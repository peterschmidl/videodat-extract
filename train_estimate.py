#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Peter Schmidl
"""
Trains a model for recover.py --estimate from a recording.

No original data is needed: every block is sent twice, so many bytes of the
faint second field are known from the other copy. The recording should be long
(about half an hour or more) and must show a faint second field; tune.py tells.

With --all-lines, it makes a model that reads all four data lines of a frame.
This is for captures that were scaled from 576 to 480 rows and still contain
both fields, but blended together. It starts with a rough guess from the
brightness levels and then learns from blocks with a correct checksum.

Several recordings can be given at once. The model then learns from all of
them in equal shares, so that one model fits all of them.
--lines, --bit-width, --phase, --first-row, --adr and --skip then take one
value per recording; a single value counts for all of them.

Two sections are kept out of the training: one to choose the best state of the
network, one for the final, honest accuracy figure. --skip keeps out more.

Needs numpy and PyTorch; a graphics card makes it much faster.

    python train_estimate.py WDR.mp4 WDR_10_94.mp4 --bit-width 8.032 5.962 \\
        --phase 33.8 28.1 -o models/faint-field.npz
    python train_estimate.py WDR_6_95.mp4 --all-lines --bit-width 6.155 \\
        --phase 22.4 -o models/blended-lines.npz
"""
import argparse
import collections
import itertools
import os
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import estimate
import recover
from estimate import FRAME_BYTES, HALF, OFFSETS, ROWS, SUB, known_bits
from main import probe_dimensions, require_ffmpeg
from version import VERSION


class Net(nn.Module):
    def __init__(self, channels, depth, around=0, lines=2):
        super().__init__()
        c = channels
        self.first = nn.Conv1d(ROWS * SUB * (2 * around + 1) + 10, c, 5,
                               padding=2)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.BatchNorm1d(c), nn.ReLU(), nn.Conv1d(c, c, 5, padding=2),
            nn.BatchNorm1d(c), nn.ReLU(), nn.Dropout(0.3), nn.Conv1d(c, c, 1))
            for _ in range(depth))
        self.last = nn.Conv1d(c, lines, 1)
        self.register_buffer("position", torch.eye(10).repeat(1, 10))

    def forward(self, x):
        h = self.first(torch.cat(
            [x, self.position.expand(len(x), -1, -1)], 1))
        for block in self.blocks:
            h = h + block(h)
        return self.last(h).reshape(len(x), -1, 10)[:, :, 1:9]

    def export(self):
        """Weights in the layout estimate.Model expects."""
        def conv(layer):
            w = layer.weight.detach().cpu().numpy()     # out, in, kernel
            return (w.transpose(2, 1, 0).reshape(-1, w.shape[0]),
                    layer.bias.detach().cpu().numpy())

        def norm(layer):
            scale = layer.weight / torch.sqrt(layer.running_var + layer.eps)
            shift = layer.bias - layer.running_mean * scale
            return scale.detach().cpu().numpy(), shift.detach().cpu().numpy()

        out = {}
        out["in_w"], out["in_b"] = conv(self.first)
        for i, b in enumerate(self.blocks):
            out[f"scale5_{i}"], out[f"shift5_{i}"] = norm(b[0])
            out[f"conv5_{i}"], out[f"bias5_{i}"] = conv(b[2])
            out[f"scale1_{i}"], out[f"shift1_{i}"] = norm(b[3])
            out[f"conv1_{i}"], out[f"bias1_{i}"] = conv(b[6])
        out["out_w"], out["out_b"] = conv(self.last)
        return out


class Data:
    """Picture rows and known bits, kept on the training device."""

    def __init__(self, rows, bits, phase, bit_width, device, around=0):
        self.around = around
        self.rows = torch.from_numpy(rows).to(device)
        self.bits = torch.from_numpy(bits).to(device)
        self.phase, self.bit_width = phase, bit_width
        self.steps = (torch.arange(100 * SUB, device=device) / SUB
                      - (SUB / 2 - 0.5) / SUB)

    def batch(self, idx, vary=False):
        n, dev = len(idx), self.rows.device
        # the frames around it are treated like additional picture rows
        rows = torch.cat([self.rows[(idx + t).clamp(0, len(self.rows) - 1)]
                          for t in range(-self.around, self.around + 1)],
                         1).float()
        count = rows.shape[1]
        phase = torch.full((n, 1), self.phase, device=dev)
        bw = torch.full((n, 1), self.bit_width, device=dev)
        if vary:        # tune.py does not hit the grid exactly
            phase = phase + (torch.rand_like(phase) - 0.5) * 0.3 * bw
            bw = bw * (1 + (torch.rand_like(bw) - 0.5) * 0.003)
        x = (phase + self.steps * bw).clamp(0, rows.shape[2] - 1.001)
        k = x.long()
        q = (x - k)[:, None]
        k = k[:, None].expand(-1, count, -1)
        v = (rows.gather(2, k) * (1 - q) + rows.gather(2, k + 1) * q) / 128 - 1
        if vary:        # brightness, contrast, noise
            gain = 1 + 0.06 * (torch.rand(n, 1, 1, device=dev) - 0.5)
            lift = 0.06 * (torch.rand(n, 1, 1, device=dev) - 0.5)
            v = v * gain + lift + 0.05 * torch.randn_like(v)
        return v.reshape(n, count, 100, SUB).transpose(2, 3) \
            .reshape(n, count * SUB, 100)


def per_frame(logits, bits):
    """Loss sum and number of known bits per frame and possible position."""
    mask = bits >= 0
    loss = F.binary_cross_entropy_with_logits(
        logits[:, None].expand(bits.shape), bits.clamp(0).float(),
        reduction="none") * mask
    return loss.sum((2, 3)), mask.sum((2, 3))


def test(net, data, idx):
    """(share of bits right, log odds, true bits) on the given frames."""
    net.eval()
    with torch.no_grad():
        logits = torch.cat([net(data.batch(i)) for i in idx.split(1024)])
        bits = data.bits[idx]
        loss, n = per_frame(logits, bits)
        kernel = torch.ones(1, 1, 7, device=loss.device)

        def smooth(v):
            return F.conv1d(v.float().T[:, None], kernel, padding=3)[:, 0].T
        loss, n = smooth(loss), smooth(n)
        mean = torch.where(n > 0, loss / n.clamp(min=1), 9.0)
        best, pick = mean.min(1)
        bits = bits[torch.arange(len(idx), device=idx.device), pick]
        mask = (bits >= 0) & (best < 0.6)[:, None, None]
        logits, bits = logits[mask], bits[mask]
        return ((logits > 0) == (bits == 1)).float().mean().item(), \
            logits, bits


# ----------------------------------------------- all four lines of a frame

def guess_lines(rows, phase, bit_width, height):
    """First guess of the bits of all four lines, without any training.

    The scaled picture rows are weighted sums of the four data lines, so each
    of the 16 possible combinations of bits has its own brightness levels. The
    weights start from the geometry and are then fitted to the recording.
    Returns bits and margins [frames, 4 lines in broadcast order, 100]."""
    x = phase + np.arange(100) * bit_width
    k = x.astype(int)
    q = (x - k).astype(np.float32)
    level = (rows[:, :5, k] * (1 - q) + rows[:, :5, k + 1] * q) \
        .transpose(0, 2, 1)                             # frames, bits, rows
    codes = np.array(list(itertools.product((0, 1), repeat=4)), np.float32)
    step = 576 / height
    some = level[np.random.default_rng(0).integers(0, len(level), 600)] \
        .reshape(-1, 5)
    best = None
    for start in np.arange(-1.5, 1.51, 0.25):           # rows cut off on top
        centre = (np.arange(5) + 0.5) * step - 0.5 + start
        weight = np.maximum(0, 1 - np.abs(
            np.arange(4) - centre[:, None]) / step) * 240 / step
        base = np.zeros(5)
        for _ in range(25):
            want = np.clip(base + codes @ weight.T, 0, 255)
            far = ((some[:, None] - want) ** 2).sum(2)
            pick = far.argmin(1)
            a = np.c_[codes[pick], np.ones(len(some))]
            fit = np.linalg.lstsq(a, some, rcond=None)[0]
            weight, base = fit[:4].T, fit[4]
        # all four lines have to be visible somewhere
        score = far.min(1).mean() + 1e4 * (weight.max(0) < 20).sum()
        if best is None or score < best[0]:
            best = score, weight, base
    _, weight, base = best
    print("rows         : shares of the four lines in % (top to bottom)")
    for r, w in enumerate(weight):
        print(f"  row {r}      : " + " ".join(f"{100 * v / 255:5.0f}"
                                             for v in w))
    want = np.clip(base + codes @ weight.T, 0, 255)
    bits = np.zeros((len(rows), 4, 100), np.int8)
    margin = np.zeros((len(rows), 100), np.float32)
    for a in range(0, len(rows), 1000):
        far = np.sqrt(((level[a:a + 1000, :, None] - want) ** 2).sum(3))
        pick = far.argmin(2)
        bits[a:a + 1000] = codes[pick].transpose(0, 2, 1)
        low = np.partition(far, 1, 2)
        margin[a:a + 1000] = low[:, :, 1] - low[:, :, 0]
    # picture lines 0, 2 are the first field, 1, 3 the second
    return bits[:, (0, 2, 1, 3)], margin


def confirmed_bits(logits):
    """Bits of all blocks whose checksum is right: [frames, 40, 8], -1 where
    unknown."""
    stats = collections.Counter()
    _, copies, evidence, at = recover.read_all_lines(logits, stats)
    blocks = recover.finish(recover.merge(copies), stats, evidence, full=True)
    good = {n for n, b in blocks.items() if b[2] in ("verified", "corrected")}
    print(f"blocks       : {len(good)} of {len(blocks)} have a correct "
          "checksum", flush=True)
    value = np.full((len(logits), FRAME_BYTES), -1, np.int16)
    for number, _, _, where in copies:
        if number in good and len(where) == len(blocks[number][1]) + 8:
            body = blocks[number][1]
            for i, pos in enumerate(where[6:-2]):
                t, k = divmod(pos, FRAME_BYTES)
                if t in at:
                    value[at[t], k] = body[i]
    bits = (value[..., None] >> np.arange(8) & 1).astype(np.int8)
    bits[value < 0] = -1
    return bits, len(good), len(blocks)


def fit_lines(net, data, train, minutes, weight=None):
    """Train on data.bits (-1 = unknown) of the given frames."""
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.05)
    start, step = time.time(), 0
    while (done := (time.time() - start) / (60 * minutes)) < 1:
        for g in opt.param_groups:
            g["lr"] = 3e-3 * min(1, step / 300) * max(
                0.01, np.cos(done * np.pi / 2) ** 2)
        net.train()
        idx = train[torch.randint(len(train), (192,), device=train.device)]
        bits = data.bits[idx]
        mask = (bits >= 0).float()
        if weight is not None:
            mask = mask * weight[idx]
        loss = F.binary_cross_entropy_with_logits(
            net(data.batch(idx, vary=True)), bits.clamp(0).float(),
            reduction="none")
        loss = (loss * mask).sum() / mask.sum().clamp(min=1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
    net.eval()


def read_frames(net, data):
    idx = torch.arange(len(data.rows), device=data.rows.device)
    with torch.no_grad():
        return torch.cat([net(data.batch(i)) for i in idx.split(512)])


def line_errors(logits, bits, frames):
    """Share of wrong bits for each of the four lines."""
    bits, logits = bits[frames], logits[frames]
    wrong = ((logits > 0) != (bits == 1)) & (bits >= 0)
    shape = len(frames), 4, 80
    return (wrong.reshape(shape).sum((0, 2))
            / (bits >= 0).reshape(shape).sum((0, 2)).clamp(min=1)).tolist()


def train_all_lines(args, width, height, device):
    recover.check_grid(width, args.phase, args.bit_width)
    rows = np.stack([top_rows(buf, width, args.first_row) for buf in
                     recover.read_rows(args.input, width,
                                       args.first_row + ROWS)])
    n = len(rows)
    signal = estimate.has_signal(rows, args.phase, args.bit_width)
    print(f"frames       : {n}, with data lines: {signal.sum()}")
    if signal.sum() < 5000:
        sys.exit("not enough data in this recording")
    val, final = np.zeros(n, bool), np.zeros(n, bool)
    val[int(n * .45):int(n * .50)] = True
    final[int(n * .68):int(n * .80)] = True

    def frames(mask):
        return torch.from_numpy(np.where(mask & signal)[0]).to(device)

    def network():
        return Net(args.channels, args.depth, args.around, 4).to(device)

    def without_signal(logits):
        logits[torch.from_numpy(~signal).to(device)] = 0
        return logits

    # 1. learn from the guess. The last line is left out: it is a mixture of
    # two frames, so its guess is often wrong. The other copy covers it.
    bits, margin = guess_lines(rows, args.phase, args.bit_width, height)
    guess = (1 - bits.reshape(n, FRAME_BYTES, 10)[:, :, 1:9]).astype(np.int8)
    guess[:, 30:] = -1
    sure = np.repeat(margin[:, None] > 12, 4, 1) \
        .reshape(n, FRAME_BYTES, 10)[:, :, 1:9]
    guess[~sure] = -1
    data = Data(rows, guess, args.phase, args.bit_width, device, args.around)
    del bits, margin, sure, guess
    net = network()
    fit_lines(net, data, frames(~val & ~final), args.minutes * 0.15)
    logits = without_signal(read_frames(net, data))
    logits[:, 30:] = 0

    # 2. learn from blocks with a correct checksum, which grow in number
    for share in (0.25, 0.6):
        bits, good, total = confirmed_bits(logits.cpu().numpy())
        if good < 100:
            sys.exit("the lines cannot be separated: too few blocks are "
                     "confirmed by their checksum")
        data.bits = torch.from_numpy(bits).to(device)
        known = (bits >= 0).any((1, 2))
        net = network()
        fit_lines(net, data, frames(known & ~val & ~final),
                  args.minutes * share)
        logits = read_frames(net, data)
        # certainty of each line: makes "90 % sure" come true in 90 % of cases
        use = frames(known & val)
        certainty = []
        for line in range(4):
            part = slice(10 * line, 10 * line + 10)
            true, odds = data.bits[use][:, part], logits[use][:, part]
            sign = torch.where(true == 1, 1.0, -1.0) * odds
            certainty.append(min(np.arange(0.3, 1.55, 0.05), key=lambda c:
                                 F.softplus(-sign[true >= 0] * c)
                                 .mean().item()))
        scale = torch.tensor(certainty, device=device, dtype=torch.float32)
        logits = without_signal(
            logits * scale.repeat_interleave(10)[None, :, None])
        wrong = line_errors(logits, data.bits, frames(known & final))
        print("wrong bits   : " + ", ".join(
            f"{100 * v:.3f}%" for v in wrong)
            + " in the four lines (unseen frames)", flush=True)
    confirmed_bits(logits.cpu().numpy())
    save(args, net, np.array(certainty, np.float32), 1 - np.mean(wrong),
         "all")


def save(args, net, certainty, score, lines):
    arrays = {k: v.astype(np.float16) for k, v in net.export().items()}
    np.savez_compressed(args.output, certainty=certainty, lines=lines,
                        score=np.float32(score), **arrays)
    print(f"model        : {args.output}")


def top_rows(buf, width, first):
    """The picture rows that the network sees."""
    return np.frombuffer(buf, np.uint8, ROWS * width, first * width) \
        .reshape(ROWS, width)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Train a model for recover.py --estimate.")
    ap.add_argument("--version", action="version",
                    version="videodat-extract " + VERSION)
    ap.add_argument("input", nargs="+", help="one or more recordings")
    ap.add_argument("-o", "--output", default="model.npz")
    ap.add_argument("--lines", nargs="+", default=["0,2"])
    ap.add_argument("--bit-width", nargs="+", type=float, default=[8.02])
    ap.add_argument("--phase", nargs="+", type=float, default=[35.0])
    ap.add_argument("--adr", nargs="+", type=lambda v: int(v, 16),
                    default=[None])
    ap.add_argument("--first-row", nargs="+", type=int, default=[0],
                    metavar="N",
                    help="picture row where the data lines begin (default: 0)")
    ap.add_argument("--minutes", type=float, default=10,
                    help="training time (default: 10)")
    ap.add_argument("--skip", nargs="+", default=[""], metavar="FIRST-LAST",
                    help="more frames to keep out, e.g. of a test clip")
    ap.add_argument("--all-lines", action="store_true",
                    help="read all four lines of a frame (scaled captures "
                         "that still contain both fields)")
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--around", type=int, default=2,
                    help="frames before and after that a model for all lines "
                         "looks at (default: 2)")
    args = ap.parse_args(argv)

    # one setting per recording
    settings = []
    for i, path in enumerate(args.input):
        one = argparse.Namespace(**vars(args))
        one.input = path
        for name in ("lines", "bit_width", "phase", "adr", "first_row",
                     "skip"):
            values = getattr(args, name)
            if len(values) not in (1, len(args.input)):
                ap.error(f"--{name.replace('_', '-')} needs one value or one "
                         "per recording")
            setattr(one, name, values[i if len(values) > 1 else 0])
        settings.append(one)

    require_ffmpeg()
    dims = [probe_dimensions(one.input) for one in settings]
    if None in dims:
        ap.error("cannot probe input")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    if args.all_lines:
        if len(settings) > 1:
            ap.error("--all-lines learns from one recording only")
        train_all_lines(settings[0], *dims[0], device)
        return 0

    parts = [faint_data(one, width, device)
             for one, (width, _) in zip(settings, dims)]
    net = Net(args.channels, args.depth).to(device)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.1)
    share = 192 // len(parts)
    best, step, start = (0, None, 1.0), 0, time.time()
    while (done := (time.time() - start) / (60 * args.minutes)) < 1:
        for g in opt.param_groups:
            g["lr"] = 2e-3 * min(1, step / 500) * max(
                0.01, np.cos(done * np.pi / 2) ** 2)
        net.train()
        # every recording has the same share of each batch
        x, bits = [], []
        for data, train, _, _ in parts:
            idx = train[torch.randint(len(train), (share,), device=device)]
            x.append(data.batch(idx, vary=True))
            bits.append(data.bits[idx])
        loss, count = per_frame(net(torch.cat(x)), torch.cat(bits))
        # each frame counts for the position that fits it best; frames that
        # fit none were placed wrongly and are left out
        mean = torch.where(count > 0, loss / count.clamp(min=1), 9.0)
        low, pick = mean.min(1, keepdim=True)
        use = low < (9 if step < 600 else 0.75 if step < 1500 else 0.6)
        total = (loss.gather(1, pick) * use).sum() \
            / (count.gather(1, pick) * use).sum().clamp(min=1)
        opt.zero_grad()
        total.backward()
        opt.step()
        step += 1
        if step % 500 == 0 and step >= 1000:
            tests = [test(net, data, val) for data, _, val, _ in parts]
            score = np.mean([t[0] for t in tests])
            if score > best[0]:
                # certainty: makes "90 % sure" come true in 90 % of cases
                logits = torch.cat([t[1] for t in tests])
                true = torch.cat([t[2] for t in tests])
                sign = torch.where(true == 1, 1.0, -1.0) * logits
                certainty = min(np.arange(0.4, 1.5, 0.05), key=lambda c:
                                F.softplus(-sign * c).mean().item())
                best = (score, {k: v.clone() for k, v in
                                net.state_dict().items()}, certainty)
            if step % 2500 == 0:
                print(f"step {step:6}  : {100 * score:.2f}% of bits right "
                      f"(best {100 * best[0]:.2f}%)", flush=True)
    if best[1] is None:
        sys.exit("training time too short")
    net.load_state_dict(best[1])
    scores = []
    for one, (data, _, _, final) in zip(settings, parts):
        score, logits, _ = test(net, data, final)
        said = torch.sigmoid(logits.abs() * best[2]).mean().item()
        scores.append(score)
        print(f"final test   : {100 * score:.2f}% of bits right on unseen "
              f"frames of {os.path.basename(one.input)} (the model expects "
              f"{100 * said:.2f}%)")
    lines = sorted({one.lines for one in settings})
    save(args, net, np.float32(best[2]), np.mean(scores), ";".join(lines))
    return 0


def faint_data(args, width, device):
    """Picture rows and the bits of the faint field known from the other copy
    of each block: (Data, frames to train on, to choose, for the final
    test)."""
    rows = []
    mixes = [recover.parse_mix(v) for v in args.lines.split(",")]
    frames = list(recover.read_lines(
        args.input, width, mixes, args.phase, args.bit_width,
        lambda buf: rows.append(top_rows(buf, width, args.first_row)),
        args.first_row + ROWS))
    recover.DATA_ADR = args.adr if args.adr is not None \
        else recover.detect_adr(frames)
    timeline = recover.Timeline(frames)
    timeline.fit_periodic_drops(recover.probe_fps(args.input))
    asm = recover.Assembler(timeline, collections.Counter())
    copies = list(asm.bodies(asm.run()))
    truth = recover.known_bytes(copies)
    slots = [None if None in frames[f] else s
             for f, s in enumerate(asm.slot)]
    bits = np.stack([known_bits(slots, truth, o) for o in OFFSETS], 1)
    n = len(frames)

    usable = (bits >= 0).any((1, 2, 3))
    val, final, keep = (np.zeros(n, bool) for _ in range(3))
    val[int(n * .45):int(n * .50)] = True
    final[int(n * .68):int(n * .80)] = True
    keep[:] = usable & ~val & ~final
    if args.skip:
        a, b = map(int, args.skip.split("-"))
        for part in (val, final, keep):
            part[a:b + 1] = False
    train, val, final = (torch.from_numpy(np.where(m & usable)[0]).to(device)
                         for m in (keep, val, final))
    print(f"{os.path.basename(args.input)}: {n} frames, for training "
          f"{len(train)}, for choosing {len(val)}, for the final test "
          f"{len(final)}", flush=True)
    if len(train) < 5000 or not len(val) or not len(final):
        sys.exit("not enough known data in this recording")
    return Data(np.stack(rows), bits, args.phase, args.bit_width, device), \
        train, val, final


if __name__ == "__main__":
    raise SystemExit(main())
