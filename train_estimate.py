#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Peter Schmidl
"""
Trains a model for recover.py --estimate from a recording.

No original data is needed: every block is sent twice, so many bytes of the
faint second field are known from the other copy. The recording should be long
(about half an hour or more) and must show a faint second field; tune.py tells.

Two sections are kept out of the training: one to choose the best state of the
network, one for the final, honest accuracy figure. --skip keeps out more.

Needs numpy and PyTorch; a graphics card makes it much faster.

    python train_estimate.py WDR.mp4 -o models/wdr1995.npz
"""
import argparse
import collections
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import recover
from estimate import HALF, OFFSETS, ROWS, SUB, known_bits
from main import probe_dimensions, require_ffmpeg


class Net(nn.Module):
    def __init__(self, channels, depth):
        super().__init__()
        c = channels
        self.first = nn.Conv1d(ROWS * SUB + 10, c, 5, padding=2)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.BatchNorm1d(c), nn.ReLU(), nn.Conv1d(c, c, 5, padding=2),
            nn.BatchNorm1d(c), nn.ReLU(), nn.Dropout(0.3), nn.Conv1d(c, c, 1))
            for _ in range(depth))
        self.last = nn.Conv1d(c, 2, 1)
        self.register_buffer("position", torch.eye(10).repeat(1, 10))

    def forward(self, x):
        h = self.first(torch.cat(
            [x, self.position.expand(len(x), -1, -1)], 1))
        for block in self.blocks:
            h = h + block(h)
        return self.last(h).reshape(len(x), HALF, 10)[:, :, 1:9]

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

    def __init__(self, rows, bits, phase, bit_width, device):
        self.rows = torch.from_numpy(rows).to(device)
        self.bits = torch.from_numpy(bits).to(device)
        self.phase, self.bit_width = phase, bit_width
        self.steps = (torch.arange(100 * SUB, device=device) / SUB
                      - (SUB / 2 - 0.5) / SUB)

    def batch(self, idx, vary=False):
        n, dev = len(idx), self.rows.device
        rows = self.rows[idx].float()
        phase = torch.full((n, 1), self.phase, device=dev)
        bw = torch.full((n, 1), self.bit_width, device=dev)
        if vary:        # tune.py does not hit the grid exactly
            phase = phase + (torch.rand_like(phase) - 0.5) * 0.3 * bw
            bw = bw * (1 + (torch.rand_like(bw) - 0.5) * 0.003)
        x = (phase + self.steps * bw).clamp(0, rows.shape[2] - 1.001)
        k = x.long()
        q = (x - k)[:, None]
        k = k[:, None].expand(-1, ROWS, -1)
        v = (rows.gather(2, k) * (1 - q) + rows.gather(2, k + 1) * q) / 128 - 1
        if vary:        # brightness, contrast, noise
            gain = 1 + 0.06 * (torch.rand(n, 1, 1, device=dev) - 0.5)
            lift = 0.06 * (torch.rand(n, 1, 1, device=dev) - 0.5)
            v = v * gain + lift + 0.05 * torch.randn_like(v)
        return v.reshape(n, ROWS, 100, SUB).transpose(2, 3) \
            .reshape(n, ROWS * SUB, 100)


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


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Train a model for recover.py --estimate.")
    ap.add_argument("input")
    ap.add_argument("-o", "--output", default="model.npz")
    ap.add_argument("--lines", default="0,2")
    ap.add_argument("--bit-width", type=float, default=8.02)
    ap.add_argument("--phase", type=float, default=35.0)
    ap.add_argument("--adr", type=lambda v: int(v, 16))
    ap.add_argument("--minutes", type=float, default=10,
                    help="training time (default: 10)")
    ap.add_argument("--skip", default="", metavar="FIRST-LAST",
                    help="more frames to keep out, e.g. of a test clip")
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--depth", type=int, default=6)
    args = ap.parse_args(argv)

    require_ffmpeg()
    dims = probe_dimensions(args.input)
    if dims is None:
        ap.error("cannot probe input")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    rows = []
    mixes = [recover.parse_mix(v) for v in args.lines.split(",")]
    frames = list(recover.read_lines(
        args.input, dims[0], mixes, args.phase, args.bit_width,
        lambda buf: rows.append(np.frombuffer(buf, np.uint8, ROWS * dims[0])
                                .reshape(ROWS, dims[0]))))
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
    print(f"frames       : {n}, for training {len(train)}, "
          f"for choosing {len(val)}, for the final test {len(final)}")
    if len(train) < 5000 or not len(val) or not len(final):
        sys.exit("not enough known data in this recording")

    data = Data(np.stack(rows), bits, args.phase, args.bit_width, device)
    del rows
    net = Net(args.channels, args.depth).to(device)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.1)
    best, step, start = (0, None, 1.0), 0, time.time()
    while (done := (time.time() - start) / (60 * args.minutes)) < 1:
        for g in opt.param_groups:
            g["lr"] = 2e-3 * min(1, step / 500) * max(
                0.01, np.cos(done * np.pi / 2) ** 2)
        net.train()
        idx = train[torch.randint(len(train), (192,), device=device)]
        loss, count = per_frame(net(data.batch(idx, vary=True)),
                                data.bits[idx])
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
            score, logits, true = test(net, data, val)
            if score > best[0]:
                # certainty: makes "90 % sure" come true in 90 % of cases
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
    score, logits, true = test(net, data, final)
    said = torch.sigmoid(logits.abs() * best[2]).mean().item()
    print(f"final test   : {100 * score:.2f}% of bits right on unseen frames "
          f"(the model expects {100 * said:.2f}%)")
    arrays = {k: v.astype(np.float16) for k, v in net.export().items()}
    np.savez_compressed(args.output, certainty=np.float32(best[2]),
                        lines=args.lines, score=np.float32(score), **arrays)
    print(f"model        : {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
