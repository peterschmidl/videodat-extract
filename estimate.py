# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Peter Schmidl
"""
Reads the faint second field of a deinterlaced capture (recover.py --estimate).

Many deinterlacers do not drop the second field but blend it weakly into the
rows around the data lines. A small neural network reads its bits from the top
eight picture rows. The result is a guess with a known certainty, never a
received byte, so everything taken from here is labelled:

  verified    the block checksum confirms the estimated bytes
  corrected   the checksum matched after changing one or two uncertain bits
  estimated   not confirmed

A model only fits recordings that were converted in the same way as the one it
was trained on. recover.py tests that: each block is sent twice, so for many
faint bytes the true value is known from the other copy.

A second kind of model reads all four data lines of a frame. It is meant for
captures that were scaled from 576 to 480 rows after both fields were put
together: neighbouring data lines then share a picture row, and the last line
is a mixture of two frames. Such a model also looks at the frames before and
after.

Needs numpy. Models are made with train_estimate.py.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

THREADS = min(8, os.cpu_count() or 1)
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "models", "faint-field.npz")
ROWS = 8                        # picture rows the network looks at
SUB = 8                         # samples per bit
FRAME_BYTES, HALF = 40, 20      # per frame sent / per field
OFFSETS = (-1, 0)               # broadcast frame the faint field belongs to
MIN_FIT = 0.85                  # known bits a fitting model gets right
MIN_BYTE = 0.5                  # less certain bytes stay missing
MIN_CONTROL = 0.95              # same for the bytes that steer the decoder
MIN_PROOF = 0.99                # certainty needed to trust a checksum match
CLEAR = 0.999                   # a byte read this well counts as received
RECEIVED = 0.97                 # same for ClearField, on its own scale


def sample_grid(phase, bit_width):
    """Picture columns of the SUB samples in each of the 100 bits."""
    return phase + (np.arange(100 * SUB) / SUB - (SUB / 2 - 0.5) / SUB) \
        * bit_width


def resample(rows, phase, bit_width):
    """uint8 [frames, ROWS, width] -> float [frames, 100, ROWS * SUB]."""
    x = np.clip(sample_grid(phase, bit_width), 0, rows.shape[2] - 1.001)
    k = x.astype(int)
    q = (x - k).astype(np.float32)
    v = (rows[:, :, k] * (1 - q) + rows[:, :, k + 1] * q) / 128 - 1
    return v.reshape(-1, ROWS, 100, SUB).transpose(0, 2, 1, 3) \
        .reshape(-1, 100, ROWS * SUB)


class Model:
    """The network of train_estimate.py, evaluated with numpy."""

    def __init__(self, path):
        with np.load(path) as z:
            self.w = {k: z[k].astype(np.float32) for k in z.files
                      if z[k].dtype.kind == "f"}
            self.lines = str(z["lines"])
        self.depth = sum(k.startswith("conv5_") for k in self.w)
        # reads all four lines, not only the two of the faint field
        self.full = self.w["out_w"].shape[1] == 4
        # frames it looks at before and after the current one
        self.around = (self.w["in_w"].shape[0] // 5 - 10) // (2 * ROWS * SUB)
        self.position = np.tile(np.eye(10, dtype=np.float32), (10, 1))

    @staticmethod
    def conv5(x, weight, bias):
        n, _, c = x.shape
        pad = np.zeros((n, 104, c), np.float32)
        pad[:, 2:102] = x
        wide = np.concatenate([pad[:, i:i + 100] for i in range(5)], 2)
        return wide @ weight + bias

    def __call__(self, rows, phase, bit_width):
        """Log odds for 'bit is 1': [frames, 20 or 40 bytes, 8 bits LSB first].

        rows has to contain the frames around the wanted ones as well."""
        # numpy frees the interpreter lock while it calculates, so threads
        # really run side by side (some builds of it use only one core)
        step, extra = 32, 2 * self.around
        parts = [rows[a:a + step + extra]
                 for a in range(0, len(rows) - extra, step)]
        with ThreadPoolExecutor(THREADS) as pool:
            return np.concatenate(list(pool.map(
                lambda part: self.read(part, phase, bit_width), parts)))

    def read(self, rows, phase, bit_width):
        w = self.w
        x = resample(rows, phase, bit_width)
        n = len(x) - 2 * self.around
        x = np.concatenate(
            [x[i:i + n] for i in range(2 * self.around + 1)]
            + [np.broadcast_to(self.position, (n, 100, 10))], 2)
        h = self.conv5(x, w["in_w"], w["in_b"])
        for i in range(self.depth):
            t = np.maximum(h * w[f"scale5_{i}"] + w[f"shift5_{i}"], 0)
            t = self.conv5(t, w[f"conv5_{i}"], w[f"bias5_{i}"])
            t = np.maximum(t * w[f"scale1_{i}"] + w[f"shift1_{i}"], 0)
            h = h + t @ w[f"conv1_{i}"] + w[f"bias1_{i}"]
        out = (h @ w["out_w"] + w["out_b"]) * w["certainty"]
        return out.transpose(0, 2, 1).reshape(n, -1, 10)[:, :, 1:9]


def has_signal(rows, phase, bit_width):
    """Which frames show data: start bits are bright, stop bits are dark."""
    x = phase + np.arange(100) * bit_width
    v = rows[:, :, np.clip(np.round(x).astype(int), 0, rows.shape[2] - 1)] \
        .astype(np.float32)
    return (v[:, :, 0::10].mean(2) - v[:, :, 9::10].mean(2)).max(1) > 60


class FaintField:
    """Collects the picture rows frame by frame and reads them in batches.

    first: picture row where the data lines begin. push() needs the top
    `rows` rows of each frame."""

    def __init__(self, model, width, phase, bit_width, first=0):
        self.model, self.width = model, width
        self.grid = phase, bit_width
        self.first, self.rows = first, first + ROWS
        self.batch, self.parts = [], []

    def push(self, buf):
        row = np.frombuffer(buf, np.uint8, ROWS * self.width,
                            self.first * self.width).reshape(ROWS, self.width)
        if not self.batch:
            self.batch = [row] * self.model.around
        self.batch.append(row)
        if len(self.batch) == 256 + 2 * self.model.around:
            self.flush()

    def flush(self):
        """Read all frames whose neighbours are known."""
        around = self.model.around
        if len(self.batch) <= 2 * around:
            return
        rows = np.stack(self.batch)
        out = self.model(rows, *self.grid)
        if self.model.full:
            out[~has_signal(rows[around:len(rows) - around], *self.grid)] = 0
        self.parts.append(out)
        self.batch = self.batch[len(self.batch) - 2 * around:]

    def logits(self):
        if self.batch:
            self.batch += [self.batch[-1]] * self.model.around
            self.flush()
            self.batch = []
        return np.concatenate(self.parts) if self.parts \
            else np.zeros((0, FRAME_BYTES if self.model.full else HALF, 8),
                          np.float32)


class ClearField:
    """A second look at the two clear lines of each frame.

    At a low resolution or bit rate, neighbouring bits run into each other and
    some are misread. A linear filter over the bits and picture rows around
    each bit corrects many of them, and its output tells how certain a bit is.
    It is fitted to the recording itself: nearly all bits are read correctly
    anyway, so they can serve as the example."""

    LINES = 4                   # picture rows it looks at
    STEPS = np.arange(-4, 5) / 2        # samples around a bit, in bits
    PART = 4000                 # frames that share a filter
    # Log odds per unit of output. Measured with bytes that were received
    # twice: at 0.1, 26 % of the bits are wrong, at 0.3 about 3 %.
    SCALE, LIMIT = 12.0, 7.0

    def __init__(self, width, phase, bit_width, first=0):
        self.width, self.first, self.rows = width, first, []
        bits = np.array([10 * b + 1 + k for b in range(10) for k in range(8)])
        x = phase + (bits[:, None] + self.STEPS) * bit_width
        self.x = np.clip(x, 0, width - 1.01)

    def push(self, buf):
        self.rows.append(np.frombuffer(buf, np.uint8, self.LINES * self.width,
                                       self.first * self.width).copy())

    def read(self, frames):
        """Log odds for 'bit is 1': [frames, 20 bytes, 8 bits]. frames: the
        lines as recover.read_lines() read them; unreadable ones stay 0."""
        seen = np.array([[-1 if v is None else v for v in f] for f in frames])
        ones = (np.maximum(seen, 0)[..., None] >> np.arange(8) & 1) * 2.0 - 1
        out = (ones * self.LIMIT * (seen >= 0)[..., None]).astype(np.float32)
        k = self.x.astype(int)
        q = (self.x - k).astype(np.float32)
        for a in range(0, len(frames), self.PART):
            v = np.stack(self.rows[a:a + self.PART]).reshape(
                -1, self.LINES, self.width)
            v = v[:, :, k] * (1 - q) + v[:, :, k + 1] * q
            v = (v - v.mean((2, 3), keepdims=True)) / 50
            v = v.transpose(0, 2, 1, 3).reshape(len(v), 80, -1)
            v = np.concatenate([v, np.ones_like(v[..., :1])], 2)
            for line in (0, 10):
                good = np.flatnonzero(seen[a:a + self.PART, line] >= 0)
                if len(good) < 200:
                    continue
                x = v[good].reshape(-1, v.shape[2])
                y = ones[a + good, line:line + 10].reshape(-1)
                fit = np.linalg.solve(x.T @ x + 10 * np.eye(x.shape[1]),
                                      x.T @ y)
                out[a + good, line:line + 10] = np.clip(
                    (x @ fit).reshape(-1, 10, 8) * self.SCALE,
                    -self.LIMIT, self.LIMIT)
        return out

    @staticmethod
    def lines(logits, least=0.0):
        """The bytes in the form of recover.read_lines(), None where a line is
        unreadable or a byte less certain than `least`."""
        best, sure = values(logits)
        sure[~logits.any(2)] = -1
        return [[v if ok else None for v, ok in zip(a, b)]
                for a, b in zip(best.tolist(), (sure >= least).tolist())]


def values(logits):
    """(most likely byte, its certainty) for log odds [..., 8]."""
    best = ((logits > 0) << np.arange(8)).sum(-1)
    sure = np.exp(-np.logaddexp(0, -np.abs(logits.astype(float))).sum(-1))
    return best, sure


def clear_bytes(logits):
    """What a model for all lines read beyond doubt, in the form of
    recover.read_lines(): 40 values per frame, None where uncertain."""
    best, sure = values(logits)
    return [[v if ok else None for v, ok in zip(a, b)]
            for a, b in zip(best.tolist(), (sure >= CLEAR).tolist())]


# --------------------------------------------------------------- placement

def known_bits(slots, truth, offset):
    """What the faint field of each frame must contain if it belongs to the
    broadcast frame `offset` away: [frames, 20, 8] with -1 = unknown."""
    out = np.full((len(slots), HALF), -1, np.int16)
    for f, t in enumerate(slots):
        if t is not None:
            at = (t + offset) * FRAME_BYTES + HALF
            out[f] = [truth.get(at + i, -1) for i in range(HALF)]
    bits = (out[..., None] >> np.arange(8) & 1).astype(np.int8)
    bits[out < 0] = -1
    return bits


def place(logits, slots, truth):
    """Find the broadcast frame of each faint field.

    Returns ({broadcast frame: captured frame}, share of known bits read
    correctly, number of known bits). Frames that fit nowhere are not used; if
    they are the majority, the model is wrong and all frames are counted."""
    cost, count, known = [], [], []
    window = np.ones(7)         # neighbouring frames decide together
    for offset in OFFSETS:
        bits = known_bits(slots, truth, offset)
        mask = bits >= 0
        loss = (np.logaddexp(0, np.where(bits == 1, -logits, logits))
                * mask).sum((1, 2))
        n = mask.sum((1, 2))
        if len(n) >= len(window):
            loss = np.convolve(loss, window, "same")
            n = np.convolve(n, window, "same")
        cost.append(np.where(n > 0, loss / np.maximum(n, 1), 9.0))
        known.append(bits)
    cost = np.array(cost)
    pick, best = cost.argmin(0), cost.min(0)
    testable = best < 9
    limit = 0.6                             # 0.69 would be pure chance
    if (best[testable] > limit).mean() > 0.5:
        limit = 8.9
    right = total = 0
    where, price = {}, {}
    for f, t in enumerate(slots):
        if t is None or best[f] > limit:
            continue
        bits = known[pick[f]][f]
        mask = bits >= 0
        right += int(((logits[f] > 0) == (bits == 1))[mask].sum())
        total += int(mask.sum())
        t += OFFSETS[pick[f]]
        if t not in where or best[f] < price[t]:
            where[t], price[t] = f, best[f]
    return where, right / max(1, total), total


def collect(logits, where, copies, first=None, out=None):
    """Add up the evidence of all copies: {block: {index: 8 log odds}}.

    first: position of the bytes of `logits` in the frame (default: they are
    the last ones), out: evidence to add to."""
    out = {} if out is None else out
    first = FRAME_BYTES - logits.shape[1] if first is None else first
    for number, _, _, positions in copies:
        block = out.setdefault(number, {})
        for i, pos in enumerate(positions):
            t, k = divmod(pos, FRAME_BYTES)
            if 0 <= k - first < logits.shape[1] and t in where:
                v = logits[where[t], k - first].astype(float)
                block[i] = block[i] + v if i in block else v
    return out


# ------------------------------------------------------------ filling gaps

def match_chance(steps, flips, target):
    """Probability that random bit errors change the 16-bit sum by `target`.

    steps: change of the sum if a bit is wrong, flips: probability of that."""
    dist = np.zeros(65536)
    dist[0] = 1
    for d, p in zip(steps, flips):
        if p > 1e-5:
            dist = dist * (1 - p) + np.roll(dist, d) * p
    return dist[target & 0xFFFF]


def prove(body, spots, odds):
    """Use the checksum on a block without gaps.

    body: the block with the most likely values, spots: estimated positions,
    odds: their log odds. Returns the label and the final block, or None.

    A plain sum is a weak check: two wrong bits can cancel each other out. So a
    match only counts if it is far more likely to be the truth than all other
    combinations of bit errors that would match as well."""
    err = sum(body[2:-2]) - body[-2] - (body[-1] << 8)
    size = len(body)
    steps, flips, places = [], [], []
    for i, row in zip(spots, odds):
        # payload bytes add to the sum, the checksum bytes are subtracted
        unit = {size - 2: -1, size - 1: -256}.get(i, 1)
        for k in range(8):
            steps.append(unit * (-1 if body[i] >> k & 1 else 1) * (1 << k))
            flips.append(1 / (1 + np.exp(abs(row[k]))))
            places.append((i, k))
    flips = np.array(flips)
    sure = np.prod(1 - flips)
    ratio = flips / (1 - flips)
    best = (sure, ()) if err & 0xFFFF == 0 else (0, ())
    weak = np.argsort(-flips)[:32]
    for n, a in enumerate(weak):
        if (err + steps[a]) & 0xFFFF == 0:
            best = max(best, (sure * ratio[a], (a,)))
        for b in weak[:n]:
            if (err + steps[a] + steps[b]) & 0xFFFF == 0:
                best = max(best, (sure * ratio[a] * ratio[b], (a, b)))
    if best[0] < 1e-12:
        return None
    if best[0] < MIN_PROOF and \
            best[0] < MIN_PROOF * match_chance(steps, flips, -err):
        return None
    body = list(body)
    for j in best[1]:
        i, k = places[j]
        body[i] ^= 1 << k
    return ("corrected" if best[1] else "verified"), body


def fill(body, evidence):
    """Fill the gaps (None) of a block. Received bytes are never changed.

    Returns (block, notes); notes[i] is None for a received byte, or
    (label, certainty) for an estimated one."""
    gaps = [i for i, v in enumerate(body) if v is None]
    spots = [i for i in gaps if i in evidence]
    notes = [None] * len(body)
    if not spots:
        return body, notes
    odds = [evidence[i] for i in spots]
    out = list(body)
    for i, row in zip(spots, odds):
        out[i] = int(sum(1 << k for k in range(8) if row[k] > 0))
    if spots == gaps:
        proof = prove(out, spots, odds)
        if proof:
            for i in spots:
                notes[i] = proof[0], 1.0
            return proof[1], notes
    control = len(body) < 263
    for i, row in zip(spots, odds):
        certainty = float(np.prod(1 / (1 + np.exp(-np.abs(row)))))
        if certainty < (MIN_CONTROL if control or i < 6 else MIN_BYTE):
            out[i] = None
        else:
            notes[i] = "estimated", certainty
    return out, notes


def drop_clear(body, notes, evidence):
    """Bytes that were read beyond doubt count as received, not as estimated
    (for models that read all lines)."""
    notes = list(notes)
    spots = [i for i, n in enumerate(notes) if n and i in evidence]
    if spots:
        best, sure = values(np.array([evidence[i] for i in spots]))
        for i, v, p in zip(spots, best, sure):
            if p >= CLEAR and v == body[i]:
                notes[i] = None
    return notes
