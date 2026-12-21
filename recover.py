#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Peter Schmidl
# Based on MULTIDEC/BT848.C from MultiDec, Copyright (C) 2000 Espresso,
# itself based on code by Ralph Metzler, Marcus Metzler and Gerd Knorr.
# Ported to Python and modified in 2026.
"""
Gap-aware VideoDat decoder for deinterlaced / frame-rate-converted captures.

main.py (the MultiDec port) needs every transmitted byte in order. A capture
that was deinterlaced shows only one field clearly, so of each 40 bytes sent
per frame (2 fields x 2 lines x 10 bytes) only 20 are left; a frame-rate
conversion additionally drops or repeats whole frames. The surviving bytes are
fine, but a sequential decoder loses its place immediately.

This tool puts every surviving byte back at its position in the original
stream and then merges the copies of each block:

  1. slice two rows per frame on a fixed bit grid
  2. find block headers (56 AE ADR SYS) and use the known block lengths to
     detect dropped / repeated frames between them
  3. number the blocks: the WDR transmission sends each group of (normally
     four) blocks twice in a row, so every block exists in two copies
  4. merge the copies, verify against the checksum, and write the files with
     an exact list of the bytes that were never captured

Missing bytes are written as 0x00 (0x80 in fragments) and are listed in
<name>.missing.txt. Nothing is guessed, except in the *_preview.wav audio
files, where gaps are interpolated to make them listenable.

With --estimate, gaps are filled from the faint remains of the second field
(see estimate.py). Every byte filled in that way is listed in
<name>.estimated.txt. If many bytes of the clear lines are misread as well,
these lines are read again with a filter; uncertain bytes then count as
estimated.

Some captures still hold both fields, but blended together because the picture
was scaled to 480 rows. With --estimate and a model made for them, all four data
lines of each frame are read; --lines is not used then.

    python recover.py capture.mp4 -o out
    python recover.py capture.mp4 -o out --estimate
    python recover.py WDR_1999.mp4 -o out --bit-width 6.0 --phase 35.5 \\
        --lines "0*0.3+1,2+3*0.8-1*0.15"
    python recover.py WDR_6_95.mp4 -o out --bit-width 6.155 --phase 22.4 \\
        --estimate --model models/blended-lines.npz
"""

import argparse
import collections
import itertools
import os
import re
import struct
import subprocess
import sys
import wave

from main import probe_dimensions, require_ffmpeg

FRAME_BYTES = 40                # 2 fields x 2 lines x 10 bytes
BLOCK_SPACING = 268             # average, including the secondary channel
SURE_GAP = 6                    # cost up to which Timeline.slack() is trusted
DATA_ADR = 0x86                 # data channel; main() detects the real one
AUX_ADR = 0x01                  # secondary (KEY 5/6) channel


def wire_len(sys_byte):
    """Bytes on the wire for a block: sync, 4 header, 2^n-1 payload, checksum."""
    return (1 << (sys_byte & 15)) + 7


def probe_fps(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=r_frame_rate", "-of", "csv=p=0", path],
        capture_output=True, text=True).stdout.strip().strip(",")
    try:
        num, den = out.split("/")
        return int(num) / int(den)
    except (ValueError, ZeroDivisionError):
        return 25.0


# ---------------------------------------------------------------- slicing

def parse_mix(spec):
    """'2+3*0.8-1*0.15' -> {2: 1.0, 3: 0.8, 1: -0.15} (row: weight)."""
    mix = {}
    for sign, row, weight in re.findall(
            r"([+-]?)(\d+)(?:\*([\d.]+))?", spec.replace(" ", "")):
        mix[int(row)] = float(weight or 1) * (-1 if sign == "-" else 1)
    return mix


def read_rows(path, width, nrows):
    """Yield the top rows of each frame as 8-bit gray values."""
    # passthrough: ffmpeg's default would insert/drop frames to even out pts
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", path, "-an",
         "-vf", f"crop={width}:{nrows}:0:0:exact=1", "-fps_mode", "passthrough",
         "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
    size = width * nrows
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        yield buf
    proc.stdout.close()
    if proc.wait():
        sys.exit("ffmpeg failed")


def check_grid(width, phase, bit_width):
    if int(phase + 99 * bit_width) + 1 >= width:
        sys.exit("bit grid is wider than the picture: check --phase/--bit-width")


def read_lines(path, width, mixes, phase, bit_width, tap=None, tap_rows=8):
    """Yield per frame a list of 20 byte values (None where a line is bad).

    Each data line is a weighted mix of image rows: vertical scaling spreads a
    broadcast line over neighbouring rows, and the mix undoes that.
    tap: is called with the top rows of each frame (at least tap_rows)."""
    nrows = max(max(m) for m in mixes) + 1
    if tap:
        nrows = max(nrows, tap_rows)
    check_grid(width, phase, bit_width)
    cells = [phase + i * bit_width for i in range(100)]
    grid = [(int(x), x - int(x)) for x in cells]
    for buf in read_rows(path, width, nrows):
        if tap:
            tap(buf)
        frame = []
        for mix in mixes:
            line = None
            for r, w in mix.items():
                row = buf[r * width:(r + 1) * width]
                if line is None:
                    line = row if w == 1 else [w * v for v in row]
                else:
                    line = [a + w * v for a, v in zip(line, row)]
            lo, hi = min(line), max(line)
            if hi - lo < 90:
                frame += [None] * 10
                continue
            mid = (lo + hi) / 2
            s = [line[k] * (1 - q) + line[k + 1] * q >= mid for k, q in grid]
            if not all(s[0::10]) or any(s[9::10]):  # start high, stop low
                frame += [None] * 10
                continue
            frame += [sum((not s[b + 1 + i]) << i for i in range(8))
                      for b in range(0, 100, 10)]
        yield frame


def detect_adr(frames):
    """The data channel is the most frequent address with KEY 4 blocks."""
    seen = collections.Counter()
    for a in frames:
        for i in range(15):
            if a[i] == 0x56 and a[i + 1] == 0xAE and a[i + 5] == 4 \
                    and a[i + 3] is not None and a[i + 3] & 0x8F == 0x88:
                seen[a[i + 2]] += 1
    return seen.most_common(1)[0][0] if seen else DATA_ADR


# ------------------------------------------------- distances between headers

def build_distances(max_blocks=12, headers=1, header_cost=9):
    """distance -> [(cost, n256, n128, n8, n32, stuffed bytes), ...].

    32-byte blocks are file headers, and the transmission header: a gap may
    hide up to `headers` of them, each at `header_cost`."""
    table = collections.defaultdict(list)
    for a in range(max_blocks):
        for b in range(3):
            for c in range(3):
                for d in range(headers + 1):
                    for e in range(3):
                        table[a * 263 + b * 135 + c * 15 + d * 39 + e].append(
                            (b + 2 * c + header_cost * d + 4 * e, a, b, c, d,
                             e))
    return table


def lbn_steps():
    """(lbn, lbn) -> how many data blocks apart the two can be."""
    steps = collections.defaultdict(set)
    for tx in range(600):
        for n in range(1, 16):
            steps[tx_to_block(tx) & 255, tx_to_block(tx + n) & 255].add(n)
    return steps


def cut_header(a):
    """Position of a data block header of which the lines of a frame hold only
    a part: its beginning at their end, or its end at their beginning (then
    the position is negative)."""
    n, head = len(a), [0x56, 0xAE, DATA_ADR]
    for i in range(n - 2):
        if a[i:i + 3] == head and (i + 3 == n or a[i + 3] is None):
            return i
    if a[-2:] == head[:2]:
        return n - 2
    # SYS, LBN and KEY follow. SYS holds the length code (8: 255 bytes) and,
    # like LBN, counts the groups of blocks; KEY is 4 for data.
    for cut in (1, 2, 3):
        if a[:3 - cut] != head[cut:]:
            continue
        sys_byte, lbn, key = a[3 - cut:6 - cut]
        if None not in (sys_byte, lbn) and sys_byte & 0x8F == 0x88 and \
                sys_byte >> 4 & 7 == (lbn + 1) // 4 % 8 and key == 4:
            return -cut
    return None


class Timeline:
    """Maps captured frames to their true frame number in the broadcast."""

    def __init__(self, frames):
        self.frames = frames
        self.n = len(frames)
        self.repeat = [f > 0 and frames[f] == frames[f - 1]
                       for f in range(self.n)]
        self.anchors = []       # (frame, index, adr, sys, lbn)
        for f, a in enumerate(frames):
            if self.repeat[f]:
                continue
            for i in range(len(a) - 3):
                if (a[i] == 0x56 and a[i + 1] == 0xAE and a[i + 2] in (DATA_ADR, AUX_ADR)
                        and a[i + 3] is not None and (a[i + 3] & 15) < 10):
                    lbn = a[i + 4] if i + 4 < len(a) else None
                    # SYS bits 4-6 count block groups, so they must match LBN
                    if lbn is not None and a[i + 2] == DATA_ADR and \
                            (a[i + 3] >> 4 & 7) != (lbn + 1) // 4 % 8:
                        lbn = None
                    self.anchors.append((f, i, a[i + 2], a[i + 3], lbn))
        # headers of which only a part is visible: {frame: position}
        self.cuts = {f: i for f, i in enumerate(map(cut_header, frames))
                     if i is not None}
        self.dist = build_distances()
        # A transmission begins 0 0 1 2 1 2: the transmission header (block 0)
        # and the first file header (block 1) are 32-byte blocks, both sent
        # twice, so up to three of them can hide between two visible headers.
        self.dist_start = build_distances(headers=3, header_cost=1)
        self.start = set()      # anchors in the first blocks of a transmission
        begin = None
        for k, x in enumerate(self.anchors):
            if x[2] == DATA_ADR and x[4] is not None:
                if x[4] == 0 and x[3] & 15 == 5:
                    begin = x[0]
                elif x[4] >= 3:
                    begin = None
            if begin is not None and x[0] - begin < 60:
                self.start.add(k)
        self.steps = lbn_steps()
        self.base = list(range(self.n))

    def slack(self, x, y, start=False):
        """Frames missing between two headers, and what lies between them.

        start: the gap lies in the first blocks of a transmission."""
        d = ((self.base[y[0]] - self.base[x[0]]) * FRAME_BYTES
             + y[1] - x[1] - wire_len(x[3]))
        steps = None
        if x[2] == y[2] == DATA_ADR and None not in (x[4], y[4]):
            steps = self.steps.get((x[4], y[4]), ())
        table = self.dist_start if start else self.dist
        best = None
        for s in range(-5, 8):
            for hit in table.get(d + s * FRAME_BYTES, ()):
                cost = hit[0] + 5 * abs(s)
                if steps is not None and not any(
                        hit[1] + hit[4] + 1 <= n <= hit[1] + hit[4] + hit[3] + 1
                        for n in steps):
                    cost += 12
                if best is None or cost < best[0]:
                    best = (cost, s, hit[1:])
        return best

    def between(self, x, y, gap):
        """The partly visible headers between two complete ones, as
        [(frame, frames missing since the header before it)].

        The headers x and y tell how many frames are missing between them,
        these tell where."""
        if not gap or gap[0] > SURE_GAP or any(gap[2][1:]) or \
                wire_len(x[3]) != 263:
            return []           # only for a row of full data blocks
        found = collections.defaultdict(list)       # block -> [(missing, f)]
        for f in range(x[0] + 1, y[0]):
            if f not in self.cuts or self.repeat[f]:
                continue
            d = ((self.base[f] - self.base[x[0]]) * FRAME_BYTES
                 + self.cuts[f] - x[1])
            for n in sorted(range(1, gap[2][0] + 1),
                            key=lambda n: abs(263 * n - d)):
                missing, rest = divmod(263 * n - d, FRAME_BYTES)
                if rest == 0 and abs(missing) <= 2:
                    found[n].append((missing, f))
                    break
        # A few other bytes look like a header by chance. Where two places
        # claim to be the same one, the one that needs no shift is right.
        out, done = [], 0
        for n in sorted(found):
            best = min(found[n], key=lambda v: abs(v[0]))[0]
            for missing, f in found[n]:
                if missing == best and (not out or f > out[-1][0]):
                    out.append((f, missing - done))
                    done = missing
        return out

    def fit_periodic_drops(self, fps):
        """A 25 -> x fps conversion drops frames at a fixed period."""
        if not 20 < fps < 24.99:
            return None
        spans = []
        for x, y in zip(self.anchors, self.anchors[1:]):
            r = self.slack(x, y)
            if r and r[1] == 1 and y[0] - x[0] < 30:
                spans.append((x[0], y[0]))
        if len(spans) < 20:
            return None
        nominal = 1 / (25 / fps - 1)
        best = (0,)
        for dp in range(-60, 61):
            period = nominal + dp * 0.0005
            hist = [0] * 200
            for lo, hi in spans:
                for k in range(200):
                    if (k * period / 200 - lo) % period < hi - lo:
                        hist[k] += 1
            m = max(hist)
            if m > best[0]:
                best = (m, period, hist.index(m) * period / 200)
        hits, period, phase = best
        if hits < 0.7 * len(spans):
            return None
        self.base = [f + int((f - phase) // period) + 1 for f in range(self.n)]
        return period, phase, hits, len(spans)


# ---------------------------------------------------------- block numbering

def tx_to_block(tx):
    """Transmission slot -> block number: 0 0, 1 2 1 2, then 3456 3456 ..."""
    if tx < 6:
        return (0, 0, 1, 2, 1, 2)[tx]
    group, slot = divmod(tx - 6, 8)
    return 3 + group * 4 + slot % 4


class Assembler:
    """Places frames on the broadcast timeline and cuts out the blocks."""

    def __init__(self, tl, stats):
        self.tl, self.stats = tl, stats
        self.seen = len(tl.frames[0]) if tl.frames else 20  # bytes per frame
        self.place()

    # -- frames -> slots ---------------------------------------------------
    def place(self):
        """First placement: header distances say how many frames are missing
        or surplus between two headers, not yet exactly where."""
        tl = self.tl
        self.slot = [None if tl.repeat[f] else tl.base[f] for f in range(tl.n)]
        self.gaps = []
        steps = []              # (header, next header, frames missing)
        self.held = set()       # frames whose place follows from a header
        for k, (x, y) in enumerate(zip(tl.anchors, tl.anchors[1:])):
            gap = tl.slack(x, y, k in tl.start)
            self.gaps.append(gap)
            if gap and gap[0] <= SURE_GAP:
                self.held |= {x[0], y[0]}
            s, last = gap[1] if gap else 0, x[0]
            for f, missing in tl.between(x, y, gap):
                steps.append((last, f, missing))
                self.held.add(f)
                s, last = s - missing, f
            steps.append((last, y[0], s))
        shift, done = 0, 0
        for first, last, s in steps:
            q = last
            if s < 0:           # surplus frames: cut at the repeated ones
                reps = [f for f in range(first + 1, last + 1) if tl.repeat[f]]
                if reps:
                    q = reps[0] + 1
            for f in range(done, q):
                if self.slot[f] is not None:
                    self.slot[f] += shift
            shift += s
            for f in range(q, last):
                if self.slot[f] is not None:
                    self.slot[f] += shift
            done = max(done, last)
        for f in range(done, tl.n):
            if self.slot[f] is not None:
                self.slot[f] += shift
        self.at = {}
        for f, t in enumerate(self.slot):
            if t is None:
                continue
            if t in self.at:    # collision: position of both is doubtful
                self.slot[f] = None
                self.stats["collisions"] += 1
            else:
                self.at[t] = f

    def byte(self, pos):
        t, i = divmod(pos, FRAME_BYTES)
        f = self.at.get(t)
        return None if f is None or i >= self.seen else self.tl.frames[f][i]

    # -- slots -> blocks ---------------------------------------------------
    def cut(self):
        """List of (position, adr, sys, lbn, size) for every block; a plain
        number stands for a break and the blocks presumably lost in it."""
        tl, out = self.tl, []
        for k, x in enumerate(tl.anchors):
            if self.slot[x[0]] is None:
                out.append(0)
                continue
            pos = self.slot[x[0]] * FRAME_BYTES + x[1]
            if k == 0:          # the clip starts in the middle of the stream
                edge = [(pos - 263 * j, DATA_ADR, 0x88, None)
                        for j in range(3, 0, -1)]
                out += edge if x[2] == DATA_ADR else []
            size = wire_len(x[3])
            if k == len(tl.anchors) - 1 or self.gaps[k] is None:
                out.append((pos, x[2], x[3], x[4], size))
                if k < len(self.gaps):
                    y = tl.anchors[k + 1]
                    dist = ((tl.base[y[0]] - tl.base[x[0]]) * FRAME_BYTES
                            + y[1] - x[1] - size)
                    out.append(max(0, round(dist / BLOCK_SPACING)))
                continue
            a, b, c, d, stuffed = self.gaps[k][2]
            body = [self.byte(pos + i) for i in range(size + stuffed)]
            extra = stuffed if stuffed and (a == 0 or any(
                body[i:i + 3] == [0x56, 0xAE, 0xFF]
                for i in range(6, size))) else 0
            out.append((pos, x[2], x[3], x[4], size + extra))
            pos += size + extra
            for adr, code in self.arrange(pos, a, b, c, d):
                out.append((pos, adr, code | (0x80 if adr == DATA_ADR else 0),
                            None, (1 << code) + 7))
                pos += (1 << code) + 7
        return [b if isinstance(b, int) or len(b) == 5 else b + (263,)
                for b in out]

    def arrange(self, pos, a, b, c, d):
        """Order of the partly hidden blocks between two visible headers."""
        # 8-byte blocks are normally secondary-channel filler, but end-of-file
        # and end-of-transmission blocks on the data channel are as short.
        best = None
        for eofs in range(c + 1):
            kinds = ([(DATA_ADR, 8)] * a + [(1, 7)] * b
                     + [(1, 3)] * (c - eofs) + [(DATA_ADR, 3)] * eofs
                     + [(DATA_ADR, 5)] * d)
            orders = [tuple(kinds)]
            if b + c + d and len(kinds) < 7:
                orders = sorted(set(itertools.permutations(kinds)))
            for order in orders:
                p, score = pos, 0
                for adr, code in order:
                    for i, want in enumerate((0x56, 0xAE, adr)):
                        v = self.byte(p + i)
                        if v is not None:
                            score += 1 if v == want else -3
                    v = self.byte(p + 3)
                    if v is not None:
                        # data blocks have the top bit set, whatever
                        # the address of their channel
                        ok = v & 15 == code and \
                            v >> 7 == (adr == DATA_ADR)
                        score += 1 if ok else -3
                    p += (1 << code) + 7
                if best is None or score > best[0]:
                    best = (score, order)
        return best[1]

    def number(self, cuts):
        """Give the data blocks their running number."""
        def first_slot(at):
            # Which of its two copies is the first numbered header? The right
            # choice is the one that predicts the headers after it.
            best = None
            for base in range(1024):
                if tx_to_block(base) & 255 != cuts[at][3]:
                    continue
                t, hits = base, 0
                for c in cuts[at:at + 40]:
                    if isinstance(c, int):
                        break
                    if c[1] == DATA_ADR:
                        if c[3] is not None:
                            hits += tx_to_block(t) & 255 == c[3]
                        t += 1
                if best is None or hits > best[0]:
                    best = (hits, base)
            return best[1]

        first = next((k for k, c in enumerate(cuts)
                      if not isinstance(c, int) and c[1] == DATA_ADR
                      and c[3] is not None), None)
        if first is None:
            return []
        tx = first_slot(first)
        tx -= sum(1 for c in cuts[:first]
                  if not isinstance(c, int) and c[1] == DATA_ADR)
        slack, out = 12, []
        for c in cuts:
            if isinstance(c, int):
                self.stats["breaks"] += 1
                tx += c
                slack = 60
                continue
            pos, adr, sys_byte, lbn, size = c
            if adr != DATA_ADR:
                continue
            if lbn is not None:
                for delta in sorted(range(-slack, slack + 1), key=abs):
                    if tx + delta >= 0 and tx_to_block(tx + delta) & 255 == lbn:
                        self.stats["renumbered"] += delta != 0
                        tx += delta
                        break
                slack = 12
            if tx >= 0:
                out.append((pos, tx_to_block(tx), sys_byte, size))
            tx += 1
        return out

    # -- fine placement ----------------------------------------------------
    def refine(self, blocks):
        """Frames next to a hole may belong into the hole. The other copy of
        the same block decides. If both copies are misplaced in the same way,
        they agree as well, so headers count too: frames with a header stay
        where they are, and no other frame can lie on top of one."""
        copies = collections.defaultdict(list)
        for pos, num, _, size in blocks:
            copies[num].append((pos, size))
        twins = collections.defaultdict(list)       # slot -> [(i, j, delta)]
        for group in copies.values():
            for p, size in group:
                for p2, size2 in group:
                    if p2 == p or size != size2:
                        continue
                    for t in range(p // FRAME_BYTES,
                                   (p + size - 1) // FRAME_BYTES + 1):
                        lo = max(0, p - t * FRAME_BYTES)
                        hi = min(self.seen, p + size - t * FRAME_BYTES)
                        if lo < hi:
                            twins[t].append((lo, hi, p2 - p))

        heads = {}              # stream position -> byte of a block header
        for pos, num, sys_byte, _ in blocks:
            for i, v in enumerate((0x56, 0xAE, DATA_ADR,
                                   0x80 | (num + 1) // 4 % 8 << 4
                                   | sys_byte & 15, num & 255)):
                heads[pos + i] = v

        def score(f, t):
            total, row = 0, self.tl.frames[f]
            for i in range(self.seen):
                v = heads.get(t * FRAME_BYTES + i)
                if None not in (v, row[i]):
                    total += 1 if v == row[i] else -10
            for lo, hi, delta in twins.get(t, ()):
                for i in range(lo, hi):
                    if row[i] is not None:
                        v = self.byte(t * FRAME_BYTES + i + delta)
                        if v is not None:
                            total += 1 if v == row[i] else -3
            return total

        moved = 0
        used = sorted(self.at)
        holes = [t for a, b in zip(used, used[1:]) for t in range(a + 1, b)
                 if b - a < 6]
        for hole in holes:
            if hole in self.at:
                continue
            best = (0, 0, 0)
            for way in (1, -1):         # pull frames from the right / left
                gain = 0
                for k in range(1, 40):
                    f = self.at.get(hole + way * k)
                    if f is None or f in self.held:
                        break
                    t = hole + way * k
                    gain += score(f, t - way) - score(f, t)
                    if gain > best[0]:
                        best = (gain, way, k)
            gain, way, count = best
            if gain >= 8:
                for k in range(1, count + 1):
                    f = self.at.pop(hole + way * k)
                    self.at[hole + way * (k - 1)] = f
                    self.slot[f] = hole + way * (k - 1)
                moved += count
        self.stats["moved"] += moved
        return moved

    def run(self):
        for _ in range(6):
            blocks = self.number(self.cut())
            if not self.refine(blocks):
                break
        for key in ("breaks", "renumbered"):
            self.stats[key] = 0
        return self.number(self.cut())

    def bodies(self, blocks):
        """Yield (number, sys, bytes, stream position of each byte) with
        56 AE FF stuffing undone."""
        for pos, num, sys_byte, size in blocks:
            body = [self.byte(pos + i) for i in range(size)]
            where = list(range(pos, pos + size))
            for i in range(size - 1, 7, -1):
                if len(body) > wire_len(sys_byte) and \
                        body[i - 2:i + 1] == [0x56, 0xAE, 0xFF]:
                    del body[i], where[i]
            if len(body) == wire_len(sys_byte):
                yield num, sys_byte, body, where
            else:               # a stuffed byte fell into a gap: unknown place
                self.stats["unstuffable"] += 1


class Merger:
    """Collects the received copies of each block."""

    def __init__(self):
        self.votes = collections.defaultdict(
            lambda: collections.defaultdict(collections.Counter))
        self.sys = {}

    def add(self, number, sys_byte, body):
        self.sys.setdefault(number, sys_byte)
        for i, v in enumerate(body):
            if v is not None:
                self.votes[number][i][v] += 1


def merge(copies):
    merger = Merger()
    for number, sys_byte, body, _ in copies:
        merger.add(number, sys_byte, body)
    return merger


def known_bytes(copies):
    """Stream position -> value, also where only the other copy of the block
    was received."""
    votes = merge(copies).votes
    return {pos: next(iter(votes[number][i]))
            for number, _, _, where in copies for i, pos in enumerate(where)
            if len(votes[number].get(i, ())) == 1}


def misread(copies):
    """Share of the bytes received twice whose copies differ in one bit."""
    seen, both, one = {}, 0, 0
    for number, _, body, _ in copies:
        for i, v in enumerate(body):
            if v is None:
                continue
            other = seen.setdefault((number, i), v)
            both += 1
            one += bin(v ^ other).count("1") == 1
    return one / max(1, both - len(seen))


def clear_evidence(logits, asm, copies, evidence):
    """Add what is known about the uncertain bytes of the clear lines."""
    import estimate
    evidence = estimate.collect(logits, asm.at, copies, 0, evidence)
    # copies that differ a lot are not misread, one is in the wrong place
    for number, votes in merge(copies).votes.items():
        for i, c in votes.items():
            if len(c) > 1 and bin(min(c) ^ max(c)).count("1") > 1:
                evidence[number].pop(i, None)
    return evidence


def estimate_gaps(field, frames, asm, copies):
    """Read the faint second field: {block: {index: log odds of the bits}}."""
    import estimate
    slots = [None if None in frames[f] else t for f, t in enumerate(asm.slot)]
    logits = field.logits()
    where, fit, known = estimate.place(logits, slots, known_bytes(copies))
    if known < 1000 or fit < estimate.MIN_FIT:
        print("second field : not used, "
              + ("too little data to test the model" if known < 1000 else
                 f"the model does not fit this recording (only {100 * fit:.0f}%"
                 " of the known bits right)"))
        return None
    print(f"second field : found in {len(where)} of {len(slots)} frames, "
          f"{100 * fit:.1f}% of {known} known bits read correctly")
    return estimate.collect(logits, where, copies)


def read_all_lines(logits, stats, adr=None):
    """Place the readings of a model for all four lines of a frame.

    Returns the timeline, the block copies, the evidence for their bytes and
    {broadcast frame: captured frame}."""
    import estimate
    global DATA_ADR
    frames = estimate.clear_bytes(logits)
    DATA_ADR = detect_adr(frames) if adr is None else adr
    tl = Timeline(frames)
    asm = Assembler(tl, stats)
    copies = list(asm.bodies(asm.run()))
    return tl, copies, estimate.collect(logits, asm.at, copies), asm.at


# --------------------------------------------------------------- finishing

def finish(merger, stats, evidence=None, full=False):
    """number -> (key, payload list with None for gaps, state, notes).

    evidence: result of estimate_gaps(). notes says for each payload byte how
    it was estimated; None is a received byte.
    full: the evidence covers all bytes, not only the faint field. Then it
    decides alone, because it also knows how certain each reading is."""
    if evidence is not None:
        import estimate
    out = {}
    for num in sorted(merger.votes):
        size = wire_len(merger.sys[num])
        body = [None] * size
        stats["suspect"] += any(len(c) > 1 for c in merger.votes[num].values())
        for i, c in merger.votes[num].items():
            if i >= size:
                continue
            ranked = c.most_common(2)
            if len(ranked) > 1:
                stats["conflicts"] += 1
                if ranked[0][1] == ranked[1][1]:
                    continue                    # undecidable: treat as missing
            stats["overlap"] += sum(c.values()) > 1
            body[i] = None if full else ranked[0][0]
        body[0], body[1], body[2], body[4] = 0x56, 0xAE, DATA_ADR, num & 255
        # SYS is known from its length code plus the group counter
        if body[3] is None:
            body[3] = 0x80 | ((num + 1) // 4 % 8) << 4 | merger.sys[num] & 15
        gaps = [i for i, v in enumerate(body[:-2]) if v is None]
        if gaps == [5]:
            body[5], gaps = 4, []
        state = "gaps"
        if body[-1] is not None and body[-2] is not None:
            want = body[-2] | body[-1] << 8
            have = sum(v for v in body[2:-2] if v is not None)
            if len(gaps) == 1 and 0 <= (want - have) & 0xFFFF < 256:
                body[gaps[0]] = (want - have) & 0xFFFF
                state = "repaired"
            elif not gaps:
                state = "ok" if want == have & 0xFFFF else "bad"
        elif not gaps:
            state = "unverified"
        notes = [None] * size
        if evidence is not None and state == "gaps":
            found = evidence.get(num, {})
            body, notes = estimate.fill(body, found)
            labels = {n[0] for n in notes if n}
            if full:
                notes = estimate.drop_clear(body, notes, found)
            state = next((s for s in ("verified", "corrected", "estimated")
                          if s in labels), state)
        out[num] = (body[5], body[6:-2], state, notes[6:-2])
    return out


def text_gaps(missing):
    runs, start = [], None
    prev = None
    for m in missing:
        if prev is None or m != prev + 1:
            if start is not None:
                runs.append((start, prev))
            start = m
        prev = m
    if start is not None:
        runs.append((start, prev))
    return runs


def write_notes(path, notes):
    """List the estimated bytes, or remove the list of an earlier run."""
    runs = []
    for i, note in enumerate(notes):
        if note is None:
            continue
        if runs and runs[-1][1] == i - 1 and runs[-1][2] == note[0]:
            runs[-1][1] = i
            runs[-1][3].append(note[1])
        else:
            runs.append([i, i, note[0], [note[1]]])
    if not runs:
        if os.path.exists(path):
            os.remove(path)
        return
    total = collections.Counter(n[0] for n in notes if n)
    with open(path, "w") as f:
        f.write(f"# {sum(total.values())} of {len(notes)} bytes were not "
                "received but estimated\n"
                f"# verified {total['verified']}: confirmed by the checksum of "
                "the block\n"
                f"# corrected {total['corrected']}: checksum matched after "
                "changing one or two uncertain bits\n"
                f"# estimated {total['estimated']}: not confirmed, with the "
                "expected share of correct bytes\n"
                "# first-last (decimal offsets, inclusive)\n")
        for a, b, label, sure in runs:
            f.write(f"{a}-{b} {label}" + (
                f" {100 * sum(sure) / len(sure):.0f}%"
                if label == "estimated" else "") + "\n")


def write_file(path, data, filler, notes=()):
    missing = [i for i, v in enumerate(data) if v is None]
    with open(path, "wb") as f:
        f.write(bytes(filler if v is None else v for v in data))
    write_notes(path + ".estimated.txt", notes)
    with open(path + ".missing.txt", "w") as f:
        f.write(f"# {len(missing)} of {len(data)} bytes were never captured\n"
                "# first-last (decimal offsets, inclusive)\n")
        for a, b in text_gaps(missing):
            f.write(f"{a}-{b}\n")
    return len(missing)


def share(data, missing, notes):
    """'77.0% recovered', or the same split up if bytes were estimated."""
    n = max(1, len(data))
    count = collections.Counter(v[0] for v in notes if v)
    guessed = sum(count.values())
    text = f"{100 * (1 - (missing + guessed) / n):.1f}% recovered"
    if guessed:
        text += (f", {100 * guessed / n:.1f}% estimated (confirmed by checksum:"
                 f" {100 * (guessed - count['estimated']) / n:.1f}%), "
                 f"{100 * missing / n:.1f}% missing")
    return text


def write_preview(path, samples, rate, notes=()):
    """8-bit mono WAV with linear interpolation across the gaps."""
    s = list(samples)
    for i, note in enumerate(notes):
        if note and note[1] < 0.99:     # a wrong sample is heard as a click
            s[i] = None
    known = [i for i, v in enumerate(s) if v is not None]
    if not known:
        return
    s[:known[0]] = [s[known[0]]] * known[0]
    s[known[-1] + 1:] = [s[known[-1]]] * (len(s) - known[-1] - 1)
    for a, b in zip(known, known[1:]):
        for i in range(a + 1, b):
            s[i] = round(s[a] + (s[b] - s[a]) * (i - a) / (b - a))
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(rate)
        w.writeframes(bytes(s))


def dos_time(raw):
    if None in raw:
        return "unknown"
    t, d = struct.unpack("<HH", bytes(raw))
    return (f"{1980 + (d >> 9)}-{d >> 5 & 15:02}-{d & 31:02} "
            f"{t >> 11:02}:{t >> 5 & 63:02}:{(t & 31) * 2:02}")


def printable(raw):
    return "".join("?" if v is None else chr(v) if 32 <= v < 127 else "."
                   for v in raw)


def write_outputs(blocks, outdir, rate):
    if not blocks:
        print("no blocks recovered")
        return
    first, last = min(blocks), max(blocks)
    if 0 in blocks and len(blocks[0][1]) < 255:
        p = blocks[0][1]
        size = p[6] or 0
        print(f"transmission : '{printable(p[7:7 + size])}', {p[4]} files, "
              f"dated {dos_time(p[:4])}")
    num, wrote = first, False
    while num <= last:
        b = blocks.get(num)
        if not (b and b[0] == 2 and len(b[1]) < 255):
            num += 1
            continue
        p = b[1]
        name = printable(p[13:13 + (p[12] or 12)]).replace("?", "_").strip(".")
        if None in p[4:8]:
            size = None
        else:
            size = int.from_bytes(bytes(p[4:8]), "little")
        data, notes, n = [], [], num + 1
        while n <= last and (size is None or len(data) < size):
            b = blocks.get(n)
            if b and len(b[1]) < 255:
                if size is None and b[0] == 2:
                    break       # the header of the next file
                # end-of-file is always followed by another control block; a
                # lone short block inside a file is a misread header
                after = blocks.get(n + 1)
                if size is None and (after is None or len(after[1]) < 255):
                    break
                b = None
            data += b[1] if b else [None] * 255
            notes += b[3] if b else [None] * 255
            n += 1
        got = len(data)
        if size is not None:
            data = (data + [None] * max(0, size - got))[:size]
            notes = (notes + [None] * max(0, size - got))[:size]
        safe = "".join(c for c in name if c.isalnum() or c in "._-") or "file"
        path = os.path.join(outdir, safe)
        miss = write_file(path, data, 0, notes)
        print(f"file         : {safe}, {len(data)} bytes"
              f"{' (size field not captured)' if size is None else ''}, "
              f"{share(data, miss, notes)}, "
              f"dated {dos_time(p[8:12])}")
        # WDR .VDB container: 12-byte record header (length first), then a VOC
        # file whose samples start 42 bytes in. Preview the first record only.
        magic = [v == m for v, m in zip(data[12:31], b"Creative Voice File")
                 if v is not None]
        if len(data) > 1000 and None not in data[:4] and \
                magic.count(False) <= 2 and magic.count(True) > len(magic) / 2:
            end = 12 + int.from_bytes(bytes(data[:4]), "little") - 1
            write_preview(path + "_preview.wav", data[54:end], rate,
                          notes[54:end])
        num, wrote = n, True
    if not wrote:
        data, notes = [], []
        for n in range(first, last + 1):
            data += blocks[n][1] if n in blocks else [None] * 255
            notes += blocks[n][3] if n in blocks else [None] * 255
        path = os.path.join(outdir, f"fragment_LBN{first & 255:02X}-"
                                    f"{last & 255:02X}.bin")
        miss = write_file(path, data, 0x80, notes)
        print(f"fragment     : no start-of-file block in this clip; wrote "
              f"{len(data)} payload bytes to {path} "
              f"({share(data, miss, notes)})")
        write_preview(path + "_preview.wav", data, rate, notes)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Recover VideoDat blocks from a deinterlaced capture.")
    ap.add_argument("input")
    ap.add_argument("-o", "--outdir", default="videodat_out")
    ap.add_argument("--lines", default="0,2", help="the two data lines, each a row or a weighted mix of "
                         "rows such as 2+3*0.8-1*0.15")
    ap.add_argument("--bit-width", type=float, default=8.02)
    ap.add_argument("--phase", type=float, default=35.0)
    ap.add_argument("--adr", type=lambda v: int(v, 16),
                    help="data channel address in hex (default: detect)")
    ap.add_argument("--rate", type=int, default=11025,
                    help="sample rate of the audio previews")
    ap.add_argument("--estimate", action="store_true",
                    help="fill gaps from the faint second field (needs numpy)")
    ap.add_argument("--model", metavar="FILE",
                    help="model for --estimate "
                         "(default: models/faint-field.npz)")
    ap.add_argument("--first-row", type=int, default=0, metavar="N",
                    help="picture row where the data lines begin, for "
                         "--estimate (default: 0)")
    args = ap.parse_args(argv)

    require_ffmpeg()
    dims = probe_dimensions(args.input)
    if dims is None:
        ap.error("cannot probe input")
    mixes = [parse_mix(v) for v in args.lines.split(",")]
    if len(mixes) != 2 or not all(mixes):
        ap.error("--lines needs exactly two lines")
    field = clear = None
    if args.estimate:
        try:
            import estimate
        except ImportError:
            sys.exit("error: --estimate needs numpy (python -m pip install "
                     "numpy)")
        args.model = args.model or estimate.MODEL
        if not os.path.isfile(args.model):
            ap.error(f"no such model: {args.model}")
        field = estimate.FaintField(estimate.Model(args.model), dims[0],
                                    args.phase, args.bit_width, args.first_row)
        if args.first_row < 0 or field.rows > dims[1]:
            ap.error("--first-row is outside of the picture")
    if field and field.model.full:
        return recover_all_lines(args, field, dims[0])
    if field:
        clear = estimate.ClearField(dims[0], args.phase, args.bit_width,
                                    args.first_row)

    def tap(buf):
        field.push(buf)
        clear.push(buf)

    frames = list(read_lines(args.input, dims[0], mixes, args.phase,
                             args.bit_width, tap if field else None,
                             field.rows if field else 0))
    os.makedirs(args.outdir, exist_ok=True)

    bad = sum(v is None for f in frames for v in f[::10])
    print(f"frames       : {len(frames)}, unreadable lines: {bad}"
          f" of {2 * len(frames)}")
    global DATA_ADR
    DATA_ADR = args.adr if args.adr is not None else detect_adr(frames)
    print(f"data channel : address {DATA_ADR:02X}")
    fps = probe_fps(args.input)

    def place(frames):
        tl, stats = Timeline(frames), collections.Counter()
        fit = tl.fit_periodic_drops(fps)
        asm = Assembler(tl, stats)
        return tl, fit, stats, asm, asm.run()

    tl, fit, stats, asm, found = place(frames)
    logits = None
    if clear:
        # Read the clear lines again with a filter. The copies of the blocks
        # tell whether that is better than the plain reading.
        logits = clear.read(frames)
        before = misread(asm.bodies(found))
        tl.frames = clear.lines(logits)
        after = misread(asm.bodies(found))
        if after < 0.9 * before:
            frames = tl.frames
            tl, fit, stats, asm, found = place(frames)
            tl.frames = clear.lines(logits, estimate.RECEIVED)
            some = sum(v is not None for f in frames for v in f)
            sure = sum(v is not None for f in tl.frames for v in f)
            print(f"clear lines  : filtered, {100 * (1 - sure / some):.1f}% "
                  "of the bytes are uncertain; copies that differ in one bit: "
                  f"{100 * before:.2f}% before, "
                  f"{100 * misread(asm.bodies(found)):.2f}% now")
        else:
            tl.frames, logits = frames, None
    if fit:
        print(f"frame drops  : one every {fit[0]:.3f} frames "
              f"({fit[2]} of {fit[3]} observed drops fit)")
    copies = list(asm.bodies(found))
    evidence = estimate_gaps(field, frames, asm, copies) if field else None
    if logits is not None:
        evidence = clear_evidence(logits, asm, copies, evidence)
    blocks = finish(merge(copies), stats, evidence)
    report(tl, blocks, stats)
    write_outputs(blocks, args.outdir, args.rate)
    return 0


def report(tl, blocks, stats):
    states = collections.Counter(b[2] for b in blocks.values())
    print(f"headers      : {len(tl.anchors)}")
    print(f"blocks       : {len(blocks)}  " +
          ", ".join(f"{k}={v}" for k, v in sorted(states.items())))
    print(f"copy check   : {stats['overlap']} bytes received more than once, "
          f"{stats['conflicts']} disagree (in {stats['suspect']} blocks)")
    print(f"tracking     : {stats['moved']} frame moves, "
          f"{stats['collisions']} frames without a place, "
          f"{stats['renumbered']} renumbered, {stats['breaks']} breaks")


def recover_all_lines(args, field, width):
    """main() for a model that reads all four lines of a frame."""
    check_grid(width, args.phase, args.bit_width)
    for buf in read_rows(args.input, width, field.rows):
        field.push(buf)
    logits = field.logits()
    data = int(logits.any((1, 2)).sum())
    print(f"frames       : {len(logits)}, with data lines: {data}")
    stats = collections.Counter()
    tl, copies, evidence, _ = read_all_lines(logits, stats, args.adr)
    print(f"data channel : address {DATA_ADR:02X}")
    blocks = finish(merge(copies), stats, evidence, full=True)
    good = sum(b[2] in ("verified", "corrected") for b in blocks.values())
    if not copies or good < 0.2 * len(blocks):
        print(f"all lines    : the model does not fit this recording (only "
              f"{good} of {len(blocks)} blocks have a correct checksum)")
        return 1
    print(f"all lines    : {good} of {len(blocks)} blocks "
          f"({100 * good / len(blocks):.1f}%) confirmed by their checksum")
    report(tl, blocks, stats)
    os.makedirs(args.outdir, exist_ok=True)
    write_outputs(blocks, args.outdir, args.rate)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
