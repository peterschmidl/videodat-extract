# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Peter Schmidl
"""
JPEG pictures of which bytes are missing (used by repair_pictures.py).

A JPEG file is one long row of blocks of 8 x 8 pixels. Each takes a different
number of bits, and its brightness is given relative to the block before. A
missing byte therefore spoils everything behind it. This is put right in steps:

  1. The data is cut into pieces at the gaps. In each piece, reading is tried
     from every bit on. From a wrong one, the codes soon become unlikely.
  2. How many blocks were lost in a gap is not known, so the place of the piece
     behind it is open. It is where its upper edge continues the blocks above.
     The brightness and colour of the piece are found the same way.
  3. Once all pieces have a place, all gaps are looked at together again, then
     the brightness of all pieces.

The parts of the picture that were lost are filled from their surroundings.

Baseline JPEG with one or three components and without restart markers.
"""

import collections
import copy
import math
import struct

import numpy as np

ZIGZAG = [0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26,
          33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57,
          50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31,
          39, 46, 53, 60, 61, 54, 47, 55, 62, 63]

# Blocks of brightness for one of each colour, across and down, most usual first
SAMPLINGS = 0x22, 0x11, 0x21
CLEAR = 12                      # a width must stand out as much from the others

# The tables of the JPEG standard (annex K). Nearly all programs of the time
# used these Huffman tables, and scaled these quantisation tables.
HUFFMAN = [bytes.fromhex(v) for v in (     # DC, DC colour, AC, AC colour
        "00010501010101010100000000000000000102030405060708090a0b",
        "00030101010101010101010000000000000102030405060708090a0b",
        "0002010303020403050504040000017d01020300041105122131410613516107"
        "227114328191a1082342b1c11552d1f02433627282090a161718191a25262728"
        "292a3435363738393a434445464748494a535455565758595a63646566676869"
        "6a737475767778797a838485868788898a92939495969798999aa2a3a4a5a6a7"
        "a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae1e2"
        "e3e4e5e6e7e8e9eaf1f2f3f4f5f6f7f8f9fa",
        "0002010204040304070504040001027700010203110405213106124151076171"
        "1322328108144291a1b1c109233352f0156272d10a162434e125f11718191a26"
        "2728292a35363738393a434445464748494a535455565758595a636465666768"
        "696a737475767778797a82838485868788898a92939495969798999aa2a3a4a5"
        "a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9da"
        "e2e3e4e5e6e7e8e9eaf2f3f4f5f6f7f8f9fa")]
QUANTISATION = (
    [16, 11, 12, 14, 12, 10, 16, 14, 13, 14, 18, 17, 16, 19, 24, 40, 26, 24,
     22, 22, 24, 49, 35, 37, 29, 40, 58, 51, 61, 60, 57, 51, 56, 55, 64, 72,
     92, 78, 64, 68, 87, 69, 55, 56, 80, 109, 81, 87, 95, 98, 103, 104, 103,
     62, 77, 113, 121, 112, 100, 120, 92, 101, 103, 99],
    [17, 18, 18, 24, 21, 24, 47, 26, 26, 47, 99, 66, 56, 66] + [99] * 50)

COSINE = np.array([[math.sqrt((1 if u == 0 else 2) / 8)
                    * math.cos((2 * x + 1) * u * math.pi / 16)
                    for x in range(8)] for u in range(8)])


# ------------------------------------------------------------------- header

def scaled(quality):
    """The two quantisation tables for a quality from 1 to 100."""
    f = 5000 // quality if quality < 50 else 200 - 2 * quality
    return [[max(1, min(255, (v * f + 50) // 100)) for v in t]
            for t in QUANTISATION]


def search(data, pattern, end, least):
    """The place before end where the pattern fits all bytes that are known,
    and most of them: (number of bytes, place). None in it fits anything."""
    best = None
    for i in range(max(0, end - len(pattern) + 1)):
        same = 0
        for a, b in zip(data[i:i + len(pattern)], pattern):
            if a is not None and b is not None:
                if a != b:
                    break
                same += 1
        else:
            if same >= least and (best is None or same > best[0]):
                best = same, i
    return best


SCAN_3 = [0xFF, 0xDA, 0, 12, 3, 1, 0, 2, 0x11, 3, 0x11, 0, 63, 0]
SCAN_1 = [0xFF, 0xDA, 0, 8, 1, 1, 0, 0, 63, 0]
FRAME_3 = [0xFF, 0xC0, 0, 17, 8] + [None] * 4 + [3, 1, None, 0, 2, 0x11, 1, 3,
                                                 0x11, 1]
FRAME_1 = [0xFF, 0xC0, 0, 11, 8] + [None] * 4 + [1, 1, 0x11, 0]


class Header:
    """What stands before the image data. Gaps in it are closed with what the
    programs of the time used to write."""

    def __init__(self, data, size=None, others=()):
        self.error = None
        self.tables = None
        self.width = self.height = None
        self.low = None                 # low byte of the height, if only this
        self.guessed = False            # is the sampling only assumed?
        if not self.strict(data) and not self.error:
            self.damaged(data, others)
        if size:
            self.width, self.height = size

    def strict(self, data):
        """Read an intact header; False if it is damaged."""
        i, quant, huff = 2, {}, {}
        if data[:2] != [0xFF, 0xD8]:
            return False
        while i + 4 <= len(data):
            if None in data[i:i + 4] or data[i] != 0xFF:
                return False
            kind, size = data[i + 1], data[i + 2] * 256 + data[i + 3]
            part = data[i + 4:i + 2 + size]
            if None in part and kind != 0xFE:
                return False
            i += 2 + size
            if kind == 0xDB:
                while part:
                    quant[part[0] & 15] = part[1:65]
                    if part[0] > 15:
                        return False
                    part = part[65:]
            elif kind == 0xC4:
                while part:
                    n = 17 + sum(part[1:17])
                    huff[part[0]] = bytes(part[1:n])
                    part = part[n:]
            elif kind == 0xDD and any(part):
                self.error = "restart markers are not supported"
                return False
            elif kind == 0xC0 or kind == 0xC1:
                self.height = part[1] * 256 + part[2]
                self.width = part[3] * 256 + part[4]
                parts = [(part[k + 1] >> 4, part[k + 1] & 15, part[k + 2])
                         for k in range(6, len(part), 3)]
            elif 0xC2 <= kind <= 0xCF and kind != 0xC8:
                self.error = "only baseline JPEG is supported"
                return False
            elif kind == 0xDA:
                break
        else:
            return False
        try:
            self.start = i
            choice = [part[k + 1] for k in range(1, 2 * part[0], 2)]
            self.parts = [(h, v, k) for k, (h, v, _) in enumerate(parts)]
            self.quant = [quant[t] for _, _, t in parts]
            self.tables = [(huff[c >> 4], huff[c & 15 | 16]) for c in choice]
        except (KeyError, IndexError, NameError, UnboundLocalError):
            return False
        return len(self.parts) in (1, 3)

    def damaged(self, data, others):
        end = min(len(data), 3000)
        found = [(search(data, SCAN_3, end, 5), 3, len(SCAN_3)),
                 (search(data, SCAN_1, end, 5), 1, len(SCAN_1))]
        found = [v for v in found if v[0]]
        if not found:
            self.error = "the start of the image data was not found"
            return
        (_, at), count, size = max(found)
        self.start = at + size
        head = data[:at]
        frame = search(head, FRAME_3 if count == 3 else FRAME_1, len(head), 5)
        sampling = 0 if count == 3 else 0x11
        if frame:
            h1, h0, w1, w0 = head[frame[1] + 5:frame[1] + 9]
            if None not in (w1, w0):
                self.width = w1 * 256 + w0
            if None not in (h1, h0):
                self.height = h1 * 256 + h0
            else:
                self.low = h0
            if count == 3:
                sampling = head[frame[1] + 11] or 0
        self.guessed = count == 3 and sampling not in SAMPLINGS
        if self.guessed:
            sampling = SAMPLINGS[0]
        self.parts = [(sampling >> 4, sampling & 15, 0), (1, 1, 1),
                      (1, 1, 1)][:count]
        # the quality for which the tables fit best
        best = None
        for quality in range(1, 101):
            hits = [search(head, t, len(head), 12) for t in scaled(quality)]
            score = sum(h[0] for h in hits if h)
            if score and (best is None or score > best[0]):
                best = score, quality
        if best is None:
            quality = next((o.quality for o in others
                            if getattr(o, "quality", None)), 50)
        else:
            quality = self.quality = best[1]
        self.quant = scaled(quality)
        self.tables = [(HUFFMAN[0], HUFFMAN[2])] + [
            (HUFFMAN[1], HUFFMAN[3])] * (count - 1)


# --------------------------------------------------------------- bit stream

def lookup(table):
    """The next 16 bits -> (number of bits, symbol)"""
    out, code, k = [None] * 65536, 0, 16
    for n in range(1, 17):
        for _ in range(table[n - 1]):
            a, size = code << (16 - n), 1 << (16 - n)
            out[a:a + size] = [(n, table[k])] * size
            code, k = code + 1, k + 1
        code <<= 1
    return out


COMPLETE, CUT_OFF, INVALID = 0, 1, 2


class Piece:
    """The data between two gaps."""

    def __init__(self, raw, tables, plain=False):
        if not plain:                   # FF 00 stands for FF
            raw = raw.replace(b"\xff\0", b"\xff")
        self.raw, self.tables = raw, tables
        self.bits, self.memo = 8 * len(raw), {}
        padded = raw + b"\0" * 8
        self.at = [int.from_bytes(padded[k:k + 4], "big")
                   for k in range(len(raw) + 4)]

    def cut(self, a, b):
        return Piece(self.raw[a:b], self.tables, True)

    def block(self, pos, kind):
        """The block of a kind of component at a bit: (end or None, difference
        of the brightness, [(index, value)], [(index, symbol, bits)], state)"""
        found = self.memo.get((pos, kind))
        if found is None:
            found = self.memo[pos, kind] = self.read(pos, kind)
        return found

    def value(self, pos, size):
        if not size:
            return 0
        v = self.at[pos >> 3] >> (32 - (pos & 7) - size) & (1 << size) - 1
        return v if v >> (size - 1) else v - (1 << size) + 1

    def read(self, pos, kind):
        at, bits, (dc, ac) = self.at, self.bits, self.tables[kind]
        values, symbols = [], []
        if pos >= bits:
            return None, None, values, symbols, CUT_OFF
        code = dc[at[pos >> 3] >> (16 - (pos & 7)) & 0xFFFF]
        if code is None or code[1] > 11:
            return None, None, values, symbols, INVALID
        n, size = code
        pos += n
        if pos + size > bits:
            return None, None, values, symbols, CUT_OFF
        first = self.value(pos, size)
        pos += size
        symbols.append((0, size, n))
        k = 1
        while k < 64:
            if pos >= bits:
                return None, first, values, symbols, CUT_OFF
            code = ac[at[pos >> 3] >> (16 - (pos & 7)) & 0xFFFF]
            if code is None:
                return None, first, values, symbols, INVALID
            n, symbol = code
            pos += n
            run, size = symbol >> 4, symbol & 15
            if pos + size > bits:
                return None, first, values, symbols, CUT_OFF
            symbols.append((k, symbol, n))
            if not size:
                if run != 15:
                    break
                k += 16
                continue
            k += run
            if k > 63:
                return None, first, values, symbols, INVALID
            values.append((k, self.value(pos, size)))
            pos += size
            k += 1
        return pos, first, values, symbols, COMPLETE


BAND = [0, 1, 2, 3, 3] + [4] * 5 + [5] * 10 + [6] * 20 + [7] * 24


class Habits:
    """How often this picture uses each symbol. Data read from a wrong bit on
    uses them as often as their length says."""

    def __init__(self):
        self.count = collections.defaultdict(collections.Counter)
        self.memo = {}

    def add(self, kind, symbols):
        for k, symbol, _ in symbols:
            self.count[kind, BAND[k]][symbol] += 1
        self.memo = {}

    def odds(self, kind, symbols):
        """Log odds that the symbols were read from the right bit on."""
        total = 0
        for k, symbol, n in symbols:
            key = kind, BAND[k], symbol
            v = self.memo.get(key)
            if v is None:
                chance, seen = 2.0 ** -n, self.count[key[:2]]
                v = self.memo[key] = math.log(
                    (seen[symbol] / chance + 20) / (sum(seen.values()) + 20))
            total += v
        return total


# ------------------------------------------------------------------ picture

RIGHT, WRONG = 3.5, 35.0        # usual step across an edge between blocks
SMOOTH = 0.85                   # share of the edges without a sharp step
EDGE = 0.5                      # weight of the pixels, which are not independent
COLOUR = 0.8                    # weight of the colour components
SPAN = 360                      # bits from which on reading is tried
READINGS = 4                    # of them, how many are followed
BEAM = 12                       # arrangements followed at the same time
GREY = 1.0                      # areas without detail are often without colour


def joined(step):
    """Log odds that two pixels with this difference are neighbours."""
    a = np.abs(step)
    return np.log(SMOOTH * WRONG / RIGHT * np.exp(-a * (1 / RIGHT - 1 / WRONG))
                  + 1 - SMOOTH)


def outside(low, high):
    """How far blocks leave the range of a pixel."""
    return np.maximum(0, -12 - low) + np.maximum(0, high - 267)


def beyond(a, b):
    """Continue the pixels from b over a by half a step."""
    return a + (a - b) * 0.25


class Run:
    """The blocks of a piece, read from one bit on; brightness relative."""

    def __init__(self, pic, score, start, phase, blocks, rest, rest_phase,
                 bits):
        self.score, self.start, self.phase = score, start, phase
        rows = [(p, r[1], r[2]) for p, r in blocks]
        if rest[1] is not None and rest[4] == CUT_OFF:
            rows.append((rest_phase, rest[1], rest[2]))     # its beginning
        self.n, self.whole = len(rows), len(blocks)
        self.bits = np.array([sum(n + (s & 15) for _, s, n in r[3])
                              for _, r in blocks], float)
        self.rest = bits - start - int(self.bits.sum())
        coef = np.zeros((self.n, 64))
        self.level = np.zeros(self.n)
        now = [0.0] * len(pic.parts)
        self.part = np.array([pic.layout[p][0] for p, _, _ in rows], int)
        for i, (p, step, values) in enumerate(rows):
            c = pic.layout[p][0]
            now[c] += step * pic.quant[c][0] / 8
            self.level[i] = now[c]
            for k, v in values:
                coef[i, ZIGZAG[k]] = v * pic.quant[c][k]
        self.pixels = np.einsum(
            "ux,nuv,vy->nxy", COSINE, coef.reshape(-1, 8, 8), COSINE
        ) + self.level[:, None, None]
        # The compression makes single pixels leave the range, so these may go
        # a good deal beyond the mean of the block.
        self.low = np.minimum(self.level, self.pixels.min(
            (1, 2), initial=1e9) + 45) + 9
        self.high = np.maximum(self.level, self.pixels.max(
            (1, 2), initial=-1e9) - 45) - 9
        self.of = [np.where(self.part == c)[0] for c in range(len(pic.parts))]
        self.top = [beyond(self.pixels[i][:, 0], self.pixels[i][:, 1])
                    for i in self.of]
        self.begin = [float(self.level[i[0]]) if len(i) else 0
                      for i in self.of]
        self.limit = [(float(self.low[i].min()), float(self.high[i].max()))
                      if len(i) else (0, 0) for i in self.of]
        self.memo = {}


class Arrangement:
    """Places for the first pieces."""

    def __init__(self, pic):
        self.score, self.next, self.rest, self.items = 0, 0, 0, []
        self.last = [128.0] * len(pic.parts)        # brightness at the end
        self.cost = np.full(pic.across * (pic.down + 1), np.nan)
        # the lowest two pixel rows of each block, one block row further down
        self.bottom = [np.full((pic.down * v + 1, pic.across * h, 2, 8),
                               np.nan, np.float32) for h, v, _ in pic.parts]

    def copy(self):
        new = Arrangement.__new__(Arrangement)
        new.score, new.next, new.rest = self.score, self.next, 0
        new.items, new.last = list(self.items), list(self.last)
        new.cost = self.cost.copy()
        new.bottom = [b.copy() for b in self.bottom]
        return new


class Picture:
    def __init__(self, header, data, reach=0.3):
        """reach: weight of a block two rows up if the one above is lost."""
        self.parts, self.reach = header.parts, reach
        self.quant = [np.array(header.quant[t]) for _, _, t in self.parts]
        self.width, self.height = header.width, header.height
        self.h = max(h for h, _, _ in self.parts)
        self.v = max(v for _, v, _ in self.parts)
        if len(self.parts) == 1:        # a lone component is never divided
            self.h = self.v = 1
            self.parts = [(1, 1, 0)]
        # the blocks of a unit: (component, column, row)
        self.layout = [(c, x, y) for c, (h, v, _) in enumerate(self.parts)
                       for y in range(v) for x in range(h)]
        self.unit = len(self.layout)
        self.kind = [min(c, 1) for c, _, _ in self.layout]
        tables = [tuple(map(lookup, t)) for t in header.tables[:2]]
        self.pieces, self.gaps, i = [], [], header.start
        while i < len(data):
            j = i
            while j < len(data) and data[j] is None:
                j += 1
            k = j
            while k < len(data) and data[k] is not None:
                k += 1
            if k > j:
                self.pieces.append(Piece(bytes(data[j:k]), tables))
                self.gaps.append(j - i)
            i = k
        self.habits = Habits()
        self.across = -(-self.width // (8 * self.h))
        self.ends = bool(self.pieces) and \
            self.pieces[-1].raw[-2:] == b"\xff\xd9"
        self.size(header.low)

    def find_width(self):
        """Without the width in the header, the picture tells it: at the right
        distance, the blocks continue those one row above. Returns the width in
        units and how clearly it stands out."""
        self.look()
        fits, count = np.zeros(160), np.zeros(160)
        for k in range(len(self.pieces)):
            for run in self.runs(k, 1):
                idx = run.of[0][run.of[0] < run.whole]
                unit, phase = np.divmod(run.phase + idx, self.unit)
                if not len(idx) or run.score < 15:
                    continue
                _, x, y = np.array(self.layout)[phase].T
                h, v, _ = self.parts[0]
                top = np.full((unit[-1] + 1, h, 8), np.nan)
                bottom, pixels = top.copy(), run.pixels[idx]
                ok = y == 0
                top[unit[ok], x[ok]] = beyond(pixels[ok][:, 0],
                                              pixels[ok][:, 1])
                ok = y == v - 1
                bottom[unit[ok], x[ok]] = beyond(pixels[ok][:, 7],
                                                 pixels[ok][:, 6])
                for n in range(3, min(len(fits), len(top))):
                    fit = joined(top[n:] - bottom[:-n])
                    fits[n] += np.nansum(fit)
                    count[n] += np.isfinite(fit).sum()
        # Smooth pictures fit at many distances, but only one stands out.
        mean = fits / np.maximum(count, 1)
        near = np.convolve(mean, np.ones(7) / 7, "same")
        peak = ((mean - near) * np.sqrt(count))[6:-6]
        return int(peak.argmax()) + 6, peak.max()

    def size(self, low):
        """Without the height in the header, the amount of data tells it."""
        if self.height is None and self.pieces:
            self.look()
            count = sum(self.count(k) for k in range(len(self.pieces)))
            bits = sum(p.bits for p in self.pieces)
            count *= 1 + 8 * sum(self.gaps) / bits
            self.height = round(count / self.unit / self.across * 8 * self.v)
            if low is not None:
                self.height = min((256 * k + low for k in range(16)),
                                  key=lambda h: abs(h - self.height))
        self.down = -(-(self.height or 8) // (8 * self.v))
        self.total = self.across * self.down * self.unit

    # -- reading -------------------------------------------------------------
    def path(self, piece, pos, phase):
        """The blocks from a bit on: ([(phase, block)], the last one, which is
        not complete, and its phase)"""
        out = []
        while True:
            r = piece.block(pos, self.kind[phase])
            if r[4]:
                return out, r, phase
            out.append((phase, r))
            pos, phase = r[0], (phase + 1) % self.unit

    def starts(self, k, most):
        """Where reading a piece can begin, the likeliest first:
        [(score, bit, phase, blocks, last one, its phase)]"""
        piece = self.pieces[k]
        if k == 0 and not self.gaps[0]:
            return [(0, 0, 0, *self.path(piece, 0, 0))]
        memo, found = {}, []

        def follow(node):               # (score from here on, last node)
            way = []
            while node not in memo:
                r = piece.block(node[0], self.kind[node[1]])
                odds = self.habits.odds(self.kind[node[1]], r[3])
                if r[4]:
                    memo[node] = -25 if r[4] == INVALID else odds, node
                else:
                    way.append((node, odds))
                    node = r[0], (node[1] + 1) % self.unit
            score, end = memo[node]
            for node, odds in reversed(way):
                score += odds
                memo[node] = score, end
            return score, end

        for bit in range(min(SPAN, piece.bits)):
            for phase in range(self.unit):
                score, end = follow((bit, phase))
                found.append((score - 0.02 * bit, bit, phase, end))
        found.sort(reverse=True)
        out, seen = [], set()
        for score, bit, phase, end in found:
            if len(out) >= most or out and score < out[0][0] - 25:
                break
            if (end, phase) not in seen:    # else only the start differs
                seen.add((end, phase))
                out.append((score, bit, phase, *self.path(piece, bit, phase)))
        return out

    def count(self, k):
        found = self.starts(k, 1)
        return len(found[0][3]) if found else 0

    def look(self):
        """Learn the habits: first from the first piece, then from all."""
        if self.habits.count or not self.pieces:
            return
        for phase, r in self.path(self.pieces[0], 0, 0)[0]:
            self.habits.add(self.kind[phase], r[3])
        for _ in range(2):
            new = Habits()
            for k in range(len(self.pieces)):
                found = self.starts(k, 1)
                if found and (found[0][0] >= 15 or k == 0):
                    for phase, r in found[0][3]:
                        new.add(self.kind[phase], r[3])
            self.habits = new

    def split(self):
        """A piece whose brightness leaves the possible range, or that ends in
        an invalid code, holds wrong bytes. Cut it there."""
        k = cuts = 0
        while k < len(self.pieces):
            piece, found = self.pieces[k], self.starts(k, 1)
            if found and found[0][3] and cuts < 60:
                _, pos, _, blocks, last, _ = found[0]
                level, rows, at = {}, [], None
                for phase, r in blocks:
                    c = self.layout[phase][0]
                    level[c] = level.get(c, 0) + r[1] * self.quant[c][0] / 8
                    rows.append((c, level[c], pos, self.habits.odds(
                        self.kind[phase], r[3]) - abs(r[1]) * 0.05))
                    pos = r[0]
                for c in level:
                    row = [(v[1], i) for i, v in enumerate(rows) if v[0] == c]
                    low, high = min(row), max(row)
                    if high[0] - low[0] > 275:
                        a, b = sorted((low[1], high[1]))
                        at = min(rows[a:b + 1], key=lambda v: v[3])[2]
                        break
                if at is None and last[4] == INVALID and \
                        piece.bits - pos > 200:
                    at = pos
                if at is not None and 48 < at < piece.bits - 64:
                    self.pieces[k:k + 1] = [
                        piece.cut(0, at >> 3),
                        piece.cut((at >> 3) + 1, len(piece.raw))]
                    self.gaps.insert(k + 1, 1)
                    cuts += 1
                    continue
            k += 1

    # -- placing -------------------------------------------------------------
    def places(self, run, first):
        """Component, block row and column of the blocks of a run that starts
        with block number first."""
        n = first + np.arange(run.n)
        unit, phase = np.divmod(n, self.unit)
        layout = np.array(self.layout)[phase]
        h = np.array([p[0] for p in self.parts])[layout[:, 0]]
        v = np.array([p[1] for p in self.parts])[layout[:, 0]]
        return (layout[:, 0], unit // self.across * v + layout[:, 2],
                unit % self.across * h + layout[:, 1])

    def inside(self, run, first):
        """What does not depend on the blocks around a run: (rows and columns
        by component or None, how well its own rows fit each other)"""
        found = run.memo.get(first)
        if found is not None:
            return found
        _, row, col = self.places(run, first)
        where, total = [], 0.0
        for c, (h, v, _) in enumerate(self.parts):
            idx = run.of[c]
            y, x = row[idx], col[idx]
            if len(y) and y.max() >= self.down * v:
                run.memo[first] = None, 0
                return None, 0
            where.append((y, x))
            if len(y) < 2:
                continue
            base, weight = y.min(), EDGE * (COLOUR if c else 1)
            own = np.full((y.max() - base + 2, self.across * h + 1), -1)
            own[y - base + 1, x + 1] = np.arange(len(y))
            pixels = run.pixels[idx]
            up = own[y - base, x + 1]
            ok = up >= 0
            if ok.any():
                a, b = pixels[up[ok]], pixels[ok]
                total += weight * joined(beyond(a[:, 7], a[:, 6])
                                         - beyond(b[:, 0], b[:, 1])).sum()
            left = own[y - base + 1, x]
            ok = left >= 0
            if ok.any():
                a, b = pixels[left[ok]], pixels[ok]
                total += weight * joined(
                    beyond(a[:, :, 7], a[:, :, 6])
                    - beyond(b[:, :, 0], b[:, :, 1])).sum()
        run.memo[first] = where, total
        return where, total

    def fit(self, arr, run, first):
        """(score, brightness to add by component) of a run at a place, None
        outside of the picture"""
        where, total = self.inside(run, first)
        if where is None:
            return None
        add = np.zeros(len(self.parts))
        for c, (y, x) in enumerate(where):
            if not len(y):
                add[c] = np.nan
                continue
            unit = self.quant[c][0] / 8         # the steps of the brightness
            up, weight = arr.bottom[c][y, x], np.ones(len(y))
            lost = np.isnan(up[:, 0, 0])
            for back in (1, 2, 3):
                lost &= y >= back
                if not self.reach or not lost.any():
                    break
                up[lost] = arr.bottom[c][y[lost] - back, x[lost]]
                weight[lost] = self.reach / back
                lost = np.isnan(up[:, 0, 0])
            step = beyond(up[:, 1], up[:, 0]) - run.top[c]
            known = ~np.isnan(step[:, 0])
            step, weight = step[known], weight[known]
            low, high = run.limit[c]
            tries = {round((arr.last[c] - run.begin[c] - 128) / unit),
                     round(-(low + high) / 2 / unit)}
            if len(step):
                m = round((float(np.median(step)) - 128) / unit)
                tries.update(range(m - 2, m + 3))
            least = math.ceil((-12 - low - 128) / unit)
            most = max(least, math.floor((267 - high - 128) / unit))
            level = 128 + unit * np.array(sorted(
                {min(max(k, least), most) for k in tries}))
            score = -np.abs(run.begin[c] + level - arr.last[c]) / (
                14.0 if c else 45.0)
            if len(step):
                score += EDGE * (COLOUR if c else 1) * (joined(
                    step[None] - level[:, None, None]).sum(2) @ weight)
            idx = run.of[c]
            score -= outside(run.low[idx] + level[:, None],
                             run.high[idx] + level[:, None]).sum(1) * 0.25
            best = int(np.argmax(score))
            add[c] = level[best]
            total += float(score[best])
        return total, add

    def put(self, arr, k, run, first, add, score, lost=0):
        new = arr.copy()
        a, b = arr.next // self.unit, (first - 1) // self.unit
        if first > arr.next:
            new.cost[a:b + 1] = lost * self.unit / (first - arr.next)
        if run.whole:
            unit = (first + np.arange(run.whole)) // self.unit
            a = unit[0]
            new.cost[a:unit[-1] + 1] = self.unit * np.bincount(
                unit - a, weights=run.bits) / np.bincount(unit - a)
        _, row, col = self.places(run, first)
        for c, level in enumerate(np.where(np.isnan(add), 0, add)):
            idx = run.of[c]
            if len(idx):
                new.last[c] = run.level[idx[-1]] + level
                idx = idx[idx < run.whole]
                new.bottom[c][row[idx] + 1, col[idx]] = \
                    run.pixels[idx][:, 6:8] + level
        new.score, new.next = arr.score + score, first + run.whole
        new.items.append((k, run, first, add))
        return new

    def runs(self, k, most):
        piece = self.pieces[k]
        out = [Run(self, *v, piece.bits) for v in self.starts(k, most)]
        return [r for r in out if r.n]

    def arrange(self):
        """Place all pieces, one after the other."""
        self.look()
        self.split()
        least = [4 if c else 6 for c, _, _ in self.layout]  # bits of a block
        blocks = [self.count(k) for k in range(len(self.pieces))]
        # blocks in the pieces from each on, and bits lost before them
        after, gone = [0], [0.0]
        for n, gap in zip(blocks[::-1], self.gaps[::-1]):
            after.append(after[-1] + n)
            gone.append(gone[-1] + 8 * gap + 45)
        after, gone = after[::-1], gone[::-1]
        rate = max(0, self.total - after[0]) / max(1, gone[1])
        beam = [Arrangement(self)]
        for k in range(len(self.pieces)):
            runs, new = self.runs(k, READINGS), []
            if k == 0 and not self.gaps[0]:
                add = np.full(len(self.parts), 128.0)
                beam = [self.put(beam[0], 0, r, 0, add, 0) for r in runs] \
                    or beam
                continue
            items = beam[0].items[-6:]
            density = max(1 / 400, sum(r.n for _, r, _, _ in items) / max(
                1, sum(self.pieces[i].bits for i, *_ in items)))
            for arr in beam:
                for run in runs:
                    new += self.tries(arr, k, run, density, least,
                                      after[k + 1], gone[k + 1], rate)
            if not new:
                continue
            new.sort(key=lambda v: -v[0])
            beam, ends = [], set()
            for score, add, arr, run, first in new:
                if len(beam) >= BEAM or score < new[0][0] - 60:
                    break
                if first + run.whole not in ends:
                    ends.add(first + run.whole)
                    lost = 8 * self.gaps[k] + run.start + arr.rest
                    beam.append(self.put(arr, k, run, first, add,
                                         score - arr.score, lost))
                    beam[-1].rest = run.rest
        return beam[0]

    def tries(self, arr, k, run, density, least, after, gone, rate):
        """All places for a run behind an arrangement."""
        out, need, expect = [], 0, 0.0
        lost = 8 * self.gaps[k] + run.start + arr.rest
        mean, skip = max(0.7, lost * density), 0
        while True:
            first = arr.next + skip
            if need > lost or first + run.whole + after * 0.985 - 2 \
                    > self.total:
                break
            if first % self.unit == run.phase:
                found = self.fit(arr, run, first)
                if found is None:
                    break
                # as many blocks as the lost bits make up, seen from the row
                # above and from the pieces before
                score = arr.score + found[0] + 0.7 * run.score
                score -= 1.5 * abs(math.log((lost + 25) / (expect + 25)))
                score -= abs(skip - mean) / (2 * mean + 4)
                # and as many as are left for all gaps of the picture
                left = self.total - first - run.whole - after - gone * rate
                score -= left * left / (2 * (40 + 6 * gone * rate))
                if k == len(self.pieces) - 1 and self.ends:
                    score -= 3 * (self.total - first - run.whole) / self.unit
                out.append((score, found[1], arr, run, first))
            size = least[first % self.unit]
            above = first // self.unit - self.across
            cost = arr.cost[above] if above >= 0 else np.nan
            expect += 1 / density if np.isnan(cost) else max(
                size, cost / self.unit)
            need += size
            skip += 1
        return out

    # -- all gaps together ---------------------------------------------------
    def replay(self, items):
        """The arrangement of these runs, scored by the picture alone."""
        arr = Arrangement(self)
        for n, (k, run, first) in enumerate(items):
            if n == 0 and first == 0:
                add, score = np.full(len(self.parts), 128.0), 0
            else:
                found = self.fit(arr, run, first)
                if found is None:
                    return None
                score, add = found
            arr = self.put(arr, k, run, first, add, score)
        return arr

    def shifted(self, arr, reach=24):
        """Move everything behind a gap sideways, for all gaps together. The
        blocks one row up stay the same for all that lies well behind the gap,
        so only the row across the gap changes."""
        items, n, units = arr.items, len(arr.items), self.across * self.down
        lags = np.arange(-reach, reach + 1)
        size = len(lags)
        gain = np.zeros((units, size))      # unit, shift against the row above
        layout = np.array(self.layout)
        for c, (h, v, _) in enumerate(self.parts):
            top = np.full((units, h, 8), np.nan)
            bottom = np.full((units, h, 8), np.nan)
            for _, run, first, add in items:
                idx = run.of[c][run.of[c] < run.whole]
                if not len(idx):
                    continue
                unit, phase = np.divmod(first + idx, self.unit)
                _, x, y = layout[phase].T
                pixels = run.pixels[idx] + add[c]
                ok = y == 0
                top[unit[ok], x[ok]] = beyond(pixels[ok][:, 0],
                                              pixels[ok][:, 1])
                ok = y == v - 1
                bottom[unit[ok], x[ok]] = beyond(pixels[ok][:, 7],
                                                 pixels[ok][:, 6])
            for a, lag in enumerate(lags):
                here = np.arange(units)
                up = here + lag - self.across
                ok = (up >= 0) & (up < units)
                step = top[here[ok]] - bottom[up[ok]]
                gain[here[ok], a] += EDGE * (COLOUR if c else 1) * np.where(
                    np.isnan(step), 0, joined(step)).sum((1, 2))
        lost = [8 * self.gaps[k] + run.start for k, run, _, _ in items]
        rate = max(0.004, (self.total - sum(r.whole for _, r, _, _ in items))
                   / max(1, sum(lost)))
        never = -1e18
        value, back = np.where(lags == 0, 0.0, never), []
        for i in range(1, n):
            _, run, first, _ = items[i]
            end = items[i - 1][2] + items[i - 1][1].whole
            change = np.full(size, never)
            for a, lag in enumerate(lags):
                skip = first - end + lag * self.unit
                if skip < 0 or skip * 4.6 > lost[i] + 260:
                    continue
                lo = first // self.unit
                hi = min(units, (end - 1) // self.unit + 1 + self.across - lag)
                change[a] = gain[lo:max(lo, hi), a].sum() - abs(
                    skip - lost[i] * rate) / (2 * lost[i] * rate + 4)
            here = np.full(size, never)
            for a, lag in enumerate(lags):
                at = first + lag * self.unit
                if 0 <= at <= self.total - run.whole:
                    where, own = self.inside(run, at)
                    if where is not None:
                        here[a] = own
            table = np.full((size, size), never)    # shift now, change
            for a, lag in enumerate(lags):
                before = np.arange(size) - lag
                ok = (before >= 0) & (before < size)
                table[ok, a] = value[before[ok]] + change[a]
            back.append(table.argmax(1))
            value = table.max(1) + here
        if self.ends:
            end = items[-1][2] + items[-1][1].whole + lags * self.unit
            value = value - 3 * np.maximum(0, self.total - end) / self.unit
        s, shift = int(value.argmax()), [0] * n
        for i in range(n - 1, 0, -1):
            shift[i] = int(lags[s])
            s -= int(lags[back[i - 1][s]])
        return [(k, run, first + d * self.unit)
                for (k, run, first, _), d in zip(items, shift)], any(shift)

    def improve(self, arr, rounds=6):
        best = now = self.replay([v[:3] for v in arr.items])
        for n in range(rounds):
            if now is None:
                break
            items, moved = self.shifted(now)
            now = self.replay(items)
            if now and now.score > best.score + 1:
                best = now
            elif n > 1 or not moved:
                break
        return best or arr

    # -- brightness ----------------------------------------------------------
    def balance(self, items, owner, planes):
        """The brightness of all pieces, for all edges between them together:
        array [piece, component]."""
        add = np.nan_to_num(np.array([v[3] for v in items], float))
        for c in range(len(self.parts)):
            left, right, steps = self.edges(owner[c], planes[c])
            if len(left):
                add[:, c] = Balance(self, items, c, left, right, steps,
                                    add[:, c]).solve()
        return add

    @staticmethod
    def edges(owner, plane):
        """Edges between two pieces: piece above or left, the other one, and
        the steps of the 8 pixels."""
        a_, b_, steps = [], [], []
        h, w = owner.shape
        blocks = plane.reshape(h, 8, w, 8).transpose(0, 2, 1, 3)
        for across in (False, True):
            dy, dx = (0, 1) if across else (1, 0)
            a, b = owner[:h - dy, :w - dx], owner[dy:, dx:]
            y, x = np.where((a >= 0) & (b >= 0) & (a != b))
            p, q = blocks[y, x], blocks[y + dy, x + dx]
            if across:
                p, q = p.transpose(0, 2, 1), q.transpose(0, 2, 1)
            a_.append(a[y, x])
            b_.append(b[y, x])
            steps.append(beyond(p[:, 7], p[:, 6]) - beyond(q[:, 0], q[:, 1]))
        return np.concatenate(a_), np.concatenate(b_), np.concatenate(steps)

    def paint(self, arr):
        """The components, nan where nothing was received."""
        items = arr.items
        planes = [np.full((self.down * v * 8, self.across * h * 8), np.nan)
                  for h, v, _ in self.parts]
        owner = [np.full((self.down * v, self.across * h), -1)
                 for h, v, _ in self.parts]
        for i, (_, run, first, _) in enumerate(items):
            part, row, col = self.places(run, first)
            for n in range(run.n):
                c, y, x = part[n], row[n], col[n]
                if y < len(owner[c]) and (n < run.whole or owner[c][y, x] < 0):
                    owner[c][y, x] = i
                    planes[c][8 * y:8 * y + 8, 8 * x:8 * x + 8] = run.pixels[n]
        add = self.balance(items, owner, planes)
        for c, plane in enumerate(planes):
            level = np.where(owner[c] >= 0, add[owner[c], c], np.nan)
            plane += np.kron(level, np.ones((8, 8)))
        return planes


class Balance:
    """Brightness of the pieces in one component, in its smallest steps."""

    def __init__(self, pic, items, c, a, b, steps, start):
        self.a, self.b, self.steps, self.c = a, b, steps, c
        self.unit, self.n = pic.quant[c][0] / 8, len(items)
        self.start = np.round((start - 128) / self.unit)
        of = [run.of[c] for _, run, _, _ in items]
        self.low = [run.low[i] + 128 for (_, run, _, _), i in zip(items, of)]
        self.high = [run.high[i] + 128 for (_, run, _, _), i in zip(items, of)]
        self.piece = np.concatenate([np.full(len(v), i)
                                     for i, v in enumerate(self.low)])
        self.lows, self.highs = map(np.concatenate, (self.low, self.high))
        self.edges_of = [np.where((a == i) | (b == i))[0]
                         for i in range(self.n)]

    def penalty(self, low, high, add):
        """Leaving the range, and colour where there is no detail."""
        out = outside(low + add, high + add).sum() * 0.25
        if self.c:
            colour = np.abs((low + high) / 2 + add - 128)
            out += colour.sum() * 0.1 + GREY * np.minimum(
                colour, 8)[high - low < self.unit].sum()
        return out

    def penalties(self, x, first=0):
        ok = self.piece >= first
        return self.penalty(self.lows[ok], self.highs[ok],
                            x[self.piece[ok]] * self.unit)

    def total(self, x):
        steps = self.steps + ((x[self.a] - x[self.b]) * self.unit)[:, None]
        return joined(steps).sum() * 0.5 - self.penalties(x)

    def together(self):
        """All pieces at once: least absolute steps, solved as weighted least
        squares again and again."""
        a, b, n = self.a, self.b, self.n
        y = self.start * self.unit
        middle = [float(np.median(lo + hi)) / 2 - 128 if len(lo) else 0
                  for lo, hi in zip(self.low, self.high)]
        for _ in range(60):
            weight = 1 / np.maximum(1, np.abs(
                self.steps + (y[a] - y[b])[:, None]))
            sums, pull = weight.sum(1), (weight * self.steps).sum(1)
            m, v = np.zeros((n, n)), np.zeros(n)
            for i, j, s in ((a, a, 1), (b, b, 1), (a, b, -1), (b, a, -1)):
                np.add.at(m, (i, j), s * sums)
            np.add.at(v, a, -pull)
            np.add.at(v, b, pull)
            m[0, 0] += 1e6
            v[0] += 1e6 * self.start[0] * self.unit
            for i in range(n):
                if not len(self.low[i]):
                    m[i, i] += 1
                    continue
                m[i, i] += 1e-3
                low, high = self.low[i].min(), self.high[i].max()
                if low + y[i] < -12:
                    m[i, i] += 20
                    v[i] += 20 * (-12 - low)
                if high + y[i] > 267:
                    m[i, i] += 20
                    v[i] += 20 * (267 - high)
                if self.c:
                    pull = 0.1 * len(self.low[i]) / max(
                        4, abs(middle[i] + y[i]))
                    m[i, i] += pull
                    v[i] -= pull * middle[i]
            new = np.linalg.solve(m, v)
            done = np.abs(new - y).max() < 0.1
            y = new
            if done:
                break
        return np.round(y / self.unit)

    def move_one(self, x, i):
        e = self.edges_of[i]
        if not len(e):
            return False
        mine = self.a[e] == i
        other = np.where(mine, x[self.b[e]], x[self.a[e]])
        sign = np.where(mine, 1, -1)[:, None]
        want = np.round(np.median(
            other[:, None] - self.steps[e] * sign / self.unit, axis=1))

        def score(v):
            step = self.steps[e] + sign * ((v - other) * self.unit)[:, None]
            return joined(step).sum() * 0.5 - self.penalty(
                self.low[i], self.high[i], v * self.unit)

        now = score(x[i])
        best = max({x[i] - 1, x[i] + 1, *want.tolist()}, key=score)
        if score(best) <= now + 1e-6:
            return False
        x[i] = best
        return True

    def move_rest(self, x, i):
        """Piece i and all after it."""
        e = np.where((self.a >= i) != (self.b >= i))[0]
        if not len(e):
            return False
        sign = np.where(self.a[e] >= i, 1, -1)
        step = self.steps[e] + ((x[self.a[e]] - x[self.b[e]])
                                * self.unit)[:, None]
        want = np.unique(np.round(-np.median(step, axis=1) * sign / self.unit))
        want = want[want != 0][:40]
        if not len(want):
            return False
        score, d = max((joined(step + (sign * d * self.unit)[:, None]).sum()
                        * 0.5, d) for d in want)
        if score - self.penalties(x + d, i) <= \
                joined(step).sum() * 0.5 - self.penalties(x, i) + 1e-6:
            return False
        x[i:] += d
        return True

    def solve(self):
        found = []
        for x in (self.start.copy(), self.together()):
            for _ in range(30):
                moved = [self.move_one(x, i) for i in range(1, self.n)]
                moved += [self.move_rest(x, i) for i in range(1, self.n)]
                if not any(moved):
                    break
            found.append((self.total(x), x))
        return 128 + max(found, key=lambda v: v[0])[1] * self.unit


def close(plane, rounds=400):
    """Fill the lost parts smoothly from their surroundings."""
    lost = np.isnan(plane)
    if lost.all():
        return np.full(plane.shape, 128.0)
    if not lost.any():
        return plane
    out = np.where(lost, np.nanmean(plane), plane)
    for _ in range(rounds):
        a = np.pad(out, 1, mode="edge")
        out[lost] = ((a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:])
                     / 4)[lost]
    return out


def complete(header, data):
    """The header with the width and the sampling, if they were lost."""
    if header.width and not header.guessed:
        return header
    best = None
    for sampling in SAMPLINGS if header.guessed else (None,):
        new = copy.copy(header)
        if sampling:
            new.parts = [(sampling >> 4, sampling & 15, 0)] + header.parts[1:]
        new.width = header.width or 8           # any, for the moment
        pic = Picture(new, data)
        units, peak = pic.find_width()
        if best is None or peak > best[0]:
            best = peak, new, units * 8 * pic.h
    peak, new, width = best
    if peak > CLEAR:
        new.width = header.width or width
        return new
    if header.width:
        return header
    raise ValueError("the size is lost, give it with --size")


def decode(header, data, reach=0.3):
    """Returns (picture as rows of RGB pixels, which pixels were received,
    score). Of several tries with another reach, the best score is right."""
    pic = Picture(complete(header, data), data, reach)
    if not pic.pieces:
        return None
    arr = pic.improve(pic.arrange())
    planes = pic.paint(arr)
    known = ~np.isnan(planes[0])
    y, *colour = [np.kron(close(p), np.ones((pic.v // v, pic.h // h)))
                  for p, (h, v, _) in zip(planes, pic.parts)]
    if colour:
        cb, cr = colour[0] - 128, colour[1] - 128
        rgb = np.stack([y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr,
                        y + 1.772 * cb], -1)
    else:
        rgb = np.stack([y] * 3, -1)
    h, w = pic.height, pic.width
    return (np.clip(np.round(rgb), 0, 255).astype(np.uint8)[:h, :w],
            np.kron(known, np.ones((1, 1), bool))[:h, :w], arr.score)


def planes_of(rgb):
    """The planes for encode() from RGB pixels; only one for a grey picture."""
    r, g, b = np.moveaxis(rgb.astype(float), 2, 0)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    if (rgb == rgb[:, :, :1]).all():
        return [y]
    return [y, 128 + (b - y) / 1.772, 128 + (r - y) / 1.402]


def encode(planes, quality, comment=b""):
    """A baseline JPEG file from planes of the same size (brightness, or
    brightness and two for the colour)."""
    h, w = planes[0].shape
    tables = scaled(quality)[:len(planes)]
    codes = []
    for t in HUFFMAN:                  # symbol -> (code, bits)
        code, k, out = 0, 16, {}
        for n in range(1, 17):
            for _ in range(t[n - 1]):
                out[t[k]] = code, n
                code, k = code + 1, k + 1
            code <<= 1
        codes.append(out)
    bits, last = [], [0] * len(planes)

    def put(value, n):
        if n:
            bits.append(format(value, f"0{n}b"))

    def number(v):
        n = abs(v).bit_length()
        return n, v if v >= 0 else v + (1 << n) - 1

    for y in range(0, h, 8):
        for x in range(0, w, 8):
            for c, plane in enumerate(planes):
                part = plane[y:y + 8, x:x + 8] - 128.0
                part = np.pad(part, ((0, 8 - part.shape[0]),
                                     (0, 8 - part.shape[1])), "edge")
                part = (COSINE @ part @ COSINE.T).ravel()
                q = np.clip(np.round(part[ZIGZAG] / tables[min(c, 1)]),
                            -1023, 1023).astype(int).tolist()
                n, v = number(q[0] - last[c])
                last[c], run = q[0], 0
                put(*codes[min(c, 1)][n])
                put(v, n)
                ac = codes[2 + min(c, 1)]
                for k in range(1, 64):
                    if not q[k]:
                        run += 1
                        continue
                    while run > 15:
                        put(*ac[0xF0])
                        run -= 16
                    n, v = number(q[k])
                    put(*ac[run << 4 | n])
                    put(v, n)
                    run = 0
                if run:
                    put(*ac[0])
    bits = "".join(bits)
    bits += "1" * (-len(bits) % 8)
    data = int(bits, 2).to_bytes(len(bits) // 8, "big")

    def part_of(kind, content):
        return bytes([255, kind]) + struct.pack(">H", len(content) + 2) \
            + content
    n = len(planes)
    order = (0, 2) if n == 1 else (0, 2, 1, 3)
    return (b"\xff\xd8" + part_of(0xE0, b"JFIF\0\1\1\0\0\1\0\1\0\0")
            + (part_of(0xFE, comment) if comment else b"")
            + b"".join(part_of(0xDB, bytes([i]) + bytes(t))
                       for i, t in enumerate(tables))
            + part_of(0xC0, b"\x08" + struct.pack(">HH", h, w) + bytes([n])
                      + b"".join(bytes([c + 1, 0x11, min(c, 1)])
                                 for c in range(n)))
            + b"".join(part_of(0xC4, bytes([(i & 1) | (i >> 1) << 4])
                               + HUFFMAN[i]) for i in order)
            + part_of(0xDA, bytes([n]) + b"".join(
                bytes([c + 1, 0x11 * min(c, 1)]) for c in range(n))
                + b"\0\x3f\0")
            + data.replace(b"\xff", b"\xff\0") + b"\xff\xd9")
