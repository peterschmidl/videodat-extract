#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Peter Schmidl
"""
Unpacks a VideoDat database (.VDB): pages, texts, pictures and sounds.

A .VDB is an electronic magazine. The tool writes its contents as ordinary
files and rebuilds the magazine as index.html, with working buttons.

Files recovered from a video have gaps and wrong bytes. If the lists written by
recover.py (.missing.txt, .estimated.txt) are next to the .VDB, they are used to
repair the structure: a damaged length or control byte is replaced by the value
that makes the rest of the file fit. Pixels that were never received are copied
from the row above. Estimated letters are corrected with a word list (see
spelling.py); corrections.txt lists every corrected word.

    python extract_vdb.py out/WDRCC-03.VDB -o magazine

The record and page layout and the colour numbers follow the description in
vdb_extract.py of https://github.com/itewreed/channel-videodat-decoder; the code
was written separately. The 256-colour pictures are not described there.

File layout (numbers little endian unless noted):
  records on 16-byte boundaries: u32 length, u16 0, u16 number, u32 flags, data
  .IDX: 'GS' 01, then the offset of record 1, 2, 3 ... with 3 bytes each
"""
import argparse
import collections
import html
import multiprocessing
import os
import re
import struct
import sys
import wave
import zlib

try:
    import numpy as np
except ImportError:
    sys.exit("error: extract_vdb.py needs numpy (python -m pip install numpy)")

import spelling
from version import VERSION

SCREEN = 640, 480
KINDS = {0x000: "", 0x001: "list", 0x010: "page", 0x014: "text",
         0x020: "program", 0x040: "document"}
DELETED = 0x800                 # flag of records that were replaced
MISSING = "\u00b7"              # stands for a character never received
MAGIC = {"": [b"VDPC", b"Creative Voice File", b"CTMF"],
         "page": [b"VR", b"VT"], "document": [b"DT"]}
EGA = [(0, 0, 0), (0, 0, 170), (0, 170, 0), (0, 170, 170), (170, 0, 0),
       (170, 0, 170), (170, 85, 0), (170, 170, 170), (85, 85, 85),
       (85, 85, 255), (85, 255, 85), (85, 255, 255), (255, 85, 85),
       (255, 85, 255), (255, 255, 85), (255, 255, 255)]
# The colour table of a picture starts at number 16. The numbers below are the
# usual colours of OS/2 and Windows, which are ordered differently from EGA.
SYSTEM = [(0, 0, 0), (0, 0, 128), (0, 128, 0), (0, 128, 128), (128, 0, 0),
          (128, 0, 128), (128, 128, 0), (128, 128, 128), (204, 204, 204),
          (0, 0, 255), (0, 255, 0), (0, 255, 255), (255, 0, 0),
          (255, 0, 255), (255, 255, 0), (255, 255, 255)]
# colour numbers of page objects (GEM) -> EGA
GEM = [15, 0, 4, 2, 1, 3, 6, 11, 7, 8, 12, 10, 9, 5, 14, 13]


class Source:
    """File content plus the certainty (0..1) of every byte."""

    def __init__(self, path):
        with open(path, "rb") as f:
            self.data = f.read()
        self.sure = np.ones(len(self.data))
        for a, b, label, percent in self.ranges(path + ".estimated.txt"):
            if label == "estimated":
                self.sure[a:b] = min(0.995, max(0.3, percent / 100))
        for a, b, _, _ in self.ranges(path + ".missing.txt"):
            self.sure[a:b] = 0

    @staticmethod
    def ranges(path):
        if not os.path.exists(path):
            return
        with open(path) as f:
            for line in f:
                m = re.match(r"(\d+)-(\d+)(?: (\w+))?(?: (\d+)%)?", line)
                if m:
                    yield (int(m[1]), int(m[2]) + 1, m[3] or "",
                           int(m[4] or 100))

    def part(self, start, end):
        return self.data[start:end], self.sure[start:end]


def byte_cost(sure, seen, value):
    """Penalty (negative log likelihood) if the true byte is `value`."""
    if sure == 0:
        return 0.0
    if seen == value:
        return -np.log(sure)
    if sure == 1:
        return 9.0
    # a wrong estimate is mostly wrong in a single one of the eight bits
    one = bin(seen ^ value).count("1") == 1
    return -np.log((1 - sure) * (0.8 / 8 if one else 0.2 / 247))


# ----------------------------------------------------------------- records

class Record:
    def __init__(self, offset, length, number, flags, src, number_sure):
        self.offset, self.number, self.flags = offset, number, flags
        self.deleted = bool(flags >> 20 & DELETED)
        self.number_sure = number_sure
        self.data, self.sure = src.part(offset + 12, offset + 12 + length)
        self.fixed = self.data          # the same with corrected texts
        self.kind = self.find_kind()

    def find_kind(self):
        def starts(text):
            # a received byte can be wrong as well: a long identifier may
            # have one wrong byte in eight
            pairs = [(a == b, s) for a, b, s in
                     zip(self.data, text, self.sure) if s > 0]
            wrong = sum(not hit and s >= 1 for hit, s in pairs)
            return len(self.data) >= len(text) and len(pairs) > 1 and \
                wrong <= len(text) // 8 and \
                sum(hit for hit, _ in pairs) > len(pairs) / 2
        for magic, kind in ((b"VDPC", "picture"), (b"CTMF", "music"),
                            (b"Creative Voice File", "sound")):
            if starts(magic):
                return kind
        kind = KINDS.get(self.flags >> 20 & ~DELETED, "")
        if kind in ("page", "text"):
            page = starts(b"VR") or starts(b"VT") or \
                sum(o["good"] for o in Page(self).objects) > 1
            kind = "page" if page else "text"
        return kind or "unknown"


def repair_numbers(records):
    """Pages and the other records are each numbered in file order, so an
    unreadable number follows from its neighbours."""
    for pages in True, False:
        row = [r for r in records if (r.kind in ("page", "list")) == pages
               and not r.deleted and r.kind != "unknown"]
        known = [i for i, r in enumerate(row) if r.number_sure]
        for a, b in zip(known, known[1:]):
            if row[b].number - row[a].number == b - a:
                for i in range(a + 1, b):
                    row[i].number = row[a].number + i - a


def read_index(path, data):
    """{offset: record number} of the entries that were read well or are
    confirmed by the database itself."""
    src = Source(path)
    if src.data[:2] != b"GS":
        return {}
    index = {}
    for k, i in enumerate(range(3, len(src.data) - 2, 3)):
        offset = int.from_bytes(src.data[i:i + 3], "little")
        if offset % 16 == 0 and offset + 12 < len(data) and (
                src.sure[i:i + 3].min() >= 0.9
                or data[offset + 4:offset + 8] == struct.pack("<HH", 0, k + 1)):
            index[offset] = k + 1
    return index


def find_records(src, index):
    """Cut the file into records.

    The chain has to run through the whole file: the length of each record
    leads to the next header. Damaged headers are repaired by choosing the
    chain that contradicts the fewest bytes. A record whose header is beyond
    repair is skipped."""
    data, sure = src.data, src.sure
    end = len(data)

    def differs(at, want):
        if at + len(want) > end:
            return 99.0
        return sum(byte_cost(sure[at + i], data[at + i], v)
                   for i, v in enumerate(want))

    def agrees(at, want):
        """An identifier or the number of a type speaks for a record, zeros
        do not: there are too many of them everywhere."""
        return 3 * sum(sure[at + i] for i, v in enumerate(want[:4])
                       if v and at + i < end and data[at + i] == v)

    chain = {end: (0.0, None, 0, 0, 0)}
    starts, totals, blind = [end], [0.0], [False]
    for o in range((end - 13) // 16 * 16, -1, -16):
        if any(sure[o + i] == 1 and data[o + i] for i in (4, 5, 8, 9)) \
                and o not in index:
            continue
        cost = differs(o + 4, b"\0\0") + differs(o + 8, b"\0\0")
        cost -= sure[o + 4:o + 12].sum() / 2
        if not sure[o + 4:o + 12].any():
            cost += 6               # only the contents can speak for it
        best = 99.0, 0
        for kind, name in KINDS.items():
            # contents of an unexpected type are possible, but rare
            known = MAGIC.get(name, [b""])
            if name == "program" or name == "list" and data[o + 6] != 1:
                known = []
            content = min([10.0] + [differs(o + 12, m) - agrees(o + 12, m)
                                    for m in known])
            for extra in 0, DELETED:
                flags = (kind | extra) << 20
                want = (flags >> 16).to_bytes(2, "little")
                best = min(best, (content + differs(o + 10, want)
                                  - agrees(o + 10, want), flags))
        cost, flags = cost + best[0], best[1]
        number = int.from_bytes(data[o + 6:o + 8], "little")
        if o in index:
            number = index[o]
            cost -= 20
        if cost > 15:
            continue

        # The record ends in front of one of the known starts, after up to 15
        # bytes of padding. These are no use as a hint: they often hold the
        # beginning of the next text ...
        nexts, total = np.array(starts), np.array(totals)
        n = np.maximum(0, nexts[:, None] - o - 12 - np.arange(16))
        # (where nothing was received at the next start, the length has to
        # lead there exactly)
        weak = 1 + 2 * np.array(blind)[:, None]
        fit = total + sum(
            np.array([byte_cost(sure[o + i], data[o + i], v)
                      for v in range(256)])[n >> 8 * i & 255]
            * (3 if sure[o + i] == 1 else weak)
            for i in range(4)).T
        k, j = np.unravel_index(fit.T.argmin(), n.shape)
        best = fit[j, k], starts[k], int(n[k, j])
        # ... or is followed by something unreadable
        read = int.from_bytes(data[o:o + 4], "little")
        later = np.where(nexts > o + 12 + read, total + 15, np.inf)
        if sure[o:o + 4].min() > 0 and later.min() < best[0]:
            best = later.min(), starts[int(later.argmin())], read
        chain[o] = best[0] + cost, best[1], best[2], number, flags
        starts.append(o)
        totals.append(best[0] + cost)
        blind.append(not sure[o + 4:o + 16].any() and o not in index)
    if 0 not in chain or len(chain) < 3:
        sys.exit("error: this does not look like a VideoDat database")
    out, o = [], 0
    while o != end:
        _, following, n, number, flags = chain[o]
        out.append(Record(o, min(n, end - o - 12), number, flags, src,
                          o in index or sure[o + 6:o + 8].min() > 0.95))
        o = following
    out = sorted(out + lost_texts(src, out), key=lambda r: r.offset)
    repair_numbers(out)
    return out


def lost_texts(src, records):
    """Gaps between the records that hold a text without a readable header."""
    out = []
    for a, b in zip(records, records[1:]):
        start = (a.offset + 12 + len(a.data) + 15) // 16 * 16
        size = b.offset - start - 12
        if size < 32:
            continue
        data, sure = src.part(start + 12, b.offset)
        known = [v for v, s in zip(data, sure) if s > 0]
        if len(known) < size / 2 or \
                sum(v >= 32 or v in b"\r\n" for v in known) < 0.95 * len(known):
            continue
        # up to 15 bytes of padding follow; the length was read in part
        head, head_sure = src.part(start, start + 4)
        length = min(range(size, max(0, size - 16), -1), key=lambda n: sum(
            byte_cost(s, v, w)
            for s, v, w in zip(head_sure, head, n.to_bytes(4, "little"))))
        flags = next(k for k, name in KINDS.items() if name == "text") << 20
        out.append(Record(start, length, 0, flags, src, False))
    return out


# ---------------------------------------------------------------- pictures
#
# 'VDPC', version 1, planes (4 = 16 colours, 255 = 256 colours), u16 width,
# u16 height; with 256 colours u16 first entry, u16 count and the palette
# (3 bytes of 6 bits per colour) follow. Then the pixel rows, inverted and
# packed. A new row always starts with a new token:
#   00 00 FF k    the next row appears k + 1 times
#   00 n a b      n times the two bytes a b
#   80 n ...      n bytes as they are
#   01..7F        that many bytes 00
#   81..FF        (value - 80) bytes FF
# A literal, zero or FF run is only followed by another one of its kind in the
# same row if it has the maximum length, or for the last two pixels of the row.
# With 256 colours, a row can have one pixel more than the width says: usually
# if the width is odd, sometimes also if it is even, and not always in all rows
# of a picture. A row without it is called SHORT here.

LITERAL, PATTERN, ZEROS, ONES, REPEAT, LOST, SHORT = range(7)
BEAM = 18.0                     # how much worse than the best is still tried
GIVE_UP = 14.0                  # penalty for declaring a row unreadable
RARE = 1e-4                     # share of rows with the unusual length
SPLIT = 2.0                     # penalty for a split run at the end of a row
TRUST = 0.5                     # weight of a comparison with the rows above
RUN = 3.0                       # ... in which a run counts like 3 pixels
CAP = 6.0                       # ... and which costs a row no more than this
START = 0.7                     # weight of a row's usual beginning
FEW = 10.0                      # so many rows are needed to know what is usual
PHOTO = 0.6                     # share of pixels that differ from the next one
                                # (photos 0.7 to 0.97, others 0.18 to 0.54)
CLEAR = 40.0                    # this much worse on a sample: not tried again
SPAN = 262                      # more than the longest token
FULL = {LITERAL: 255, ZEROS: 127, ONES: 127}


class Unpacker:
    """Finds the most likely sequence of tokens in damaged data.

    State: position in the data, column in the pixel row and the kind of run
    that must not follow (slot = width * kind + column). Where a control
    byte is uncertain, all its values are tried. Only sequences in which every
    row ends exactly at the picture's edge survive. Penalties are relative to
    taking every byte for a pixel, so they can be compared between positions.

    short: share of rows that are one pixel shorter than `width`."""

    def __init__(self, data, sure, width, short=0.0):
        self.raw = np.frombuffer(data, np.uint8)
        self.short = short
        self.give_up = GIVE_UP
        self.sure, self.width, self.size = sure, width, len(data)
        seen = np.bincount(self.raw[sure > 0.9], minlength=256) + 0.5
        likely = sure * (seen / seen.sum())[self.raw] + (1 - sure) / 256
        self.pixel = np.where(sure > 0, -np.log(likely), 0)
        self.kinds = -np.log([0.45, 0.35, 0.08, 0.08, 0.03])
        usual = 1 / (np.arange(256) + 2.0)
        self.ends = 0.2
        self.first = np.zeros((5, 256))
        self.same = np.zeros((2, 3))    # see compare()
        self.set_counts(np.tile(usual / usual.sum(), (5, 1)))

    def set_counts(self, p):
        """A token either fills the row exactly or has one of the counts that
        still fit. fits[kind][room] is the share of counts that do."""
        self.counts = -np.log(p)
        room = np.minimum(np.arange(self.width + 1), 255)
        self.fits = np.cumsum(p, axis=1)[:, room]
        self.fits[PATTERN] = self.fits[PATTERN][
            np.arange(self.width + 1) // 2]
        self.fits[REPEAT] = 1

    def learn(self, tokens):
        """Take over how often the undamaged part uses each token."""
        kinds, counts = np.full(5, 2.0), np.full((5, 256), 0.02)
        first = np.zeros((5, 256))
        ends = total = 1
        x = 0
        for (at, kind, n), after in zip(tokens, tokens[1:] + [(0, LOST, 0)]):
            if kind == SHORT:
                continue
            begin = x == 0
            x = 0 if kind == LOST else \
                x + n * (kind != REPEAT) * (1 + (kind == PATTERN))
            end = x == self.width or after[1] == SHORT
            if kind != LOST and self.sure[at:at + 2].min() == 1:
                kinds[kind] += 1
                if begin and kind != REPEAT:
                    first[kind][n] += 1
                if not end:
                    counts[kind][n] += 1
                ends += end
                total += kind != REPEAT
            x *= not end
        self.kinds = -np.log(kinds / kinds.sum())
        self.ends = min(0.9, ends / total)
        p = counts / counts.sum(1, keepdims=True)
        self.set_counts(p)
        # What do rows begin with? A usual beginning tells that a row is at
        # its right place.
        usual = p * (kinds / kinds.sum())[:, None] + 1e-6
        self.first = START * np.log(
            (first / usual / FEW + 1) / (first.sum() / FEW + 1))

    def pixels(self, at, kind, n):
        """The bytes that a token stands for."""
        if kind == LITERAL:
            return self.raw[at + 2:at + 2 + n]
        if kind == PATTERN:
            return np.tile(self.raw[at + 2:at + 4], n)
        return np.full(n, 0 if kind == ZEROS else 255, np.uint8)

    def compare(self, tokens):
        """Learn how much a match with the rows above says: how often do pixels
        match them, and how often do they match them at a wrong place?

        A pixel matches if it is the same as in one of the two rows above. In
        a pattern like a chessboard, only the second one fits: with the first
        one alone, a place that is wrong by one pixel would look better."""
        rows, row = [], []
        for at, kind, n in tokens:
            if kind == REPEAT:
                continue
            if kind == LOST:
                rows.append(None)
                row = []
                continue
            if kind == SHORT:
                rows.append(row)
                row = []
                continue
            row.append((kind, self.pixels(at, kind, n)))
            if sum(len(p) for _, p in row) >= self.width:
                rows.append(row)
                row = []
        hits, total = np.full((2, 2), 0.5), np.ones((2, 2))
        for k, (a, b) in enumerate(zip(rows, rows[1:])):
            if not a or not b:
                continue
            above = np.concatenate([p for _, p in a])
            second = above
            if k and rows[k - 1]:
                second = np.concatenate([p for _, p in rows[k - 1]])
            x = 0
            for kind, p in b:
                run = int(kind != LITERAL)
                weight = min(1, RUN / len(p)) if run else 1
                for wrong, shift in enumerate((0, 7, -7, 23, -23)):
                    one, two = (np.roll(v, shift)[x:x + len(p)]
                                for v in (above, second))
                    if len(one) == len(two) == len(p):
                        hits[int(wrong > 0), run] += \
                            ((one == p) | (two == p)).sum() * weight
                        total[int(wrong > 0), run] += len(p) * weight
                x += len(p)
        share = np.clip(hits / total, 0.01, 0.99)
        # same[run][match]
        self.same = TRUST * np.stack([
            np.log((1 - share[0]) / (1 - share[1])),
            np.log(share[0] / share[1]), np.zeros(2)], 1)

    def option(self, at, value):
        """Penalty for the control byte at `at` being `value` (or an array)."""
        s = self.sure[at]
        if s == 0:
            return np.zeros(np.shape(value))
        return np.where(np.equal(value, self.raw[at]), -np.log(s),
                        40.0 if s == 1 else -np.log(max(1e-9, 1 - s) / 255)) \
            - self.pixel[at]

    def run(self):
        """Return (penalty, tokens as (position, kind, count))."""
        size, w = self.size, self.width
        lost = 4 * w            # extra slot: unreadable, until a new row
        cost = np.full((SPAN, lost + 1), np.inf)    # positions modulo SPAN
        back = np.zeros((SPAN, lost + 1), np.int64)     # position, slot, token
        group = {LITERAL: 1, ZEROS: 2, ONES: 3}
        kept = {}
        up = np.zeros((SPAN, lost + 1), np.int64)   # start of the state's row
        got = np.zeros((SPAN, lost + 1))    # reward for matches with that row
        # the row above, found by the start of the row (modulo its length)
        ring = 2 * w + 1024
        above = np.full((ring, 2 * w + 256), 256, np.int16)
        second = above.copy()       # the row above that one
        steps = np.arange(w + 256)
        cost[0, 0] = best = 0.0
        numbers = np.arange(256)
        raw, sure = self.raw, self.sure

        def store(price, r, x, code, start, gain):
            good = np.flatnonzero(price < cost[r, x])
            # several offers for one state: the cheapest has to win
            good = good[np.argsort(-price[good], kind="stable")]
            cost[r[good], x[good]] = price[good]
            back[r[good], x[good]] = here << 32 | code[good]
            up[r[good], x[good]] = start[good]
            got[r[good], x[good]] = gain[good]

        def offer(to, adv, price, kind, n):
            """Reach new states from all columns of the current position; the
            arguments may be arrays (one entry per count)."""
            price = np.atleast_1d(price)
            ok = np.flatnonzero(price - (self.counts[kind][n] if
                                         kind != REPEAT else 0)
                                + low <= best + BEAM)
            if not len(ok):
                return
            price = price[ok]
            to, adv, n = (np.broadcast_to(v, (len(ok),)) if np.ndim(v) == 0
                          else v[ok] for v in (to, adv, n))
            use = np.flatnonzero((held != group.get(kind, 9))
                                 | (cols % w >= w - 2))
            if kind == REPEAT:
                use = use[cols[use] == 0]
            c = frm[use] + SPLIT * (held[use] == group.get(kind, 9))
            least = price.min() if kind == REPEAT else \
                (price - self.counts[kind][n]).min()
            good = c + least <= best + BEAM
            use, c = use[good], c[good, None] + price
            if not len(use):
                return
            x = cols[use, None] % w
            if kind != REPEAT and self.same.any():
                longest = int(n.max()) * (1 + (kind == PATTERN))
                place = start[use, None] % ring, x + steps[:longest]
                over, these = above[place], self.pixels(here, kind,
                                                        int(n.max()))
                match = (over == these) | (second[place] == these)
                match = np.where(over > 255, 2, match)
                gain = self.same[int(kind != LITERAL)][match]
                if kind == LITERAL:
                    gain = gain * sure[here + 2:here + 2 + longest]
                gain = np.cumsum(gain, 1)[:, adv - 1]
                if kind != LITERAL:
                    gain = gain * np.minimum(1, RUN / adv)
                before = got[here % SPAN][cols[use], None]
                gain = np.maximum(before + gain, -CAP)
                c = c - gain + before
            else:
                gain = np.zeros(c.shape)
            if kind != REPEAT:
                c = c - self.counts[kind][n]
                go = np.exp(-self.counts[kind][n]) * (1 - self.ends)
                p = go / self.fits[kind][w - x] + self.ends * (x + adv == w)
                if self.short:
                    q = go / self.fits[kind][np.maximum(w - x - 1, 1)]
                    i, j = np.nonzero(x + adv == w - 1)
                    if len(i):
                        store(c[i, j] - np.log(
                            self.short * (q[i, j] + self.ends)),
                              to[j] % SPAN, np.zeros(len(i), int),
                              cols[use[i]] << 12 | (kind + 8) << 8 | n[j],
                              start[use[i]], gain[i, j])
                    p = p * (1 - self.short) \
                        + q * self.short * (x + adv < w - 1)
                c = c - np.log(p)
            if kind != REPEAT and cols[use[0]] == 0:
                c[0] = c[0] - self.first[kind][n]
            x = x + adv
            i, j = np.nonzero((c <= best + BEAM) & (x <= w))
            if not len(i):
                return
            c, x, r = c[i, j], x[i, j], to[j] % SPAN
            if kind in FULL:
                x = np.where((x < w) & (n[j] < FULL[kind]),
                             x + w * group[kind], np.where(x == w, 0, x))
            else:
                x[x == w] = 0
            store(c, r, x, cols[use[i]] << 12 | kind << 8 | n[j],
                  start[use[i]], gain[i, j])

        for here in range(size):
            row = cost[here % SPAN]
            if here % 8 == 0:
                best = cost.min()
            stuck = row[lost]
            row[lost] = np.inf
            cols = np.flatnonzero(row <= best + BEAM)
            frm, held = row[cols], cols // w
            start = up[here % SPAN][cols]
            kept[here] = cols, back[here % SPAN][cols], back[here % SPAN, lost]
            row[:] = np.inf
            after = (here + 1) % SPAN
            if here and len(cols) and cols[0] == 0:
                # a row ends here: put it together for comparisons
                code, parts = int(back[here % SPAN, 0]), []
                if code >> 8 & 7 == LOST:
                    above[here % ring] = above[start[0] % ring]
                    second[here % ring] = second[start[0] % ring]
                else:
                    while True:
                        at, x = code >> 32, code >> 12 & 0xFFFFF
                        if code >> 8 & 7 != REPEAT:
                            parts.append(self.pixels(at, code >> 8 & 7,
                                                     code & 255))
                        if x == 0:
                            break
                        c, b, _ = kept[at]
                        code = int(b[np.searchsorted(c, x)])
                    if parts:
                        parts = np.concatenate(parts[::-1])
                        second[here % ring] = above[start[0] % ring]
                        above[here % ring] = 256
                        above[here % ring, :len(parts)] = parts
                    else:       # only a repeat token so far
                        above[here % ring] = above[start[0] % ring]
                        second[here % ring] = second[start[0] % ring]
                start[0] = here
                got[here % SPAN, 0] = 0
            if stuck < np.inf:
                up[after, lost] = up[here % SPAN, lost]
                cost[after, lost] = stuck + 0.2
                back[after, lost] = here << 32 | lost << 12 | LOST << 8
                if stuck + 2 < min(cost[after, 0], best + BEAM):
                    cost[after, 0] = stuck + 2
                    back[after, 0] = here << 32 | lost << 12 | LOST << 8
                    up[after, 0] = up[here % SPAN, lost]
            if not len(cols):
                continue
            k = int(frm.argmin())
            low = frm[k]
            if low + self.give_up < cost[after, lost]:
                cost[after, lost] = low + self.give_up
                back[after, lost] = here << 32 | int(cols[k]) << 12 | LOST << 8
                up[after, lost] = start[k]

            first, certain = int(raw[here]), sure[here] == 1
            if here + 1 < size:
                fixed = sure[here + 1] == 1
                values = raw[here + 1:here + 2].astype(int) if fixed \
                    else numbers
                n = values[(values > 0) & (values <= w)
                           & (here + 2 + values <= size)]
                if (not certain or first == 0x80) and len(n):
                    offer(here + 2 + n, n,
                          self.option(here, 0x80) + self.kinds[LITERAL]
                          + self.option(here + 1, n) + self.counts[LITERAL][n],
                          LITERAL, n)
                n = values[(values > 0) & (values <= w // 2)]
                if (not certain or first == 0) and here + 4 <= size:
                    if len(n):
                        offer(here + 4, 2 * n, self.option(here, 0)
                              + self.kinds[PATTERN] + self.option(here + 1, n)
                              + self.counts[PATTERN][n], PATTERN, n)
                    if cols[0] == 0 and (not fixed or values[0] == 0) and \
                            (sure[here + 2] < 1 or raw[here + 2] == 255):
                        each = self.option(here + 3, numbers) \
                            + self.counts[REPEAT]
                        n = int(each.argmin())
                        offer(here + 4, 0, self.option(here, 0)
                              + self.option(here + 1, 0)
                              + self.option(here + 2, 255)
                              + self.kinds[REPEAT] + each[n], REPEAT, n)
            for kind, base in (ZEROS, 0), (ONES, 0x80):
                if certain:
                    if 0 < first - base < 0x80:
                        n = first - base
                        offer(here + 1, n, self.kinds[kind] - self.pixel[here]
                              + self.counts[kind][n], kind, n)
                else:
                    n = numbers[1:min(w, 127) + 1]
                    offer(here + 1, n, self.option(here, n + base)
                          + self.kinds[kind] + self.counts[kind][n], kind, n)

        last = cost[size % SPAN]
        x = 0 if last[0] <= last[lost] + self.give_up else lost
        total, code = float(last[x]), int(back[size % SPAN, x])
        tokens = []
        while True:
            at, x = code >> 32, code >> 12 & 0xFFFFF
            if code >> 11 & 1:
                tokens.append((at, SHORT, 0))
            tokens.append((at, code >> 8 & 7, code & 255))
            if at == 0:
                return total, tokens[::-1]
            cols, backs, stuck = kept[at]
            code = int(stuck if x == lost
                       else backs[np.searchsorted(cols, x)])


class Picture:
    """Pixels as palette numbers, plus the certainty of each."""

    def __init__(self, record, hints=(), others=()):
        """hints: sizes of this picture according to the pages, others: sizes
        of the other pictures of the file, both as (width, height)"""
        d, sure = record.data, record.sure
        if len(d) < 16:
            raise ValueError("too short")

        def pick(at, values):
            return min(values, key=lambda v: byte_cost(sure[at], d[at], v))

        def number(at, default, low=1, high=2048):
            v = int.from_bytes(d[at:at + 2], "little")
            good = sure[at:at + 2].min() > 0.8 and low <= v <= high
            return v if good else default

        self.version = pick(4, (1, 0))
        self.planes = pick(5, (255, 4, 1))
        start, self.palette = 10, EGA
        if self.planes == 1:
            self.palette = [(255, 255, 255), (0, 0, 0)]
        if self.planes == 255:
            first, count = number(10, 16, 0, 255), number(12, 240, 1, 256)
            start = 14 + 3 * count
            raw = [(v & 63) * 255 // 63 for v in d[14:start]]
            self.palette = (SYSTEM + [(0, 0, 0)] * 240)[:first] + list(
                zip(raw[0::3], raw[1::3], raw[2::3]))
            self.palette = (self.palette + [(0, 0, 0)] * 256)[:256]
            self.certain = np.ones((256, 3))
            part = sure[14:start][:3 * (256 - first)]
            part = part[:len(part) // 3 * 3].reshape(-1, 3)
            self.certain[first:first + len(part)] = part
        self.body, self.sure = d[start:], sure[start:]

        # width and height as read or as the pages say
        def fits(at, value):
            return sum(40 if sure[at + i] == 1 and d[at + i] != v
                       else byte_cost(sure[at + i], d[at + i], v)
                       for i, v in enumerate(value.to_bytes(2, "little")))

        self.height = min([number(8, 0)] + [h for _, h in hints],
                          key=lambda h: fits(8, h) + 9 * (h == 0)) or None
        widths = {w: fits(6, w) - 8 * (w in [h[0] for h in hints])
                  for w in range(8, SCREEN[0] + 1)}
        for w, n in collections.Counter(o[0] for o in others).items():
            if w in widths:
                widths[w] -= min(7, 3 + n)
        self.width = min(widths, key=widths.get)
        if self.version == 0 and sure.min() < 1 and not self.is_pcx():
            self.version = 1        # the version was misread
        self.extra = self.planes == 255 and self.width % 2
        if self.version != 0 and self.planes == 255:
            self.extra = 1
        if self.version == 0:
            return self.unpack_pcx()
        likely = [w for w in widths if widths[w] < widths[self.width] + 12]
        if len(likely) > 1:
            self.width = self.guess_width(likely, widths,
                                          {o[0] for o in others})
        if self.height is None:
            same = collections.Counter(h for w, h in others
                                       if w == self.width and fits(8, h) < 9)
            self.height = max(same, key=same.get, default=None)
        size = self.row_size(self.width)
        short = self.short_rows(self.width)
        unpacker = Unpacker(self.body, self.sure, size, short)
        options = (short, 1 - short, 0.5) if short else (0,)
        if self.sure.min(initial=1) < 1:
            # a small sample is enough to learn how the tokens are used
            samples = [Unpacker(*self.stretch(8000), size, s)
                       for s in options[:2]]
            tries = [s.run() for s in samples]
            best = min(range(len(tries)), key=lambda i: tries[i][0])
            sample = samples[best]
            if len(tries) > 1 and tries[1 - best][0] > tries[best][0] + CLEAR:
                options = (options[best], 0.5)      # the other is hopeless
            sample.learn(tries[best][1])
            sample.compare(tries[best][1])
            tokens = sample.run()[1]
            sample.learn(tokens)
            sample.compare(tokens)
            unpacker.same, unpacker.first = sample.same, sample.first
            unpacker.kinds, unpacker.ends = sample.kinds, sample.ends
            unpacker.counts, unpacker.fits = sample.counts, sample.fits
        else:                   # nothing is damaged: every row can be read
            unpacker.give_up = 500.0
        # Which rows have the extra pixel: as usual, the other way round, or
        # mixed? Only the whole picture can tell for sure.
        results = []
        for unpacker.short in options:
            results.append(unpacker.run())
        self.assemble(min(results, key=lambda r: r[0])[1])

    def row_size(self, width):
        if self.planes == 255:
            return width + self.extra
        return (width + 7) // 8 * self.planes

    def short_rows(self, width):
        """Expected share of rows without the extra pixel."""
        return 0 if self.planes != 255 else RARE if width % 2 else 1 - RARE

    def guess_width(self, likely, penalty, known=()):
        """The right width is the one at which the rows come out even.
        known: widths of the other pictures, they are always tried."""
        sizes = {}
        for w in likely:
            size = self.row_size(w)
            if size not in sizes or penalty[w] < sizes[size][0]:
                sizes[size] = penalty[w], w

        def cost(size, length, learn=False):
            usual = self.short_rows(sizes[size][1])
            unpacker = Unpacker(*self.stretch(length), size, usual)
            total, tokens = unpacker.run()
            if learn:
                unpacker.learn(tokens)
                total, _ = unpacker.run()
            return total + sizes[size][0]

        order = sorted(sizes, key=lambda size: sizes[size][0])
        if len(order) > 20 and sizes[order[1]][0] > sizes[order[0]][0] + 3:
            # The width as read is right if it stands out from a few others.
            others = order[1::len(order) // 8]
            if cost(order[0], 1500) + 10 < min(cost(size, 1500)
                                               for size in others):
                order = order[:1]
        if len(order) > 4:
            first = [size for size in order
                     if size == order[0] or sizes[size][1] in known]
            order = first + sorted(
                (size for size in order if size not in first),
                key=lambda size: cost(size, 700))[:3]
        if len(order) > 1:
            order = [min(order, key=lambda size: cost(size, 8000, True))]
        return sizes[order[0]][1]

    def stretch(self, length):
        """The part of the pixel data with the fewest gaps."""
        length = min(length, len(self.body))
        good = np.concatenate([[0], np.cumsum(self.sure == 1)])
        at = int((good[length:] - good[:len(good) - length]).argmax())
        return self.body[at:at + length], self.sure[at:at + length]

    def assemble(self, tokens):
        size, body = self.row_size(self.width), self.body
        rows, row, trust, repeat, doubt = [], [], [], 1, False

        def lost(count):
            if rows and rows[-1][0] is None:
                rows[-1][1] += count
            else:
                rows.append([None, count])

        for at, kind, n in tokens:
            if kind == LOST:
                if row:
                    row, trust = [], []
                lost(1)
                continue
            if kind == SHORT:
                rows.append([row + [255], trust + [0], repeat, doubt])
                row, trust, repeat = [], [], 1
                continue
            if kind == REPEAT:
                repeat, doubt = n + 1, self.sure[at:at + 4].min() < 1
                continue
            if kind == LITERAL:
                row += body[at + 2:at + 2 + n]
                trust += list(self.sure[at + 2:at + 2 + n])
            elif kind == PATTERN:
                row += body[at + 2:at + 4] * n
                trust += list(self.sure[at + 2:at + 4]) * n
            else:
                row += [0 if kind == ZEROS else 255] * n
                trust += [self.sure[at]] * n
            if len(row) >= size:
                rows.append([row[:size], trust[:size], repeat, doubt])
                row, trust, repeat = [], [], 1

        # A damaged byte can look like a repeated row. Too many rows reveal it.
        groups = [r for r in rows if r[0] is not None]
        excess = sum(r[2] for r in groups) - (self.height or 1 << 30)
        for r in sorted(groups, key=lambda r: -r[2]):
            if r[3] and excess > 0:
                less = min(r[2] - 1, excess)
                r[2] -= less
                excess -= less
        rows = [part for r in rows
                for part in ([r] if r[0] is None else [r[:2]] * r[2])]

        # How many rows are in the unreadable parts? The height tells the sum.
        good = sum(r[0] is not None for r in rows)
        gone = sum(r[1] for r in rows if r[0] is None)
        if self.height is None:
            self.height = good + round(gone * good / max(1, len(body) - gone))
        spare, done, out, sure = max(0, self.height - good), 0, [], []
        blank = [255] * size
        for r in rows:
            if r[0] is not None:
                out.append(r[0])
                sure.append(r[1])
                continue
            before = round(spare * done / gone)
            done += r[1]
            for _ in range(round(spare * done / gone) - before):
                out.append(blank)
                sure.append([0] * size)
        while len(out) < self.height:
            out.append(blank)
            sure.append([0] * size)
        self.pixels(np.array(out[:self.height], np.uint8),
                    np.array(sure[:self.height], float))

    def is_pcx(self):
        """Is this really a version 0 picture? Its pixels have to add up to its
        size, and it must not have the blocks of version 1.

        Only undamaged stretches are counted. After a byte below 0xC0, a new
        run or pixel begins in any case, so counting can start there."""
        if not self.height:
            return False
        # In version 1, 0x80 and a length introduce pixels as they are. In
        # photos, the next such block often follows right behind them.
        body = np.frombuffer(bytes(self.body), np.uint8).astype(int)
        good = self.sure == 1
        at = np.flatnonzero((body[:-1] == 0x80) & good[:-1] & good[1:])
        after = at + 2 + body[at + 1]
        after = after[after < len(body)]
        after = after[good[after]]
        if len(after) and (body[after] == 0x80).mean() \
                > 3 * (body[good] == 0x80).mean():
            return False
        pixels = used = 0
        i, synced, end = 0, True, len(self.body)
        while i < end:
            run = self.body[i] >= 0xC0
            if self.sure[i:i + 1 + run].min() < 1:
                i, synced = i + 1, False
            elif not synced:
                i, synced = i + 1, not run
            else:
                pixels += self.body[i] & 63 if run else 1
                used += 1 + run
                i += 1 + run
        size = self.width if self.planes == 255 \
            else (self.width + 7) // 8 * self.planes
        return 0.7 < pixels / max(1, used) * end / (size * self.height) < 1.4

    def unpack_pcx(self):
        size = (self.width + 7) // 8 * self.planes \
            if self.planes != 255 else self.row_size(self.width)
        self.height = self.height or 1
        out, sure, i = bytearray(), [], 0
        while i < len(self.body) and len(out) < size * self.height:
            v, n, s = self.body[i], 1, self.sure[i]
            if v >= 0xC0 and i + 1 < len(self.body):
                n, i = v & 63, i + 1
                v, s = self.body[i], min(s, self.sure[i])
            out += bytes([v]) * n
            sure += [s] * n
            i += 1
        want = size * self.height
        out = bytes(out[:want]).ljust(want, b"\0")
        sure = (sure + [0] * want)[:want]
        self.pixels(255 - np.frombuffer(out, np.uint8).reshape(-1, size),
                    np.array(sure, float).reshape(-1, size))

    def pixels(self, rows, sure):
        """Packed rows -> one value per pixel; holes take over the pixel
        above."""
        rows = 255 - rows
        if self.planes != 255:
            each = (self.width + 7) // 8
            bits = np.unpackbits(rows, axis=1).reshape(
                len(rows), self.planes, each * 8)
            rows = sum(bits[:, p].astype(np.uint8) << p
                       for p in range(self.planes))
            sure = np.repeat(sure.reshape(len(sure), self.planes, each)
                             .min(axis=1), 8, axis=1)
        self.image = rows[:, :self.width].copy()
        self.trust = sure[:, :self.width]
        for y in range(1, self.height):
            hole = self.trust[y] == 0
            self.image[y][hole] = self.image[y - 1][hole]
        if self.planes == 255 and self.certain.min() < 1:
            self.guess_colours()

    def guess_colours(self):
        """In a photo, a pixel looks like its neighbours. So they tell what is
        missing in the colour table, and which estimated value is wrong."""
        image, table = self.image, np.array(self.palette, float)
        pairs = [(image[:, 1:], image[:, :-1]), (image[1:], image[:-1])]
        a = np.concatenate([p[i].ravel() for p in pairs for i in (0, 1)])
        b = np.concatenate([p[i].ravel() for p in pairs for i in (1, 0)])
        if (a != b).mean() < PHOTO:
            return
        a, b = a[a != b], b[a != b]
        # Neighbours of the same colour, as in a plain area, say nothing.
        useful = np.bincount(a, minlength=256) > \
            np.bincount(image.ravel(), minlength=256)
        for part in range(3):
            sure = self.certain[:, part]
            good = sure[b] > 0.95
            count = np.bincount(a[good], minlength=256)
            total = np.bincount(a[good], table[b[good], part], minlength=256)
            guess = total / np.maximum(count, 1)
            use = useful & (count > 0) & (
                (sure == 0) | (sure <= 0.95)
                & (abs(table[:, part] - guess) > 64))
            table[use, part] = guess[use]
        self.palette = [tuple(int(round(v)) for v in c) for c in table]


def write_png(path, image, palette):
    def chunk(name, data):
        return (struct.pack(">I", len(data)) + name + data
                + struct.pack(">I", zlib.crc32(name + data)))
    h, w = image.shape
    raw = np.zeros((h, w + 1), np.uint8)
    raw[:, 1:] = image
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n"
                + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 3, 0, 0, 0))
                + chunk(b"PLTE", bytes(v for c in palette for v in c))
                + chunk(b"IDAT", zlib.compress(raw.tobytes(), 9))
                + chunk(b"IEND", b""))


# ------------------------------------------------------------------- pages
#
# 'VR' or 'VT', u16 offset of the object tree, header up to 16, strings and
# text descriptions, then the objects as in a GEM resource file, 24 bytes each:
#   s16 next, first child, last child; u16 type, flags, state (big endian);
#   4 bytes depending on the type; s16 x, y, width, height (little endian)

PICTURE_OBJECTS = 0x21, 0x27, 0x2A
LABELLED = 0x16, 0x1A, 0x25, 0x2C
OBJECTS = (0x14, 0x16, 0x1A, 0x23, 0x25, 0x26, 0x2C) + PICTURE_OBJECTS


class Page:
    def __init__(self, record):
        self.data, self.sure = record.data, record.sure
        self.fixed = record.fixed
        at = int.from_bytes(self.data[2:4], "little")
        if self.sure[2:4].min(initial=1) < 1 or not self.plausible(at):
            at = max(range(16, max(17, len(self.data) - 23)),
                     key=lambda p: (self.plausible(p), p == at))
        self.objects = []
        for p in range(at, len(self.data) - 23, 24):
            follow, child, _, kind = struct.unpack_from(">hhhH", self.data, p)
            x, y, w, h = struct.unpack_from("<hhhh", self.data, p + 16)
            self.objects.append(dict(
                next=follow, child=child, kind=kind & 255, colour=kind >> 8,
                flags=self.data[p + 9], x=x, y=y, w=w, h=h,
                sure=self.sure[p:p + 24].min(), spec=p + 12,
                number=int.from_bytes(self.data[p + 12:p + 14], "little"),
                good=self.good(p)))

    def good(self, p):
        """Does an object at p make sense?"""
        x, y, w, h = struct.unpack_from("<hhhh", self.data, p + 16)
        return self.data[p + 7] in OBJECTS and 0 <= x < SCREEN[0] \
            and 0 <= y < SCREEN[1] and 0 < w <= SCREEN[0] \
            and 0 < h <= SCREEN[1] and self.sure[p + 7] > 0

    def plausible(self, p):
        """How many objects from p on make sense, the first being the frame."""
        if p < 16 or p + 24 > len(self.data) or self.data[p + 7] != 0x14:
            return 0
        return sum(self.good(q) for q in range(p, len(self.data) - 23, 24))

    def word(self, p):
        return int.from_bytes(self.data[p:p + 2], "big")

    def string(self, p):
        """Position and end of a text (zero-terminated)."""
        end = self.data.find(b"\0", p)
        return p, end if 0 < end < p + 300 else min(len(self.data), p + 80)

    def label(self, o):
        """Text of a button or boxed text: (start, end), style position."""
        p = self.word(o["spec"] + 2) - 36
        if not 4 <= p < len(self.data) or self.sure[o["spec"] + 2:
                                                     o["spec"] + 4].min() == 0:
            return None, None
        if o["kind"] != 0x16:
            return self.string(p), None
        if p + 28 > len(self.data) or self.sure[p + 2:p + 4].min() == 0:
            return None, None
        at = self.word(p + 2) - 36
        return (self.string(at) if 4 <= at < len(self.data) else None), p

    def placed(self):
        """Objects with their position on the screen, in drawing order."""
        out, seen = [], set()

        def walk(i, left, top):
            while 0 <= i < len(self.objects) and i not in seen:
                seen.add(i)
                o = self.objects[i]
                x, y = left + o["x"], top + o["y"]
                if o["good"]:
                    out.append((o, x, y))
                if i and o["child"] > 0 and o["good"]:
                    walk(o["child"], x, y)
                if not i:
                    break
                i = o["next"]

        walk(0, 0, 0)
        walk(1, 7, 7)
        for i, o in enumerate(self.objects):    # cut off by a damaged link
            if i not in seen and o["good"]:
                walk(i, 7, 7)
        return out


def picture_sizes(records):
    """{picture number: [(width, height)]} as the pages display them or as
    another version of the picture says."""
    sizes = {}
    for r in records:
        if r.kind == "picture" and len(r.data) > 10 \
                and r.sure[6:10].min() > 0.8:
            sizes.setdefault(r.number, []).append(
                struct.unpack_from("<HH", r.data, 6))
        if r.kind == "page":
            for o in Page(r).objects:
                if o["kind"] in PICTURE_OBJECTS and o["good"] \
                        and o["sure"] > 0.6:
                    sizes.setdefault(o["number"], []).append((o["w"], o["h"]))
    return sizes


# ------------------------------------------------------------------- music

def byte_costs(data, sure):
    """byte_cost() for all 256 values of every byte. A received byte can be
    wrong as well."""
    seen = np.frombuffer(bytes(data), np.uint8)[:, None]
    flips = np.unpackbits((seen ^ np.arange(256, dtype=np.uint8))[..., None],
                          axis=2).sum(2)
    s = np.clip(sure, 0.01, 0.9995)[:, None]
    cost = np.where(flips == 0, -np.log(s), np.where(
        flips == 1, -np.log((1 - s) * 0.8 / 8), -np.log((1 - s) * 0.2 / 247)))
    cost[np.asarray(sure) == 0] = 0
    return cost


def repair_music(record):
    """(the CMF file, number of changed bytes) so that a player can read it.

    A tune is a list of events: ticks to wait (one or two bytes), then a
    status byte, which may be left out if it is the same as before, and one or
    two data bytes below 0x80. Nothing marks the start of an event. After a
    single wrong byte, a player takes notes for waiting times and falls silent
    for minutes. This looks for the most likely bytes that form events all the
    way to the end."""
    data, sure = record.data, np.asarray(record.sure)
    if len(data) < 60 or sure.min() == 1:
        return data, 0
    start = int.from_bytes(data[8:10], "little")
    if not 40 <= start < len(data) - 8 or sure[8:10].min() == 0:
        return data, 0
    body = np.frombuffer(data[start:], np.uint8)
    cost = byte_costs(body, sure[start:])
    n = len(body)

    # the status bytes that this tune uses; 0x80 to 0x8F may also be the
    # first byte of a longer waiting time
    count = np.bincount(body[sure[start:] == 1], minlength=256)
    notes = count[0x90:0xA0].sum()
    usual = [v for v in range(0x80, 0xF0) if count[v] > max(2, n / 4000)
             and (v >= 0x90 or count[v] > notes / 4)]
    if not usual:
        return data, 0
    size = len(usual)
    pair = np.array([v >> 4 not in (0xC, 0xD) for v in usual] + [True])
    status = cost[:, usual] + np.log(count[usual].max() / count[usual]) / 2
    low = cost[:, :128]
    tick = low + 0.02 * np.arange(128)          # mostly short waiting times
    more = cost[:, 0x81:0x84] + [2.5, 7, 9]
    ending = [cost[:, v] for v in (0xFF, 0x2F, 0x00)]

    # State = what the next byte is (rows), and the last status (columns; the
    # last column: none yet). WAIT: waiting time, LONG: its second byte,
    # EVENT: status or first data byte, FIRST, SECOND: data bytes.
    WAIT, LONG, EVENT, FIRST, SECOND = range(5)
    best = np.full((5, size + 1), np.inf)
    best[WAIT, size] = 0
    before = np.zeros((n, 5, size + 1), np.int8)    # the state before
    origin = np.zeros(n, np.int16)                  # the status before
    final = np.full(4, np.inf)                      # FF, 2F, 00 read, over
    over = n                                        # where the tune ends
    results = []
    for i in range(n):
        new = np.full((5, size + 1), np.inf)
        least = low[i].min()
        a, b = best[WAIT] + tick[i].min(), best[LONG] + least
        new[EVENT], before[i, EVENT] = np.minimum(a, b), np.where(
            a <= b, WAIT, LONG)
        new[LONG], before[i, LONG] = best[WAIT] + more[i].min(), WAIT
        origin[i] = best[EVENT].argmin()
        new[FIRST, :size] = best[EVENT, origin[i]] + status[i]
        before[i, FIRST] = EVENT
        again = best[EVENT] + 0.5
        again[size] = np.inf                    # no status to repeat
        a = np.minimum(best[FIRST], again) + least
        come = np.where(best[FIRST] <= again, FIRST, EVENT)
        new[SECOND], before[i, SECOND] = np.where(pair, a, np.inf), come
        b = best[SECOND] + least
        new[WAIT] = np.where(pair, b, a)
        before[i, WAIT] = np.where(pair, SECOND, come)
        # the end: FF 2F 00
        ends = np.array([best[EVENT].min(), final[0], final[1]]) \
            + [e[i] for e in ending]
        final[:3] = ends
        results.append((ends[2] + 3 * (n - 1 - i), i))
        best = new
    total, over = min(results)
    fixed = bytearray(data)
    if total < best[WAIT].min() + 10:
        fixed[start + over - 2:start + over + 1] = b"\xff\x2f\x00"
        i, state, column = over - 3, EVENT, int(origin[over - 2])
    else:
        i, state, column = n - 1, WAIT, int(best[WAIT].argmin())
    while i >= 0:
        came = int(before[i, state, column])
        if state == EVENT:
            v = tick[i].argmin() if came == WAIT else low[i].argmin()
        elif state == LONG:
            v = 0x81 + more[i].argmin()
        elif state == FIRST:
            v = usual[column]
            column = int(origin[i])
        else:
            v = low[i].argmin()
        fixed[start + i] = v
        i, state = i - 1, came
    changed = sum(a != b for a, b in zip(fixed, data))
    return bytes(fixed), changed


# ----------------------------------------------------------- texts and sound

def decode_text(record, start=0, end=None):
    """[(character, certainty, character read before the correction or None)];
    a middle dot stands for a missing character."""
    def shown(c, s):
        return "\n" if c == "\r" else c if s and (c >= " " or c == "\n") \
            else MISSING

    out = []
    for was, c, s in zip(record.data[start:end].decode("cp437"),
                         record.fixed[start:end].decode("cp437"),
                         record.sure[start:end]):
        if c != was:
            out.append((shown(c, 1), s, shown(was, s)))
        elif s == 0:
            out.append((MISSING, 0, None))
        elif c == "\n" and out and out[-1][0] == "\n":
            continue
        elif c >= " " or c in "\r\n" or s < 1:
            out.append((shown(c, s), s if c >= " " or c in "\r\n" else 0,
                        None))
    while out and out[-1][0] in "\n ":
        out.pop()
    return out


def text_range(record):
    start, end = 2 if record.kind == "document" else 0, len(record.data)
    while end > start and record.data[end - 1] == 0:
        end -= 1
    return start, end


def record_text(record):
    return decode_text(record, *text_range(record))


def write_text(path, record):
    text = "".join(c for c, _, _ in record_text(record))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")


def split_words(chars):
    """Cut a text at its blanks: [(blank?, characters)]. A blank that is a
    correction itself stays within the word."""
    out = []
    for c in chars:
        blank = c[0] in " \n" and c[2] is None
        if not out or out[-1][0] != blank:
            out.append((blank, []))
        out[-1][1].append(c)
    return out


def before_after(word):
    """A word as it was read and as it is now, None if nothing changed."""
    if any(was is not None for _, _, was in word):
        return ("".join(was or c for c, _, was in word),
                "".join(c for c, _, _ in word))
    return None


def correct_texts(records, words):
    """Correct the estimated letters of all texts and page labels.
    words: spelling of the word list, see spelling.Speller"""
    places = []
    for r in records:
        if r.kind in ("text", "document"):
            places.append((r, *text_range(r)))
        elif r.kind == "page":
            page = Page(r)
            labels = {page.label(o)[0] for o in page.objects
                      if o["good"] and o["kind"] in LABELLED}
            places += [(r, *where) for where in labels if where]
    texts = [(r, a, r.data[a:b], r.sure[a:b].tolist()) for r, a, b in places
             if b > a]
    if all(min(sure) == 1 for _, _, _, sure in texts):
        return
    print("correcting the texts", flush=True)
    speller = spelling.Speller([w for _, _, data, sure in texts
                                for w in spelling.whole_words(data, sure)],
                               words)
    for r, a, data, sure in texts:
        new = speller.correct(data, sure)
        r.fixed = r.fixed[:a] + new + r.fixed[a + len(data):]


def list_corrections(records):
    """Lines for corrections.txt"""
    out = []

    def add(place, chars, count=True):
        line = 1
        for _, word in split_words(chars):
            changed = before_after(word)
            if changed:
                old, new = (w.replace("\n", " / ") for w in changed)
                out.append(place + f", line {line}" * count
                           + f": {old} -> {new}")
            line += sum(c == "\n" for c, _, _ in word)

    for r in records:
        if r.kind in ("text", "document") and r.file:
            add(r.file, record_text(r))
        elif r.kind == "page" and not r.deleted:
            page = Page(r)
            for where in sorted({page.label(o)[0] or (0, 0) for o in
                                 page.objects
                                 if o["good"] and o["kind"] in LABELLED}):
                add(f"page {r.number}", decode_text(r, *where), False)
    return out


def write_sound(path, record):
    """Creative Voice File -> WAV."""
    data, sure = record.data, record.sure
    rate, bits, channels, parts = 11025, 8, 1, []
    p = 26
    while p + 4 <= len(data):
        kind, size = data[p], int.from_bytes(data[p + 1:p + 4], "little")
        head = {1: 2, 2: 0, 9: 12}.get(kind)
        if head is None or size <= head:
            break
        info = data[p + 4:p + 16]
        if kind == 1:
            rate = round(1e6 / (256 - info[0]))
        elif kind == 9:
            rate, bits, channels = struct.unpack_from("<IBB", info)
        parts.append(slice(p + 4 + head, min(len(data), p + 4 + size)))
        p += 4 + size
    if not parts or not 4000 <= rate <= 48000 or bits not in (8, 16) \
            or channels not in (1, 2):
        rate, bits, channels, parts = 11025, 8, 1, [slice(42, len(data))]
    pcm = np.concatenate([np.frombuffer(data[c], np.uint8) for c in parts])
    trust = np.concatenate([sure[c] for c in parts])
    if bits == 8 and channels == 1 and 0 < (trust > 0).sum() < len(pcm):
        x = np.arange(len(pcm))
        pcm = np.interp(x, x[trust > 0], pcm[trust > 0]).astype(np.uint8)
    with wave.open(path, "wb") as f:
        f.setparams((channels, bits // 8, rate, 0, "NONE", ""))
        f.writeframes(pcm.tobytes()[:len(pcm) // 4 * 4])


# ---------------------------------------------------------------- web page

STYLE = """
body { font: 15px/1.5 system-ui, sans-serif; margin: 2rem auto;
  max-width: 980px; padding: 0 1rem; color: #222; background: #e8e8e4 }
h2 { margin: 3rem 0 .5rem; font-size: 1.1rem }
.page { position: relative; width: 640px; height: 440px; zoom: 1.5;
  background: #ddd; overflow: hidden; border: 1px solid #555 }
.page > * { position: absolute; box-sizing: border-box; overflow: hidden }
.page a { background: #fff; color: #000; border: 1px solid #000;
  box-shadow: inset -2px -2px #aaa; text-align: center;
  text-decoration: none; font: 13px/1.6 monospace }
.page a { z-index: 1 }
.page pre, .file pre { margin: 0; overflow: auto; white-space: pre-wrap }
.page pre { font-family: Arial, sans-serif; line-height: 1.2 }
.page pre.mono { font-family: monospace }
.label { display: flex; align-items: center; white-space: pre;
  font-family: Arial, sans-serif; line-height: 1 }
.icon, .none { background: #ccc; color: #555; font: 10px sans-serif;
  text-align: center }
.file { background: #fff; border: 1px solid #999; padding: 1rem;
  margin: 1rem 0; overflow: auto }
.file pre { font: 13px/1.35 monospace }
i { font-style: normal; opacity: .55 }
u { text-decoration: underline dotted #b00 }
img { image-rendering: pixelated }
"""


def to_html(chars):
    """Uncertain characters are shown paler, corrected words underlined."""
    out = []
    for _, word in split_words(chars):
        body, dim = [], False
        for c, s, was in word:
            if (s < 0.9 and was is None) != dim and c != "\n":
                dim = not dim
                body.append("<i>" if dim else "</i>")
            body.append(html.escape(c))
        body = "".join(body) + "</i>" * dim
        changed = before_after(word)
        if changed:
            body = f'<u title="read: {html.escape(changed[0])}">{body}</u>'
        out.append(body)
    return "".join(out)


def css_colour(number, share=7):
    """GEM colour number, mixed with white for the fill patterns 0..7."""
    rgb = EGA[GEM[number & 15]]
    return "#" + "".join(f"{255 - (255 - v) * min(share, 7) // 7:02x}"
                         for v in rgb)


def page_html(record, files):
    """One page. files: {number: (kind, file, record)}"""
    page, out, shown = Page(record), [], set()
    for o, x, y in page.placed():
        kind, number, w, h = o["kind"], o["number"], o["w"], o["h"]
        box = f"left:{x}px;top:{y}px;width:{w}px;height:{h}px"
        have, path, other = files.get(number, ("", "", None))

        def framed(word, width):
            style = (f";background:{css_colour(word, word >> 4 & 7)}"
                     f";color:{css_colour(word >> 8)}")
            if width:
                width = min(4, width if width < 128 else 256 - width)
                style += f";border:{width}px solid {css_colour(word >> 12)}"
            return style

        if kind == 0x14:
            style = framed(page.word(o["spec"] + 2), page.data[o["spec"] + 1])
            out.append(f'<div style="{box}{style}"></div>')
        elif kind == 0x16:
            where, p = page.label(o)
            if where is None:
                out.append(f'<div class="none" style="{box}">?</div>')
                continue
            chars = decode_text(page, *where)
            size = max(8, min(h * .8, 1.9 * w / max(1, len(chars))))
            align = {1: "flex-end", 2: "center"}.get(page.word(p + 16),
                                                     "flex-start")
            style = framed(page.word(p + 18), page.data[p + 23])
            out.append(f'<div class="label" style="{box}{style};font-size:'
                       f'{size:.0f}px;justify-content:{align}">'
                       f"<span>{to_html(chars)}</span></div>")
        elif kind in (0x1A, 0x25, 0x2C):
            where, _ = page.label(o)
            text = to_html(decode_text(page, *where)) \
                if where else "?"
            if kind == 0x1A:
                path = f"#page-{number}"
            elif other is not None:
                shown.add(number)
            link = f' href="{html.escape(path)}"' if path else ""
            out.append(f'<a{link} style="{box}">{text}</a>')
        elif kind in PICTURE_OBJECTS and have == "picture":
            shown.add(number)
            out.append(f'<img src="{html.escape(path)}" alt="" '
                       f'style="left:{x}px;top:{y}px">')
        elif kind == 0x26 and have in ("text", "document"):
            shown.add(number)
            chars = record_text(other)
            lines = "".join(c for c, _, _ in chars).split("\n")
            # nearly the longest: damaged texts have lines run together
            longest = sorted(map(len, lines))[len(lines) * 9 // 10]
            p = page.word(o["spec"] + 2) - 36
            mono = 4 <= p < len(page.data) - 20 and page.word(p + 12) < 128
            size = min(15, h / len(lines) / 1.2,
                       w / max(1, longest) / (.6 if mono else .5))
            out.append(f'<pre{" class=mono" * mono} style="{box};font-size:'
                       f'{max(8, size):.1f}px">{to_html(chars)}</pre>')
        elif kind == 0x23:
            out.append(f'<div class="icon" style="{box}" title="symbol of '
                       f'the original program"></div>')
        else:
            out.append(f'<div class="none" style="{box}">'
                       + (f"no. {number} is missing" if number else "?")
                       + "</div>")
    return "\n".join(out), shown


LEGEND = """<p>Parts of this magazine were not received well. <i>Pale
letters</i> are uncertain, a middle dot stands for a missing letter. Words with
a <u title="read: dottdd">dotted</u> line were corrected with a word list:
place the mouse on them to see what was read. <a href="corrections.txt">List of
all corrections</a></p>
"""


def write_index(path, title, records, files, corrected):
    parts, shown = [], set()
    pages = {r.number: r for r in reversed(records)
             if r.kind == "page" and not r.deleted}
    for number in sorted(pages):
        body, used = page_html(pages[number], files)
        shown |= used
        parts.append(f'<h2 id="page-{number}">Page {number}</h2>\n'
                     f'<div class="page">\n{body}\n</div>')
    rest = [f for r in records for f in [r.file]
            if f and (files.get(r.number, ("", ""))[1] != f
                      or r.number not in shown)]
    if rest:
        parts.append("<h2>Not shown on a page</h2>")
    for r in records:
        if r.file not in rest:
            continue
        name = html.escape(r.file)
        if r.kind == "picture":
            view = f'<img src="{name}" alt="">'
        elif r.kind == "sound":
            view = f'<audio controls src="{name}"></audio>'
        elif r.kind in ("text", "document"):
            view = f"<pre>{to_html(record_text(r))}</pre>"
        else:
            view = ""
        parts.append(f'<div class="file"><a href="{name}">{name}</a>'
                     f"<br>{view}</div>")
    title = html.escape(title)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f'<!DOCTYPE html>\n<html lang="de">\n<meta charset="utf-8">\n'
                f"<title>{title}</title>\n<style>{STYLE}</style>\n"
                f"<h1>{title}</h1>\n" + LEGEND * corrected + "\n".join(parts) + "\n</html>\n")


# -------------------------------------------------------------------- main

FOLDERS = {"picture": ("pictures", ".png"), "text": ("texts", ".txt"),
           "document": ("documents", ".txt"), "sound": ("sounds", ".wav"),
           "program": ("programs", ".bin"),
           "music": ("sounds", ".cmf"), "page": ("", ""), "list": ("", ""),
           "unknown": ("unknown", ".bin")}


def find_index(path, data):
    """The .IDX belonging to a database: the file next to it whose offsets
    lead to records."""
    best, folder = (0, None), os.path.dirname(os.path.abspath(path))
    for name in sorted(os.listdir(folder)):
        other = os.path.join(folder, name)
        if not os.path.isfile(other) or os.path.getsize(other) > 200000:
            continue
        with open(other, "rb") as f:
            if f.read(3) != b"GS\x01":
                continue
        entries = read_index(other, data)
        hits = sum(data[o + 4:o + 10] == struct.pack("<HHH", 0, n, 0)
                   for o, n in entries.items())
        if hits > len(entries) / 2:
            best = max(best, (hits, other))
    return best[1]


def unpack_picture(job):
    try:
        return Picture(*job)
    except ValueError as e:
        return str(e)


def combine(picture, older):
    """Fill the holes of a picture from a replaced version of it."""
    if picture.image.shape != older.image.shape:
        return
    both = (picture.trust == 1) & (older.trust == 1)
    if both.sum() < 500 or \
            (picture.image == older.image)[both].mean() < 0.9:
        return
    better = older.trust > picture.trust
    picture.image[better] = older.image[better]
    picture.trust[better] = older.trust[better]


def extract(path, outdir, index_path=None, jobs=None, words="old"):
    """words: spelling of the word list that corrects the texts, see
    spelling.Speller; None leaves them as they are"""
    src = Source(path)
    index_path = index_path or find_index(path, src.data)
    index = read_index(index_path, src.data) if index_path else {}
    records = find_records(src, index)
    print(f"{os.path.basename(path)}: {len(records)} records"
          + (f", index {os.path.basename(index_path)}" if index_path else ""))
    at, holes = 0, []
    for r in records:
        if r.offset > at:
            holes.append(r.offset - at)
        at = (r.offset + 12 + len(r.data) + 15) // 16 * 16
    if holes:
        print(f"  {sum(holes)} bytes in {len(holes)} places belong to records "
              "whose header is unreadable; they are left out")

    for folder, _ in FOLDERS.values():
        if folder and any(FOLDERS[r.kind][0] == folder for r in records):
            os.makedirs(os.path.join(outdir, folder), exist_ok=True)
    os.makedirs(outdir, exist_ok=True)

    used, files = set(), {}
    for r in records:
        folder, ending = FOLDERS[r.kind]
        r.file = ""
        if not folder or not (r.sure > 0).any():
            continue
        base = f"{folder}/{r.number:03d}" + "_old" * r.deleted
        name, k = base, 1
        while name in used:
            k += 1
            name = f"{base}_{k}"
        used.add(name)
        r.file = name + ending
        if not r.deleted and r.kind != "unknown" and r.number:
            files.setdefault(r.number, (r.kind, r.file, r))

    pictures = [r for r in records if r.kind == "picture"]
    sizes = picture_sizes(records)
    known = {id(r): struct.unpack_from("<HH", r.data, 6) for r in pictures
             if len(r.data) > 10 and r.sure[6:10].min() > 0.8}
    work = [(r, sizes.get(r.number, ()),
             [size for k, size in known.items() if k != id(r)])
            for r in pictures]
    order = sorted(range(len(work)), key=lambda i: -len(work[i][0].data))
    damaged = any(r.sure.min(initial=1) < 1 for r in pictures)
    jobs = jobs or min(8, max(1, (os.cpu_count() or 2) // 2))
    if damaged and sum(len(r.data) for r in pictures) > 100000:
        print(f"unpacking {len(pictures)} damaged pictures, "
              "this takes a few minutes", flush=True)
    if damaged and jobs > 1 and len(work) > 1:
        with multiprocessing.Pool(min(jobs, len(work))) as pool:
            done = pool.map(unpack_picture, [work[i] for i in order], 1)
    else:
        done = [unpack_picture(work[i]) for i in order]
    result = {id(work[i][0]): p for i, p in zip(order, done)}
    for r in pictures:
        picture = result[id(r)]
        if isinstance(picture, str):
            print(f"  picture {r.number} at {r.offset}: {picture}")
            r.file = ""
            files = {n: f for n, f in files.items() if f[2] is not r}
            continue
        for old in pictures:
            if old.deleted and not r.deleted and old.number == r.number \
                    and not isinstance(result[id(old)], str):
                combine(picture, result[id(old)])
        write_png(os.path.join(outdir, r.file), picture.image,
                  picture.palette)
        print(f"  {r.file}: {picture.width} x {picture.height}, "
              f"{100 * (picture.trust > 0).mean():.0f}% of the pixels read")

    if words:
        correct_texts(records, words)
    corrections = list_corrections(records)
    target = os.path.join(outdir, "corrections.txt")
    if corrections:
        with open(target, "w", encoding="utf-8", newline="\n") as f:
            f.write("Words with uncertain letters that were corrected with a "
                    "word list: as read -> as corrected\n\n"
                    + "\n".join(corrections) + "\n")
        print(f"  {len(corrections)} words corrected, see corrections.txt")
    elif os.path.exists(target):        # left by an earlier run
        os.remove(target)

    for r in records:
        if not r.file or r.kind == "picture":
            continue
        target = os.path.join(outdir, r.file)
        if r.kind in ("text", "document"):
            write_text(target, r)
        elif r.kind == "sound":
            write_sound(target, r)
        elif r.kind == "music":
            tune, changed = repair_music(r)
            with open(target, "wb") as f:
                f.write(tune)
            if changed:
                print(f"  {r.file}: {changed} damaged bytes changed so that "
                      "it can be played")
        else:
            with open(target, "wb") as f:
                f.write(r.data)
    title = os.path.splitext(os.path.basename(path))[0]
    write_index(os.path.join(outdir, "index.html"), title, records, files,
                bool(corrections))

    names = collections.Counter(r.kind for r in records if not r.deleted)
    print(", ".join(f"{n} {k}{'s' * (n > 1 and k not in ('music', 'unknown'))}"
                    for k, n in names.most_common() if k != "list"))
    print(f"open {os.path.join(outdir, 'index.html')} in a browser")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Unpack a VideoDat database (.VDB): pages, texts, "
                    "pictures and sounds.")
    ap.add_argument("--version", action="version",
                    version="videodat-extract " + VERSION)
    ap.add_argument("input", help="the .VDB file")
    ap.add_argument("-o", "--outdir",
                    help="output folder (default: name of the .VDB without "
                         "its ending, next to it)")
    ap.add_argument("--idx", metavar="FILE",
                    help="the .IDX of the database (default: looked up next "
                         "to it)")
    ap.add_argument("--jobs", type=int,
                    help="pictures to unpack at the same time")
    ap.add_argument("--spelling", choices=("old", "new"), default="old",
                    help="German spelling of the texts, for the correction "
                         "of estimated letters: old (before the reform of "
                         "1996, the default) or new")
    ap.add_argument("--no-correct", action="store_true",
                    help="leave the estimated letters of the texts as they "
                         "are")
    args = ap.parse_args(argv)
    if not os.path.isfile(args.input):
        ap.error(f"no such file: {args.input}")
    outdir = args.outdir or os.path.splitext(args.input)[0]
    if os.path.isfile(outdir):
        ap.error(f"{outdir} is a file, pass another folder with -o")
    extract(args.input, outdir, args.idx, args.jobs,
            None if args.no_correct else args.spelling)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
