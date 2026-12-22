# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Peter Schmidl
"""
GIF pictures of which bytes are missing (used by repair_pictures.py).

GIF data is a row of codes, each of which stands for a string of pixels. Every
code also adds a string to the table: that of the code before and one pixel
more. A normal decoder stops making sense at the first missing byte. Three
things help to go on behind it:

  - The width of a code depends only on how many codes came before, so the
    codes behind a gap can still be told apart. What is lost is how many pixels
    the codes in the gap stood for, and the strings they added.
  - Rows of a picture resemble the rows next to them. So the codes behind a gap
    show themselves where they belong.
  - A string added in a gap is used again later, often several times. Each use
    tells something about it.

So the decoder follows many readings of the data at the same time. They differ
in the length of the gaps and in the strings added there. A model of the picture
that is learned on the way tells which one is likely.
"""

import bisect
import collections
import heapq
import math
import random
import time

import numpy as np

MAX_TABLE = 4096                # codes have at most 12 bits
FRAME = 40                      # bytes of a broadcast frame, lost together


# -------------------------------------------------------------- file format

def sub_blocks(data, i):
    """The image data from the sub-blocks at i on, and where it ends. A missing
    length is taken to be the usual one, which is 255 or 254, depending on the
    program."""
    best = None
    for usual in (255, 254):
        out, j, right = [], i, 0
        while j < len(data) and data[j] != 0:
            n, rest = data[j], len(data) - j - 1
            follows = data[j + 1 + n] if n is not None \
                and j + 1 + n < len(data) else None
            right += n == usual or n is not None and follows == 0
            if n is None or (n != usual and follows not in (None, 0, usual)
                             and rest > usual):
                n = usual if rest > usual + 2 else max(0, rest - 2)
            out += data[j + 1:j + 1 + n]
            j += 1 + n
        right += j < len(data) and data[j] == 0
        if best is None or right > best[0]:
            best = right, out, j + 1
    return best[1:]


def split_codes(data, code_size):
    """[(code or None, mask of the known bits, these bits, first bit)]"""
    known = int.from_bytes(bytes(0 if v is None else 255 for v in data),
                           "little")
    value = int.from_bytes(bytes(v or 0 for v in data), "little")
    clear, bits = 1 << code_size, 8 * len(data)
    width, table, pos, out, first = code_size + 1, clear + 2, 0, [], True
    while pos + width <= bits:
        full = (1 << width) - 1
        mask, v = known >> pos & full, value >> pos & full
        if not pos:                     # always there, also if it was lost
            mask, v = full, clear
        out.append((v if mask == full else None, mask, v & mask, pos))
        pos += width
        if mask == full and v == clear:
            width, table, first = code_size + 1, clear + 2, True
            continue
        if mask == full and v == clear + 1:
            break
        if first:
            first = False
        elif table < MAX_TABLE:
            table += 1
        if table == 1 << width and width < 12:
            width += 1
    return out


def impossible(data, code_size):
    """The bytes of data that hold a code beyond the end of the table."""
    clear, table, first, out = 1 << code_size, (1 << code_size) + 2, True, []
    for v, _, _, pos in split_codes(data, code_size):
        if v == clear:
            table, first = clear + 2, True
            continue
        if first:
            limit, first = clear, False
        else:
            limit = table + 1           # the string added right now
            table = min(MAX_TABLE, table + 1)
        if v is not None and v >= limit:
            out.append(pos // 8)
    return out


def drop_misplaced(data, code_size):
    """Take out broadcast frames that lie in the wrong place: they give codes
    that cannot be. Returns the data and the number of bytes taken out."""
    data, gone = list(data), 0
    wrong = impossible(data, code_size)
    for _ in range(12):
        if not wrong:
            break
        best = None
        for a in range(max(0, wrong[0] - FRAME + 1), wrong[0] + 2):
            trial = data[:a] + [None] * FRAME + data[a + FRAME:]
            left = impossible(trial[:len(data)], code_size)
            if best is None or len(left) < len(best[0]):
                best = left, trial[:len(data)]
        gone += sum(a is not None and b is None
                    for a, b in zip(data, best[1]))
        if len(best[0]) >= len(wrong):
            data = [None if i in wrong else v for i, v in enumerate(data)]
            gone += len(set(wrong))
            break
        wrong, data = best
    return data, gone


def find_flags(data):
    """The lost byte that tells the length of the palette, from the place of
    the image behind it."""
    for bits in range(7, -1, -1):
        i = 13 + 3 * (2 << bits)
        if data[i:i + 5] == [0x2C, 0, 0, 0, 0] or \
                data[i:i + 3] == [0x21, 0xF9, 4]:
            return 0x80 | bits
    return None


class Header:
    """What stands before the image data.

    data: with gaps filled by complete_header(), original: without."""

    def __init__(self, data, size=None, original=None):
        self.error = None
        original = original or data
        flags = data[10] if len(data) > 13 else None
        if flags is None:
            flags = find_flags(data)
        if flags is None:
            self.error = "the start of the file is lost"
            return
        self.colors = 2 << (flags & 7)
        i = 13 + (3 * self.colors if flags & 128 else 0)
        raw = data[13:i] if flags & 128 else [None] * 3 * self.colors
        self.control = []               # transparent colour, time to show
        while i < len(data) and data[i] != 0x2C:    # extensions
            if data[i] not in (0x21, None):
                break
            # a control extension is always 8 bytes long, also a damaged one
            if data[i + 1:i + 2] in ([0xF9], [None]):
                if None not in data[i:i + 8]:
                    self.control = data[i:i + 8]
                i += 8
                continue
            i += 2
            while i < len(data) and data[i]:
                i += 1 + data[i]
            i += 1
        if i + 11 >= len(data):
            self.error = "the image is lost"
            return

        def number(k):                  # of the image, or of the whole screen
            for d in (original, data):
                for j in (i + k, k + 1):
                    if None not in d[j:j + 2] and len(d) > j + 1:
                        return d[j] + 256 * d[j + 1]
            return None

        self.width, self.height = size or (number(5), number(7))
        for k, own in ((6, self.width), (8, self.height)):
            if own and None not in original[k:k + 2] and \
                    own > original[k] + 256 * original[k + 1]:
                self.error = "the image is lost"    # larger than the screen
        more = data[i + 9] or 0
        self.interlaced = bool(more & 64)
        if more & 128:                              # a palette of its own
            self.colors = 2 << (more & 7)
            raw = data[i + 10:i + 10 + 3 * self.colors]
            i += 3 * self.colors
            if i + 11 >= len(data):
                self.error = "the image is lost"
                return
        self.palette = [128 if v is None else v for v in raw]
        self.code_size = data[i + 10] or (flags & 7) + 1
        if self.error:
            return
        if not self.width or not self.height:
            self.error = "the size is lost, give it with --size"
        elif not 2 <= self.code_size <= 8:
            self.error = "the image is lost"
        else:
            self.data, end = sub_blocks(data, i + 11)
            # further pictures of an animation
            self.rest = data[end:]
            self.animated = [0x2C, 0, 0, 0, 0] in (
                self.rest[k:k + 5] for k in range(len(self.rest)))


def complete_header(data, others):
    """Fill gaps in the header from other files that begin the same way."""
    flags = data[10] if len(data) > 13 else None
    if flags is None:
        return data
    end = 13 + (3 * (2 << (flags & 7)) if flags & 128 else 0) + 19
    ranked = []
    for other in others:
        pairs = [(a, b) for a, b in zip(data[:end], other[:end])
                 if a is not None and b is not None]
        same = sum(a == b for a, b in pairs)
        if same > 15 and same > 0.95 * len(pairs):
            ranked.append((same, other))
    out = list(data)
    for _, other in sorted(ranked, key=lambda v: -v[0]):
        for i, v in enumerate(other[:min(end, len(out))]):
            if out[i] is None:
                out[i] = v
    return out


def pack(pixels, code_size):
    """The pixels as LZW data, in sub-blocks."""
    clear = 1 << code_size
    table, new, width = {}, clear + 2, code_size + 1
    out, bits, size = bytearray(), clear, width

    def put(code):
        nonlocal bits, size
        bits |= code << size
        size += width
        while size > 7:
            out.append(bits & 255)
            bits >>= 8
            size -= 8

    last, *rest = pixels
    for v in rest:
        if (last, v) in table:
            last = table[last, v]
            continue
        put(last)
        if new < 4096:                  # a full table is used to the end
            table[last, v] = new
            width += new == 1 << width and width < 12
            new += 1
        last = v
    put(last)
    width += new == 1 << width and width < 12
    put(clear + 1)
    out += bytes([bits]) if size else b""
    return b"".join(bytes([len(out[i:i + 255])]) + out[i:i + 255]
                    for i in range(0, len(out), 255)) + b"\0"


def encode(header, pixels, comment=b""):
    """The picture as a GIF file. Further pictures of an animation are kept if
    they are not damaged; returns also whether that is so."""
    h, w = pixels.shape
    n = 1 << header.code_size
    palette = (header.palette + [0] * 3 * n)[:3 * max(n, header.colors)]
    depth = (len(palette) // 3).bit_length() - 1
    size = w.to_bytes(2, "little") + h.to_bytes(2, "little")
    whole = None not in header.rest and header.rest[:1] in ([0x21], [0x2C])
    return (b"GIF89a" + size + bytes([0xF0 | depth - 1, 0, 0])
            + bytes(palette)
            + (b"\x21\xfe" + bytes([len(comment)]) + comment + b"\0"
               if comment else b"")
            + bytes(header.control)
            + b"," + bytes(4) + size + bytes([0, header.code_size])
            + pack(pixels.ravel().tolist(), header.code_size)
            + (bytes(header.rest) if whole else b";")), \
        whole or not header.animated


# ------------------------------------------------------------ picture model

class PixelModel:
    """How likely each colour is for a pixel, given the pixels around it.

    Counts what followed the same neighbours before. Where that was seen too
    rarely, a coarser table decides, and in the end how close the colours are
    to those of the neighbours."""

    REACH = 30.0                # difference of colours that still is similar

    def __init__(self, palette, colors):
        self.n = colors
        p = np.array(palette[:3 * colors], float).reshape(-1, 3)
        self.distance = np.abs(p[:, None] - p[None]).sum(2)
        self.tables = [{} for _ in range(4)]
        self.memo = {}

    @staticmethod
    def keys(x):
        """From fine to coarse. x: pass, left, above, below, above right, above
        left, two to the left, and the same pixel in two similar pictures."""
        k, w, n, b, ne, nw, ww, r1, r2 = x
        if r1 >= 0 or r2 >= 0:
            return (r1, r2, w, n), (k, w, n, b, ne, nw, ww), \
                (k, w, n, b, ne), (w, n)
        return (k, w, n, b, ne, nw, ww), (k, w, n, b, ne), (w, n, b), (w, n)

    WEIGHTS = 6, 3, 2, 2        # of the coarser table, from coarse to fine

    def add(self, x, pixel):
        for table, key in zip(self.tables, self.keys(x)):
            row = table.setdefault(key, {})
            row[pixel] = row.get(pixel, 0) + 1

    def logs(self, x):
        """Log probability of every colour."""
        out = self.memo.get(x)
        if out is None:
            near = [v for v in x[1:4] if v >= 0]
            if near:
                q = np.exp(-self.distance[near].mean(0) / self.REACH)
                q *= 0.5 / q.sum()
                q += 0.05 / self.n
                for v in near:
                    q[v] += 0.45 / len(near)
            else:
                q = np.full(self.n, 1 / self.n)
            for table, key, weight in zip(self.tables[::-1],
                                          self.keys(x)[::-1], self.WEIGHTS):
                row = table.get(key)
                if row:
                    q = weight * q
                    for v, m in row.items():
                        q[v] += m
                    q /= sum(row.values()) + weight
            out = self.memo[x] = np.log(np.maximum(q, 1e-5)).tolist()
        return out


def row_order(height, interlaced):
    """The rows in the order in which they are sent, and the pass of each."""
    if not interlaced:
        return list(range(height)), [1] * height
    rows, passes = [], []
    for k, (first, step) in enumerate(((0, 8), (4, 8), (2, 4), (1, 2))):
        for y in range(first, height, step):
            rows.append(y)
            passes.append(k)
    return rows, passes


# ----------------------------------------------------------------- decoder

class Reading:
    """One way to read the data up to a certain code."""

    __slots__ = ("pos", "image", "strings", "children", "last", "score",
                 "open", "root", "uses", "link", "gap", "way")

    def copy(self):
        new = Reading()
        new.pos, new.score, new.last = self.pos, self.score, self.last
        new.gap, new.way = self.gap, self.way
        new.image, new.strings = bytearray(self.image), list(self.strings)
        new.children, new.open = dict(self.children), dict(self.open)
        new.root, new.uses = dict(self.root), dict(self.uses)
        new.link = dict(self.link)
        return new


# fields of a Reading:
#   strings   the table: code -> pixels
#   children  code -> {pixel: code of the string that is one pixel longer}
#   last      the code before
#   open      codes added in a gap and not used since: {code: True, or False
#             if only the last pixel is unknown}
#   root      code -> code added in a gap with whose string it begins
#   uses      root -> (length, pixels at its start that are certain, places,
#             log probability there)
#   link      code -> root whose first pixel is its last one
#   gap       the code before lay in a gap
#   way       the places of the codes: (way before, code, place, length)


class Decoder:
    SAMPLES = 40                # random fillings of a gap
    FAR = 12                    # rows that a gap may be long
    STARTS = 100                # places tried behind a gap
    PER_PLACE = 2               # readings kept that go on at the same place
    LOOK = 200                  # strings tried for one from a gap
    LOOK_WIDTH = 2              # of each length
    MAX_COST = 14.0             # negative log probability of such a string
    OLD_COST, NEW_COST = 1.0, 2.0   # of the string of the filling, or another
    KEEP_USES = 4               # places at which a string from a gap is checked

    def __init__(self, header, data, width=150, margin=30.0, seconds=60,
                 like=(None, None), seed=1):
        """width: readings followed at the same time; margin: how much less
        likely than the best they may be; like: pictures of the same size that
        resemble this one."""
        self.w, self.h = header.width, header.height
        self.n = 1 << header.code_size
        self.end = self.w * self.h
        self.clear = self.n
        self.codes = split_codes(data, header.code_size)
        self.rows, self.passes = row_order(self.h, header.interlaced)
        self.most, self.margin, self.like = width, margin, like
        self.until = time.monotonic() + seconds
        self.random = random.Random(seed)
        palette = header.palette + [128] * (3 * self.n)
        self.model = PixelModel(palette, self.n)
        self.sums, self.ranks = {}, {}
        # the nearest rows above and below that were sent before each row,
        # as row numbers and as numbers in the order of sending
        self.above, self.below, sent = [], [], []
        for y in self.rows:
            k = bisect.bisect_left(sent, y)
            self.above.append(sent[k - 1] if k else -1)
            self.below.append(sent[k] if k < len(sent) else -1)
            sent.insert(k, y)
        at = {y: i for i, y in enumerate(self.rows)}
        at[-1] = -1
        self.sent_above = np.array([at[y] for y in self.above])
        self.sent_below = np.array([at[y] for y in self.below])

    # -- pixels --------------------------------------------------------------
    def around(self, image, pos, left, left2):
        y, x = divmod(pos, self.w)
        w, up, down = self.w, self.above[y], self.below[y]
        n = nw = ne = b = -1
        if up >= 0:
            i = up * w + x
            n = image[i]
            nw = image[i - 1] if x else -1
            ne = image[i + 1] if x < w - 1 else -1
        if down >= 0:
            b = image[down * w + x]
        i, (r1, r2) = self.rows[y] * w + x, self.like
        return (self.passes[y], left if x else -1, n, b, ne, nw,
                left2 if x > 1 else -1, r1[i] if r1 else -1,
                r2[i] if r2 else -1)

    def before(self, image, pos):
        """The two pixels sent before pos."""
        w, rows = self.w, self.rows
        return tuple(image[rows[(pos - k) // w] * w + (pos - k) % w]
                     if pos >= k else -1 for k in (1, 2))

    def fit(self, r, string, pos=None):
        """Log probability of the pixels at a place, None beyond the end."""
        image, pos = r.image, r.pos if pos is None else pos
        if pos + len(string) > self.end:
            return None
        left, left2 = self.before(image, pos)
        total, logs, around = 0.0, self.model.logs, self.around
        for p in string:
            total += logs(around(image, pos, left, left2))[p]
            left2, left, pos = left, p, pos + 1
        return total

    def write(self, image, pos, string):
        i, w = 0, self.w
        while i < len(string):
            y, x = divmod(pos, w)
            k = min(w - x, len(string) - i)
            a = self.rows[y] * w + x
            image[a:a + k] = string[i:i + k]
            i, pos = i + k, pos + k

    def learn(self, r, since):
        image, w = r.image, self.w
        left, left2 = self.before(image, since)
        for pos in range(since, r.pos):
            p = image[self.rows[pos // w] * w + pos % w]
            self.model.add(self.around(image, pos, left, left2), p)
            left2, left = left, p
        self.model.memo, self.sums, self.ranks = {}, {}, {}

    def teach(self, image, like):
        """Learn from another picture how it follows from those like it."""
        r = Reading()
        r.image, r.pos = image, self.end
        self.like, mine = like, self.like
        self.learn(r, 0)
        self.like = mine

    # -- table ---------------------------------------------------------------
    def begin(self):
        r = Reading()
        r.pos, r.image, r.score, r.way = 0, bytearray(self.end), 0.0, None
        self.reset(r)
        return r

    def reset(self, r):
        r.strings = [bytes([i]) for i in range(self.n)] + [b"", b""]
        r.children, r.last, r.gap = {}, None, False
        r.open, r.root, r.uses, r.link = {}, {}, {}, {}

    def add_child(self, r, code, pixel, new):
        r.children[code] = {**r.children.get(code, {}), pixel: new}

    def string(self, r, code):
        if code < len(r.strings):
            return r.strings[code]
        if code == len(r.strings) and r.last is not None:
            return r.strings[r.last] + r.strings[r.last][:1]
        return b""

    def append(self, r, code, string):
        """Place a received code and add its string to the table."""
        new, last = len(r.strings), r.last
        if last is not None and new < MAX_TABLE:
            self.add_child(r, last, string[0], new)
            if r.gap:
                r.open[new] = True
            elif last in r.root:
                r.root[new] = r.root[last]
            if code in r.root:
                r.link[new] = r.root[code]
            r.strings.append(r.strings[last] + string[:1])
        self.write(r.image, r.pos, string)
        r.pos += len(string)
        r.last, r.gap = code, False

    # -- gaps ----------------------------------------------------------------
    def draw(self, around):
        """A random pixel."""
        sums = self.sums.get(around)
        if sums is None:
            sums = self.sums[around] = np.cumsum(
                np.exp(self.model.logs(around))).tolist()
        return min(bisect.bisect(sums, self.random.random() * sums[-1]),
                   self.n - 1)

    def filling(self, start, count, limit):
        """Fill a gap of so many codes at random, as the model expects it."""
        r = start.copy()
        image, pos, w, rows = r.image, r.pos, self.w, self.rows
        left, left2 = self.before(image, pos)
        used = r.children.get(r.last, ()) if r.last is not None else ()
        for _ in range(20):             # the code before ended here
            p = self.draw(self.around(image, pos, left, left2))
            if p not in used:
                break
        for k in range(count):
            if pos >= limit:
                return None
            code, new, last = p, len(r.strings), r.last
            if last is not None and new < MAX_TABLE:
                self.add_child(r, last, p, new)
                r.open[new] = k > 0 or last in r.root
                r.strings.append(r.strings[last] + bytes([p]))
            while True:
                image[rows[pos // w] * w + pos % w] = p
                left2, left, pos = left, p, pos + 1
                if pos >= limit:
                    break
                p = self.draw(self.around(image, pos, left, left2))
                longer = r.children.get(code)
                if not longer or p not in longer:
                    break
                code = longer[p]
            r.last, r.gap = code, True
        r.pos = pos
        return r

    def behind(self, start, i, count):
        """The pixels from code i on, up to the first unknown string."""
        table = start.strings + [None] * min(
            count, MAX_TABLE - len(start.strings))
        last, out, size = None, [], 0
        for v, *_ in self.codes[i:]:
            if v is None or v in (self.clear, self.clear + 1):
                break
            s = table[v] if v < len(table) else last and last + last[:1]
            if s is None:
                break
            if len(table) < MAX_TABLE:
                table.append(last and last + s[:1])
            last = s
            out.append(s)
            size += len(s)
            if size > 6 * self.w:
                break
        return np.frombuffer(b"".join(out), np.uint8).astype(int)

    def evidence(self, start, pixels, places):
        """How well the pixels behind a gap fit the rows around them, if they
        begin at each of the places."""
        w, n = self.w, self.n
        sent = np.frombuffer(bytes(start.image), np.uint8).reshape(
            self.h, w)[self.rows].reshape(-1)[:start.pos].astype(int)
        y, x = np.divmod(np.arange(len(sent)), w)
        count = np.zeros((n, n))        # [pixel above or below, pixel]
        for near in (self.sent_above, self.sent_below):
            ok = near[y] >= 0
            np.add.at(count, (sent[near[y[ok]] * w + x[ok]], sent[ok]), 1)
        share = np.bincount(sent, minlength=n) + 0.5
        share /= share.sum()
        guess = np.exp(-self.model.distance / PixelModel.REACH) * share
        guess = (0.4 * np.eye(n) + 0.55 * guess / guess.sum(1, keepdims=True)
                 + 0.05 / n)
        table = (count + 6 * guess) / (count.sum(1, keepdims=True) + 6)
        out = np.zeros(len(places))
        for k, place in enumerate(places):
            pos = place + np.arange(len(pixels))
            pos = pos[pos < self.end]
            y, x = np.divmod(pos, w)
            here = pixels[:len(pos)]
            total, seen = np.zeros(len(pos)), np.zeros(len(pos))
            for near in (self.sent_above, self.sent_below):
                at = np.where(near[y] >= 0, near[y] * w + x, -1)
                other = np.full(len(pos), -1)
                ok = (at >= 0) & (at < start.pos)
                other[ok] = sent[at[ok]]
                ok = (at >= place) & (at - place < len(pixels))
                other[ok] = pixels[at[ok] - place]
                ok = other >= 0
                total[ok] += table[other[ok], here[ok]]
                seen[ok] += 1
            ok = seen > 0
            out[k] = np.log(total[ok] / seen[ok] / share[here[ok]]).sum()
        return out

    def least(self, start, i, count):
        """The least number of pixels of the codes from i on."""
        size = [len(s) for s in start.strings]
        size += [2] * min(count, MAX_TABLE - len(size))
        last, total = 0, 0
        for v, *_ in self.codes[i:]:
            if v == self.clear:
                size, last = size[:self.clear + 2], 0
                continue
            if v == self.clear + 1:
                break
            k = 1 if v is None else size[v] if v < len(size) else last + 1
            if len(size) < MAX_TABLE:
                size.append(last + 1)
            last = k
            total += k
        return total

    def cross(self, readings, i, j):
        """The readings behind a gap, the codes i to j - 1."""
        count, starts, out = j - i, {}, []
        for r in readings:              # the best first
            if r.score > readings[0].score - 12 and len(starts) < 6:
                starts.setdefault(r.pos, r)
        limits = {p: self.end - self.least(r, j, count)
                  for p, r in starts.items()}
        fits = [r for p, r in starts.items() if limits[p] >= p + count]
        if not fits:                    # something before was read too long
            fits = [readings[0]]
            limits[fits[0].pos] = min(self.end, fits[0].pos + count + 20)
        for start in fits:
            pos, limit = start.pos, limits[start.pos]
            if limit < pos + count:
                continue
            fillings = [self.filling(start, count, limit) for _ in range(
                max(12, self.SAMPLES // len(fits)))]
            fillings = [r for r in fillings if r]
            if not fillings:
                continue
            sizes = np.array([r.pos - pos for r in fillings], float)
            mean = sizes.mean()
            last = min(limit, int(pos + max(self.FAR * self.w,
                                            3 * sizes.max())))
            places = np.arange(pos + count, last + 1)
            size = places - pos
            prior = 0.1 / (mean * (1 + size / mean) ** 2)
            for s in sizes:
                b = max(3, 0.15 * s)
                prior += 0.9 / len(sizes) * np.exp(-np.abs(size - s) / b) / 2 / b
            prior = np.log(prior)
            pixels = self.behind(start, j, count)
            total = prior + (self.evidence(start, pixels, places)
                             if len(pixels) and pos else 0)
            order = np.argsort(-total)[:self.STARTS]
            for k in order:
                if total[k] < total[order[0]] - self.margin:
                    break
                place = int(places[k])
                r = min(fillings, key=lambda r: abs(r.pos - place)).copy()
                while r.pos < place:    # longer than any filling
                    y, x = divmod(r.pos, self.w)
                    p = r.image[self.above[y] * self.w + x] \
                        if self.above[y] >= 0 else \
                        max(0, self.before(r.image, r.pos)[0])
                    r.image[self.rows[y] * self.w + x] = p
                    r.pos += 1
                r.pos, r.score = place, start.score + float(prior[k])
                out.append((start.score + float(total[k]), r))
        out.sort(key=lambda v: -v[0])
        return [r for _, r in out[:self.STARTS]]

    # -- strings added in a gap ----------------------------------------------
    def rank(self, logs):
        """The four likeliest colours: [(colour, negative log)]"""
        found = self.ranks.get(id(logs))
        if found is None:
            found = self.ranks[id(logs)] = [
                (p, -logs[p]) for p in sorted(range(self.n),
                                              key=lambda p: -logs[p])[:4]]
        return found

    def guesses(self, r, longest):
        """Likely strings of any length at the current place, the best first:
        [(log probability, string)]"""
        image, start, w = r.image, r.pos, self.w
        end, out, count = min(self.end, start + longest), [], {}
        heap = [(0.0, b"", *self.before(image, start))]
        for _ in range(self.LOOK):
            if not heap:
                break
            cost, string, left, left2 = heapq.heappop(heap)
            size = len(string)
            if size:
                k = count[size] = count.get(size, 0) + 1
                if k == 1:
                    out.append((-cost, string))
                elif k > self.LOOK_WIDTH:
                    continue
            if start + size >= end:
                continue
            if size >= w - 1:           # its own row above
                self.write(image, start, string)
            logs = self.model.logs(self.around(image, start + size, left,
                                               left2))
            for p, more in self.rank(logs):
                if cost + more < self.MAX_COST:
                    heapq.heappush(heap, (cost + more, string + bytes((p,)),
                                          p, left))
        return out

    def revise(self, r, root):
        """The string of a root that fits all its places and the current one
        best: (string, log probability at the places before)."""
        size, sure, places, _ = r.uses[root]
        if r.pos + size > self.end:
            return None
        old, image, logs = r.strings[root], r.image, self.model.logs
        places = places + (r.pos,)
        near = [self.before(image, p) for p in places]
        out, total = bytearray(), 0.0
        for i in range(size):
            rows = [logs(self.around(image, p + i, *b))
                    for p, b in zip(places, near)]
            c = old[i] if i < sure else max(
                {p for row in rows for p, _ in self.rank(row)},
                key=lambda p: sum(row[p] for row in rows))
            total += sum(row[c] for row in rows[:-1])
            near = [(c, b[0]) for b in near]
            out.append(c)
        return bytes(out), total

    def replace(self, r, root, string, total):
        """Give a root another string, in the table and in the picture."""
        size, sure, places, _ = r.uses[root]
        first = r.strings[root][0]
        for code, v in r.root.items():
            if v == root:
                r.strings[code] = string + r.strings[code][size:]
        if string[0] != first:
            for code, v in r.link.items():
                if v == root:
                    r.strings[code] = r.strings[code][:-1] + string[:1]
        for p in places:
            self.write(r.image, p, string)
        r.uses[root] = size, sure, places, total

    # -- codes ---------------------------------------------------------------
    def choices(self, r, code, longest):
        """What a received code can stand for: [(score, place behind it,
        reading, string, new string of its root or None)]"""
        out, size = [], len(r.strings)
        if code > size or code == size and r.last is None:
            return out
        if code in r.open:                  # its first use
            s = r.strings[code]
            fit = self.fit(r, s if r.open[code] else s[:-1])
            if r.open[code]:
                found = [(fit - self.OLD_COST, s)] if fit is not None else []
                found += [(v - self.NEW_COST, q)
                          for v, q in self.guesses(r, longest)]
            elif fit is None or r.pos + len(s) > self.end:
                found = []
            else:
                left = s[-2]
                left2 = s[-3] if len(s) > 2 else self.before(r.image, r.pos)[0]
                logs = self.model.logs(self.around(
                    r.image, r.pos + len(s) - 1, left, left2))
                found = [(fit - cost, s[:-1] + bytes((p,)))
                         for p, cost in self.rank(logs)[:2]]
            return [(r.score + v, r.pos + len(q), r, q, None)
                    for v, q in found]
        s = self.string(r, code)
        fit = self.fit(r, s) if s else None
        if fit is None:
            return out
        # The encoder takes the longest string it can. If this one could have
        # been longer, something is wrong.
        longer = r.children.get(r.last, {}).get(s[0]) \
            if r.last is not None and size < MAX_TABLE else None
        if longer is not None:
            unsure = r.gap or longer in r.open or any(
                c in r.root for c in (r.last, code, longer))
            fit -= 2 if unsure else 12
        root = r.root.get(code if code < size else r.last)
        if root is not None:
            found = self.revise(r, root)
            if found and found[0] != r.strings[root]:
                n, total = r.uses[root][0], r.uses[root][3]
                other = found[0] + s[n:]
                if code == size:
                    other = other[:-1] + other[:1]
                better = self.fit(r, other)
                if better is not None:
                    better += found[1] - total - (
                        0 if longer is None else 2)
                    if better > fit + 0.5:
                        return [(r.score + better, r.pos + len(s), r, other,
                                 found)]
        return [(r.score + fit, r.pos + len(s), r, s, None)]

    def follow(self, readings, i, longest):
        """The readings after the received code i."""
        code, found = self.codes[i][0], []
        for r in readings:
            found += self.choices(r, code, longest)
        if not found:                       # too long for the picture: cut it
            for r in readings:
                s = self.string(r, code)[:self.end - r.pos]
                if s and code not in r.open:
                    found.append((r.score + self.fit(r, s) - 5, r.pos + len(s),
                                  r, s, None))
        found.sort(key=lambda v: -v[0])
        count, chosen = collections.Counter(), []
        for v in found:
            if v[0] < found[0][0] - self.margin or len(chosen) >= self.most:
                break
            if count[v[1]] < self.PER_PLACE:
                count[v[1]] += 1
                chosen.append(v)
        left, out = collections.Counter(id(v[2]) for v in chosen), []
        for score, _, r, string, new in chosen:
            left[id(r)] -= 1
            if left[id(r)]:
                r = r.copy()                # it is needed again
            if code in r.open:
                sure = 0 if r.open.pop(code) else len(string) - 1
                r.strings[code] = string
                r.root[code] = code
                r.uses[code] = (len(string), sure, (r.pos,),
                                self.fit(r, string))
            else:
                root = r.root.get(code if code < len(r.strings) else r.last)
                if root is not None:
                    if new:
                        self.replace(r, root, *new)
                    size, sure, places, total = r.uses[root]
                    here = self.fit(r, r.strings[root][:self.end - r.pos])
                    if len(places) >= self.KEEP_USES:
                        total -= total / len(places)
                        places = places[1:]
                    r.uses[root] = (size, sure, places + (r.pos,),
                                    total + here)
            r.way = r.way, i, r.pos, len(string)
            self.append(r, code, string)
            r.score = score
            out.append(r)
        return out

    def run(self):
        """Returns the best reading; self.done tells how many codes it covers
        and self.finished whether it fills the picture exactly."""
        readings, i, learned, last, longest = [self.begin()], 0, 0, 0, 1
        while i < len(self.codes) and time.monotonic() < self.until:
            code, best = self.codes[i][0], readings[0]
            if best.pos - learned > 40 and (code is None or i - last >= 60):
                self.learn(best, learned)
                learned, last = best.pos, i
            if code is None:
                j = i
                while j < len(self.codes) and self.codes[j][0] is None:
                    j += 1
                longest = max(longest, max(map(len, best.strings))) + j - i
                new = self.cross(readings, i, j)
                i = j if new else i
            elif code == self.clear:
                for r in readings:
                    self.reset(r)
                longest, new = 1, readings
                i += 1
            elif code == self.clear + 1:
                i = len(self.codes)
                break
            else:
                new = self.follow(readings, i, longest)
                i += bool(new)
            if not new:
                break
            readings = new
        self.done = i
        full = [r for r in readings if r.pos == self.end]
        self.finished = i == len(self.codes) and bool(full)
        return (full or readings)[0]

    def received(self, reading):
        """Which pixels stem from received codes."""
        out, way = bytearray(self.end), reading.way
        while way:
            way, _, pos, size = way
            self.write(out, pos, b"\1" * size)
        return np.frombuffer(bytes(out), np.uint8).reshape(self.h, self.w) > 0


def fill_rows(image, rows, pos):
    """Show the row above for the rows of an interlaced picture that were not
    read any more (from position pos on), as a browser does while loading."""
    w = image.shape[1]
    done, part = divmod(pos, w)
    sent = sorted(rows[:done])
    for k in range(done, len(rows)):
        above = bisect.bisect_left(sent, rows[k])
        if above:
            first = part if k == done else 0
            image[rows[k], first:] = image[sent[above - 1], first:]


def decode(header, data, seconds=60, like=(None, None), examples=(), seed=1):
    """Returns (pixels, which of them were received, share of the data read,
    whether the picture is filled exactly, score).

    examples: [(picture, pictures like it)] to learn from."""
    best, until = None, time.monotonic() + seconds
    for width, margin in ((150, 30.0), (600, 45.0)):
        left = until - time.monotonic()
        if best and left < 0.3 * seconds:
            break
        d = Decoder(header, data, width, margin, left, like, seed)
        for picture, others in examples:
            d.teach(picture, others)
        r = d.run()
        share = d.done / max(1, len(d.codes))
        key = d.finished, round(share, 2), r.score
        if best is None or key > best[0]:
            image = np.array(r.image, np.uint8).reshape(d.h, d.w)
            if header.interlaced:
                fill_rows(image, d.rows, r.pos)
            best = key, (image, d.received(r), share, d.finished, r.score)
        if all(c[0] is not None for c in d.codes):
            break                       # nothing is missing
    return best[1]
