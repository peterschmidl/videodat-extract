#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Peter Schmidl
"""
Corrects estimated letters of German texts with a word list.

Used by extract_vdb.py. A letter that recover.py estimated is often wrong in a
single bit: "Dadurcj" is "Dadurch" with one bit turned over. So every uncertain
letter is tried with all its possible misreadings, and the text is searched
that fits both the letters read and the words of the German language best.
Letters that were received are never changed.

A language model says how likely a text is. It knows
  - the words of the list, those starting with a capital letter at the start of
    a sentence, and words put together from several others,
  - the words that stand undamaged elsewhere in the same magazine (names!),
  - anything else by its sequence of letters, which is far less likely.

There are two word lists, in the spelling before and after the reform of
1996; see words/README.md.
"""
import bisect
import collections
import gzip
import math
import os
import re

WORDS = {spelling: os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "words", f"german-{spelling}-spelling.txt.gz")
         for spelling in ("old", "new")}
LETTERS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
                    "\u00c4\u00d6\u00dc\u00e4\u00f6\u00fc\u00df\u00e9")
DIGITS = frozenset("0123456789")
# how often these characters follow a word
MARKS = {" ": .70, "\r": .12, ",": .05, ".": .05, "-": .03, ":": .01,
         '"': .008, ")": .006, "!": .003, "?": .003, ";": .002, "(": .002,
         "/": .002, "'": .001, "%": .001, "&": .0005, "*": .0005, "+": .0005,
         "=": .0005, "\n": .0001}
CODES = {c: c.encode("cp437")[0]
         for c in sorted(LETTERS | DIGITS | set(MARKS))}
WORD = re.compile("[%s]+" % "".join(sorted(LETTERS)))

DIVISION = re.compile("-\r\n?")
DIVIDED = re.compile(f"x+(?:{DIVISION.pattern}x+)*")

SURE = 0.9                      # needed to change a letter
SURE_GAP = 0.95                 # needed to fill in a missing one
GAP = 3                         # fill words with up to so many missing letters
PART = 4                        # shortest part of a word put together
# Wrong bits of wrongly estimated bytes, measured with known recordings: the
# share of bytes with 1, 2 and more wrong bits, per possible byte
WRONG = [0, .745 / 8, .20 / 28] + [.055 / 219] * 6
BEAM, LIMIT = 120, 12.0         # readings followed at the same time


class Words:
    """A weighted word list that can be walked through letter by letter. A
    position is (first word, last word + 1, letters so far)."""

    def __init__(self, weights):
        self.words = sorted(weights)
        self.sums = [0.0]
        for w in self.words:
            self.sums.append(self.sums[-1] + weights[w])
        self.start = 0, len(self.words), 0

    def step(self, at, letter):
        """(new position, share of the words), None if there is no such word"""
        low, high, n = at
        begin = self.words[low][:n] + letter
        a = bisect.bisect_left(self.words, begin, low, high)
        b = bisect.bisect_left(self.words, begin + "\U0010ffff", a, high)
        if a == b:
            return None
        return (a, b, n + 1), self.share(a, b, at)

    def end(self, at):
        """Share of the words that end here."""
        low, high, n = at
        if not n or len(self.words[low]) != n:
            return 0
        return self.share(low, low + 1, at)

    def share(self, a, b, at):
        return (self.sums[b] - self.sums[a]) / \
            (self.sums[at[1]] - self.sums[at[0]])


class Letters:
    """How likely a letter is after the three before it."""

    def __init__(self, weights):
        self.pairs, self.total = collections.Counter(), collections.Counter()
        for word, weight in weights.items():
            word = "^" + word + "$"
            for i in range(1, len(word)):
                for start in range(max(0, i - 3), i + 1):
                    self.pairs[word[start:i + 1]] += weight
                    self.total[word[start:i]] += weight

    def share(self, before, letter):
        p = 1 / 90
        for start in range(len(before), -1, -1):
            total = self.total[before[start:]]
            if total:
                p = (self.pairs[before[start:] + letter] + 4 * p) / (total + 4)
        return p


class Speller:
    """own: words that stand undamaged in the same magazine, repeated ones
    count more. spelling: "old" or "new", or the path of a word list (one word
    per line, UTF-8, may be gzipped)"""

    def __init__(self, own=(), spelling="old"):
        path = WORDS.get(spelling, spelling)
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            listed = [w for w in map(str.strip, f) if w and w[0] != "#"]
        own = collections.Counter(own)
        self.listed = set(listed)
        self.known = set(listed) | set(own)
        share = sum(own.values()) / (sum(own.values()) + 300)
        weights = dict.fromkeys(listed, (1 - share) / len(listed))
        for w, n in own.items():
            weights[w] = weights.get(w, 0) + share * n / sum(own.values())
        capital, small = collections.Counter(), collections.Counter()
        for w, p in weights.items():
            if w[0].islower():
                capital[w[0].upper() + w[1:]] += p
        for w in listed:
            if len(w) >= 3:
                small[w.lower()] += weights[w]
        self.parts = set(small)
        self.lists = {"word": Words(weights), "capital": Words(capital),
                      "part": Words(small)}
        letters = collections.Counter(dict.fromkeys(listed, 1))
        for w, n in own.items():
            letters[w] += 30 * n
        self.letters = Letters(letters)
        self.starts = [(("word", self.lists["word"].start), .80),
                       (("capital", self.lists["capital"].start), .12),
                       (("other", "^"), .04), (("number", 0), .04)]
        self.memo = {}

    # The model is a machine whose state says what is being written:
    #   mark    after a blank or punctuation mark
    #   word, capital, part   within a word of that list
    #   other   within an unknown word, with its last letters
    #   number  within a number
    #   hyphen  a word is divided at the end of the line and will go on
    def follow(self, state, c):
        """[(next state, penalty)] if the character c comes next"""
        found = self.memo.get((state, c))
        if found is None:
            found = [(s, -math.log(p)) for s, p in self.moves(state, c) if p]
            self.memo[state, c] = found
        return found

    def moves(self, state, c):
        kind, at = state
        if kind == "mark":
            if c == "\n":
                return [(("mark", c), .05)] if at == "\r" else []
            if c in MARKS:
                return [(("mark", c), MARKS[c] * (.12 if at in "\r\n "
                                                  else .9))]
            new = .88 if at in '\r\n "(-' else .06
            return [(s, new * p * q) for start, p in self.starts
                    for s, q in self.moves(start, c)]
        if kind == "hyphen":
            word, line_end = at
            if not line_end:
                return [(("hyphen", (word, True)), 1)] if c == "\r" else []
            if c == "\n":
                return [(word, .05)]
            return [(s, .95 * p) for s, p in self.moves(word, c)
                    if c not in MARKS]
        if kind == "number":
            if c in DIGITS:
                return [(("number", 1), .085)]
            if at and c in MARKS:
                return [(("mark", c), .15 * MARKS[c])]
            return [(("other", "^" + c), .001)] if at else []
        if kind == "other":
            if c not in MARKS:
                return [(("other", (at + c)[-3:]), self.letters.share(at, c))]
            out = [(("mark", c), self.letters.share(at, "$") * MARKS[c])]
            return out + [(("hyphen", (state, False)), .02)] * (c == "-")
        words, out = self.lists[kind], []
        end = words.end(at)
        if c in LETTERS:
            step = words.step(at, c)
            if step:
                out.append(((kind, step[0]), step[1]))
            if end and at[2] >= 3:          # another word is joined to it,
                parts = self.lists["part"]
                step = parts.step(parts.start, c)
                if step:
                    out.append((("part", step[0]), end * .03 * step[1]))
                if c == "s":                # often with an s between them
                    out.append((("part", parts.start), end * .01))
        elif c in MARKS:
            out.append((("mark", c), end * .96 * MARKS[c]))
            if c == "-" and at[2] >= 2:
                out.append((("hyphen", (state, False)), .02))
        return out

    def is_word(self, word):
        """In the list, also with a capital letter or put together?"""
        small = word[0].lower() + word[1:]
        if word in self.known or small in self.known:
            return True
        word = word.lower()
        good = [True] + [False] * len(word)     # can be divided up to here
        for end in range(PART, len(word) + 1):
            good[end] = any(
                good[a] and word[a:end] in self.parts
                or a and word[a] == "s" and good[a] and
                word[a + 1:end] in self.parts for a in range(end - PART + 1))
        return good[-1]

    def correct(self, data, sure):
        """Corrected copy of a text (bytes, code page 437). sure: certainty
        (0..1) of every byte."""
        text = data.decode("cp437")
        tried = [s < 1 for s in sure]
        best = list(text)
        for a, b in tokens(text, sure):     # too many gaps: leave it alone
            gaps = sum(s == 0 for s in sure[a:b])
            if gaps > GAP or 3 * gaps > b - a:
                tried[a:b] = [None] * (b - a)
        start = 0
        while start < len(text):
            end = start
            while end < len(text) and not self.border(text, sure, tried, end):
                end += 1
            if any(tried[start:end]):
                self.search(data, text, sure, tried, start, end, best)
            start = end + 1
        self.check(text, sure, best)
        return bytes(b if c == t else CODES[c]
                     for b, c, t in zip(data, best, text))

    @staticmethod
    def border(text, sure, tried, i):
        """Can the text be divided here, at a certain end of a word?"""
        if tried[i] is None:
            return True
        if tried[i] or text[i] in CODES and text[i] not in ' ,.;:!?()"\r\n':
            return False
        return text[i] not in "\r\n" or not (
            "-" in text[max(0, i - 2):i] or i and tried[i - 1])

    def search(self, data, text, sure, tried, start, end, best):
        """Find the most likely reading of one part, character by character."""
        before = text[start - 1] if start else "\n"
        readings = [(0.0, ("mark", before if before in MARKS else " "), ())]
        for i in range(start, min(end + 1, len(text))):
            if tried[i]:
                options = misreadings(data[i], sure[i])
            else:
                options = [(0.0, text[i] if text[i] in CODES else " ")]
            new, limit = {}, math.inf
            for cost, state, chosen in readings:
                if cost > limit:
                    break
                for extra, c in options:
                    if cost + extra > limit:
                        break
                    for after, p in self.follow(state, c):
                        total = cost + extra + p
                        key = after, chosen + (c,) if tried[i] else chosen
                        if total < new.get(key, limit):
                            new[key] = total
                            limit = min(limit, total + LIMIT)
            readings = sorted(((v, *k) for k, v in new.items()
                               if v <= limit), key=lambda r: r[0])[:BEAM]
            if not readings:
                return
        weights = [math.exp(readings[0][0] - r[0]) for r in readings]
        places = [i for i in range(start, min(end + 1, len(text))) if tried[i]]
        for k, i in enumerate(places):
            votes = collections.Counter()
            for w, (_, _, chosen) in zip(weights, readings):
                votes[chosen[k]] += w
            c, share = votes.most_common(1)[0]
            if share >= (SURE if sure[i] else SURE_GAP) * sum(weights):
                best[i] = c

    def check(self, text, sure, best):
        """Take back the changes that were often wrong in tests."""
        shape = "".join("x" if a in LETTERS or b in LETTERS else
                        b if b in "-\r\n" else " " for a, b in zip(text, best))
        for m in DIVIDED.finditer(shape):
            a, b = m.span()
            old = DIVISION.sub("", text[a:b])
            new = DIVISION.sub("", "".join(best[a:b]))
            if new != old and not self.better(old, new, min(sure[a:b]) == 0):
                best[a:b] = text[a:b]
        for i, (a, b) in enumerate(zip(text, best)):
            if a == b or shape[i] == "x":
                continue
            if b in DIGITS or a in DIGITS and shape[i - 1:i + 2] != "x x":
                best[i] = a             # nothing is known about numbers

    def better(self, old, new, gaps):
        """May a word be replaced? gaps: the old one has missing letters"""
        if not all(map(self.is_word, WORD.findall(new))):
            return False
        if gaps:
            return True
        if len(old) > 1 and old.isalpha() and old.isupper():
            return False                # abbreviations are rarely in the list
        if len(old) > 2 and old in self.known:
            return False
        if new[1:] == old[1:] and new.lower() == old.lower():
            return new in self.listed and old not in self.listed
        return True


def tokens(text, sure):
    """Start and end of everything between blanks; a missing character is not
    a blank."""
    start = None
    for i, (c, s) in enumerate(zip(text, sure)):
        blank = s > 0 and c in " \r\n"
        if blank and start is not None:
            yield start, i
            start = None
        elif not blank and start is None:
            start = i
    if start is not None:
        yield start, len(text)


def misreadings(byte, sure):
    """[(penalty, character)] that a byte may really be, the best first"""
    if not sure:
        return [(math.log(len(CODES)), c) for c in CODES]
    return sorted((-math.log(sure if code == byte else (1 - sure) *
                             WRONG[bin(code ^ byte).count("1")]), c)
                  for c, code in CODES.items())


def whole_words(data, sure):
    """The words of a text that were received completely."""
    text = data.decode("cp437")
    for m in WORD.finditer(text):
        a, b = m.span()
        if min(sure[max(0, a - 1):b + 1]) >= 1 and text[b:b + 1] != "-" \
                and not re.search("-\r\n?$", text[max(0, a - 3):a]):
            yield m[0]
