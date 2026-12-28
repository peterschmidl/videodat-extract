#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Peter Schmidl
"""
Make HTML pages with missing bytes readable, and their links work.

recover.py calls this at the end. It can also be called for a folder:

    python repair_pages.py out
    python repair_pages.py out --save my-recording

First, corrections made earlier are applied: the files in known_fixes/ hold
those for certain recordings. They are found by the content of the pages, so
nothing has to be chosen. What is still missing then is treated by rules: text
that was lost becomes [...], links are completed if only one file fits, tags are
completed if the same place is found elsewhere in the pages, and other broken
tags are closed or taken out.

The pages as they were received are moved to the folder "damaged".

--save compares the pages in the folder with those in "damaged" and keeps the
differences in known_fixes/, so that corrections made by hand are applied in
every later run.
"""

import argparse
import difflib
import json
import os
import re
import zlib

from version import VERSION

KEPT = "damaged"                # folder for the files as received
LISTS = "", ".missing.txt", ".estimated.txt"    # a file and what belongs to it
KNOWN_FIXES = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "known_fixes")
LOST = "[...]"
PIECE = 64                      # bytes for each checksum
SHORT = 8                       # shorter stretches may agree by chance


def read_file(path):
    """The bytes of a file, None for those that recover.py lists as missing."""
    with open(path, "rb") as f:
        data = list(f.read())
    try:
        with open(path + ".missing.txt") as f:
            for a, b in re.findall(r"^(\d+)-(\d+)", f.read(), re.M):
                for i in range(int(a), min(int(b) + 1, len(data))):
                    data[i] = None
    except FileNotFoundError:
        pass
    return data


def keep(folder, name):
    """Move a file as it was received, and its lists, out of the way."""
    os.makedirs(os.path.join(folder, KEPT), exist_ok=True)
    for ext in LISTS:
        path = os.path.join(folder, name + ext)
        kept = os.path.join(folder, KEPT, name + ext)
        if os.path.isfile(path):
            os.replace(path, kept)
        elif os.path.isfile(kept):              # from an earlier recovery
            os.remove(kept)


def as_text(data):
    """Bytes as characters, a missing one as NUL."""
    return "".join("\0" if v is None else chr(v) for v in data)


def is_page(name, data):
    return name.lower().endswith((".htm", ".html")) or \
        re.match(r"\s*<(html|!doctype html)", as_text(data[:40]), re.I)


# ------------------------------------------------------------- corrections

def checksums(data):
    """Four digits for each piece of the data, ---- if it has gaps."""
    pieces = [data[i:i + PIECE] for i in range(0, len(data), PIECE)]
    return "".join("----" if None in p else
                   f"{zlib.crc32(bytes(p)) & 0xFFFF:04x}" for p in pieces)


def agree(data, sums):
    """(pieces that agree, pieces that can be compared)"""
    own = checksums(data)
    if len(own) != len(sums):
        return 0, len(sums) // 4
    pairs = [(own[i:i + 4], sums[i:i + 4]) for i in range(0, len(own), 4)]
    pairs = [p for p in pairs if "----" not in p]
    return sum(a == b for a, b in pairs), len(pairs)


def received(folder, *names):
    """A file as it was received, under the first of the names there is."""
    for name in names:
        for place in (os.path.join(folder, KEPT), folder):
            path = os.path.join(place, name)
            fresh = os.path.join(folder, name) + ".missing.txt"
            if os.path.isfile(path) and (
                    place == folder or not os.path.isfile(fresh)):
                return read_file(path)
    return None


def find_corrections(folder):
    """The corrections that belong to the files in the folder."""
    found = []
    if not os.path.isdir(KNOWN_FIXES):
        return found
    for name in sorted(os.listdir(KNOWN_FIXES)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(KNOWN_FIXES, name), encoding="utf-8") as f:
            c = json.load(f)
        old = {new: old for old, new in c["names"].items()}
        same = count = 0
        for file, sums in c["check"].items():
            data = received(folder, file, old.get(file, file))
            if data is not None:
                s, n = agree(data, sums)
                same, count = same + s, count + n
        # a later broadcast may have some of the files in common
        if count > 4 and same > 0.9 * count:
            found.append(c)
    return found


def rename(folder, corrections, names):
    """Names that were lost, but are known from the corrections."""
    for c in corrections:
        for old, new in c["names"].items():
            if os.path.isfile(os.path.join(folder, old)) and (
                    not os.path.exists(os.path.join(folder, new))
                    or old in names and new not in names):
                for ext in LISTS:
                    if os.path.isfile(os.path.join(folder, old + ext)):
                        os.replace(os.path.join(folder, old + ext),
                                   os.path.join(folder, new + ext))
                print(f"name         : {old} is {new}")


def usable(part, text, was):
    """Does a correction still fit to what was received?

    was: what had been received there when it was made."""
    if any(a != b and "\0" not in (a, b) for a, b in zip(part, was)):
        return False
    if all(a == "\0" or b != "\0" for a, b in zip(part, was)):
        return True
    # more was received than at that time: it has to agree
    plain = re.sub(r"[][]", "", text)
    return len(plain) == len(part) and all(
        a in ("\0", b) for a, b in zip(part, plain))


def correct(text, changes):
    """Returns the text with the changes, and how many of them fit."""
    out, at, used = [], 0, 0
    for start, length, new, *was in changes:
        part = text[start:start + length]
        if start >= at and usable(part, new, was[0] if was else "\0" * length):
            out += [text[at:start], new]
            at = start + length
            used += 1
    return "".join(out) + text[at:], used


def matches(old, new, a, b, c, d):
    """The stretches of old[a:b] that are found again in new[c:d]."""
    if b - a < SHORT or d - c < SHORT:
        return []
    m = difflib.SequenceMatcher(None, old[a:b], new[c:d], False)
    i, j, n = m.find_longest_match(0, b - a, 0, d - c)
    if n < min(SHORT, b - a):
        return []
    i, j = a + i, c + j
    return matches(old, new, a, i, c, j) + [(i, j, n)] + \
        matches(old, new, i + n, b, j + n, d)


def differences(old, new):
    """Changes [first character, number, text, what was there] that make the
    corrected page out of the received one. The last is left out if nothing
    was received there."""
    # whole lines first, then what is between them
    lines = [t.splitlines(True) for t in (old, new)]
    starts = [[0] for _ in lines]
    for start, part in zip(starts, lines):
        for line in part:
            start.append(start[-1] + len(line))
    found, i, j = [], 0, 0
    same = difflib.SequenceMatcher(None, *lines, False)
    for m in same.get_matching_blocks():
        a, b = starts[0][m.a], starts[1][m.b]
        found += matches(old, new, i, a, j, b)
        i, j = starts[0][m.a + m.size], starts[1][m.b + m.size]
        if m.size:
            found.append((a, b, i - a))
    changes, i, j = [], 0, 0
    for a, b, n in found + [(len(old), len(new), 0)]:
        if a > i or b > j:
            change = [i, a - i, new[j:b]]
            if old[i:a].strip("\0"):
                change.append(old[i:a])
            changes.append(change)
        i, j = a + n, b + n
    return changes


def save(folder, name):
    """Keep the corrections made by hand for later runs."""
    path = os.path.join(KNOWN_FIXES, os.path.splitext(name)[0] + ".json")
    c = {"about": "", "names": {}, "pictures": {}, "check": {}, "pages": {}}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            c = json.load(f)
    place = os.path.join(folder, KEPT)
    for file in sorted(os.listdir(place) if os.path.isdir(place) else []):
        page = os.path.join(folder, file)
        if file.endswith(".txt") or not os.path.isfile(page):
            continue
        data = received(folder, file)
        c["check"][file] = checksums(data)
        if not is_page(file, data):
            continue
        with open(page, "rb") as f:
            new = f.read().decode("latin-1")
        old = as_text(data)
        changes = differences(old, new)
        assert correct(old, changes) == (new, len(changes)), file
        c["pages"][file] = changes
        print(f"{file:<20} : {len(changes)} corrections saved")
    if not c["pages"]:
        print(f"no corrected pages in {folder}")
        return
    os.makedirs(KNOWN_FIXES, exist_ok=True)
    text = json.dumps(c, indent=1, ensure_ascii=True)
    # one line for each correction
    text = re.sub(r"\[\n\s+(\d+),\n\s+(\d+),\n\s+(\".*\")(?:,\n\s+(\".*\"))?"
                  r"\n\s+\]", lambda m: "[" + ", ".join(
                      v for v in m.groups() if v) + "]", text)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")
    print(f"written to {path}")


# ------------------------------------------------------------------- rules

def tags_from_elsewhere(text, sources, least=14, reach=24, most=100):
    """Fill gaps in tags with what stands in the same surroundings elsewhere.

    How many characters are missing is known exactly, and pages repeat their
    tags. Tested with gaps made in received pages, this gave back a third of
    the lost characters of tags, none of them wrong. Of the text between tags,
    3 % were wrong, so this stays lost."""
    out = list(text)
    for m in re.finditer("\0+", text):
        a, b = m.span()
        if b - a > most:
            continue
        left = re.search("[^\0]*$", text[max(0, a - reach):a])[0]
        right = re.match("[^\0]*", text[b:b + reach])[0]
        # the longest surroundings that are found at least twice, or once if
        # they are very long
        best = None
        for total in range(len(left) + len(right), least - 1, -2):
            r = min(len(right), max(total // 2, total - len(left)))
            l = min(len(left), total - r)
            if min(l, r) < 3:
                continue
            before, after = left[len(left) - l:], right[:r]
            found = set()
            count = 0
            for source in sources:
                i = source.find(before)
                while i >= 0:
                    k = i + l
                    if source.startswith(after, k + b - a) and \
                            "\0" not in source[k:k + b - a]:
                        found.add(source[k:k + b - a])
                        count += 1
                    i = source.find(before, i + 1)
            if count > 1 or count and total > 35:
                best = found
                break
        if best:
            fill = "".join(c[0] if len(set(c)) == 1 else "\0"
                           for c in zip(*best))
            before = "".join(out[:a])
            tag = before.rfind("<") > before.rfind(">")
            done = re.match("[^>]*>?", fill)[0] if tag else ""
            for part in re.findall("<[^>]*>?|[^<]+", fill[len(done):]):
                # between the tags, only spaces are certain
                sure = part[0] == "<" or re.fullmatch(r"(\s|&nbsp;)*", part)
                done += part if sure else "\0" * len(part)
            out[a:b] = done
    return "".join(out)


def complete_links(text, files):
    """Links of which the end was lost, if only one file fits."""
    def full(m):
        head, start, gap = m[1], m[2], len(m[3])
        fits = {f.lower() for f in files if f.lower().startswith(start.lower())
                and 0 <= len(f) - len(start) <= gap}
        if len(start) < 2 or len(fits) != 1:
            return m[0]
        quote = head[-1] if head[-1] in "\"'" else ""
        rest = text[m.end():]
        inside = re.match(r"[^<>]*>", rest)
        return head + start + fits.pop()[len(start):] + quote + (
            "" if inside and rest[0] in " >" else " " if inside else ">")
    return re.sub(r"""(?i)(\b(?:src|href|background)\s*=\s*["']?)"""
                  r"""([^\s"'<>\0]*)(\0+)""", full, text)


def close_tag(tag):
    """A tag of which the end was lost, without the attribute at the end."""
    if not re.match(r"</?\w+\s", tag):
        return ""
    return re.sub(r"""\s+[^\s="']*(\s*=\s*("[^"]*"?|'[^']*'?|[^\s"']*))?$""",
                  "", tag) + ">"


def fill_gaps(text):
    """Put [...] for lost text, and close or take out broken tags."""
    out, rest = "", text
    while "\0" in rest:
        i = rest.index("\0")
        out, rest = out + rest[:i], rest[i:].lstrip("\0")
        script = out.lower().rfind("<script") > out.lower().rfind("</script")
        if script:
            out += "/* ... */"
            continue
        tag = out.rfind("<")
        if tag > out.rfind(">"):
            out = out[:tag] + close_tag(out[tag:])
        inside = re.match(r"[^<>\0]*>", rest)
        if inside:
            rest = rest[inside.end():]
        else:                           # half of a letter such as &uuml;
            rest = re.sub(r"^\w{0,6};", "", rest)
        out = re.sub(r"&\w{0,6}$", "", out)
        # nothing is shown in front of the text
        if re.search(r"<(body|h\d|p|dt|table)\b", out, re.I) and \
                not out.endswith(LOST):
            out += LOST
    # an open title would swallow the whole page
    return re.sub(r"(<title>[^<]*)(?=<)(?!</title)", r"\1</TITLE>",
                  out + rest, flags=re.I)


def pages_made(folder):
    """{name: content} of the pages in a folder that were repaired, by this
    tool or by hand, in an earlier run."""
    made, place = {}, os.path.join(folder, KEPT)
    for name in os.listdir(place) if os.path.isdir(place) else []:
        path = os.path.join(folder, name)
        if name.lower().endswith((".htm", ".html")) and os.path.isfile(path) \
                and not os.path.isfile(path + ".missing.txt"):
            with open(path, "rb") as f:
                made[name] = f.read()
    return made


def keep_edited(folder, before):
    """Keep pages that a new run has replaced by something else: they may have
    been corrected by hand."""
    now = set()
    for name in os.listdir(folder):
        if name.lower().endswith((".htm", ".html")):
            with open(os.path.join(folder, name), "rb") as f:
                now.add(f.read())
    for name, page in sorted(before.items()):
        if page in now:
            continue
        with open(os.path.join(folder, name) + ".old", "wb") as f:
            f.write(page)
        print(f"page         : {name} is different now, the one before is kept "
              f"as {name}.old")


def repair(folder, names=()):
    """Repair the pages in a folder. names: files that recover.py has just
    written."""
    corrections = find_corrections(folder)
    for c in corrections:
        print(f"corrections  : {c['about']}")
    rename(folder, corrections, names)
    files = [f for f in sorted(os.listdir(folder))
             if os.path.isfile(os.path.join(folder, f))
             and not f.endswith((".txt", ".png", ".old"))]
    pages = {}
    for name in files:
        data = received(folder, name)
        if is_page(name, data):
            pages[name] = as_text(data)
    for name in files:
        path = os.path.join(folder, name)
        if not os.path.isfile(path + ".missing.txt"):
            continue                    # repaired already, or made by hand
        data = read_file(path)
        if not is_page(name, data):
            continue
        text, used = as_text(data), 0
        for c in corrections:
            if name in c["pages"] and not used:
                text, used = correct(text, c["pages"][name])
        if None not in data and not used:
            continue
        gaps = len(re.findall("\0+", text))
        if gaps:
            text = tags_from_elsewhere(text, [text] + [
                v for k, v in pages.items() if k != name])
            text = fill_gaps(complete_links(text, files))
        keep(folder, name)
        with open(path, "wb") as f:
            f.write(text.encode("latin-1"))
        parts = [f"{used} corrections"] * (used > 0) + \
            [f"{gaps} gaps marked or closed"] * (gaps > 0)
        print(f"page         : {name}, {', '.join(parts)}")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Make HTML pages with missing bytes readable.")
    ap.add_argument("--version", action="version",
                    version="videodat-extract " + VERSION)
    ap.add_argument("folder", help="folder written by recover.py")
    ap.add_argument("--save", metavar="NAME",
                    help="keep the corrections made by hand in "
                         "known_fixes/NAME.json for later runs")
    args = ap.parse_args(argv)
    if not os.path.isdir(args.folder):
        ap.error(f"no such folder: {args.folder}")
    if args.save:
        save(args.folder, os.path.basename(args.save))
    else:
        repair(args.folder)


if __name__ == "__main__":
    main()
