#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Peter Schmidl
"""
Analyses a capture and suggests which tool to run, with all settings.

  1. fit the bit grid: averaged over many frames, start bits are always
     bright and stop bits always dark, while data bits average out to gray
  2. find the image rows that carry data and group those that show the same
     broadcast line (vertical scaling spreads a line over several rows)
  3. assemble the byte stream the way main.py does and test block checksums:
     if they match, the capture is complete -> main.py
     if not, bytes are missing between the lines -> recover.py
  4. in that case, look for faint remains of the second field in the rows
     around the data lines, and test which model reads them
     -> recover.py --estimate --model
  5. if neighbouring data lines are blended, try the models that can separate
     them and count correct checksums -> recover.py --estimate --model

Example:
    python tune.py capture.mkv
    python tune.py dump.gray --raw-input --width 2048 --height 32
"""
import argparse
import collections
import itertools
import os
import shlex
import sys

import recover
from main import probe_dimensions, iter_frames, require_ffmpeg
from slicer import SliceParams, slice_line

MIN_CONTRAST = 60
# rows that show different lines agree in about 1 % of their bytes; a weaker
# copy of the same line, even a noisy one, in far more
SAME_LINE = 0.1
BITS = 100                      # 10 bytes of 10 bits per line


MIN_FIT = 0.85                  # as estimate.MIN_FIT, which needs numpy


def quote(path):
    try:
        path = os.path.relpath(path)
    except ValueError:
        pass                    # on another drive (Windows)
    return shlex.quote(path) if os.name != "nt" else f'"{path}"'


def has_signal(line):
    return max(line) - min(line) >= MIN_CONTRAST


def mean_profile(lines):
    """Average of the contrast-normalised lines (0 = dark, 1 = bright)."""
    acc = [0.0] * len(lines[0])
    for line in lines:
        lo, hi = min(line), max(line)
        scale = 1 / (hi - lo)
        for x, v in enumerate(line):
            acc[x] += (v - lo) * scale
    return [a / len(lines) for a in acc]


def at(line, x):
    k = int(x)
    q = x - k
    return line[k] * (1 - q) + line[k + 1] * q if q else line[k]


def fit_grid(profile):
    """Return (score, bit_width, phase); a perfect signal scores 1."""
    width = len(profile)

    def score(bw, phase):
        if phase < 0 or phase + (BITS - 1) * bw > width - 2:
            return -1
        starts = [at(profile, phase + b * bw) for b in range(0, BITS, 10)]
        stops = [at(profile, phase + (b + 9) * bw) for b in range(0, BITS, 10)]
        # the weakest byte counts, so that all ten have to be in place
        return (min(starts) - max(stops)
                + (sum(starts) - sum(stops)) / 10) / 2

    # 10 bytes at 2 Mbit/s fill 80..99 % of a line
    lo, hi = 0.80 * width / BITS, 0.995 * width / BITS
    step = width / BITS / 400
    grid = []
    for i in range(int((hi - lo) / step) + 1):
        bw = lo + i * step
        phase = 0.0
        while phase + (BITS - 1) * bw <= width - 2:
            grid.append((score(bw, phase), bw, phase))
            phase += bw / 8
    top = max(grid)
    # the optimum is a plateau: take its centre
    near = [(score(top[1] + i * step / 2, top[2] + j * top[1] / 16),
             top[1] + i * step / 2, top[2] + j * top[1] / 16)
            for i in range(-12, 13) for j in range(-12, 13)]
    best = max(near)[0]
    flat = [v for v in near if v[0] >= best - 0.03]
    bw = sum(v[1] for v in flat) / len(flat)
    phase = sum(v[2] for v in flat) / len(flat)
    return score(bw, phase), bw, phase


def slice_row(line, bw, phase):
    """(10 bytes, margin 0..0.5), or None if start/stop bits do not fit."""
    lo, hi = min(line), max(line)
    if hi - lo < MIN_CONTRAST:
        return None
    mid = (lo + hi) / 2
    s = [at(line, phase + i * bw) - mid for i in range(BITS)]
    if min(s[0::10]) < 0 or max(s[9::10]) > 0:
        return None
    data = bytes(sum((s[b + 1 + i] < 0) << i for i in range(8))
                 for b in range(0, BITS, 10))
    return data, min(abs(v) for v in s) / (hi - lo)


def refine(lines, bw, phase):
    """Fine-tune the grid for the clearest bit decisions.

    Sharp signals give many equally good settings; the centre of those is the
    safest choice, as it stays away from the bit edges."""
    tried = []
    for i in range(-3, 4):
        for j in range(-6, 7):
            b, p = bw * (1 + i / 800), phase + j * bw / 16
            if p < 0 or p + (BITS - 1) * b > len(lines[0]) - 2:
                continue
            got = [slice_row(line, b, p) for line in lines]
            total = sum(g[1] if g else -0.5 for g in got) / len(got)
            tried.append((total, b, p))
    best = max(tried)[0]
    good = [t for t in tried if t[0] >= best - 0.02]
    return (sum(t[1] for t in good) / len(good),
            sum(t[2] for t in good) / len(good))


def group_rows(decoded):
    """Group neighbouring rows that show the same broadcast line.

    decoded: {row: [slice_row() result per frame]}; returns the clearest row
    of each group."""
    def agree(r1, r2):
        same = total = 0
        for a, b in zip(decoded[r1], decoded[r2]):
            if a and b:
                total += 10
                same += sum(x == y for x, y in zip(a[0], b[0]))
        return same / total if total else 0

    groups = []
    for row in sorted(decoded):
        if groups and row == groups[-1][-1] + 1 and \
                max(agree(other, row) for other in groups[-1]) > SAME_LINE:
            groups[-1].append(row)
            continue
        groups.append([row])

    def clarity(row):
        got = [g[1] if g else 0 for g in decoded[row]]
        return sum(got) / len(got)
    return [max(g, key=clarity) for g in groups]


def check_blocks(frames, width, rows, params):
    """Assemble the stream like main.py; return (good, all) blocks."""
    stream = bytearray()
    for fr in frames:
        for r in rows:
            stream += slice_line(fr[r * width:(r + 1) * width], params) or b""
    good = total = 0
    pos = stream.find(b"\x56\xAE")
    while pos >= 0:
        if pos + 4 > len(stream):
            break
        size = (1 << (stream[pos + 3] & 15)) + 7
        if stream[pos + 2] != 0xFF and size <= 519 \
                and pos + size <= len(stream):
            block = stream[pos:pos + size]
            total += 1
            good += (sum(block[2:-2]) & 0xFFFF) == (block[-2] | block[-1] << 8)
        pos = stream.find(b"\x56\xAE", pos + 2)
    return good, total


def row_orders(rows):
    """Possible transmission orders: field by field, either field first."""
    if len(rows) == 4:
        a, b, c, d = rows
        return [(a, c, b, d), (b, d, a, c)]
    return [tuple(rows)]


def analyse(frames, width, top_rows):
    """Return a dict with the geometry and the verdict, or None."""
    active = []
    for r in range(top_rows):
        lines = [fr[r * width:(r + 1) * width] for fr in frames]
        lines = [v for v in lines if has_signal(v)]
        if len(lines) >= max(8, len(frames) // 5):
            active.append((r, lines))

    best = None
    for r, lines in active:
        some = lines[::max(1, len(lines) // 60)]
        score, bw, phase = fit_grid(mean_profile(some))
        if best is None or score > best[0]:
            best = (score, r, bw, phase, some)
    if best is None or best[0] < 0.4:
        return None
    _, _, bw, phase, some = best
    bw, phase = refine(some, bw, phase)
    bw, phase = round(bw, 3), round(phase, 1)

    decoded = {}
    for r, lines in active:
        got = [slice_row(fr[r * width:(r + 1) * width], bw, phase)
               for fr in frames]
        if sum(g is not None for g in got) >= 0.6 * len(lines):
            decoded[r] = got
    if not decoded:
        return None
    rows = group_rows(decoded)

    params = SliceParams(bit_width=bw, fixed_start=phase, auto_threshold=True)
    good, total, order = max(
        (check_blocks(frames, width, o, params) + (o,)
         for o in row_orders(rows)), key=lambda v: v[0])
    return {"bit_width": bw, "phase": phase, "rows": rows,
            "data_rows": sorted(decoded), "order": order,
            "good": good, "total": total,
            "complete": good >= 2 and good >= 0.5 * total}


def assemble(frames, width, rows, bw, phase):
    """Read two data lines and place them in the stream: (bytes per frame,
    assembler, stream position -> value known from either copy)."""
    cells = [[slice_row(fr[r * width:(r + 1) * width], bw, phase)
              for r in rows] for fr in frames]
    data = [[v for g in pair for v in (g[0] if g else [None] * 10)]
            for pair in cells]
    recover.DATA_ADR = recover.detect_adr(data)
    asm = recover.Assembler(recover.Timeline(data), collections.Counter())
    truth = recover.known_bytes(list(asm.bodies(asm.run())))
    return data, asm, truth


def faint_models():
    """Models that read a faint second field: [(path, model)]."""
    import estimate
    folder, found = os.path.dirname(estimate.MODEL), []
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if name.endswith(".npz"):
            model = estimate.Model(os.path.join(folder, name))
            if not model.full:
                found.append((os.path.join(folder, name), model))
    return found


def fit_models(frames, width, rows, bw, phase, first):
    """How well each model reads the second field, as recover.py tests it:
    [(share of the known bits read right, path)], the best first."""
    import estimate
    data, asm, truth = assemble(frames, width, rows, bw, phase)
    slots = [None if None in data[f] else t for f, t in enumerate(asm.slot)]
    out = []
    for path, model in faint_models():
        field = estimate.FaintField(model, width, phase, bw, first)
        for fr in frames:
            field.push(fr)
        _, fit, known = estimate.place(field.logits(), slots, truth)
        if known >= 1000:
            out.append((fit, path))
    return sorted(out, reverse=True)


def faint_field(frames, width, rows, bw, phase):
    """Strength (0..1) of the second field's traces, None if untestable.

    Each block is sent twice, so many bytes of the missing field are known
    from the other copy. If the picture still follows those bits after the
    influence of the two visible lines is removed, the field is not gone."""
    data, asm, truth = assemble(frames, width, rows, bw, phase)

    def bits(values):           # 1 = white, with start and stop bits
        return [b for v in values for b in
                [1] + [1 - (v >> i & 1) for i in range(8)] + [0]]

    samples = []                # frame, bit, visible pattern, hidden bits
    for f, t in enumerate(asm.slot):
        if t is None or None in data[f]:
            continue
        top, low = bits(data[f][:10]), bits(data[f][10:])
        hidden = [[truth.get((t + shift) * recover.FRAME_BYTES + 20 + i)
                   for i in range(20)] for shift in (-1, 0)]
        for i in range(10):
            near = [None if v[i + half] is None else bits([v[i + half]])
                    for v in hidden for half in (0, 10)]
            if near == [None] * 4:
                continue
            for k in range(1, 9):
                c = 10 * i + k
                samples.append((f, c, (*top[c - 1:c + 2], *low[c - 1:c + 2]),
                                [n and n[k] for n in near]))
    if len(samples) < 4000:
        return None

    strongest = 0
    for r in range(rows[-1] + 2):
        values = [at(frames[f][r * width:(r + 1) * width], phase + c * bw)
                  for f, c, _, _ in samples]
        groups = collections.defaultdict(list)
        for v, (_, _, pattern, _) in zip(values, samples):
            groups[pattern].append(v)
        mean = {p: sum(v) / len(v) for p, v in groups.items()}
        rest = [v - mean[s[2]] for v, s in zip(values, samples)]
        for which in range(4):
            pairs = [(e, s[3][which]) for e, s in zip(rest, samples)
                     if s[3][which] is not None]
            if len(pairs) < 1000:
                continue
            n = len(pairs)
            me = sum(e for e, _ in pairs) / n
            mb = sum(b for _, b in pairs) / n
            cov = sum((e - me) * (b - mb) for e, b in pairs)
            var = sum((e - me) ** 2 for e, _ in pairs) \
                * sum((b - mb) ** 2 for _, b in pairs)
            if var > 0:
                strongest = max(strongest, abs(cov) / var ** 0.5)
    return strongest


def blended_models():
    """Models that read all four lines of a frame: [(path, model)]."""
    import estimate
    folder, found = os.path.dirname(estimate.MODEL), []
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if name.endswith(".npz"):
            model = estimate.Model(os.path.join(folder, name))
            if model.full:
                found.append((os.path.join(folder, name), model))
    return found


def try_model(model, frames, width, bw, phase, first):
    """(confirmed, all) blocks if the model reads these frames."""
    import estimate
    field = estimate.FaintField(model, width, phase, bw, first)
    for fr in frames:
        field.push(fr)
    stats = collections.Counter()
    _, copies, evidence, _ = recover.read_all_lines(field.logits(), stats)
    blocks = recover.finish(recover.merge(copies), stats, evidence, full=True)
    return (sum(b[2] in ("verified", "corrected") for b in blocks.values()),
            len(blocks))


def separated(found):
    return found[1] >= 5 and found[1] >= 0.5 * found[2]


def find_model(frames, source, width, top_rows, bw, phase, row):
    """The model that separates blended lines best: (path, good blocks, all
    blocks, first row). row: first row in which data was found. The lines can
    begin a row earlier, if that one is too faint to be read."""
    tries = [(path, model, first) for path, model in blended_models()
             for first in (row, row - 1, row + 1)
             if 0 <= first <= top_rows - 8]
    best = None
    while tries:
        for path, model, first in tries:
            if best and best[0] == path and separated(best):
                continue                # its row is already known
            good, total = try_model(model, frames, width, bw, phase, first)
            if best is None or good > best[1]:
                best = path, good, total, first
        # the data may start late: read on until there is enough to test
        more = [] if best[2] >= 20 or len(frames) > 4000 else [
            fr[:top_rows * width] for fr in itertools.islice(source, 900)]
        if not more:
            break
        frames += more
        best = None
    return best


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Analyse a capture and suggest the right tool and settings.")
    ap.add_argument("input")
    ap.add_argument("--width", type=int)
    ap.add_argument("--height", type=int)
    ap.add_argument("--raw-input", action="store_true",
                    help="input is a raw gray8 stream, not a container")
    ap.add_argument("--max-frames", type=int, default=600)
    ap.add_argument("--top-rows", type=int, default=40,
                    help="how many rows from the top to search (default: 40)")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.input):
        ap.error(f"no such file: {args.input}")
    width, height = args.width, args.height
    if not args.raw_input:
        require_ffmpeg()
        if width is None or height is None:
            probed = probe_dimensions(args.input)
            if probed is None:
                ap.error("ffprobe cannot read this file as a video")
            width, height = probed
    if width is None or height is None:
        ap.error("--width/--height required for --raw-input")

    top_rows = min(args.top_rows, height)
    source = iter_frames(args.input, width, height, args.raw_input)
    frames = [fr[:top_rows * width]
              for fr in itertools.islice(source, args.max_frames)]
    if not frames:
        ap.error("no frames read")
    print(f"analysed     : {len(frames)} frames, {width}x{height}")

    res = analyse(frames, width, top_rows)
    if res is None:
        print("No VideoDat signal found. The data lines may have been cropped "
              "out,\nor the recording starts without them (try a larger "
              "--max-frames).")
        return 1

    rows = res["rows"]
    print(f"bit grid     : {res['bit_width']} px per bit, "
          f"phase {res['phase']} px")
    print(f"data rows    : {', '.join(map(str, res['data_rows']))}")
    print(f"data lines   : {len(rows)} different, clearest in "
          f"row{'s' if len(rows) > 1 else ''} {', '.join(map(str, rows))}")
    print(f"block check  : {res['good']} of {res['total']} complete blocks "
          "have a correct checksum")

    python = os.path.splitext(os.path.basename(sys.executable))[0] or "python"
    quoted = shlex.quote(args.input) if os.name != "nt" else f'"{args.input}"'
    geometry = f"--bit-width {res['bit_width']} --phase {res['phase']}"

    if res["complete"]:
        raw = (f" --raw-input --width {width} --height {height}"
               if args.raw_input else "")
        lines = ",".join(map(str, res["order"]))
        print("\nThe recording is complete: use main.py\n")
        print(f"  {python} main.py {quoted} --lines {lines} {geometry} "
              f"--auto-threshold{raw} -o out")
        if res["good"] < 0.9 * res["total"]:
            print("\nSome blocks are damaged (noisy signal), so files may "
                  "contain errors.")
        return 0

    if len(rows) > 2 and not args.raw_input and top_rows >= 8:
        try:
            found = find_model(frames, source, width, top_rows,
                               res["bit_width"], res["phase"],
                               res["data_rows"][0])
        except ImportError:
            print("\nMore than one field is visible, but the lines cannot be "
                  "read directly. They may be\nblended because the picture was "
                  "scaled. Install numpy and run tune.py again: it\ncan then "
                  "test whether recover.py --estimate separates them.")
            return 1
        if found and separated(found):
            path, good, total, first = found
            print(f"separation   : {good} of {total} blocks have a correct "
                  f"checksum with {os.path.basename(path)}")
            print("\nBoth fields are there, but neighbouring lines are blended "
                  "(the picture was scaled):\nuse recover.py with the model "
                  "that separates them (needs numpy)")
            try:
                path = os.path.relpath(path)
            except ValueError:
                pass                    # on another drive (Windows)
            path = shlex.quote(path) if os.name != "nt" else f'"{path}"'
            print(f"\n  {python} recover.py {quoted} {geometry} --estimate "
                  f"--model {path} "
                  + (f"--first-row {first} " if first else "") + "-o out")
            return 0

    if res["total"] < 2:
        print("\nToo few blocks in this clip for a certain verdict.")
    if len(rows) == 2 and not args.raw_input:
        # the data may start late: read on until there is enough to test
        for _ in range(4):
            trace = faint_field(frames, width, rows, res["bit_width"],
                                res["phase"])
            more = [] if trace is not None else [
                fr[:top_rows * width] for fr in itertools.islice(source, 900)]
            if not more:
                break
            frames += more
        option, fits = "", None
        print("second field : " + (
            "not enough data blocks to look for it" if trace is None else
            f"{'clear' if trace >= 0.3 else 'weak'} traces (strength "
            f"{trace:.2f})" if trace >= 0.1 else "no traces left"))
        print("\nData is missing between the lines (deinterlaced or converted "
              "video): use recover.py")
        first = res["data_rows"][0]
        if trace is not None and trace >= 0.3:
            try:
                fits = fit_models(frames, width, rows[:2], res["bit_width"],
                                  res["phase"], first)
            except ImportError:
                fits = None
            if fits:
                print("models       : " + ", ".join(
                    f"{os.path.basename(path)} reads {100 * fit:.0f}%"
                    for fit, path in fits) + " of the known bits")
        if trace is not None and trace >= 0.3 and fits is None:
            option = "--estimate " + f"--first-row {first} " * bool(first)
            print("The second field is still faintly visible, so --estimate "
                  "can fill many of the\ngaps (needs numpy). Without it, only "
                  "bytes that were really received are used.")
        elif trace is not None and trace >= 0.3 and fits \
                and fits[0][0] >= MIN_FIT:
            fit, path = fits[0]
            option = "--estimate " + f"--first-row {first} " * bool(first)
            if os.path.basename(path) != "faint-field.npz":
                option += f"--model {quote(path)} "
            print("The second field is still faintly visible, and "
                  f"{os.path.basename(path)} reads it well, so\n--estimate "
                  "can fill many of the gaps. Without it, only bytes that "
                  "were really\nreceived are used.")
        elif trace is not None and trace >= 0.3:
            print("The second field is still faintly visible, but no model "
                  f"reads it well enough yet\n(recover.py needs "
                  f"{100 * MIN_FIT:.0f}%). train_estimate.py can train the "
                  "model again with this\nrecording added (needs PyTorch). "
                  "Put the recordings it learned from (see\nREADME.md) and "
                  "their settings in front, so it keeps fitting them:\n\n"
                  f"  {python} train_estimate.py {quoted} --lines "
                  f"{rows[0]},{rows[1]} {geometry}"
                  + f" --first-row {first}" * bool(first)
                  + " -o models/faint-field.npz")
        elif trace is not None and trace >= 0.1:
            print("The traces of the second field are probably too weak for "
                  "--estimate.")
        print(f"\n  {python} recover.py {quoted} --lines {rows[0]},{rows[1]} "
              f"{geometry} {option}-o out")
        return 0
    if len(rows) == 2:
        print("\nData is missing between the lines. recover.py could handle "
              "this, but it\nneeds a video file instead of a raw stream.")
        return 1
    print(f"\nNo clear recommendation: found {len(rows)} data line(s) per frame. "
          "A complete recording\nhas 4 (main.py), a deinterlaced one 2 "
          "(recover.py). Check the rows listed above.")
    if len(rows) > 2 and not args.raw_input:
        print("If the picture was scaled, the lines may be blended, and no "
              "model fits this recording\nyet. train_estimate.py --all-lines "
              "can make one.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
