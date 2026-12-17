#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Peter Schmidl
"""
Front-end tuning helper for videodat-extract.

Finds the VideoDat data band in a VBI-preserving capture and derives the
slicer geometry, even for re-scaled/lossy captures where the original
BT848 numbers do not apply. Method:

  1. rank rows by 'decisiveness' (bimodal black/white) to find the band
  2. autocorrelate the band to find the byte period (10 bits)
  3. fold modulo the period to find the start-bit phase
  4. emit a ready-to-run main.py command (--lines / --bit-width / --phase)

Example:
    python tune.py capture.mkv
    python tune.py dump.gray --raw-input --width 854 --height 474
"""
import argparse
import sys

from main import probe_dimensions, iter_frames


def decisiveness(row):
    return sum(1 for v in row if v < 64 or v > 192) / len(row)


def autocorr_period(frames, row, W, maxlag=160):
    acc = [0.0] * (maxlag + 1)
    used = 0
    for fr in frames:
        line = fr[row * W:(row + 1) * W]
        lo, hi = min(line), max(line)
        if hi - lo < 60:
            continue
        mid = (lo + hi) / 2
        s = [v - mid for v in line]
        norm = sum(x * x for x in s) or 1
        used += 1
        for lag in range(2, maxlag + 1):
            acc[lag] += sum(s[i] * s[i + lag] for i in range(W - lag)) / norm
    if not used:
        return None, []
    ac = [a / used for a in acc]
    peaks = [(lag, ac[lag]) for lag in range(3, maxlag)
             if ac[lag] > ac[lag - 1] and ac[lag] >= ac[lag + 1] and ac[lag] > 0.05]
    peaks.sort(key=lambda x: x[1], reverse=True)
    return (peaks[0][0] if peaks else None), peaks[:6]


def find_phase(frames, row, W, period):
    """Fold mod period; the start bit is the cell that is consistently HIGH
    immediately after the consistently-LOW stop cell."""
    P = int(round(period))
    acc = [0.0] * P
    cnt = [0] * P
    for fr in frames:
        line = fr[row * W:(row + 1) * W]
        if max(line) - min(line) < 60:
            continue
        for x in range(W):
            acc[x % P] += line[x]
            cnt[x % P] += 1
    mean = [acc[b] / cnt[b] for b in range(P)]
    # start-bit phase = position of the maximum mean (the always-high cell)
    return max(range(P), key=lambda b: mean[b]), mean


def main(argv=None):
    ap = argparse.ArgumentParser(description="Find VideoDat scanline/geometry.")
    ap.add_argument("input")
    ap.add_argument("--width", type=int)
    ap.add_argument("--height", type=int)
    ap.add_argument("--raw-input", action="store_true")
    ap.add_argument("--max-frames", type=int, default=120)
    ap.add_argument("--top-rows", type=int, default=40,
                    help="how many top rows to consider as the band")
    args = ap.parse_args(argv)

    W, Hh = args.width, args.height
    if (W is None or Hh is None) and not args.raw_input:
        probed = probe_dimensions(args.input)
        if probed is None:
            ap.error("could not probe dimensions; pass --width/--height")
        W, Hh = probed
    if W is None or Hh is None:
        ap.error("--width/--height required for --raw-input")

    frames = []
    for fr in iter_frames(args.input, W, Hh, args.raw_input):
        frames.append(fr)
        if len(frames) >= args.max_frames:
            break
    if not frames:
        ap.error("no frames read")

    # 1. rank rows by mean decisiveness
    rows = min(args.top_rows, Hh)
    scored = []
    for r in range(rows):
        d = sum(decisiveness(fr[r * W:(r + 1) * W]) for fr in frames) / len(frames)
        sp = sum(1 for fr in frames if max(fr[r * W:(r + 1) * W]) - min(fr[r * W:(r + 1) * W]) >= 60)
        scored.append((d, sp, r))
    # require real contrast (band present in most frames), then rank by decisiveness
    need = len(frames) * 0.5
    scored = [s for s in scored if s[1] >= need] or scored
    scored.sort(reverse=True)
    print(f"{len(frames)} frames, {W}x{Hh}")
    print("most data-like rows (decisiveness, frames-with-band, row):")
    for d, sp, r in scored[:6]:
        print(f"  row {r:3}  dec={d:.2f}  band-frames={sp}")

    # for each contrast-bearing candidate row, derive geometry and test-decode,
    # scoring by how many VideoDat syncs (0x56 0xAE) appear in the stream.
    def sync_score(row, phase, bw):
        hits = 0
        for fr in frames:
            line = fr[row * W:(row + 1) * W]
            lo, hi = min(line), max(line)
            if hi - lo < 60:
                continue
            mid = (lo + hi) / 2
            prev = None
            for g in range(int((W - phase) / bw) // 10):
                v = 0
                for i in range(1, 9):
                    x = int(phase + (g * 10 + i) * bw)
                    if x < W and line[x] >= mid:
                        v |= (1 << (i - 1))      # lsb-first
                v ^= 0xFF                         # invert
                if prev == 0x56 and v == 0xAE:
                    hits += 1
                prev = v
        return hits

    best = None
    for _, _, row in scored[:8]:
        period, peaks = autocorr_period(frames, row, W)
        if period is None:
            continue
        bw = period / 10.0
        phase, _ = find_phase(frames, row, W, period)
        score = sync_score(row, phase, bw)
        print(f"  row {row:3}: period={period}px bit_width={bw:.2f} phase={phase} -> {score} sync")
        if best is None or score > best[0]:
            best = (score, row, bw, phase)

    if best is None:
        print("\nNo periodic structure found -- capture may not carry VideoDat.")
        return 1
    score, row, bit_width, phase = best
    print(f"\nbest: row {row}, bit_width {bit_width:.2f}px, phase {phase}px, {score} syncs")

    raw = (f" --raw-input --width {W} --height {Hh}" if args.raw_input else "")
    print("\nSuggested command:")
    print(f"  python main.py {args.input} --lines {row} "
          f"--bit-width {bit_width:.2f} --phase {phase} --auto-threshold{raw} -o out")
    print("\n(If no blocks decode, the capture may be too lossy/short for the "
          "checksum + 8-block voting to recover a complete file.)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
