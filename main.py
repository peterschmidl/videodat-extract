#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Peter Schmidl
# Based on MULTIDEC/BT848.C from MultiDec, Copyright (C) 2000 Espresso,
# itself based on code by Ralph Metzler, Marcus Metzler and Gerd Knorr.
# Ported to Python and modified in 2026.
"""
videodat-extract -- standalone VideoDat decoder.

Reads a video capture that still contains the VideoDat lines, slices the
data out of the configured image rows, and writes both:

  * the raw sliced byte stream      -> <outdir>/VideoDat.raw
  * the reconstructed payload files -> <outdir>/<dir>/<files>

The raw stream corresponds to MultiDec's VD_RAW mode (VideoDat_Flush);
the reconstructed files correspond to its live block decoder.

Input handling:
  - a container (mkv/avi/mp4/...) is decoded to 8-bit grayscale frames
    via ffmpeg; dimensions are probed with ffprobe unless given.
  - a raw grayscale stream can be fed directly with --raw-input
    together with --width/--height.

The capture MUST contain the VideoDat lines as image rows. WDR sent them in
lines 24, 25, 337 and 338, at the top of the picture and not in the vertical
blanking interval (VBI), so a 576-line capture that is not cropped has them.
Use --lines to point at the right rows and tune.py to find them. The default
rows 17 and 18 are those of the original BT848 capture, not broadcast lines.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys

from slicer import SliceParams, slice_line, DEFAULT_BIT_WIDTH
from decode import VideoDatDecoder
from version import VERSION


def require_ffmpeg():
    """Exit with a clear message if ffmpeg/ffprobe cannot be found."""
    missing = [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]
    if missing:
        sys.exit(f"error: {' and '.join(missing)} not found. Install ffmpeg "
                 "and open a new terminal\n(Windows: winget install "
                 "Gyan.FFmpeg), or run this script in WSL.")


def probe_dimensions(path):
    """Return (width, height) via ffprobe, or None on failure."""
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height",
             "-of", "csv=p=0:s=x", path],
            stderr=subprocess.STDOUT,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    # MPEG-2 files, such as those of a DVD, give "720x576x", and there may be
    # warnings in front of it
    size = re.search(r"^(\d+)x(\d+)", out.decode(errors="replace"), re.M)
    return (int(size[1]), int(size[2])) if size else None


def iter_frames(path, width, height, raw_input, start=0):
    """Yield each frame as a `bytes` block of width*height gray samples.

    start: seconds to skip. A raw stream has no frame rate, 25 is assumed; it
    must be a file then, not '-'."""
    frame_size = width * height
    if raw_input:
        src = open(path, "rb") if path != "-" else sys.stdin.buffer
        if start:
            src.seek(int(start * 25) * frame_size)
        proc = None
    else:
        proc = subprocess.Popen(
            ["ffmpeg", "-v", "error",
             *(["-ss", f"{start:.3f}"] if start else []), "-i", path,
             # one output frame per stored frame: the default sync mode
             # duplicates/drops frames, which corrupts the byte stream
             "-fps_mode", "passthrough",
             "-f", "rawvideo", "-pix_fmt", "gray", "-"],
            stdout=subprocess.PIPE,
        )
        src = proc.stdout
    try:
        while True:
            buf = src.read(frame_size)
            if len(buf) < frame_size:
                break
            yield buf
    finally:
        if proc is not None:
            proc.kill()             # the caller may stop before the end
            proc.stdout.close()
            proc.wait()
        elif path != "-":
            src.close()


def parse_lines(spec):
    return [int(x) for x in spec.split(",") if x.strip() != ""]


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Extract VideoDat data from a video capture that "
                    "still contains the VideoDat lines.")
    ap.add_argument("--version", action="version",
                    version="videodat-extract " + VERSION)
    ap.add_argument("input", help="input video file (or raw gray stream / '-')")
    ap.add_argument("-o", "--outdir", default="videodat_out",
                    help="output directory (default: videodat_out)")
    ap.add_argument("--lines", default="17,18",
                    help="comma-separated frame row indices carrying VideoDat "
                         "(default: 17,18)")
    ap.add_argument("--width", type=int, help="frame width in samples")
    ap.add_argument("--height", type=int, help="frame height in lines")
    ap.add_argument("--raw-input", action="store_true",
                    help="input is a raw gray8 stream, not a container")

    # slicer geometry (retune for non-BT848 captures)
    ap.add_argument("--bit-width", type=float, default=DEFAULT_BIT_WIDTH,
                    help=f"samples per bit (default: {DEFAULT_BIT_WIDTH:.4f})")
    ap.add_argument("--phase", type=float, default=None,
                    help="fixed start-bit sample position of byte 0 (skips the "
                         "signal-start search; use with a tuned --bit-width)")
    ap.add_argument("--search-start", type=int, default=100)
    ap.add_argument("--search-end", type=int, default=260)
    ap.add_argument("--search-limit", type=int, default=200)
    ap.add_argument("--start-level", type=int, default=100)
    ap.add_argument("--bit-level", type=int, default=128)
    ap.add_argument("--no-invert", action="store_true",
                    help="disable the final NRZ inversion (XOR 0xff)")
    ap.add_argument("--auto-threshold", action="store_true",
                    help="derive bit threshold per line (AGC) -- recommended "
                         "for real captures")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    if not args.raw_input:
        require_ffmpeg()
    width, height = args.width, args.height
    if (width is None or height is None) and not args.raw_input:
        probed = probe_dimensions(args.input)
        if probed is None:
            ap.error("could not probe dimensions; pass --width and --height")
        width, height = probed
    if width is None or height is None:
        ap.error("--width and --height are required for --raw-input")

    lines = parse_lines(args.lines)
    if max(lines) >= height:
        ap.error(f"line index {max(lines)} >= frame height {height}")

    os.makedirs(args.outdir, exist_ok=True)

    params = SliceParams(
        bit_width=args.bit_width,
        search_start=args.search_start,
        search_end=args.search_end,
        search_limit=args.search_limit,
        start_level=args.start_level,
        bit_level=args.bit_level,
        invert=not args.no_invert,
        auto_threshold=args.auto_threshold,
        fixed_start=args.phase,
    )

    decoder = VideoDatDecoder(args.outdir, verbose=args.verbose)
    raw_path = os.path.join(args.outdir, "VideoDat.raw")
    raw_fp = open(raw_path, "wb")

    frames = 0
    sliced = 0
    misses = 0
    try:
        for frame in iter_frames(args.input, width, height, args.raw_input):
            frames += 1
            for row in lines:
                line = frame[row * width:(row + 1) * width]
                data = slice_line(line, params)
                if data is None:
                    misses += 1
                    continue
                sliced += 1
                raw_fp.write(data)            # raw byte-stream sink
                decoder.feed(data)            # block decoder
    finally:
        raw_fp.close()
        decoder.flush()

    print(f"frames read     : {frames}")
    print(f"lines sliced    : {sliced}  (misses: {misses})")
    print(f"blocks ok / crc : {decoder.blocks_ok} / {decoder.crc_errors}")
    print(f"raw stream      : {raw_path}")
    if decoder.files_written:
        print("files written   :")
        for name, size in decoder.files_written:
            print(f"  - {name} ({size} bytes)")
    else:
        print("files written   : none "
              "(no complete SOF/EOF blocks decoded -- check --lines/geometry)")
    if decoder.last_error:
        print(f"last error      : {decoder.last_error}")

    if sliced == 0:
        print("\nNo lines sliced. The configured rows probably do not carry "
              "VideoDat, or the geometry needs tuning. See README.md.",
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
