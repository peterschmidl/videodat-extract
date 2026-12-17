# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Peter Schmidl
# Based on MULTIDEC/BT848.C from MultiDec, Copyright (C) 2000 Espresso,
# itself based on code by Ralph Metzler, Marcus Metzler and Gerd Knorr.
# Ported to Python and modified in 2026.
"""
VideoDat VBI line slicer (front-end).

Port of the sample-level logic from MULTIDEC/BT848.C:
  VBI_decode_line  (the line==17/18 branch, BT848.C:6223)
  VBI_VDatScan     (BT848.C:6287)
  VBI_AGC          (BT848.C:6800)

This is the geometry-dependent half of the pipeline. It turns one VBI
scanline (a 1-D array of 8-bit luminance samples) into 10 data bytes.

Everything here must be matched to the actual capture: the original
assumed the BT848 VBI geometry (2048 samples per line at 35.46895 MHz,
2 MHz data rate -> ~17.73 samples per bit). For a different capture the
SliceParams must be retuned -- see README.md and tools/tune.py.
"""

from dataclasses import dataclass

# Original BT848 / PAL constants (BT848.C:5979, 5968, 5987)
PAL_SAMPLE_RATE_MHZ = 35.46895
VDAT_DATA_RATE_MHZ = 2.0
DEFAULT_BIT_WIDTH = PAL_SAMPLE_RATE_MHZ / VDAT_DATA_RATE_MHZ   # ~17.7345


@dataclass
class SliceParams:
    bit_width: float = DEFAULT_BIT_WIDTH  # samples per bit (the "step")
    search_start: int = 100               # first sample of start-bit search
    search_end: int = 260                 # last sample of start-bit search
    search_limit: int = 200               # start must be found before this
    start_level: int = 100                # luma >= this marks signal start
    bit_level: int = 128                  # luma >= this -> raw bit "1"
    invert: bool = True                   # final XOR 0xff (NRZ inversion)
    auto_threshold: bool = False          # derive bit_level per line (AGC)
    agc_start: int = 120                  # AGC window (BT848.C:6167)
    agc_stop: int = 450
    fixed_start: float = None             # if set, use this start-bit sample
                                          # position directly (skip search)


def _agc_threshold(line):
    """Port of VBI_AGC: per-line threshold = (min+max)/2."""
    lo, hi = 255, 0
    for v in line:
        if v < lo:
            lo = v
        if v > hi:
            hi = v
    return (lo + hi) // 2


def slice_line(line, p):
    """Apply SliceParams `p` to one scanline.

    Returns a 10-byte ``bytes`` object on success, or ``None`` if no
    valid start of signal / start bit was found.
    """
    n = len(line)
    bit_level = p.bit_level
    if p.auto_threshold:
        s, e = max(0, p.agc_start), min(n, p.agc_stop)
        bit_level = _agc_threshold(line[s:e])

    def is_one(idx):
        return idx < n and line[idx] >= bit_level

    step = p.bit_width

    if p.fixed_start is not None:
        # decode on a fixed grid: fixed_start is the start-bit center of
        # byte 0 (used when the geometry is known, e.g. a tuned capture).
        spos = p.fixed_start
    else:
        # --- find start of signal (VBI_decode_line, BT848.C:6225) ---
        pos = p.search_start
        while pos < min(p.search_end, n) and line[pos] < p.start_level:
            pos += 1
        if pos >= p.search_limit:
            return None
        spos = pos + step / 2.0           # fractional sample position

    out = bytearray(10)
    for byte_idx in range(10):
        # start bit must be present (VBI_VDatScan returns -1 otherwise)
        if not is_one(int(spos)):
            return None
        spos += step
        value = 0
        # first sampled data bit -> LSB, last -> MSB (BT848.C:6303)
        for j in range(7, -1, -1):
            if is_one(int(spos)):
                value |= (0x80 >> j)
            spos += step
        # stop bit position is skipped (ignored in the original too)
        spos += step
        if p.invert:
            value ^= 0xFF
        out[byte_idx] = value
    return bytes(out)
