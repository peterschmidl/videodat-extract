# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Peter Schmidl
"""End-to-end self test: encode a VideoDat transmission into a raw gray
VBI stream, run main.py on it, and verify the reconstructed file matches.

Encoding is the exact inverse of slicer.slice_line / decode's frame format,
so a successful round trip exercises both halves of the pipeline.
"""
import os
import subprocess
import sys
import tempfile

from slicer import DEFAULT_BIT_WIDTH

WIDTH, HEIGHT, ROW = 2048, 20, 17
STEP = DEFAULT_BIT_WIDTH
START = 110          # sample where the signal begins (must be 100..199)


def encode_byte_cells(d):
    """Return the 10 raw cell levels (start, 8 data LSB..MSB, stop) for byte d.
    Decoder assembles LSB-first then XORs 0xff, so raw A = d ^ 0xff."""
    a = d ^ 0xFF
    cells = [1]                                   # start bit (raw high)
    cells += [(a >> bit) & 1 for bit in range(8)]  # data: first sample = LSB
    cells += [1]                                   # stop bit
    return cells


def encode_group(ten_bytes):
    """Render one 10-byte group to a WIDTH-sample gray scanline."""
    cells = []
    for b in ten_bytes:
        cells += encode_byte_cells(b)
    line = bytearray(WIDTH)
    for x in range(WIDTH):
        if x < START:
            line[x] = 0
            continue
        c = int((x - START) / STEP)
        line[x] = 200 if (c < len(cells) and cells[c]) else 20
    return line


def checksum(adr, sys_, lbn, key, payload, length):
    cs = (adr + sys_ + lbn + key + sum(payload[:length])) & 0xFFFF
    return cs & 0xFF, (cs >> 8) & 0xFF


def make_block(adr, sys_, lbn, key, payload):
    # SYS low nibble 8 -> length 256 -> decoder Lenght = 255
    length = 255
    pl = bytearray(length)
    pl[:len(payload)] = payload[:length]
    csl, csh = checksum(adr, sys_, lbn, key, pl, length)
    return bytes([0x56, 0xAE, adr, sys_, lbn, key]) + bytes(pl) + bytes([csl, csh])


def main():
    content = bytes([(i % 50) + 1 for i in range(100)])

    sot = bytearray(255)
    sot[0] = 15              # date
    sot[4] = 1               # number of files
    sot[6] = 2               # len(GeneralName)
    sot[7:9] = b"CC"
    sot[9] = 0               # len(ExecCommand)
    sot[10] = 0              # len(Kommentar)

    sof = bytearray(255)
    sof[4:8] = (100).to_bytes(4, "little")   # file size
    sof[13:13 + 8] = b"TEST.BIN"

    data = bytearray(255)
    data[:100] = content

    SYS = 0x08  # interleave 0, length code 8
    stream = b"".join([
        make_block(0x01, SYS, 0, 0, sot),   # SOT  LBN0
        make_block(0x01, SYS, 1, 2, sof),   # SOF  LBN1
        make_block(0x01, SYS, 2, 4, data),  # DATA LBN2
        make_block(0x01, SYS, 3, 3, b""),   # EOF  LBN3
        make_block(0x01, SYS, 4, 1, b""),   # EOT  LBN4
    ])

    # chunk into 10-byte groups, one per frame
    groups = [stream[i:i + 10].ljust(10, b"\x00") for i in range(0, len(stream), 10)]

    tmp = tempfile.mkdtemp(prefix="vdat_")
    raw_path = os.path.join(tmp, "stream.gray")
    with open(raw_path, "wb") as f:
        for g in groups:
            frame = bytearray(WIDTH * HEIGHT)
            line = encode_group(g)
            frame[ROW * WIDTH:(ROW + 1) * WIDTH] = line
            f.write(frame)

    outdir = os.path.join(tmp, "out")
    rc = subprocess.call([sys.executable, "main.py", raw_path,
                          "--raw-input", "--width", str(WIDTH),
                          "--height", str(HEIGHT), "--lines", str(ROW),
                          "-o", outdir, "-v"])
    assert rc == 0, f"main.py exited {rc}"

    produced = os.path.join(outdir, "CC", "TEST.BIN")
    assert os.path.exists(produced), f"missing {produced}"
    got = open(produced, "rb").read()
    assert got == content, f"content mismatch: {len(got)} bytes, {got[:8]!r}"
    assert os.path.exists(os.path.join(outdir, "CC", "VideoDat.txt"))
    assert os.path.getsize(os.path.join(outdir, "VideoDat.raw")) > 0

    print("\nSELFTEST PASSED:", produced, len(got), "bytes match")


if __name__ == "__main__":
    main()
