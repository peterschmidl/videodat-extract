# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Peter Schmidl
"""End-to-end self test: encode a VideoDat transmission into a raw gray
VBI stream, run main.py on it, and verify the reconstructed file matches.

Encoding is the exact inverse of slicer.slice_line / decode's frame format,
so a successful round trip exercises both halves of the pipeline.

A second test makes an artificial deinterlaced recording and checks recover.py
with and without --estimate. It needs ffmpeg, and numpy for --estimate.
"""
import os
import random
import re
import shutil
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


def wdr_stream(content):
    """The byte stream of a WDR transmission with one file."""
    def block(number, key, payload, code=8):
        head = bytes([0x86, 0x80 | ((number + 1) // 4 % 8) << 4 | code,
                      number & 255, key])
        body = head + payload.ljust((1 << code) - 1, b"\0")
        body += (sum(body) & 0xFFFF).to_bytes(2, "little")
        return b"\x56\xAE" + body

    sof = (bytes(4) + len(content).to_bytes(4, "little") + bytes(4)
           + b"\x08TEST.BIN")
    data = [content[i:i + 255] for i in range(0, len(content), 255)]
    blocks = [block(0, 0, bytes(4) + b"\1\0\2CC", 5), block(1, 2, sof, 5)]
    blocks += [block(i + 2, 4, d) for i, d in enumerate(data)]
    blocks += [block(len(blocks), 3, b"", 3), block(len(blocks) + 1, 1, b"", 3)]
    groups = [blocks[:1], blocks[1:3]] + [blocks[i:i + 4]
                                          for i in range(3, len(blocks), 4)]
    return b"".join(b"".join(g) * 2 for g in groups)


def deinterlaced_video(stream, path):
    """Show only the first field of each frame clearly. The second one of the
    frame before is blended in as weakly as in the 1995 recording."""
    width, height, noise = 854, 16, random.Random(2)
    # brightness of rows 0-4: base, two visible lines, two hidden lines
    rows = [(25, 190, 12, 11, -4), (24, 55, 145, 32, -17),
            (22, -2, 168, -12, 25), (20, 1, 29, -9, 19), (15, -1, -6, 0, -5)]
    frames = [stream[i:i + 40].ljust(40, b"\xFF")
              for i in range(0, len(stream), 40)]
    cell = [int((x - 31) / 8.02) if x >= 31 else 100 for x in range(width)]

    def line(ten_bytes):
        bits = []
        for b in ten_bytes:
            bits += encode_byte_cells(b)[:9] + [0]      # stop bits are dark
        bits += [0] * 10
        v = [bits[min(c, 100)] for c in cell]
        return [sum(v[max(0, x - 2):x + 3]) / 5 for x in range(width)]

    before = b"\xFF" * 40
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray",
         "-s", f"{width}x{height}", "-r", "25", "-i", "-", "-c:v", "ffv1",
         path], stdin=subprocess.PIPE)
    for now in frames:
        parts = [line(v) for v in (now[:10], now[10:20],
                                   before[20:30], before[30:40])]
        picture = bytearray()
        for base, *weights in rows:
            picture += bytes(
                min(255, max(0, int(base + noise.gauss(0, 4) + sum(
                    w * v for w, v in zip(weights, column)))))
                for column in zip(*parts))
        picture += bytes([20]) * (width * (height - len(rows)))
        proc.stdin.write(picture)
        before = now
    proc.stdin.close()
    assert proc.wait() == 0, "ffmpeg failed"


def read_list(path):
    """Entries of .missing.txt / .estimated.txt: {offset: label}."""
    out = {}
    if os.path.exists(path):
        for a, b, label in re.findall(r"^(\d+)-(\d+) ?(\w*)",
                                      open(path).read(), re.M):
            out.update((i, label) for i in range(int(a), int(b) + 1))
    return out


def test_recover():
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        print("recover.py test skipped: ffmpeg not found")
        return
    try:
        import numpy
    except ImportError:
        numpy = None
    content = random.Random(1).randbytes(255 * 60)
    tmp = tempfile.mkdtemp(prefix="vdat_")
    video = os.path.join(tmp, "clip.mkv")
    # the lead-in keeps the header of the file out of the missing field
    deinterlaced_video(b"\xFF" * 5 + wdr_stream(content), video)

    def run(name, *options):
        outdir = os.path.join(tmp, name)
        subprocess.run([sys.executable, "recover.py", video, "-o", outdir,
                        *options], check=True)
        path = os.path.join(outdir, "TEST.BIN")
        got = open(path, "rb").read()
        assert len(got) == len(content), f"{len(got)} bytes"
        return (got, read_list(path + ".missing.txt"),
                read_list(path + ".estimated.txt"))

    got, gaps, notes = run("plain")
    assert gaps and not notes
    assert all(got[i] == v for i, v in enumerate(content) if i not in gaps)
    if numpy is None:
        print("--estimate test skipped: numpy not found")
        return
    got, left, notes = run("estimate", "--estimate")
    # received bytes stay as they are, every other byte is accounted for
    assert all(got[i] == v for i, v in enumerate(content) if i not in gaps)
    assert set(left) | set(notes) == set(gaps) and not set(left) & set(notes)
    assert all(got[i] == content[i] for i, label in notes.items()
               if label != "estimated"), "confirmed byte is wrong"
    right = sum(got[i] == content[i] for i in notes)
    print(f"gaps {len(gaps)}, estimated {len(notes)}, of these correct {right}")
    assert len(notes) > 0.5 * len(gaps) and right > 0.6 * len(notes)
    print("SELFTEST PASSED: recover.py with and without --estimate")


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
    test_recover()
