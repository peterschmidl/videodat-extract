# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Peter Schmidl
"""End-to-end self test: encode a VideoDat transmission into a raw gray
VBI stream, run main.py on it, and verify the reconstructed file matches.

Encoding is the exact inverse of slicer.slice_line / decode's frame format,
so a successful round trip exercises both halves of the pipeline.

A second test makes an artificial deinterlaced recording and checks recover.py
with and without --estimate. It needs ffmpeg, and numpy for --estimate.

A third test makes a recording with blended lines, as scaling from 576 to 480
rows does, and checks tune.py and recover.py with the model for all lines. It
needs ffmpeg and numpy.

The last tests pack pictures and a small database and check extract_vdb.py with
intact and damaged copies of them. They need numpy.
"""
import collections
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
import zlib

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


def wdr_stream(content, adr=0x86):
    """The byte stream of a WDR transmission with one file."""
    def block(number, key, payload, code=8):
        head = bytes([adr, 0x80 | ((number + 1) // 4 % 8) << 4 | code,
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
    # brightness of rows 0-4: base, two visible lines, two hidden lines
    rows = [(25, 190, 12, 11, -4), (24, 55, 145, 32, -17),
            (22, -2, 168, -12, 25), (20, 1, 29, -9, 19), (15, -1, -6, 0, -5)]
    write_video(stream, path, 854, 8.02, 31, rows,
                lambda now, before: (now[:10], now[10:20],
                                     before[20:30], before[30:40]))


def blended_video(stream, path, above=0):
    """Both fields, scaled to 480 rows: each row shows two data lines. The last
    line is a mixture of two frames, as in the recording of June 1995.
    above: empty picture rows above the data."""
    # brightness of rows 0-3: base, the four lines from top to bottom, and the
    # last line of the frame before
    rows = [(11, 186, 44, 0, 0, 0), (12, 0, 158, 75, 0, 0),
            (9, 0, 0, 143, 32, 32), (3, 0, 0, 0, 19, 19)]
    write_video(stream, path, 642, 6.155, 19.4, rows,
                lambda now, before: (now[:10], now[20:30], now[10:20],
                                     now[30:40], before[30:40]), above)


def write_video(stream, path, width, bit_width, start, rows, pick, above=0):
    """rows: base brightness and weights of the lines that pick() returns."""
    height, noise = 16, random.Random(2)
    frames = [stream[i:i + 40].ljust(40, b"\xFF")
              for i in range(0, len(stream), 40)]
    cell = [int((x - start) / bit_width) if x >= start else 100
            for x in range(width)]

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
        parts = [line(v) for v in pick(now, before)]
        picture = bytearray([20]) * (width * above)
        for base, *weights in rows:
            picture += bytes(
                min(255, max(0, int(base + noise.gauss(0, 4) + sum(
                    w * v for w, v in zip(weights, column)))))
                for column in zip(*parts))
        picture += bytes([20]) * (width * (height - above - len(rows)))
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


def test_start():
    """A transmission whose first headers fall into the missing field, on a
    data channel with an address below 0x80, as in October 1994."""
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        print("recover.py start test skipped: ffmpeg not found")
        return
    content = random.Random(3).randbytes(255 * 30)
    tmp = tempfile.mkdtemp(prefix="vdat_")
    video = os.path.join(tmp, "clip.mkv")
    # Without a lead-in, only the first copy of block 0 and then block 3 show
    # their headers. The second copy of block 0 and both copies of the file
    # header (block 1), all of them short, are hidden in between.
    deinterlaced_video(wdr_stream(content, adr=0x05), video)
    outdir = os.path.join(tmp, "out")
    subprocess.run([sys.executable, "recover.py", video, "-o", outdir],
                   check=True)
    path = os.path.join(outdir, "TEST.BIN")
    assert os.path.exists(path), "the file header was lost"
    got, gaps = open(path, "rb").read(), read_list(path + ".missing.txt")
    assert len(got) == len(content), f"{len(got)} bytes"
    assert all(got[i] == v for i, v in enumerate(content) if i not in gaps)
    print("SELFTEST PASSED: recover.py at the start of a transmission")


def test_dropped_frames():
    """Each copy of a block lost a frame. Which one is not always known, but
    every frame that shows a header, or a part of one, has a certain place."""
    import recover

    content = random.Random(8).randbytes(255 * 40)
    frames = wrong = sure = 0
    for lead in range(5, 45, 2):
        stream = b"\xFF" * lead + wdr_stream(content)
        whole = [list(stream[i:i + 20].ljust(20, b"\0"))
                 for i in range(0, len(stream), 40)]
        headers = [m.start() for m in re.finditer(b"\x56\xAE\x86", stream)
                   if stream[m.start() + 5] == 4]
        copies = [p for p in headers if stream[p + 4] == 13]
        # the first 20 of 40 bytes are visible, at least three are needed
        shown = {(p + 3) // 40 for p in headers if (p + 3) % 40 <= 20}
        assert len(copies) == 2
        for at in range(20, 250, 40):
            gone = {(p + at) // 40 for p in copies}
            kept = [k for k in range(len(whole)) if k not in gone]
            timeline = recover.Timeline([whole[k] for k in kept])
            place = recover.Assembler(timeline, collections.Counter())
            place.run()
            first = place.slot[0] - kept[0]
            bad = [k for slot, k in zip(place.slot, kept)
                   if slot is not None and slot - first != k]
            frames += len(kept)
            wrong += len(bad)
            sure += len(shown.intersection(bad))
    print(f"dropped frames: {wrong} of {frames} frames at a wrong place, "
          f"{sure} of them with a header")
    assert sure == 0
    print("SELFTEST PASSED: recover.py with dropped frames")


def test_clear_lines():
    """The filter for blurred recordings, on lines with known bytes."""
    try:
        import numpy as np
    except ImportError:
        print("test of the clear lines skipped: numpy not found")
        return
    import estimate
    rnd = random.Random(4)
    truth = [list(rnd.randbytes(20)) for _ in range(1500)]
    width, bit_width, phase = 640, 5.964, 28.2
    cell = ((np.arange(width) - phase) / bit_width + 0.5).astype(int)
    cell[(cell < 0) | (cell > 99)] = 100
    grain, kernel = np.random.default_rng(4), np.ones(9) / 9
    clear, plain = estimate.ClearField(width, phase, bit_width), []
    x = np.round(phase + np.arange(100) * bit_width).astype(int)
    for frame in truth:
        # white is 1, with start and stop bits as in read_lines()
        lines = [np.array([v for b in frame[k:k + 10] for v in
                           [1] + [1 - (b >> i & 1) for i in range(8)] + [0]]
                          + [0], float) for k in (0, 10)]
        a, b = (np.convolve(v[cell], kernel, "same") for v in lines)
        rows = np.stack([a, (a + b) / 2, b, b / 4]) * 180 + 20
        rows += grain.normal(0, 17, rows.shape)
        rows = rows.clip(0, 255).astype(np.uint8)
        clear.push(rows.tobytes())
        line = rows[::2][:, x] >= 110
        plain.append([int(sum((not v[b + 1 + i]) << i for i in range(8)))
                      for v in line for b in range(0, 100, 10)])
    logits = clear.read(plain)

    def wrong(lines):
        pairs = [(v, w) for a, b in zip(lines, truth) for v, w in zip(a, b)
                 if v is not None]
        return sum(v != w for v, w in pairs) / len(pairs), len(pairs) / 30000

    before, better = wrong(plain)[0], wrong(clear.lines(logits))[0]
    rest, kept = wrong(clear.lines(logits, estimate.RECEIVED))
    print(f"clear lines: {before:.2%} of the bytes wrong, filtered "
          f"{better:.2%}, without the {1 - kept:.1%} uncertain ones {rest:.2%}")
    assert better < 0.6 * before and rest < 0.5 * better and kept > 0.8
    print("SELFTEST PASSED: estimate.py with blurred lines")


def test_blended():
    try:
        import numpy  # noqa: F401
    except ImportError:
        print("test of blended lines skipped: numpy not found")
        return
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        print("test of blended lines skipped: ffmpeg not found")
        return
    for above in (0, 2):
        check_blended(above)
    print("SELFTEST PASSED: recover.py with blended lines")


def check_blended(above):
    content = random.Random(4).randbytes(255 * 60)
    tmp = tempfile.mkdtemp(prefix="vdat_")
    video = os.path.join(tmp, "clip.mkv")
    blended_video(b"\xFF" * 5 + wdr_stream(content), video, above)
    text = subprocess.run([sys.executable, "tune.py", video], check=True,
                          stdout=subprocess.PIPE, text=True).stdout
    print(text)
    found = re.search(r"recover\.py .*--bit-width (\S+) --phase (\S+) "
                      r"--estimate --model [\"']?([^\"' ]+)[\"']? "
                      r"(?:--first-row (\d+) )?-o", text)
    assert found, "tune.py does not recognise the blended lines"
    assert int(found[4] or 0) == above, "wrong row"
    outdir = os.path.join(tmp, "out")
    subprocess.run([sys.executable, "recover.py", video, "-o", outdir,
                    "--bit-width", found[1], "--phase", found[2], "--estimate",
                    "--model", found[3], "--first-row", found[4] or "0"],
                   check=True)
    path = os.path.join(outdir, "TEST.BIN")
    got = open(path, "rb").read()
    assert len(got) == len(content), f"{len(got)} bytes"
    left = read_list(path + ".missing.txt")
    notes = read_list(path + ".estimated.txt")
    sure = [i for i in range(len(content))
            if i not in left and notes.get(i) != "estimated"]
    wrong = sum(got[i] != content[i] for i in sure)
    print(f"confirmed {len(sure)} of {len(content)}, wrong {wrong}")
    assert len(sure) > 0.9 * len(content) and not wrong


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


def pack_row(row):
    """One pixel row in the run-length code of the pictures."""
    row = bytes(255 - v for v in row)
    out, plain, i = b"", b"", 0

    def flush():
        nonlocal out, plain
        while plain:
            out += bytes([0x80, len(plain[:255])]) + plain[:255]
            plain = plain[255:]

    while i < len(row):
        run = 1
        while i + run < len(row) and row[i + run] == row[i]:
            run += 1
        pair = row[i:i + 2]
        pairs = 1
        while row[i + 2 * pairs:i + 2 * pairs + 2] == pair:
            pairs += 1
        if row[i] in (0, 255) and run > 2:
            flush()
            run = min(run, 127)
            out += bytes([run if row[i] == 0 else 0x80 + run])
            i += run
        elif pairs > 3:
            flush()
            pairs = min(pairs, 255)
            out += bytes([0, pairs]) + pair
            i += 2 * pairs
        else:
            plain += row[i:i + 1]
            i += 1
    flush()
    return out


def pack_picture(pixels, planes, palette=b"", extra=None):
    """pixels: rows of colour numbers -> picture record. extra: says for each
    row of an even number of pixels whether it gets an additional one."""
    width, height = len(pixels[0]), len(pixels)
    out, before, again = b"", None, 0
    packed = []
    for row in pixels:
        if planes == 255:
            row = bytes(row) + b"\xFF" * (width % 2)
        else:
            padded = list(row) + [0] * (-width % 8)
            row = bytes(sum((padded[x + b] >> p & 1) << 7 - b
                            for b in range(8))
                        for p in range(planes)
                        for x in range(0, len(padded), 8))
        packed.append(row)
    for k, row in enumerate(packed):
        if extra:
            out += pack_row(row) + (b"\x80\x01\xE8" if extra(k) else b"")
            continue
        if row == before:
            continue
        before, again = row, 0
        while k + again + 1 < height and packed[k + again + 1] == row:
            again += 1
        out += (bytes([0, 0, 255, again]) if again else b"") + pack_row(row)
    head = b"VDPC" + bytes([1, planes]) + struct.pack("<HH", width, height)
    if planes == 255:
        head += struct.pack("<HH", 16, 240) + palette
    return head + out


def make_database():
    """A magazine with one page: text, two pictures, sound and their index."""
    rnd = random.Random(3)
    palette = bytes(v >> 2 for c in range(16, 256)
                    for v in (c, 255 - c, c * 7 & 255))
    photo = [[16 + (x * 2 + y + rnd.randrange(9)) % 230 for x in range(121)]
             for y in range(90)]
    drawing = [[(x // 9 + y // 7) % 16 if 20 < y < 50 else 15
                for x in range(100)] for y in range(60)]
    text = "Gr\u00fc\u00dfe aus K\u00f6ln\n" + "\n".join(
        f"Zeile {i} mit etwas Text darin" for i in range(20))
    samples = bytes(128 + (i % 50) for i in range(3000))
    sound = (b"Creative Voice File\x1A\x1A\0\x14\x01\x1F\x11\x09"
             + (len(samples) + 12).to_bytes(3, "little")
             + struct.pack("<IBBHI", 11025, 8, 1, 0, 0) + samples + b"\0")

    strings = b"weiter\0\0"
    tree = b""
    for follow, child, kind, spec, box in (
            (-257, 1, 0x14, b"\0\1\x17\x85", (7, 7, 626, 424)),
            (2, -1, 0x1A, struct.pack("<H", 2) + struct.pack(">H", 16 + 36),
             (538, 401, 88, 23)),
            (3, -1, 0x26, struct.pack("<HH", 3, 0), (6, 4, 273, 390)),
            (0, -1, 0x2A, struct.pack("<H", 4) + b"\xFF\xFF",
             (290, 6, 121, 90))):
        tree += struct.pack(">hhhHHH", follow, child, child, kind, 0, 0)
        tree += spec + struct.pack("<hhhh", *box)
    page = (b"VR" + struct.pack("<H", 16 + len(strings)) + bytes(12)
            + strings + tree)

    records = [(6, 0, sound), (2, 0x01000000, page),
               (3, 0x01400000, text.replace("\n", "\r").encode("cp437")),
               (4, 0, pack_picture(photo, 255, palette)),
               (5, 0, pack_picture(drawing, 4)),
               (1, 0x00100000, struct.pack("<II", 1, 2))]
    data, offsets = b"", {}
    for number, flags, content in records:
        offsets[number] = len(data)
        data += struct.pack("<IHHI", len(content), 0, number, flags) + content
        data += bytes(-len(data) % 16)
    index = b"GS\x01" + b"".join(offsets[n].to_bytes(3, "little")
                                 for n in range(1, 7))
    return data, index, offsets, photo, drawing, text, samples


def read_png(path):
    """Rows of palette numbers of an uncompressed-filter PNG."""
    data = open(path, "rb").read()
    width, height = struct.unpack(">II", data[16:24])
    at, body = 8, b""
    while at < len(data):
        size = int.from_bytes(data[at:at + 4], "big")
        if data[at + 4:at + 8] == b"IDAT":
            body += data[at + 8:at + 8 + size]
        at += size + 12
    raw = zlib.decompress(body)
    return [list(raw[y * (width + 1) + 1:(y + 1) * (width + 1)])
            for y in range(height)]


def test_row_lengths():
    """Photos with an additional pixel in no, in some and in all rows."""
    try:
        import numpy as np
    except ImportError:
        print("test of row lengths skipped: numpy not found")
        return
    import extract_vdb

    class Damaged:
        pass

    rnd = random.Random(5)
    photo = [[16 + (x + 2 * y + rnd.randrange(9)) % 230 for x in range(300)]
             for y in range(70)]
    for name, extra in (("no", lambda k: False), ("some", lambda k: k % 3),
                        ("all", lambda k: True)):
        data = bytearray(pack_picture(photo, 255, bytes(720), extra))
        sure = np.ones(len(data))
        for at in range(800, len(data) - 8, 400):
            data[at:at + 5], sure[at:at + 5] = bytes(5), 0
        for share in (sure, np.ones(len(data))):
            record = Damaged()
            record.sure = share
            record.data = bytes(data) if share is sure else pack_picture(
                photo, 255, bytes(720), extra)
            got = extract_vdb.Picture(record).image
            right = (got == np.array(photo)).mean()
            print(f"additional pixel in {name} rows"
                  f"{', damaged' if share is sure else ''}: {right:.1%} right")
            assert right > 0.9 if share is sure else right == 1
    print("SELFTEST PASSED: extract_vdb.py with different row lengths")


def test_picture_version():
    """A damaged version number must not select the wrong format."""
    try:
        import numpy as np
    except ImportError:
        print("test of picture versions skipped: numpy not found")
        return
    import extract_vdb

    class Damaged:
        pass

    rnd = random.Random(6)
    photo = [[100 + (x + y) // 3 + rnd.randrange(9) for x in range(200)]
             for y in range(60)]
    new = pack_picture(photo, 255, bytes(720))
    old = bytearray(new[:734])          # the same picture as version 0
    old[4] = 0
    for v in (v for row in photo for v in row):
        old += bytes([0xC1, v]) if v >= 0xC0 else bytes([v])
    for data, version in (new, 1), (old, 0):
        data, sure = bytearray(data), np.ones(len(data))
        for at in range(760, len(data) - 8, 60):
            data[at:at + 3], sure[at:at + 3] = bytes(3), 0
        data[4], sure[4] = 0, 0.8       # estimated as 0 in both cases
        record = Damaged()
        record.data, record.sure = bytes(data), sure
        picture = extract_vdb.Picture(record)
        assert picture.version == version, picture.version
    print("SELFTEST PASSED: extract_vdb.py with a damaged version number")


def test_damaged_headers():
    """Wrong bits in record headers, a lost width and the standard colours."""
    try:
        import numpy as np
    except ImportError:
        print("test of damaged headers skipped: numpy not found")
        return
    import extract_vdb

    rnd = random.Random(7)
    photos = [[[16 + (x + (n + 2) * y + rnd.randrange(9)) % 230
                for x in range(200)] for y in range(60)] for n in range(4)]
    data, offsets = b"", []
    for n, photo in enumerate(photos):
        content = pack_picture(photo, 255, bytes(720))
        offsets.append(len(data))
        data += struct.pack("<IHHI", len(content), 0, n + 1, 0) + content
        data += bytes(-len(data) % 16)
    data, sure = bytearray(data), np.ones(len(data))
    for at in offsets[1:3]:             # one estimated bit is wrong
        data[at + 3], data[at + 9] = 0x80, 0x80
        sure[at:at + 12] = 0.93
    at = offsets[3] + 12
    data[at + 6:at + 9], sure[at + 6:at + 9] = bytes(3), 0

    class Damaged:
        def part(self, start, end):
            return bytes(self.data[start:end]), self.sure[start:end]

    src = Damaged()
    src.data, src.sure = bytes(data), sure
    records = extract_vdb.find_records(src, {})
    assert [r.offset for r in records] == offsets
    assert all(r.kind == "picture" for r in records)
    picture = extract_vdb.Picture(records[3], (), [(200, 60)] * 3)
    assert (picture.width, picture.height) == (200, 60)
    assert (picture.image == np.array(photos[3])).mean() > 0.9
    assert picture.palette[7:9] == [(128,) * 3, (204,) * 3]
    print("SELFTEST PASSED: extract_vdb.py with damaged headers")


def test_lost_header():
    """A misplaced frame can put other bytes where the header of a text should
    be. Its place and number follow from the neighbours."""
    try:
        import numpy as np
    except ImportError:
        print("test of a lost header skipped: numpy not found")
        return
    import extract_vdb

    class Damaged:
        def part(self, start, end):
            return bytes(self.data[start:end]), self.sure[start:end]

    rnd = random.Random(11)
    texts = [bytes(rnd.choice(b"abcdefghij klmn. ") for _ in range(400 + n))
             for n in range(6)]
    data, offsets = b"", []
    for n, text in enumerate(texts):
        offsets.append(len(data))
        data += struct.pack("<IHHI", len(text), 0, n + 1, 0x014 << 20) + text
        data += bytes(-len(data) % 16)
    source = Damaged()
    source.data, source.sure = bytearray(data), np.ones(len(data))
    at = offsets[3]
    source.data[at:at + 12] = b"some letters"
    records = extract_vdb.find_records(source, {})
    assert [(r.offset, r.number, r.kind) for r in records] == [
        (o, n + 1, "text") for n, o in enumerate(offsets)]
    assert all(r.data.startswith(text) for r, text in zip(records, texts))
    print("SELFTEST PASSED: extract_vdb.py with a lost header")


def test_row_above():
    """In an uneven picture with many estimated bytes, a wrong length moves
    the rest of the row. The next rows must be at their right place again."""
    try:
        import numpy as np
    except ImportError:
        print("test of damaged rows skipped: numpy not found")
        return
    import extract_vdb

    class Damaged:
        pass

    rings = (45, 35, 25, 40), (95, 45, 30, 90), (70, 70, 22, 160)
    picture = [[255] + [0] * 149 for _ in range(100)]
    for y, row in enumerate(picture):
        for cx, cy, radius, colour in rings:
            for x in range(150):
                d = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5
                if abs(d - radius) < 2.5 or \
                        d < radius - 8 and (x + y) % 9 < 3:
                    row[x] = colour + int(d) % 3
    data = pack_picture(picture, 255, bytes(720))
    share = []
    for seed in range(2):
        rnd = np.random.default_rng(2 * seed)
        record = Damaged()
        broken, record.sure = bytearray(data), np.ones(len(data))
        for at in range(760, len(data) - 12, 40):
            record.sure[at:at + 10] = 0.85
            for i in range(at, at + 10):
                if rnd.random() < 0.15:
                    broken[i] ^= 1 << rnd.integers(8)
        record.data = bytes(broken)
        same = extract_vdb.Picture(record).image == np.array(picture)
        share.append((same.mean(1) > 0.8).mean())
    print("damaged rows: {:.0%} and {:.0%} at their place".format(*share))
    assert min(share) > 0.9
    print("SELFTEST PASSED: extract_vdb.py with damaged rows")


def test_colours():
    """Gaps in the colour table of a photo are filled from its neighbouring
    pixels. In a drawing, they stay as they are."""
    try:
        import numpy as np
    except ImportError:
        print("test of missing colours skipped: numpy not found")
        return
    import extract_vdb

    class Damaged:
        pass

    rnd = random.Random(10)
    photo = [[16 + (x + 2 * y) % 200 // 4 * 4 + rnd.randrange(20)
              for x in range(200)] for y in range(60)]
    drawing = [[16 + (x // 20 + y // 20) * 7 % 220 for x in range(200)]
               for y in range(60)]
    table = bytes(v for i in range(240)
                  for v in (i // 4, 50 - i // 6, 10 + i // 5))
    for name, pixels in ("photo", photo), ("drawing", drawing):
        record = Damaged()
        record.data = pack_picture(pixels, 255, table)
        record.sure = np.ones(len(record.data))
        want = np.array(extract_vdb.Picture(record).palette)
        data = bytearray(record.data)
        for at in range(14 + 40, 14 + 600, 60):     # four colours each
            data[at:at + 12], record.sure[at:at + 12] = bytes(12), 0
        data[14 + 30] ^= 32                         # estimated, but wrong
        record.sure[14 + 30] = 0.8
        record.data = bytes(data)
        picture = extract_vdb.Picture(record)
        got, used = np.array(picture.palette), np.unique(picture.image)
        worst = abs(got - want)[used].max()
        print(f"missing colours in a {name}: largest error {worst} of 255")
        assert worst < 40 if name == "photo" else worst > 100
    print("SELFTEST PASSED: extract_vdb.py with missing colours")


def test_music():
    """A damaged tune has to keep its length."""
    try:
        import numpy as np
    except ImportError:
        print("test of damaged music skipped: numpy not found")
        return
    import extract_vdb

    class Damaged:
        pass

    def play(data):
        """(events, length and longest pause in ticks) as a player reads it"""
        at, status = int.from_bytes(data[8:10], "little"), 0
        events = length = longest = 0
        while at < len(data):
            wait = 0
            while at < len(data) - 1 and data[at] & 0x80:
                wait = (wait | data[at] & 127) << 7
                at += 1
            wait |= data[at]
            length, longest = length + wait, max(longest, wait)
            at += 1
            if at < len(data) and data[at] & 0x80:
                status = data[at]
                at += 1
            if status == 0xFF:
                break
            events += 1
            at += 1 if status >> 4 in (0xC, 0xD) else 2
        return events, length, longest

    rnd = random.Random(9)
    good = (b"CTMF\1\1" + struct.pack("<HHHH", 56, 72, 48, 96) + bytes(6)
            + bytes([1] * 16) + struct.pack("<HH", 1, 120)).ljust(72, b"\0")
    start, last = len(good), 0
    for _ in range(1500):
        status = 0x90 + rnd.choice((0, 0, 0, 1, 2))
        good += bytes([rnd.choice((0, 0, 6, 12, 12, 24))])
        good += bytes([status] if status != last else [])
        good += bytes([rnd.randrange(40, 80), rnd.choice((0, 90, 127))])
        last = status
    good += b"\0\xFF\x2F\0"

    record = Damaged()
    record.data, record.sure = good, np.ones(len(good))
    assert extract_vdb.repair_music(record) == (good, 0)
    broken = bytearray(good)
    for at in range(start + 60, len(good) - 40, 40):
        record.sure[at:at + 12] = 0.9
        for i in range(at, at + 12):
            if rnd.random() < 0.1:
                broken[i] ^= 1 << rnd.randrange(8)
        if at % 5 == 0:
            broken[at + 20:at + 22] = bytes(2)
            record.sure[at + 20:at + 22] = 0
    record.data = bytes(broken)
    repaired, changed = extract_vdb.repair_music(record)
    want, got = play(good), play(repaired)
    print(f"damaged music: {play(broken)} -> {got}, should be {want}")
    assert changed and got[0] == want[0]
    assert abs(got[1] / want[1] - 1) < 0.1 and got[2] < 128
    print("SELFTEST PASSED: extract_vdb.py with damaged music")


def test_spelling():
    """Wrong bits of estimated letters are corrected; what was received, names,
    abbreviations, numbers and unclear cases stay."""
    import spelling
    speller = spelling.Speller(["Yogeshwar"] * 3)
    # text as it was read (a middle dot is a missing letter), correct text and
    # letters that are estimated although they were read correctly
    for read, right, estimated in (
            ("Dadurcj k\u00f6nnen", "Dadurch k\u00f6nnen", ""),
            ("wird ein-\rgesmtxt.", "wird ein-\rgesetzt.", ""),
            ("wei\u00b7erverar\u00b7eitet", "weiterverarbeitet", ""),
            ("Ranga Yogmshwar", "Ranga Yogeshwar", ""),
            ("im TV um 10:15 Uhr", "im TV um 10:15 Uhr", "TV:15"),
            ("wir k\u00b7nnen das", "wir k\u00b7nnen das", ""),   # e or o umlaut
            ("D\u00b7\u00b7\u00b7\u00b7ch das", "D\u00b7\u00b7\u00b7\u00b7ch das", "")):
        data = read.replace("\u00b7", "\0").encode("cp437")
        sure = [0.0 if a == "\u00b7" else 0.7 if a != b or a in estimated
                else 1.0 for a, b in zip(read, right)]
        got = speller.correct(data, sure).decode("cp437")
        assert got.replace("\0", "\u00b7") == right, (read, got)
    # the same wrong letter, but received
    assert speller.correct(b"Dadurcj das", [1.0] * 11) == b"Dadurcj das"
    # "dass" exists only in the new spelling: one bit from "dasq"
    for words, right in (("old", "dasq"), ("new", "dass")):
        got = spelling.Speller([], words).correct(b"so dasq es", [1.0] * 6
                                                  + [0.7] + [1.0] * 3)
        assert got.decode("cp437") == "so " + right + " es", (words, got)
    print("SELFTEST PASSED: spelling.py corrects estimated letters")


def test_database():
    try:
        import numpy                                            # noqa: F401
    except ImportError:
        print("extract_vdb.py test skipped: numpy not found")
        return
    data, index, offsets, photo, drawing, text, samples = make_database()
    tmp = tempfile.mkdtemp(prefix="vdat_")

    def run(name, content, missing=(), estimated=()):
        folder = os.path.join(tmp, name)
        os.makedirs(folder)
        path = os.path.join(folder, "TEST.VDB")
        with open(path, "wb") as f:
            f.write(content)
        with open(os.path.join(folder, "TEST.IDX"), "wb") as f:
            f.write(index)
        for ending, lines in ((".missing.txt", missing),
                              (".estimated.txt", estimated)):
            if lines:
                with open(path + ending, "w") as f:
                    f.write("\n".join(lines) + "\n")
        subprocess.run([sys.executable, "extract_vdb.py", path], check=True)
        out = os.path.join(folder, "TEST")
        with open(os.path.join(out, "texts", "003.txt"),
                  encoding="utf-8") as f:
            words = f.read()
        with open(os.path.join(out, "index.html"), encoding="utf-8") as f:
            page = f.read()
        return (read_png(os.path.join(out, "pictures", "004.png")),
                read_png(os.path.join(out, "pictures", "005.png")),
                words, page, os.path.join(out, "sounds", "006.wav"))

    a, b, words, page, sound = run("intact", data)
    assert a == photo and b == drawing and words == text + "\n"
    assert 'href="#page-2"' in page and "pictures/004.png" in page
    with wave.open(sound) as f:
        assert f.getframerate() == 11025
        assert f.readframes(f.getnframes()) == samples

    # Losses like those of a deinterlaced recording. The first byte of the
    # photo's width is lost as well.
    rnd = random.Random(4)
    broken, missing, estimated = bytearray(data), [], []
    at = offsets[4] + 12 + 6
    broken[at] = 0
    missing.append(f"{at}-{at}")
    for at in range(offsets[2] + 400, len(data) - 300, 190):
        if -100 < at - offsets[4] < 800:      # header and colour table
            continue
        broken[at:at + 8] = bytes(8)
        missing.append(f"{at}-{at + 7}")
        for i in range(at + 60, at + 80):
            if rnd.random() < 0.1:
                broken[i] = rnd.randrange(256)
        estimated.append(f"{at + 60}-{at + 79} estimated 90%")
    a, b, words, _, _ = run("damaged", bytes(broken), missing, estimated)
    assert len(a) == 90 and len(a[0]) == 121, "wrong size"
    share = [sum(v == w for r, q in zip(got, want) for v, w in zip(r, q))
             / len(want) / len(want[0])
             for got, want in ((a, photo), (b, drawing))]
    print("damaged copy: {:.0%} and {:.0%} of the pixels right".format(*share))
    assert share[0] > 0.85 and share[1] > 0.85 and "\u00b7" in words
    # every word that was corrected is a word of the true text
    import spelling
    with open(os.path.join(tmp, "damaged", "TEST", "corrections.txt"),
              encoding="utf-8") as f:
        fixes = [line.split(" -> ")[1] for line in f.read().split("\n")[2:]
                 if line]
    assert fixes and all(w in text.split() for fix in fixes
                         for w in spelling.WORD.findall(fix)), fixes
    print("SELFTEST PASSED: extract_vdb.py with intact and damaged database")


if __name__ == "__main__":
    main()
    test_recover()
    test_start()
    test_dropped_frames()
    test_clear_lines()
    test_blended()
    test_row_lengths()
    test_picture_version()
    test_damaged_headers()
    test_lost_header()
    test_row_above()
    test_colours()
    test_music()
    test_spelling()
    test_database()
