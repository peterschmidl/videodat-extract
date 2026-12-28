#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Peter Schmidl
"""
Make GIF and JPEG pictures with missing bytes visible.

recover.py writes files with gaps, listed in <name>.missing.txt. Usual programs
show nothing behind the first gap of a picture. This tool finds out how the
data goes on behind each gap, and replaces the file by one that every program
can show. The file as it was received is moved to the folder "damaged" next to
it, and is used again if the tool is called once more.

    python repair_pictures.py out
    python repair_pictures.py out/PHOTO.JPG --size 368x278

Without the names of files, all pictures with gaps in a folder are repaired.

The result is a reconstruction. What was lost is filled in from what is around
it, and parts of the picture can be out of place. --mark shows which pixels
were not received. See damaged_gif.py and damaged_jpeg.py for how it works.
"""

import argparse
import collections
import os
import re
import struct
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

from version import VERSION

# the processes would only get in each other's way
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

try:
    import numpy as np

    import damaged_gif
    import damaged_jpeg
    from repair_pages import KEPT, find_corrections, keep, read_file
except ImportError:
    sys.exit("error: repair_pictures.py needs numpy "
             "(python -m pip install numpy)")

MARK = 255, 0, 255
REACHES = 0.0, 0.3              # tries for JPEG, the better score is taken
COMMENT = b"Reconstruction by repair_pictures.py, parts were not received"
QUALITY = 92                    # of the JPEG pictures written


def write_png(path, pixels):
    """pixels: rows of RGB values"""
    def chunk(name, data):
        return (struct.pack(">I", len(data)) + name + data
                + struct.pack(">I", zlib.crc32(name + data)))
    h, w, _ = pixels.shape
    raw = np.zeros((h, 3 * w + 1), np.uint8)
    raw[:, 1:] = pixels.reshape(h, 3 * w)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n"
                + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw.tobytes(), 9))
                + chunk(b"IEND", b""))


def repaired(data):
    """Was the picture written by this tool?"""
    head = data[:3000]
    return None not in data and COMMENT in bytes(head)


def received_file(folder, name):
    """Path of a file as it was received: a repaired one is in KEPT."""
    path, kept = os.path.join(folder, name), os.path.join(folder, KEPT, name)
    if os.path.isfile(kept) and (not os.path.isfile(path)
                                 or repaired(read_file(path))):
        return kept
    return path


def kind_of(path, data):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".gif" or data[:4] == list(b"GIF8"):
        return "gif"
    if ext in (".jpg", ".jpeg") or data[:3] == [0xFF, 0xD8, 0xFF] \
            or data[6:10] == list(b"JFIF"):
        return "jpeg"
    return None


class Job:
    """A picture and the best result for it so far."""

    def __init__(self, path, data, kind):
        self.path, self.data, self.kind = path, data, kind
        self.name = os.path.basename(path)
        self.note = self.error = self.header = None
        self.pixels = self.received = self.score = None
        self.finished, self.share = False, 1.0

    def prepare(self, jobs, size):
        others = [j for j in jobs if j is not self and j.kind == self.kind]
        if self.kind == "gif":
            data = damaged_gif.complete_header(
                self.data, [j.data for j in others])
            self.header = damaged_gif.Header(data, size, self.data)
            if not self.header.error:
                self.image, gone = damaged_gif.drop_misplaced(
                    self.header.data, self.header.code_size)
                if gone:
                    self.note = f"{gone} misplaced bytes dropped"
        else:
            self.header = damaged_jpeg.Header(
                self.data, size,
                [damaged_jpeg.Header(j.data) for j in others])
        self.error = self.header.error


def repair_gif(header, data, seconds, like=(None, None), examples=()):
    return damaged_gif.decode(header, data, seconds, like, examples)


def repair_jpeg(header, data, reach):
    try:
        return damaged_jpeg.decode(header, data, reach)
    except ValueError as err:
        return str(err)


# ------------------------------------------- pictures that resemble each other

def alike(a, b):
    """How much one picture tells about the other one, in bits per pixel.
    The numbers of the colours need not be the same."""
    count = np.zeros((256, 256))
    np.add.at(count, (a.ravel(), b.ravel()), 1)
    p = count / count.sum()
    q = p.sum(1, keepdims=True) * p.sum(0, keepdims=True)
    return float((p[p > 0] * np.log2(p[p > 0] / q[p > 0])).sum())


def same_colours(a, b):
    return np.mean(np.array(a.header.palette) == b.header.palette) > 0.9


def relatives(job, finished):
    """Finished pictures like this one: (that with other colours, that with the
    same colours). Buttons, for example, often exist in two colours."""
    out = []
    for same in (False, True):
        found = [j for j in finished if j is not job
                 and same_colours(j, job) == same]
        out.append(max(found, key=lambda j: alike(j.pixels, job.pixels),
                       default=None))
    return out


def image_of(job):
    return None if job is None else job.pixels.tobytes()


def with_relatives(pool, jobs, seconds, save):
    """Decode GIF pictures again, with finished ones of the same size as an
    example of what to expect. Returns how many were tried."""
    groups, tasks = collections.defaultdict(list), []
    for job in jobs:
        if job.kind == "gif" and job.pixels is not None:
            h = job.header
            groups[h.width, h.height, h.code_size].append(job)
    for group in groups.values():
        finished = [j for j in group if j.finished]
        for job in group:
            if job.finished and job.received.mean() > 0.9:
                continue
            like = relatives(job, finished)
            if like == [None, None]:
                continue
            examples = []
            for other in finished:
                if other is job or other in like or \
                        not same_colours(other, job):
                    continue
                pair = relatives(other, [j for j in finished if j is not job])
                if [p is None for p in pair] == [p is None for p in like]:
                    examples.append((image_of(other),
                                     tuple(map(image_of, pair))))
            tasks.append((job, pool.submit(
                repair_gif, job.header, job.image, seconds,
                tuple(map(image_of, like)), examples)))
    for job, task in tasks:
        pixels, received, share, done, score = task.result()
        # the scores cannot be compared, they depend on the examples
        if (done, round(share, 2)) >= (job.finished, round(job.share, 2)):
            changed = (pixels != job.pixels).any()
            job.pixels, job.received, job.share = pixels, received, share
            job.finished, job.score = done, score
            if changed:
                save(job)
    return len(tasks)


# -------------------------------------------------------------------- main

def run(jobs, seconds, processes, save):
    """Repair the pictures. save(job) is called for each as soon as there is a
    result, and again if a better one is found."""
    with ProcessPoolExecutor(processes) as pool:
        tasks, left = {}, collections.Counter()
        # JPEG first, it takes only seconds
        for job in sorted(jobs, key=lambda j: j.kind == "gif"):
            if job.error:
                save(job)
            elif job.kind == "gif":
                tasks[pool.submit(repair_gif, job.header, job.image,
                                  seconds)] = job
            else:
                for reach in REACHES:
                    tasks[pool.submit(repair_jpeg, job.header, job.data,
                                      reach)] = job
        for job in tasks.values():
            left[job.path] += 1
        for task in as_completed(tasks):
            job, result = tasks[task], task.result()
            if result is None or isinstance(result, str):
                job.error = result or "no image data"
            elif job.kind == "gif":
                (job.pixels, job.received, job.share, job.finished,
                 job.score) = result
            elif job.score is None or result[2] > job.score:
                job.pixels, job.received, job.score = result
            left[job.path] -= 1
            if not left[job.path]:
                save(job)
        for _ in range(2):
            if not with_relatives(pool, jobs, seconds, save):
                break


def first_passes(pixels, number):
    """An interlaced picture with the rows of the first passes only."""
    pixels = pixels.copy()
    rows, passes = damaged_gif.row_order(len(pixels), True)
    damaged_gif.fill_rows(pixels, rows, pixels.shape[1] * sum(
        p < number for p in passes))
    return pixels


def report(job):
    h, w = job.pixels.shape[:2]
    text = f"{job.name:<20} : {w}x{h}, {100 * job.received.mean():.0f}% received"
    if job.kind == "gif" and not job.finished:
        text += (f", only {100 * job.share:.0f}% of the data read"
                 if job.share < 1 else ", does not fill the picture exactly")
    if job.note:
        text += f", {job.note}"
    print(text, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Make GIF and JPEG pictures with missing bytes visible.")
    ap.add_argument("--version", action="version",
                    version="videodat-extract " + VERSION)
    ap.add_argument("path", nargs="+",
                    help="pictures, or folders written by recover.py")
    ap.add_argument("-o", "--outdir",
                    help="write the repaired pictures to this folder, and "
                         "leave the files as they are (default: replace the "
                         f"files, and keep the old ones in '{KEPT}')")
    ap.add_argument("--size", metavar="WxH",
                    help="size of the picture, if it was lost (only for a "
                         "single picture)")
    ap.add_argument("--seconds", type=float, default=60,
                    help="time limit for each step of a GIF picture "
                         "(default: 60)")
    ap.add_argument("--jobs", type=int,
                    default=max(1, min(8, (os.cpu_count() or 2) // 2)),
                    help="pictures repaired at the same time "
                         "(default: %(default)s)")
    ap.add_argument("--passes", type=int, choices=(1, 2, 3),
                    help="use only the first passes of interlaced GIF "
                         "pictures (every 8th, 4th or 2nd row), if the rows "
                         "between them turn out to be misplaced")
    ap.add_argument("--mark", action="store_true",
                    help="also write <name>.png, which shows the pixels that "
                         "were not received in magenta")
    args = ap.parse_args(argv)

    jobs, context, choices = [], [], {}
    for path in args.path:
        whole = os.path.isdir(path)
        # the other files of the folder help to close gaps in the header
        folder, only = (path, None) if whole else os.path.split(path)
        folder = folder or "."
        kept = os.path.join(folder, KEPT)
        for c in find_corrections(folder):
            choices.update(c["pictures"])
        names = {n for d in (folder, kept) if os.path.isdir(d)
                 for n in os.listdir(d)
                 if os.path.isfile(os.path.join(d, n))
                 and not n.lower().endswith((".txt", ".png", ".wav", ".old"))}
        if not whole and only not in names:
            ap.error(f"no such picture: {path}")
        for name in sorted(names):
            source = received_file(folder, name)
            target = os.path.join(folder, name)
            if any(j.path == target for j in jobs):
                continue
            data = read_file(source)
            kind = kind_of(name, data)
            if kind and len(data) > 13:
                job = Job(target, data, kind)
                job.source = source
                context.append(job)
                if whole and None in data or name == only:
                    jobs.append(job)
            elif name == only:
                ap.error(f"not a GIF or JPEG picture: {path}")
    if not jobs:
        print("no pictures with missing bytes")
        return 1
    size = None
    if args.size:
        found = re.fullmatch(r"(\d+)x(\d+)", args.size)
        if not found or len(jobs) != 1:
            ap.error("--size needs a width and height such as 368x278, and a "
                     "single picture")
        size = int(found[1]), int(found[2])
        if not (0 < size[0] < 65536 and 0 < size[1] < 65536):
            ap.error("--size is out of range")
    for job in jobs:
        job.prepare(context, size)
    if args.outdir:
        os.makedirs(args.outdir, exist_ok=True)

    def save(job):
        if job.pixels is None:
            print(f"{job.name:<20} : {job.error}", flush=True)
            return
        pixels = job.pixels
        if job.kind == "gif":
            passes = args.passes or choices.get(job.name, {}).get("passes")
            if passes and job.header.interlaced:
                pixels = first_passes(pixels, passes)
            data, whole = damaged_gif.encode(job.header, pixels, COMMENT)
            if not whole:
                job.note = "only the first picture of the animation"
            palette = np.array((job.header.palette + [128] * 768)[:768],
                               np.uint8).reshape(-1, 3)
            pixels = palette[pixels]
        else:
            data = damaged_jpeg.encode(damaged_jpeg.planes_of(pixels),
                                       QUALITY, COMMENT)
        path = os.path.join(args.outdir, job.name) if args.outdir \
            else job.path
        folder = os.path.dirname(job.path)
        if not args.outdir and job.source == job.path:
            keep(folder, job.name)
            job.source = os.path.join(folder, KEPT, job.name)
        with open(path, "wb") as f:
            f.write(data)
        if args.mark:
            write_png(path + ".png", np.where(
                job.received[:, :, None], pixels, np.array(MARK, np.uint8)))
        report(job)

    print(f"pictures with gaps: {len(jobs)}; difficult ones take minutes, and "
          "are written again if a better result is found", flush=True)
    run(jobs, args.seconds, args.jobs, save)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
