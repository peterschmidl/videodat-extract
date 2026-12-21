# videodat-extract

A standalone fork of the **VideoDat** decoder from
[MultiDec](https://github.com/denizkoekden/Multi_Dec), extracted from the
Windows/BT848 capture application into a small, dependency-light Python tool.

VideoDat was an analog datacasting system that embedded binary data into a PAL
TV signal, used, among others, by the **WDR Computerclub** to broadcast software
and files. WDR placed the data in the **first two picture lines of each field**,
just below the vertical blanking interval. This tool takes a video capture that
still contains those lines and recovers the data.

## Which tool to use

| Your capture | Tool |
|---|---|
| Every VideoDat line survives, in order (both fields, no dropped frames) | `main.py` |
| Deinterlaced and/or frame-rate converted video, e.g. a typical MP4 | `recover.py`, usually with `--estimate` |
| Both fields are there, but the picture was scaled to 480 rows (e.g. 640x480), so neighbouring data lines are blended | `recover.py` with `--estimate` and a model that separates the lines |

Not sure? Run `tune.py` first. It analyses the video and prints the right
command with all settings:

```sh
python tune.py capture.mp4
```

`main.py` is the port of MultiDec's decoder. It needs an unbroken byte stream:
one missing line and the current block is lost. `recover.py` expects gaps. It
puts the surviving bytes back in their original positions, merges the repeated
copies of each block, and reports exactly which bytes were never captured.

With `--estimate`, `recover.py` also fills gaps from the faint remains of the
second field, if the video still contains them. These bytes are estimates and
are listed separately. `tune.py` suggests the option when it makes sense. It
also tells you which model to use if the data lines are blended.

If the recovered files include a `.VDB`, `extract_vdb.py` unpacks it. It is an
electronic magazine with pages, texts, pictures and sounds:

```sh
python extract_vdb.py out/WDRCC-03.VDB
```

## What they produce

`main.py`:

| Output | File | Origin in MultiDec |
|---|---|---|
| Raw sliced byte stream | `<outdir>/VideoDat.raw` | `VD_RAW` mode / `VideoDat_Flush` |
| Reconstructed payload files | `<outdir>/<dir>/<files>` + `VideoDat.txt` | live block decoder (`VBI_VDAT_DecodeBlockz`) |

`recover.py`:

| Output | File |
|---|---|
| Recovered files, missing bytes written as `0x00` | `<outdir>/<file>` |
| List of the missing byte ranges | `<outdir>/<file>.missing.txt` |
| With `--estimate`: list of the estimated byte ranges and how certain they are | `<outdir>/<file>.estimated.txt` |
| Payload fragment (gaps `0x80`), if the clip contains no start-of-file block | `<outdir>/fragment_LBNxx-yy.bin` |
| Audio preview with interpolated gaps, for fragments and voice files | `<outdir>/*_preview.wav` |

Characters of a file name that were not captured are replaced by `_`.

`extract_vdb.py`:

| Output | File |
|---|---|
| The magazine with all pages and working buttons, for the browser | `<outdir>/index.html` |
| Texts and documents (UTF-8) | `<outdir>/texts/*.txt`, `<outdir>/documents/*.txt` |
| Pictures | `<outdir>/pictures/*.png` |
| Sounds; music stays in its original format | `<outdir>/sounds/*.wav`, `*.cmf` |
| Contents that could not be identified, and programme entries | `<outdir>/unknown/*.bin`, `<outdir>/programs/*.bin` |
| Words with estimated letters that were corrected, as read and as corrected | `<outdir>/corrections.txt` |

## Frame format

```
sync 0x56 0xAE | ADR | SYS(interleave,length) | LBN | KEY | payload | CSL CSH
KEY: 0=SOT 1=EOT 2=SOF 3=EOF 4=DATA
```

Each byte is sent as 10 bits (start bit high, 8 inverted data bits LSB first,
stop bit low), 10 bytes per line, two lines per field. Every group of blocks is
transmitted twice. The 1995 and 1999 recordings also carry a second channel
(ADR `01`, KEY 5/6) that is not decoded. In the PRO7 variant, the same numbers
stand for filler data (5) and a clock (6), so it is probably the same here.

## Background

The WDR VideoDat makers described the system on videodat.de, which is preserved
in the Internet Archive (in German):

- [Start page](https://web.archive.org/web/20011222045841/http://www.videodat.de/index.html)
- [Transmission format](https://web.archive.org/web/20020607184528/http://www.videodat.de/about3.html)
- [Structure of the TV picture](https://web.archive.org/web/20020210134523/http://www.videodat.de/about2.html)
- [History](https://web.archive.org/web/20020201195257/http://www.videodat.de/about.html)

WDR used three formats over the years. This tool only decodes the last one, so
recordings made before October 1993 will not work:

| Period | Format | Data rate | Supported |
|---|---|---|---|
| from January 1986 | small block in the top left corner of the picture | 50 bytes/s | no |
| from about 1988 | 2 bytes per line, two lines per field | 200 bytes/s | no |
| from October 1993 | 10 bytes per line, two lines per field | 1,000 bytes/s | yes |

The current format uses lines 24 and 25 of the first field and lines 337 and 338
of the second. The signal was designed to survive home video recorders, so VHS
tapes can still contain it.

Channel Videodat, the commercial service on PRO7, used the same line signal on
three lines inside the blanking interval. Its packets have four more header
bytes and a scrambled payload, so **this tool cannot decode PRO7 recordings**.
See the related projects below.

## Related projects

- [channel-videodat-decoder](https://github.com/itewreed/channel-videodat-decoder)
  decodes PRO7 recordings (1990 and 1993 variants), but not the WDR format. It
  also includes `vdb_extract.py` for VideoDat databases (`.VDB`). Its description
  of the file format was the basis for `extract_vdb.py` in this repository, which
  is separate code made for damaged files and also reads 256-colour pictures.
- [raspi-teletext](https://github.com/itewreed/raspi-teletext/tree/claude/videodat-encoder-l0e2aj)
  (VideoDat branch) is an encoder for the PRO7 format. It sends VideoDat from a
  Raspberry Pi or simulates a capture.

## Requirements

- Python 3.8+
- `ffmpeg` / `ffprobe` 5.1 or newer on `PATH` (for `-fps_mode`; not needed for
  raw gray input to `main.py`). On Windows, running the scripts in WSL works.

No third-party Python packages, with two exceptions:

- `recover.py --estimate` and `extract_vdb.py` need `numpy` (`python -m pip install numpy`, or
  `sudo apt install python3-numpy` on Debian and Ubuntu).
- `train_estimate.py`, which is only needed to make new models, also needs
  PyTorch.

## Important: the input

The VideoDat lines must be visible in the video, typically as flickering black
and white dashes in the top image rows. Many digitizers crop them out; such a
file contains no data. Best is an **interlaced full-field capture** in which
every data line survives (or a raw 8-bit grayscale dump of those lines, for
`main.py`). From deinterlaced files, part of the data can only be estimated (see
`--estimate` below).

The image rows, the bit width and the position of the first bit differ from
capture to capture. You don't have to work them out yourself: `tune.py` measures
them. (The built-in defaults of `main.py`, rows 17 and 18 with 17.73 samples per
bit, are those of the original BT848 capture card and rarely fit a video file.)

## Usage: `tune.py`

```sh
python tune.py capture.mkv
# or, for a raw gray dump:
python tune.py dump.gray --raw-input --width 768 --height 576
```

Example output:

```
analysed     : 600 frames, 854x474
bit grid     : 8.032 px per bit, phase 33.8 px
data rows    : 0, 1, 2
data lines   : 2 different, clearest in rows 0, 2
block check  : 1 of 86 complete blocks have a correct checksum
second field : clear traces (strength 0.61)

Data is missing between the lines (deinterlaced or converted video): use recover.py
models       : faint-field.npz reads 96% of the known bits
The second field is still faintly visible, and faint-field.npz reads it well, so
--estimate can fill many of the gaps. Without it, only bytes that were really
received are used.

  python3 recover.py WDR.mp4 --lines 0,2 --bit-width 8.032 --phase 33.8 --estimate -o out
```

A complete recording has four different data lines per frame (two fields with
two lines each) and correct checksums; a deinterlaced one has only two lines.
With three or more lines but wrong checksums, the lines are probably blended.
`tune.py` then tries the included models and recommends one if it produces
correct checksums. A row that only shows a weaker copy of the line above it does
not count as a line of its own. If the second field is faintly visible,
`tune.py` tests the included models in the same way as `recover.py` (see below)
and recommends `--estimate` only if one of them fits.
If the recording starts without a data signal, raise `--max-frames` (default
600).

## Usage: `main.py`

```sh
python main.py capture.mkv --lines 0,2,1,3 --bit-width 6.75 --phase 31 --auto-threshold -o out
```

List the rows in transmission order, i.e. field by field: `0,2,1,3`, or
`1,3,0,2` if the fields are swapped. `tune.py` finds out which. The program
prints the number of lines sliced, blocks with correct and wrong checksum, and
the files written.

## Key options (`main.py`)

| Option | Meaning |
|---|---|
| `--lines 0,2,1,3` | image rows carrying VideoDat, counted from 0, in transmission order |
| `--bit-width` | samples per bit (the sampling step) |
| `--phase` | fixed position of the first start bit (skips the signal search) |
| `--auto-threshold` | per-line AGC threshold (recommended for real captures) |
| `--start-level` / `--bit-level` | signal-start and bit-decision luma levels |
| `--no-invert` | disable the NRZ inversion (final XOR 0xFF) |
| `--raw-input --width W --height H` | input is a raw gray8 stream |

## Usage: `recover.py`

```sh
python recover.py capture.mp4 -o out
```

| Option | Meaning |
|---|---|
| `--lines 0,2` | the two data lines; each a row or a weighted mix of rows, e.g. `"0*0.3+1,2+3*0.8-1*0.15"` |
| `--bit-width 8.02` | samples per bit |
| `--phase 35` | position of the first start bit |
| `--adr 86` | address of the data channel in hex (default: detected) |
| `--rate 11025` | sample rate of the audio previews |
| `--estimate` | fill gaps from the faint second field |
| `--model FILE` | model for `--estimate` (default: `models/faint-field.npz`) |
| `--first-row N` | picture row where the data lines begin, for `--estimate` (default: 0, the top row) |

The defaults fit an 854x474 capture whose data sits in rows 0 and 2.

## Estimating the missing field (`--estimate`)

Many deinterlacers do not drop the second field but blend it weakly into the
rows around the data lines. A small neural network can still read most of its
bits. Each estimated byte gets a label in `<file>.estimated.txt`:

| Label | Meaning |
|---|---|
| `verified` | the checksum of the block confirms it |
| `corrected` | the checksum matched after changing one or two uncertain bits |
| `estimated 93%` | not confirmed; about 93 % of the bytes in this range are right |

Bytes that are less than 50 % certain stay missing. Only few blocks can be
confirmed, because the checksum is a plain sum: several wrong bits can cancel
each other out, so a match alone proves little.

This helps with pictures, text and sound, where single wrong bytes do little
harm. Compressed files and programs will usually stay broken.

Received bytes are not changed, with one exception. In a blurred recording, for
example one with a low resolution, neighbouring bits run into each other, and
some bytes of the clear lines are misread as well. `recover.py --estimate` then
reads these lines again with a filter that also looks at the neighbouring bits
and picture rows. Bytes that are still less than 97 % certain count as
estimated. The filter is only used if it makes the two copies of the blocks
agree better.

A model only fits recordings that were converted in a similar way to the ones
it learned from. `recover.py` tests this with bytes it knows from the second
copy of each block, and ignores the model if it does not fit. The included model
learned from two recordings that were converted differently: March 1995
(854x474, described below) and October 1994 (640x480). A model trained on only
one of them read just 70 to 81 % of the bits of the other, too few to be used.
The model trained on both reads 94 % of the March and 92 % of the October
recording, on sections it did not learn from.

If it does not fit another recording, train it again with that recording added
to the ones it learned from, so that it keeps fitting them (a graphics card
helps). `--bit-width` and `--phase`, and if they differ `--lines` and
`--first-row`, take one value for each recording, in the same order:

```sh
python train_estimate.py WDR.mp4 WDR_10_94.mp4 capture.mp4 --lines 0,2 --bit-width 8.032 5.962 8.02 --phase 33.8 28.1 35 -o models/faint-field.npz
```

## Blended lines (scaled recordings)

If a picture with both fields is scaled from 576 to 480 rows, each of the top
rows shows a mixture of two data lines. None of them can be read directly with
certainty, but together they still contain almost everything. A model that
reads all four lines at once separates them again:

```sh
python recover.py capture.mp4 --bit-width 6.155 --phase 22.4 --estimate --model models/blended-lines.npz -o out
```

`--lines` is not used here. If there are other picture rows above the data,
`--first-row` says where the data begins; `tune.py` adds it to the command when
it is needed. The width of the picture does not matter.

Bytes that the model reads with at least 99.9 % certainty count as received; all
others are listed in `<file>.estimated.txt` as described above. If too few
blocks have a correct checksum, `recover.py` says that the model does not fit
and writes no files.

To make such a model for another long recording:

```sh
python train_estimate.py capture.mp4 --all-lines --bit-width 6.155 --phase 22.4 -o models/mine.npz
```

The training needs no finished example. It starts with a rough guess from the
brightness levels and then learns from the blocks whose checksum is correct.

## Usage: `extract_vdb.py`

```sh
python extract_vdb.py out/WDRCC-03.VDB
```

This creates the folder `out/WDRCC-03`. Open its `index.html` in a browser.

| Option | Meaning |
|---|---|
| `-o FOLDER` | output folder (default: name of the `.VDB` without its ending, next to it) |
| `--idx FILE` | the `.IDX` of the database (default: looked up next to it) |
| `--jobs N` | number of pictures to unpack at the same time |
| `--spelling old\|new` | German spelling of the texts, for the correction of estimated letters: `old` (before the reform of 1996, the default) or `new` |
| `--no-correct` | leave the estimated letters of the texts as they are |

Keep the `.IDX`, `.missing.txt` and `.estimated.txt` files next to the `.VDB`.
The tool uses them to find records with a damaged header and to see which bytes
it can trust. In the pictures, a single wrong control byte would garble
everything after it, so the tool looks for the reading in which all rows come
out complete and fit the rows above. With many gaps this takes several minutes.

How damage shows in the result:

- A middle dot (`·`) stands for a character that was never received. In
  `index.html`, uncertain characters are paler.
- Estimated letters are corrected with a German word list (`spelling.py`, see
  `--spelling`). An
  estimated letter is often wrong in a single bit: "Dadurcj" is "Dadurch" with
  one bit turned over. The tool tries the likely misreadings of every uncertain
  letter and keeps the reading that fits the word list and the words found
  undamaged elsewhere in the magazine. It changes a letter only if that
  reading is clearly the most likely one, and fills a gap only if a word lacks
  at most three letters. Received letters, words in capitals and numbers stay
  as they are. In `index.html`, corrected words have a dotted line; the mouse
  shows what was read. `corrections.txt` lists them all. Tested with known
  texts and the damage of the March 1995 recording, the correction repaired
  about half of the damaged words (826 of 1,756) and spoiled one correct word
  for every 24 it repaired. The `.VDB` itself is not changed.
- Pixels that were never received are copied from the row above. Gaps in the
  colour table of a photo are filled with colours that fit the neighbouring
  pixels.
- In a piece of music (`.cmf`), a single wrong byte would make a player fall
  silent for minutes. The tool therefore changes damaged bytes so that the
  events can be read up to the end, and prints how many it changed. Single
  notes can still be wrong. The `.VDB` keeps the original bytes.
- If the size of a picture was not received, the tool tries the sizes of the
  other pictures in the file as well.
- A text whose header is unreadable is recognized by its contents. Other records
  without a readable header are left out. The tool prints how many bytes this
  affects.
- Grey areas on a page stand for texts or pictures that are missing. Small grey
  squares are symbols that were part of the original viewer program.
- Records that were replaced by a newer version but are still in the file are
  saved with `_old` in their name.

Fonts and text sizes are approximations, because the original fonts are not in
the file.

## Worked example: a deinterlaced broadcast recording

The recordings themselves are not part of this repository. The figures below
come from an 854x474 h264 MP4 (45 minutes) of a 1995 WDR Computerclub broadcast
whose data lines survived in the top image rows.

```sh
python recover.py WDR.mp4 --estimate -o out
```

The transmission is named `WDRCC-03` and dated 11 March 1995:

| File | Size | Received | Estimated | Still missing | Expected to be right |
|---|---|---|---|---|---|
| `WDRCC-03.VDB` (container, starts with a voice clip) | 911,872 bytes | 77.1 % | 19.2 % | 3.7 % | about 95 % |
| `WDRCC-03.IDX` | 378 bytes | 54.8 % | 12.4 % | 32.8 % | about 66 % |
| `WDRCC-03.EXE` (LHa self-extracting archive) | 289,858 bytes | 76.4 % | 18.0 % | 5.6 % | about 92 % |

Without `--estimate`, only the bytes in the "Received" column are written and
all others stay missing.

**Why not 100 %?** Compression is not the problem; almost every line decodes
without framing errors. Part of the data is missing from the video:

- Deinterlacing kept only one field per frame clearly, so only 20 of the 40
  bytes sent per frame can be read directly. The other 20 are only faintly
  visible and have to be estimated.
- Converting 25 to 24.486 fps dropped one frame in every 47.6.
- Each block is sent only twice, and the second copy fills only part of the
  gaps of the first.

On a section that was not used for training, the model read 94.7 % of the hidden
bits correctly (92.4 % in the October 1994 recording), and the certainty it
states matched the real error rate within half a percentage point.

From this damaged `.VDB`, `extract_vdb.py` restores 41 of the 45 pages (a few of
them empty or incomplete), 60 texts, 14 pictures, 2 documents and the opening
sound. Most texts read well, with single wrong or missing letters. The photos
are clearly recognisable. The drawings with 16 colours suffer more, because they
are packed more tightly.

Guaranteed complete files still need a capture with **both fields intact**, i.e.
interlaced and at the original 25 fps.

## Worked example: a recording from 1994

A 640x480 h264 MP4 (45 minutes, 25 fps) of the WDR Computerclub broadcast of
October 1994 was deinterlaced like the recording above, but scaled differently.
`tune.py` finds two data lines in rows 0 and 2 and a faint second field, which
the included model reads:

```sh
python recover.py WDR_10_94.mp4 --lines 0,2 --bit-width 5.964 --phase 28.2 --estimate -o out
python extract_vdb.py out/WDRCC-10.VDB
```

In 1994 the data channel had the address 05 instead of 86; `recover.py` finds it
by itself. The transmission is named `WDRCC-10`, the database is dated
19 October 1994:

| File | Size | Received | Estimated | Still missing |
|---|---|---|---|---|
| `WDRCC-10.VDB` | 925,056 bytes | 75.6 % | 21.4 % | 3.0 % |
| index (name not received, written as `____________`) | 765 bytes | 25.4 % | 10.6 % | 64.1 % |
| `WDRCC-10.EXE` (written as `WDRCC-10.E__`) | 165,843 bytes | 77.1 % | 18.6 % | 4.3 % |

This recording is worse than the one from March 1995: it has a lower
resolution, so neighbouring bits run into each other. Of the bytes received
twice, 1.49 % differ in one bit (0.17 % in March). `recover.py` therefore reads
the clear lines again with a filter, which lowers this to 0.28 %.

From this `.VDB`, `extract_vdb.py` restores 52 pages, 73 texts, 20 pictures, the
opening voice clip and a piece of music. About 3 % of the characters in the
texts are missing. Do not expect clean pictures: all but one are easy to
recognize and the text in them is mostly readable, but in some of the large
screenshots, groups of rows are still shifted sideways, and one drawing is
largely destroyed. The index is too damaged to be used, but it is not needed.

## Worked example: a recording with blended lines

A 642x480 h264 MP4 (45 minutes, 25 fps) of the WDR Computerclub broadcast of
June 1995 still contains both fields, but the picture was scaled from 576 to
480 rows. `tune.py` finds three different data lines, none with a correct
checksum, and recommends the model `blended-lines.npz`:

```sh
python recover.py WDR_6_95.mp4 --bit-width 6.155 --phase 22.4 --estimate --model models/blended-lines.npz -o out
python extract_vdb.py out/WDRCC-06.VDB
```

The checksum confirms 93.6 % of all blocks. The transmission is named `WDRCC-06`
and dated 17 June 1995:

| File | Size | Received | Estimated | Still missing |
|---|---|---|---|---|
| `WDRCC-06.VDB` | 836,176 bytes | 98.6 % | 0.8 % | 0.6 % |
| `WDRCC-06.IDX` (written as `WDRCC-0_____`) | 336 bytes | 56.0 % | 7.1 % | 36.9 % |
| `WDRCC-06.EXE` | 229,025 bytes | 95.3 % | 3.0 % | 1.7 % |

The last of the four lines is the weak spot: the conversion also mixed it with
the frame before, so about 13 % of its bits are read wrongly (below 0.02 % in the
other three). Because each block is sent twice at different positions, the
other copy usually fills in. The model was trained on this same recording; these
error rates come from frames that were kept out of the training.

From this `.VDB`, `extract_vdb.py` restores 36 pages, 49 texts, 14 pictures, a
document, a sound and a piece of music. Only 65 of about 27,500 characters in
the texts are missing, and at least 96 % of the pixels of every picture could be
read. The `.EXE` is a compressed archive, so even its few wrong bytes will
probably keep it from unpacking.

## Known limitations

- `recover.py` does not yet handle transmissions made of many small files. A
  640x480 recording from February 1999 (`VDP0299`, HTML pages and GIFs) slices
  well with `--bit-width 6.0 --phase 35.5 --lines "0*0.3+1,2+3*0.8-1*0.15"`, but
  the files are not reconstructed correctly: short last blocks and
  end-of-file blocks change the repeat pattern it relies on.
- The included model for `--estimate` does not fit that 1999 recording. Its
  second field is much fainter.
- Where the two copies of a block disagree, some recovered bytes may be wrong.
  In the 1995 recording this affects about 280 of 4,740 blocks.
- Where a frame was dropped, the headers of the blocks tell `recover.py` how many
  frames are missing between two of them, but not always which ones. Some bytes
  are then written 40 positions too early, although they count as received. In one
  picture that was sent in two versions, this affects about 0.5 % of the bytes.
- `extract_vdb.py` has been tested with three real databases (October 1994,
  March and June 1995). Programme entries, monochrome pictures on pages and
  older picture formats are only supported as far as the format description
  goes.
- `main.py` has only been tested with synthetic signals so far, because no
  complete real recording was available. `selftest.py` covers `tune.py` only
  for recordings with blended lines.

## Files

- `slicer.py`: sample-level front-end (`VBI_decode_line`, `VBI_VDatScan`,
  `VBI_AGC`); the geometry-dependent half, tunable via `SliceParams`.
- `decode.py`: byte-level block decoder + file reconstruction
  (`Work_VideoDat`, `Blockaustausch`, `DecodeBlockz`, …); a faithful port.
- `main.py`: CLI, ffmpeg frame reader, dual output.
- `recover.py`: gap-aware decoder for deinterlaced, frame-converted and scaled
  captures.
- `estimate.py`: reads the faint second field, or all four blended lines, for
  `recover.py --estimate`.
- `models/`: trained models for `estimate.py`.
  - `faint-field.npz` reads a faint second field (trained on the March 1995
    and October 1994 recordings, 854x474 and 640x480).
  - `blended-lines.npz` separates blended lines (trained on the June 1995
    recording, 642x480).
- `train_estimate.py`: makes a model from one or more long recordings.
- `extract_vdb.py`: unpacks a `.VDB` database and rebuilds its pages.
- `spelling.py`: corrects estimated letters of German texts with a word list,
  for `extract_vdb.py`.
- `words/`: German word lists in the spelling before and after the reform of
  1996, from the Debian packages `wogerman` and `wngerman`; see
  [words/README.md](words/README.md).
- `tune.py`: analyses a capture and suggests the tool and its settings.
- `selftest.py`: tests `main.py`, `recover.py`, `tune.py`, `extract_vdb.py` and
  `spelling.py` with generated signals and files.

## Provenance

Logic ported from `MULTIDEC/BT848.C` of MultiDec. Original is Windows-only and
reads a live BT848 capture-card DMA buffer; this fork replaces the capture loop
with a file reader and parameterizes the fixed BT848 geometry. The byte-level
decode follows the original, with two additions: buffered blocks are flushed at
end-of-stream, and directories and files are only created from headers with a
correct checksum. `recover.py`, `extract_vdb.py` and `spelling.py` are new and
not part of MultiDec.

## License

GNU General Public License, version 2 or (at your option) any later version; see
[LICENSE](LICENSE). This is the license of MultiDec, from which the decoder is
derived:

- MultiDec, Copyright (C) 1999-2002 Espresso
- `BT848.C` is based on code by Ralph Metzler and Marcus Metzler (1996-98) and
  Gerd Knorr (1997-98)
- Python port and changes, Copyright (C) 2026 Peter Schmidl
- The word lists in `words/` are Copyright (C) 1996-2002 Heinz Knutzen and
  others, and 1999-2016 Björn Jacke and others, GPL version 2 or later

The program comes without any warranty. The license covers this software only,
not recordings or files extracted with it.
