# videodat-extract

A standalone fork of the **VideoDat** decoder from
[MultiDec](https://github.com/denizkoekden/Multi_Dec), extracted from the
Windows/BT848 capture application into a small, dependency-light Python tool.

VideoDat was an analog datacasting system that embedded binary data into a PAL
TV signal, used, among others, by the **WDR Computerclub** to broadcast software
and files. WDR placed the data at the **top of the picture**, in the second and
third line of each field, just below the vertical blanking interval (VBI) and not
inside it. This tool takes a video capture that still contains those lines and
recovers the data.

## Which tool to use

| Your capture | Tool |
|---|---|
| Every VideoDat line survives, in order (both fields, no dropped frames) | `main.py` |
| All four VideoDat lines are there, but the tape has dropouts or frames were lost | `recover.py` with all four lines in `--lines` |
| Deinterlaced and/or frame-rate converted video, e.g. a typical MP4 | `recover.py`, usually with `--estimate` |
| Both fields are there, but the picture was scaled to 480 rows (e.g. 640x480), so neighbouring data lines are blended | `recover.py` with `--estimate` and a model that separates the lines |
| Each frame shows only one field, the two fields in turn (video at 50 frames per second) | `recover.py` with `--second-field` |

Not sure? Run `tune.py` first. It analyses the video and prints the right
command with all settings:

```sh
python tune.py capture.mp4
```

It looks at the first 600 frames (12 to 24 seconds). If the data starts later in
the recording, say where to begin:

```sh
python tune.py capture.mp4 --start 1:30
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

If the recovered files include HTML pages or GIF and JPEG pictures with gaps,
`recover.py` makes them readable at the end, so that the pages can be used with
their links and pictures. The files as they were received are kept in the folder
`damaged`. With `--as-received`, nothing is repaired. The two tools for this,
`repair_pages.py` and `repair_pictures.py`, can also be called for a folder.

## How the tools work together

The way from the video to the readable files. A click on a box opens the script.
The dotted arrows mean that `tune.py` only prints the command to run.

```mermaid
---
config:
  flowchart:
    diagramPadding: 12
    wrappingWidth: 220
---
%% Based on https://gitdiagram.com/peterschmidl/videodat-extract
flowchart TD

video["Captured video"]
tune["Settings finder<br/>[tune.py]"]
main["VideoDat extractor<br/>[main.py]"]
slicer["Line slicer<br/>[slicer.py]"]
decode["Block decoder<br/>[decode.py]"]
recover["File recovery<br/>[recover.py]"]
estimate["Byte estimator<br/>[estimate.py]"]
repair_pictures["Picture repair<br/>[repair_pictures.py]"]
repair_pages["Page repair<br/>[repair_pages.py]"]
extract_vdb["Magazine builder<br/>[extract_vdb.py]"]
spelling["Spelling correction<br/>[spelling.py]"]
damaged_gif["GIF repair<br/>[damaged_gif.py]"]
damaged_jpeg["JPEG repair<br/>[damaged_jpeg.py]"]
vdb["VDB database<br/>(.VDB file)"]

video --> tune
tune -.->|"complete recording"| main
tune -.->|"recording with gaps"| recover
main --> slicer --> decode
main --> vdb
recover --> vdb
recover --> estimate
recover --> repair_pictures
recover --> repair_pages
vdb --> extract_vdb --> spelling
repair_pictures --> damaged_gif
repair_pictures --> damaged_jpeg

click tune "https://github.com/peterschmidl/videodat-extract/blob/master/tune.py"
click main "https://github.com/peterschmidl/videodat-extract/blob/master/main.py"
click slicer "https://github.com/peterschmidl/videodat-extract/blob/master/slicer.py"
click decode "https://github.com/peterschmidl/videodat-extract/blob/master/decode.py"
click recover "https://github.com/peterschmidl/videodat-extract/blob/master/recover.py"
click estimate "https://github.com/peterschmidl/videodat-extract/blob/master/estimate.py"
click extract_vdb "https://github.com/peterschmidl/videodat-extract/blob/master/extract_vdb.py"
click spelling "https://github.com/peterschmidl/videodat-extract/blob/master/spelling.py"
click repair_pages "https://github.com/peterschmidl/videodat-extract/blob/master/repair_pages.py"
click repair_pictures "https://github.com/peterschmidl/videodat-extract/blob/master/repair_pictures.py"
click damaged_gif "https://github.com/peterschmidl/videodat-extract/blob/master/damaged_gif.py"
click damaged_jpeg "https://github.com/peterschmidl/videodat-extract/blob/master/damaged_jpeg.py"

classDef rose fill:#ffe4e6,stroke:#e11d48,stroke-width:1.5px,color:#881337
class tune rose
classDef blue fill:#dbeafe,stroke:#2563eb,stroke-width:1.5px,color:#172554
class main,slicer,decode blue
classDef amber fill:#fef3c7,stroke:#d97706,stroke-width:1.5px,color:#78350f
class recover,estimate amber
classDef mint fill:#dcfce7,stroke:#16a34a,stroke-width:1.5px,color:#14532d
class extract_vdb,spelling,repair_pages,repair_pictures,damaged_gif,damaged_jpeg mint
classDef indigo fill:#e0e7ff,stroke:#4f46e5,stroke-width:1.5px,color:#312e81
class video,vdb indigo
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

Characters of a file name that were not captured are replaced by `_`, unless the
HTML pages contain exactly one link without a file that fits. If two files end up
with the same name, `-2`, `-3` and so on is added to the later ones.

`extract_vdb.py`:

| Output | File |
|---|---|
| The magazine with all pages and working buttons, for the browser | `<outdir>/index.html` |
| Texts and documents (UTF-8) | `<outdir>/texts/*.txt`, `<outdir>/documents/*.txt` |
| Pictures | `<outdir>/pictures/*.png` |
| Sounds; music stays in its original format | `<outdir>/sounds/*.wav`, `*.cmf` |
| Contents that could not be identified, and programme entries | `<outdir>/unknown/*.bin`, `<outdir>/programs/*.bin` |
| Words with estimated letters that were corrected, as read and as corrected | `<outdir>/corrections.txt` |

`repair_pages.py` and `repair_pictures.py` (called by `recover.py`):

| Output | File |
|---|---|
| Each HTML page that had gaps | `<outdir>/<file>` |
| Each GIF or JPEG picture that had gaps, as far as it can be read | `<outdir>/<file>`, or in the folder given with `-o` |
| The page or picture as it was received, and the list of its gaps | `<outdir>/damaged/<file>`, `<outdir>/damaged/<file>.missing.txt` |
| A page corrected by hand that a new run has replaced | `<outdir>/<file>.old` |
| With `repair_pictures.py --mark`: the picture with the parts not received in magenta | `<outdir>/<file>.png` |

## Frame format

```
sync 0x56 0xAE | ADR | SYS(interleave,length) | LBN | KEY | payload | CSL CSH
KEY: 0=SOT 1=EOT 2=SOF 3=EOF 4=DATA
```

Each byte is sent as 10 bits: a start bit (0), 8 data bits with the lowest first,
and a stop bit (1). There are 10 bytes per line and two lines per field.

| Picture | Signal level | Bit value |
|---|---|---|
| white | high (0.93 V) | **0** |
| black | low (0.3 V) | **1** |

Every group of blocks is transmitted twice. The 1995 and 1999 recordings also
carry a second channel (ADR `01`, KEY 5/6) that is not decoded. In the PRO7
variant, the same numbers stand for filler data (5) and a clock (6), so it is
probably the same here.

This is what the four data lines of one broadcast frame look like, here from the
recording of Computerclub from April 1997. Each line is stretched in height, and the colours only
tell the lines apart. Bright is 0, dark is 1:

![The four data lines of one frame as coloured bar patterns, two from the upper and two from the lower field](docs/four-data-lines.png)

These 40 bytes are a piece of an HTML page (`⏎` is a line feed):

| Line | Broadcast line | Bytes |
|---|---|---|
| 1 | 24 | `/FONT></LI` |
| 2 | 25 | `>⏎</UL>⏎⏎<` |
| 3 | 337 | `P><FONT FA` |
| 4 | 338 | `CE="Arial"` |

The row numbers apply only to this video file, which was scaled to 720 rows and
shows one field per frame (see
[One field per frame](#one-field-per-frame---second-field)). In a standard
576-line recording, the four lines are in rows 2, 4, 3 and 5.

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
of the second. These lines are part of the picture, not of the blanking interval,
which WDR already used for teletext, VPS and test signals (see
[Structure of the TV picture](https://web.archive.org/web/20020210134523/http://www.videodat.de/about2.html)).
The signal was designed to survive home video recorders, so VHS tapes can still
contain it.

Channel Videodat, the commercial service on PRO7, used the same line signal on
three lines per field inside the blanking interval, so a 576-line recording does
not contain it. Its packets have four more header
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

- `recover.py --estimate`, `extract_vdb.py` and `repair_pictures.py` need `numpy`
  (`python -m pip install numpy`, or `sudo apt install python3-numpy` on Debian
  and Ubuntu).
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

### How to digitise a tape

- 720x576 pixels, 25 frames per second, with both fields: no scaling, no
  deinterlacing, no cropping at the top. The data is normally in rows 2 to 5,
  counted from 0; some devices shift the picture by a few rows.
- A VBI recording is not needed. WDR VideoDat is
  [not in the blanking interval](#background) but in lines 24, 25, 337 and 338,
  which belong to the 576 picture lines. Many VBI-only recordings even end just
  before these lines. Full-height recordings with more than 576 lines also work, if
  they are not scaled.
- Lossless (FFV1, HuffYUV) if possible, otherwise DV, MPEG-2 at 6 to 8 Mbit/s, as
  on a DVD, or interlaced H.264 at high quality. The `.VOB` files of a DVD can be
  read directly; copy them instead of converting them.
- Switch off the noise reduction of the recorder: it mixes successive pictures, but
  the data is different in each. White must not be clipped.
- Switch off options that drop or insert frames to keep the sound in sync.
- Try one minute first: `tune.py` should find four different data lines.

## Usage: `tune.py`

```sh
python tune.py capture.mkv
# if the data signal starts late:
python tune.py capture.mkv --start 1:30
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

If each frame shows only one field, the frames show the two fields in turn, and
their data lines lie in different rows. `tune.py` then names the rows of both
fields:

```
fields       : one per frame, in turn; data lines in rows 2,5 and in rows 4,7
field order  : rows 2,5 first; the copies of the blocks disagree in 21.4%
               of the bytes received twice, the other way round in 37.0%

Each frame shows only one field (the video was converted to 50 frames per second):
use recover.py, which puts the fields of each frame together again

  python3 recover.py WDR_4_97.mp4 --lines 2,5 --second-field 4,7 --bit-width 9.0 --phase 46.6 -o out
```

To find out which field was sent first, `tune.py` puts the fields together both
ways round and keeps the way in which the two copies of the blocks agree better.
For this it reads up to 3,000 frames. It needs a video file: a raw dump has no
frame rate.

`tune.py` analyses the first 600 frames (`--max-frames`). If the recording
starts without a data signal, say where to begin with `--start`, in seconds or
as `M:SS` or `H:MM:SS`. A raw dump has no frame rate, so 25 frames per second
are assumed. The other tools need no such option: they read the whole recording.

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

If blocks have a wrong checksum or files are missing, use `recover.py` with the
same `--lines`, `--bit-width` and `--phase` (see below).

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
| `--second-field 4,7` | the data lines of the other field, if each frame shows only one field; `--lines` then gives those of the field sent first (see below) |

The defaults fit an 854x474 capture whose data sits in rows 0 and 2.

A complete capture (see "How to digitise a tape") has all four data lines. Give
them in the order they were sent, as for `main.py`; `tune.py` prints the command:

```sh
python recover.py capture.mkv --lines 0,2,1,3 --bit-width 6.77 --phase 27.5 -o out
```

Everything is sent twice, so a spoilt line or a lost frame can be filled from the
second copy. In tests with a synthetic signal, with 2 % of the lines spoilt or 5 %
of the frames lost, more than 99 % of the file came back and no byte was wrong,
while `main.py` lost most of it. `--estimate` is not used here, as there is no
faint field.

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

## One field per frame (`--second-field`)

Some converters make 50 frames per second out of the 25 interlaced ones: each
field becomes a frame of its own, stretched to the full height. The frames then
show the two fields in turn, and the data lines of the two fields lie in
different rows. Both fields are clear, so nothing has to be estimated:

```sh
python recover.py capture.mp4 --lines 2,5 --second-field 4,7 --bit-width 9.0 --phase 46.6 -o out
```

`recover.py` reads in each frame the field it shows and puts each field sent
first together with the field after it. This gives all 40 bytes of a broadcast
frame. `--estimate` cannot be used with it.

Such recordings can still have many gaps. In the recording from 1997 (see below),
about a quarter of the frames is missing, and the capture repeats fields at
irregular times to make up for the time. The time at which a frame was shown
tells which broadcast frame it is, but only to within a few frames. The block
headers fix where the frames with a header belong. For the frames between two
headers, `recover.py` tries the possible arrangements, together with the frames
that hold the other copy of the same blocks, and keeps the one in which both
copies agree best and which fits the times. Then it looks for places for the
frames and single fields that were left over. A frame that another arrangement,
almost as good, puts somewhere else is left out, and its bytes count as missing.
`recover.py` prints how many frames that affects:

```
placement    : 30280 frames and single fields placed, 2720 left out because their place is uncertain
```

## HTML pages with gaps (`repair_pages.py`)

This works for the `.htm` and `.html` files of every recording:

- Lost text is shown as `[...]`. Nothing is guessed.
- A link of which the end was lost is completed if only one file fits.
- A tag is completed if the same place is found elsewhere in the pages. The number
  of lost characters is known exactly, so there is hardly a doubt: in a test with
  gaps made in received pages, a third of the lost characters of tags came back,
  and none was wrong.
- Other broken tags are closed or taken out.

What only a person can tell can be corrected by hand, once. Edit the pages in the
output folder, then save the corrections:

```sh
python repair_pages.py out --save my-recording
```

They are written to `known_fixes/my-recording.json`, and every later run of
`recover.py` applies them. Nothing has to be chosen for this: the corrections are
found by the content of the files, so they are never applied to another broadcast.
If a better run receives more than before, what was received takes precedence. A
page that was edited, but not saved, is kept as `<file>.old` when a new run
replaces it.

The file also has room for names of files that were lost (`names`) and the number
of passes for interlaced pictures (`pictures`), see
[known_fixes/cc-report-160.json](known_fixes/cc-report-160.json).

## Pictures with gaps (`repair_pictures.py`)

GIF and JPEG pictures are compressed. A lost byte spoils everything behind it,
because the place in the picture, the brightness (JPEG) and the meaning of the
codes (GIF) depend on what came before. `repair_pictures.py` finds these out
again from the picture itself:

- JPEG: behind a gap, it looks for the bit at which the data can be read again,
  and puts the piece where its upper edge continues the picture above. Then it
  adjusts the brightness and colour of all pieces to each other.
- GIF: it tries how many pixels a gap may have covered, and keeps what fits best
  with the rows above. Pictures of the same size that are finished serve as an
  example, for instance the same button in another colour.
- Gaps in the file header are closed with what the programs of the time used to
  write, and with the headers of the other pictures in the folder. If the size of
  a JPEG picture was lost, it is found from the picture. If that fails, give it
  with `--size 368x278`.

```sh
python repair_pictures.py out                   # all pictures with gaps
python repair_pictures.py out/BEATE.JPG --mark  # one picture, lost parts marked
```

JPEG pictures take seconds, GIF pictures up to a few minutes (`--seconds` limits
each step). Each picture is written as soon as it is ready, and again if a better
result is found. It gets the name of the damaged one, which is moved to the folder
`damaged`. Calling the tool again starts from the files in this folder.

Interlaced GIF pictures are sent in four passes: every 8th row first, then the
rows between them. If the later rows turn out to be misplaced, `--passes 2` shows
only the first two passes, coarse but clearer. In the 1997 recording, this helps
with `LOGO2.GIF`.

**The result is a reconstruction.** Lost parts are filled in from their
surroundings, and pieces can be out of place. A comment in each file says so. With
`--mark`, a PNG file shows the pixels that were not received in magenta. JPEG
pictures are compressed once more, so use the files in `damaged` for any further
work.

JPEG pictures survive gaps much better than GIF pictures: large GIF drawings with
several gaps often stay unreadable. Of an animated GIF with gaps in the later
pictures, only the first picture is written.

## Worked example: a recording with one field per frame

A 960x720 h264 MP4 (30 minutes, 50 fps) of the WDR Computerclub broadcast of
5 April 1997 (CC Report 160) shows one field per frame. The data signal begins
after 18 seconds, so `tune.py` needs `--start`:

```sh
python tune.py WDR_4_97.mp4 --start 20
python recover.py WDR_4_97.mp4 --lines 2,5 --second-field 4,7 --bit-width 9.0 --phase 46.6 -o out
```

In 1997 the data channel had the address E7. Of the 90,727 frames of the video,
the fields of 32,110 broadcast frames are put together. The transmission consists
of 40 files, HTML pages with their pictures and a program; the newest are dated
14 March 1997:

| File | Size | Received |
|---|---|---|
| `SOFTR03.EXE` | 494,635 bytes | 90.4 % |
| name not received, written as `unnamed-700.JPG` | 47,483 bytes | 91.6 % |
| `INFO01.HTM` | 38,055 bytes | 93.1 % |
| `INFO03.HTM` | 32,130 bytes | 92.0 % |
| `SAN2N.JPG` | 10,543 bytes | 93.1 % |
| `BEATE.JPG` | 8,304 bytes | 91.7 % |
| 34 smaller pages and pictures | 123 to 9,511 bytes | 2.4 to 98.8 % |

There is no `.VDB` in this broadcast: the magazine is now a set of HTML pages for
Netscape Navigator or Internet Explorer, so `extract_vdb.py` is not needed.

For some files, the block with the name and size was lost. They begin behind the
end of the file before, and their type is recognised from the content. The links
in the pages complete three names of which a part was received (`DROEGE.GIF`,
`BLINKG.GIF`, `INFO03.HTM`). If nothing of the name was received, a file is called
`unnamed-` and the number of the block. The order of the files tells what some of
them are: `unnamed-77.GIF`, for example, comes just before `BILD_4ON.GIF`, so it is
`BILD_4OF.GIF`. The corrections file mentioned below gives them these names.

Of the bytes received twice, 1.3 % disagree (in 241 of 2,873 blocks). The texts of
the pages read well, with gaps where nothing was received; in a few places a piece
of text is repeated or left out without a gap. The program is compressed, so it
can only be read up to its first gap: of the ten files packed into `SOFTR03.EXE`
(GoldWave 3.22), only `FILE_ID.DIZ` comes out complete.

The corrections for this broadcast are included
([known_fixes/cc-report-160.json](known_fixes/cc-report-160.json)). They restore the
links and tags of the pages and the names of seven more files. A word was only
added if it is clear and fits the gap to the character; it stands in `[brackets]`.
Open `START.HTM` to read the magazine. 23 links in `INFO05.HTM` lead to pages on the
author's own disk that were not received.

All four JPEG pictures can be recognised: the studio (`SAN2N.JPG`), two portraits
(`BEATE.JPG`, `BAU1A.JPG`) and a screenshot of GoldWave (`unnamed-700.JPG`), with
some damaged or shifted strips. Of the GIF pictures, a portrait (`DROEGE.GIF`), a
globe (`WELT2.GIF`), a small drawing (`ANGEBOTE.GIF`) and several buttons can be
recognised, and `LOGO2.GIF` in outlines. `LOGO1.GIF`, `PLAN.GIF` and the other
buttons cannot be read.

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
- With one field per frame, a few frames still end up in the wrong place. In
  the 1997 recording, five block headers turn up inside the recovered files.
- `repair_pictures.py` often cannot read larger GIF pictures with several gaps.
  It handles baseline JPEG only, without restart markers.
- `extract_vdb.py` has been tested with three real databases (October 1994,
  March and June 1995). Programme entries, monochrome pictures on pages and
  older picture formats are only supported as far as the format description
  goes.
- `main.py`, and `recover.py` with all four lines, have only been tested with
  synthetic signals so far, because no complete real recording was available.
  `selftest.py` covers `tune.py` only for complete recordings and for those with
  blended lines and with one field per frame.

## Files

- `slicer.py`: sample-level front-end (`VBI_decode_line`, `VBI_VDatScan`,
  `VBI_AGC`); the geometry-dependent half, tunable via `SliceParams`.
- `decode.py`: byte-level block decoder + file reconstruction
  (`Work_VideoDat`, `Blockaustausch`, `DecodeBlockz`, …); a faithful port.
- `main.py`: CLI, ffmpeg frame reader, dual output.
- `recover.py`: gap-aware decoder for deinterlaced, frame-converted and scaled
  captures, and for captures with one field per frame.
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
- `repair_pages.py`: makes HTML pages with gaps readable, for `recover.py`.
- `known_fixes/`: corrections made by hand for certain broadcasts, for
  `repair_pages.py`.
- `repair_pictures.py`: makes GIF and JPEG pictures with gaps visible, with
  `damaged_gif.py` and `damaged_jpeg.py`.
- `docs/`: the picture in this README.
- `tune.py`: analyses a capture and suggests the tool and its settings.
- `selftest.py`: tests `main.py`, `recover.py`, `tune.py`, `extract_vdb.py`,
  `spelling.py`, `repair_pages.py` and `repair_pictures.py` with generated signals
  and files.
- `version.py`, [CHANGELOG.md](CHANGELOG.md): the version number, which every tool
  prints with `--version`, and what changed. Please give it if you report a problem.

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
