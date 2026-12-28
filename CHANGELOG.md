# Changes

The version number is in [version.py](version.py); every tool prints it with
`--version`.

## 0.9.0 (2026-12-28)

The first version with a number. Four broadcasts of the WDR Computerclub from
1994 to 1997 have been recovered with it. It is not called 1.0 yet, because no
recording with all four data lines was available to test it.

- `main.py`: the decoder of MultiDec, for complete recordings.
- `recover.py`: for recordings with gaps. It reads deinterlaced recordings,
  those with one field per frame (`--second-field`) and complete ones with
  dropouts (four `--lines`). With `--estimate`, it also reads a faint second
  field or blended lines.
- `tune.py`: finds the right tool and its settings.
- `extract_vdb.py`: unpacks `.VDB` magazines with pages, texts, pictures, sounds
  and music, and corrects estimated letters with a German word list.
- `repair_pages.py`, `repair_pictures.py`: make HTML pages, GIF and JPEG
  pictures with gaps usable. `recover.py` calls them at the end.
- Files of a DVD (`.VOB`, MPEG-2) can be read directly.
