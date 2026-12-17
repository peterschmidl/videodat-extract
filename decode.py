# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Peter Schmidl
# Based on MULTIDEC/BT848.C from MultiDec, Copyright (C) 2000 Espresso,
# itself based on code by Ralph Metzler, Marcus Metzler and Gerd Knorr.
# Ported to Python and modified in 2026.
"""
VideoDat block decoder.

Faithful Python port of the byte-level VideoDat logic from MultiDec's
MULTIDEC/BT848.C (functions Work_VideoDat, VBI_VDat_Blockaustausch,
VBI_VDAT_DecodeBlockz, VBI_VDat_WriteData, VBI_VDat_Filename,
VBI_VDat_FileSize, VBI_VDAT_SOTInfo, VideoDat_Flush).

This half of the pipeline is sample-rate independent: it consumes the
10-byte-per-VBI-line groups produced by the slicer (see slicer.py) and
reconstructs the transmitted files plus the SOT metadata.

VideoDat frame format (analog datacast used by the WDR Computerclub):
  sync:  0x56 0xAE
  ADR :  address           (0xff = invalid -> resync)
  SYS :  bits 6..4 = interleave, bits 3..0 = length code
  LBN :  logical block number
  KEY :  block type   0=SOT 1=EOT 2=SOF 3=EOF 4=DATA
  ...payload (length-1 bytes, with 56 AE FF byte-destuffing)...
  CSL, CSH:  16-bit additive checksum (low, high)
"""

import os

# length code (SYS & 0x0F) -> payload length, see BT848.C:6342
_LENGTH_TABLE = {0: 1, 1: 2, 2: 4, 3: 8, 4: 16, 5: 32,
                 6: 64, 7: 128, 8: 256, 9: 512}

KEY_SOT = 0   # Start of Transmission
KEY_EOT = 1   # End of Transmission
KEY_SOF = 2   # Start of File
KEY_EOF = 3   # End of File
KEY_DATA = 4  # Data


class Block:
    """Mirror of struct TVDatBlockz."""
    __slots__ = ("KEY", "LBN", "Fehler_Frei", "XDATA", "Lenght")

    def __init__(self):
        self.KEY = 99
        self.LBN = 0
        self.Fehler_Frei = False
        self.XDATA = bytearray(1024)
        self.Lenght = 0


class VideoDatDecoder:
    """Port of the TVDat state machine + block reconstruction."""

    def __init__(self, outdir, verbose=False):
        self.outdir = outdir
        self.current_dir = outdir   # Current_VD_DIR; SOT redirects this
        self.verbose = verbose

        # --- TVDat state machine fields ---
        self.Status = 0
        self.LastKillPos = 0
        self.Interleave = 0
        self.Lenght = 0
        self.Pos = 0
        self.Blockzaehler = 0
        self.eLBN = 0
        self.ADR = 0
        self.SYS = 0
        self.LBN = 0
        self.KEY = 0
        self.XDATA = bytearray(1024)
        self.CSL = 0
        self.CSH = 0
        self.Fehler_Frei = False

        # block ring of 8 (VDATBlockz[8])
        self.blocks = [Block() for _ in range(8)]

        # output file handle for the file currently being written
        self.fp = None
        self.file_name = ""
        self.file_size = 0

        # statistics
        self.blocks_ok = 0
        self.crc_errors = 0
        self.files_written = []
        self.last_error = ""

    # ------------------------------------------------------------------
    # state machine -- port of Work_VideoDat (BT848.C:6319)
    # ------------------------------------------------------------------
    def feed(self, buffer):
        """Feed one 10-byte group (the output of one VBI line slice)."""
        for byte in buffer:
            self._step(byte & 0xFF)

    def _step(self, b):
        st = self.Status
        if st == 0:
            if b == 0x56:
                self.Status = 1
            self.LastKillPos = 0
        elif st == 1:
            self.Status = 2 if b == 0xAE else 0
        elif st == 2:
            self.ADR = b
            self.Status = 3 if b != 0xFF else 0
        elif st == 3:
            self.SYS = b
            self.Interleave = (b & 0x70) >> 4
            self.Lenght = _LENGTH_TABLE.get(b & 0x0F, 1) - 1
            self.Status = 4
        elif st == 4:
            self.LBN = b
            self.Status = 5
        elif st == 5:
            self.KEY = b
            self.Pos = 0
            for i in range(512):
                self.XDATA[i] = 0
            self.Status = 6
        elif st == 6:
            self.XDATA[self.Pos] = b
            self.Pos += 1
            # detect & undo "56 AE FF" byte-stuffing
            if self.XDATA[self.Pos - 1] == 0xFF and self.Pos > 2:
                if (self.XDATA[self.Pos - 2] == 0xAE and
                        self.XDATA[self.Pos - 3] == 0x56 and
                        self.LastKillPos != (self.Pos - 1)):
                    self.Pos -= 1            # drop the stuffed FF
                    self.LastKillPos = self.Pos
            self.Status = 6 if self.Pos < self.Lenght else 7
        elif st == 7:
            self.CSL = b
            self.Status = 8
        elif st == 8:
            self.CSH = b
            self._finish_block()
            self.Status = 0

    def _finish_block(self):
        checksum = (self.ADR + self.SYS + self.LBN + self.KEY +
                    sum(self.XDATA[j] for j in range(self.Lenght))) & 0xFFFF
        self.Fehler_Frei = (self.CSL == (checksum & 0xFF) and
                            self.CSH == ((checksum >> 8) & 0xFF))
        if not self.Fehler_Frei:
            self.crc_errors += 1
        else:
            self.blocks_ok += 1

        if self.KEY <= 4:
            if self.Blockzaehler >= 8:
                self._blockaustausch()
                self.Blockzaehler = 0
            blk = self.blocks[self.Blockzaehler]
            blk.KEY = self.KEY
            blk.LBN = self.LBN
            blk.Fehler_Frei = self.Fehler_Frei
            blk.Lenght = self.Lenght
            blk.XDATA[:self.Lenght] = self.XDATA[:self.Lenght]
            self.Blockzaehler += 1

        if self.KEY == 0:
            self.eLBN = 0

    # ------------------------------------------------------------------
    # error correction -- port of VBI_VDat_Blockaustausch (BT848.C:6433)
    # ------------------------------------------------------------------
    def _blockaustausch(self):
        for i in range(8):
            if not self.blocks[i].Fehler_Frei:
                for j in range(8):
                    if self.blocks[i].LBN == self.blocks[j].LBN:
                        src, dst = self.blocks[j], self.blocks[i]
                        dst.KEY = src.KEY
                        dst.LBN = src.LBN
                        dst.Fehler_Frei = src.Fehler_Frei
                        dst.Lenght = src.Lenght
                        dst.XDATA[:src.Lenght] = src.XDATA[:src.Lenght]
        if self._decode_blockz() == 0:
            for blk in self.blocks:
                blk.KEY = 99

    # ------------------------------------------------------------------
    # block -> file -- port of VBI_VDAT_DecodeBlockz (BT848.C:6453)
    # ------------------------------------------------------------------
    def _decode_blockz(self):
        for i in range(8):
            blk = self.blocks[i]
            if self.eLBN != blk.LBN:
                continue
            # Only create dirs/files from checksum-valid headers, so corrupt
            # blocks from a lossy capture don't spawn garbage names/files.
            if blk.KEY == KEY_SOT:
                if blk.Fehler_Frei:
                    self._sot_info(blk)
                self.eLBN = (self.eLBN + 1) & 0xFF
            elif blk.KEY == KEY_EOT:
                self.eLBN = (self.eLBN + 1) & 0xFF
            elif blk.KEY == KEY_SOF:
                if blk.Fehler_Frei:
                    self.file_name = self._filename(blk)
                    self.file_size = self._filesize(blk)
                    path = os.path.join(self.current_dir, self.file_name)
                    try:
                        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
                        self.fp = open(path, "wb")
                        if self.verbose:
                            print(f"  [SOF] {self.file_name} ({self.file_size} bytes)")
                    except OSError as exc:
                        self.fp = None
                        self.last_error = f"cannot open {path}: {exc}"
                self.eLBN = (self.eLBN + 1) & 0xFF
            elif blk.KEY == KEY_EOF:
                if self.fp is not None:
                    self.fp.close()
                    self.files_written.append((self.file_name, self.file_size))
                    self.fp = None
                self.eLBN = (self.eLBN + 1) & 0xFF
            elif blk.KEY == KEY_DATA:
                if self.fp is not None:
                    self._write_data(blk)
                self.eLBN = (self.eLBN + 1) & 0xFF
        return 0

    # port of VBI_VDat_WriteData (BT848.C:6533)
    def _write_data(self, blk):
        written = self.fp.tell()
        if (written + 255) > self.file_size:
            to_write = self.file_size - written
        else:
            to_write = 255
        if to_write > 0:
            self.fp.write(bytes(blk.XDATA[:to_write]))

    # keep only filesystem-safe characters from a decoded name field
    @staticmethod
    def _safe_name(raw, default):
        keep = []
        for ch in raw:
            if ch.isalnum() or ch in "._- ":
                keep.append(ch)
        name = "".join(keep).strip(" .")
        return name[:64] if name else default

    # port of VBI_VDat_Filename (BT848.C:6501) -- name at XDATA[13..]
    @classmethod
    def _filename(cls, blk):
        name = bytearray()
        for t in range(13):
            c = blk.XDATA[13 + t]
            if c == 0x00:
                break
            name.append(c)
        return cls._safe_name(name.decode("latin-1", "replace"), "VDATFILE")

    # port of VBI_VDat_FileSize (BT848.C:6515) -- LE u32 at XDATA[4..7]
    @staticmethod
    def _filesize(blk):
        return (blk.XDATA[4] | (blk.XDATA[5] << 8) |
                (blk.XDATA[6] << 16) | (blk.XDATA[7] << 24))

    # port of VBI_VDAT_SOTInfo (BT848.C:6550)
    def _sot_info(self, blk):
        x = blk.XDATA
        date = x[0]
        fanz = x[4]
        size_gn = x[6]
        general = self._safe_name(
            x[7:7 + size_gn].decode("latin-1", "replace"), "")
        off = 6 + size_gn + 1
        size_ec = x[off]
        exec_cmd = x[off + 1:off + 1 + size_ec].decode("latin-1", "replace") if size_ec else ""
        off2 = off + size_ec + 1
        size_ko = x[off2]
        comment = x[off2 + 1:off2 + 1 + size_ko].decode("latin-1", "replace") if size_ko else ""

        if general:
            self.current_dir = os.path.join(self.outdir, general)
            try:
                os.makedirs(self.current_dir, exist_ok=True)
            except OSError:
                self.current_dir = self.outdir
        else:
            self.current_dir = self.outdir

        txt = os.path.join(self.current_dir, "VideoDat.txt")
        try:
            with open(txt, "w", encoding="latin-1") as f:
                f.write("***********************************************************************\n\n")
                f.write("                     MultiDecoder - VideoDat\n\n")
                f.write("***********************************************************************\n\n")
                f.write(f"Datum der Sendung             : {date} \n")
                f.write(f"Anzahl der Dateien            : {fanz} \n")
                f.write(f"Name des Verzeichnisses       : {general} \n")
                f.write(f"Auszufuehrendes Kommando      : {exec_cmd} \n")
                f.write(f"Kommentar                     : {comment} \n\n")
        except OSError:
            pass
        if self.verbose:
            print(f"  [SOT] dir='{general}' files={fanz} cmd='{exec_cmd}' comment='{comment}'")

    # ------------------------------------------------------------------
    def flush(self):
        """Decode any blocks still buffered (< 8) at end of stream.

        Enhancement over the original, which only block-decoded in groups
        of 8 from the live stream; for a finite file we must drain the tail.
        """
        if self.Blockzaehler > 0:
            self._blockaustausch()
            self.Blockzaehler = 0
        if self.fp is not None:
            self.fp.close()
            self.files_written.append((self.file_name, self.file_size))
            self.fp = None
