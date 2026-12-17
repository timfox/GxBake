"""Byte order: every GameCube-native file GxBake writes is big-endian, and this checks it.

The GameCube's Gekko CPU is a big-endian PowerPC, and Flipper's GX hardware reads
textures (RGB565/RGB5A3 texels, CMPR colour endpoints, TLUTs), display lists and
vertex arrays as big-endian words. So every format that only exists for the
GameCube is written big-endian, and the port reads it with byte-wise big-endian
loads (port/gc_*.c) or hands it straight to GX.

Two kinds of output are little-endian on purpose, and are listed here so the
exception is explicit rather than an accident:

* PC formats whose specification is little-endian (GoldSrc .mdl/.bsp/.spr/.wad,
  RIFF .wav, Quake .lmp). Xash3D loads them through its LittleLong/LittleShort
  path on every platform, so rewriting them big-endian would break the engine.
* The legacy .gcvid/.gcpcm versions (GCV2, GCPA), written only when asked for
  (--legacy-gcvid), for port builds whose intro player predates GCV3/GCPB.

Three ways the rule is held:

* `pack()` / `Be` below refuse any struct format that is not explicitly '>'.
* tests/test_byteorder.py scans the source: a struct format without an explicit
  byte order ('@', '=' or none: host order) fails anywhere, and a little-endian
  write ('<' pack/pack_into, '<' numpy dtype, int.to_bytes(..., "little")) fails
  in any module not in LE_SPEC_WRITERS.
* `check_bytes()` / `check_tree()` read each GameCube-native file's header and
  fail when it is byte-swapped. `gxbake endian`, `gxbake validate`, `gxbake
  convert` and `gxbake build` run them on what they write.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

BIG = "big"
LITTLE_SPEC = "little (format specification)"
LITTLE_LEGACY = "little (legacy GCV2/GCPA, written only on request)"

# Modules allowed to produce little-endian bytes, and why: PC formats written to their
# specification, the port's two little-endian readers, and in-memory handling of
# little-endian sources. Everything else in gxbake/ that produces multi-byte values
# produces them big-endian; tests/test_byteorder.py fails otherwise.
LE_SPEC_WRITERS: dict[str, str] = {
	"bsp30.py": "GoldSrc BSP v30 is little-endian by specification",
	"radiosity.py": "relit GoldSrc BSP (v30) lumps; .gclm itself is big-endian",
	"studio.py": "GoldSrc studio .mdl is little-endian by specification",
	"studio_slim.py": "GoldSrc studio .mdl is little-endian by specification",
	"models.py": "GoldSrc studio .mdl is little-endian by specification",
	"skeleton.py": "GoldSrc studio .mdl animation data is little-endian by specification",
	"sprite.py": "GoldSrc/Quake .spr is little-endian by specification",
	"particles.py": "GoldSrc .spr is little-endian by specification",
	"sfx.py": "RIFF WAV is little-endian by specification",
	"vsnd.py": "RIFF WAV is little-endian by specification",
	"quake.py": "Quake .lmp/.spr/.mdl are little-endian by specification",
	"vbf.py": "VBF (SRYK) archives are little-endian by specification",
	"media.py": "legacy GCV2/GCPA (legacy=True) for port builds older than the big-endian intro player",
	"gct.py": "host-only encode cache entries (never staged); .gct itself is big-endian",
	"project.py": "magic comparison against a little-endian source header (Quake BSP version)",
	"camera.py": "reads little-endian sources; .gcam itself is big-endian",
	"archives.py": "magic comparison against a little-endian source header (VPK signature)",
	"consoletex.py": "decodes PS1 15-bit colours (little-endian source data) in memory",
	"matpreview.py": "binary glTF (.glb) is little-endian by specification; a host-side preview, never staged",
	"source_bsp.py": "rebuilds a little-endian LZMA-alone header in memory to decompress Source lumps",
}

# Extension -> byte order, for every file type GxBake stages for the port.
FORMATS: dict[str, str] = {
	".gct": BIG, ".gsk": BIG, ".gsv": BIG, ".gcam": BIG, ".gclm": BIG, ".gxm": BIG,
	".tpl": BIG, ".bti": BIG, ".thp": BIG, ".dsp": BIG, ".yaz0": BIG, ".szs": BIG, ".cmp": BIG,
	".gcvid": BIG, ".gcpcm": BIG, ".gcflare": BIG, ".gcimp": BIG,
	".mdl": LITTLE_SPEC, ".bsp": LITTLE_SPEC, ".spr": LITTLE_SPEC, ".wad": LITTLE_SPEC,
	".wav": LITTLE_SPEC, ".lmp": LITTLE_SPEC,
}


# -- writing --------------------------------------------------------------------------------------

def _require_be(fmt: str) -> str:
	if not fmt or fmt[0] != ">":
		raise ValueError(f"GameCube data is big-endian: struct format {fmt!r} must start with '>'")
	return fmt


def pack(fmt: str, *values) -> bytes:
	"""struct.pack, refusing anything but an explicit big-endian format."""
	return struct.pack(_require_be(fmt), *values)


def pack_into(fmt: str, buf, offset: int, *values) -> None:
	struct.pack_into(_require_be(fmt), buf, offset, *values)


def Be(fmt: str) -> struct.Struct:	# noqa: N802 - reads like struct.Struct
	"""struct.Struct, refusing anything but an explicit big-endian format."""
	return struct.Struct(_require_be(fmt))


def be_array(a, dtype: str) -> bytes:
	"""A numpy array as big-endian bytes of `dtype` ('u2', 'i2', 'f4', ...), whatever the host."""
	import numpy as np

	return np.asarray(a).astype(">" + dtype.lstrip("<>=|")).tobytes()


# -- checking -------------------------------------------------------------------------------------

@dataclass
class Finding:
	path: str
	order: str
	ok: bool
	message: str = ""

	def __str__(self) -> str:
		return f"{self.path}: {'ok' if self.ok else 'ERROR'} ({self.order}){': ' + self.message if self.message else ''}"


def _u16(d: bytes, o: int, le: bool = False) -> int:
	return struct.unpack_from("<H" if le else ">H", d, o)[0]


def _u32(d: bytes, o: int, le: bool = False) -> int:
	return struct.unpack_from("<I" if le else ">I", d, o)[0]


def _need(d: bytes, n: int) -> str | None:
	return None if len(d) >= n else f"truncated ({len(d)} bytes, header needs {n})"


def _swapped(be_ok: bool, le_ok: bool, what: str) -> str | None:
	if be_ok:
		return None
	if le_ok:
		return f"{what} is little-endian (byte-swapped); GameCube files must be big-endian"
	return f"{what} is invalid"


def _tpl(d: bytes) -> str | None:
	if e := _need(d, 12):
		return e
	return _swapped(_u32(d, 0) == 0x0020AF30, _u32(d, 0, True) == 0x0020AF30, "TPL magic")


def _bti(d: bytes) -> str | None:
	if e := _need(d, 32):
		return e

	def sane(le: bool) -> bool:
		w, h, off = _u16(d, 2, le), _u16(d, 4, le), _u32(d, 28, le)
		return d[0] <= 14 and 0 < w <= 1024 and 0 < h <= 1024 and 32 <= off <= len(d)
	return _swapped(sane(False), sane(True), "BTI header (width/height/data offset)")


def _counted(magic: bytes, count_at: int, entry: int, first: int, extra: Callable[[bytes, bool], bool] | None = None):
	def check(d: bytes) -> str | None:
		if e := _need(d, first):
			return e
		if d[:4] != magic:
			return f"magic {d[:4]!r}, expected {magic!r}"

		def sane(le: bool) -> bool:
			n = _u32(d, count_at, le)
			return first + n * entry <= len(d) and (extra is None or extra(d, le))
		return _swapped(sane(False), sane(True), f"{magic.decode()} entry count")
	return check


def _versioned(magic: bytes, at: int, version: int, width: int = 2, size_at: int | None = None):
	def check(d: bytes) -> str | None:
		if e := _need(d, at + width):
			return e
		if d[:4] != magic:
			return f"magic {d[:4]!r}, expected {magic!r}"
		rd = _u16 if width == 2 else _u32

		def sane(le: bool) -> bool:
			return rd(d, at, le) == version and (size_at is None or _u32(d, size_at, le) == len(d))
		return _swapped(sane(False), sane(True), f"{magic.decode()} version/size")
	return check


def _thp(d: bytes) -> str | None:
	if e := _need(d, 48):
		return e
	if d[:4] != b"THP\0":
		return f"magic {d[:4]!r}, expected b'THP\\x00'"
	return _swapped(_u32(d, 4) in (0x00010000, 0x00011000), _u32(d, 4, True) in (0x00010000, 0x00011000), "THP version")


def _dsp(d: bytes) -> str | None:
	if e := _need(d, 96):
		return e

	def sane(le: bool) -> bool:
		samples, nibbles, rate = _u32(d, 0, le), _u32(d, 4, le), _u32(d, 8, le)
		return 0 < samples and 1000 <= rate <= 192000 and nibbles == (samples + 13) // 14 * 16
	return _swapped(sane(False), sane(True), "DSP header (samples/nibbles/rate)")


def _yaz0(d: bytes) -> str | None:
	if e := _need(d, 16):
		return e
	if d[:4] != b"Yaz0":
		return f"magic {d[:4]!r}, expected b'Yaz0'"
	body = len(d) - 16	# a group is 1 flag byte + 8 items of 1-3 bytes, each 1-273 bytes out

	def sane(n: int) -> bool:
		return body * 8 // 25 - 8 <= n <= body * 273 + 273
	return _swapped(sane(_u32(d, 4)), sane(_u32(d, 4, True)), "Yaz0 decompressed size")


def _gxm(d: bytes) -> str | None:
	if e := _need(d, 12):
		return e
	return None if d[:4] == b"GXM1" else f"magic {d[:4]!r}, expected b'GXM1'"


def _gclm(d: bytes) -> str | None:
	if e := _need(d, 32):
		return e
	if d[:4] != b"GCLM":
		return f"magic {d[:4]!r}, expected b'GCLM'"

	def sane(le: bool) -> bool:
		return _u16(d, 4, le) == 1 and _u32(d, 16, le) <= len(d) and _u32(d, 20, le) <= len(d)
	return _swapped(sane(False), sane(True), "GCLM version/offsets")


def _gcvid(d: bytes) -> str | None:
	if e := _need(d, 28):
		return e
	if d[:4] not in (b"GCV3", b"GCV2"):
		return f"magic {d[:4]!r}, expected b'GCV3'"
	le = d[:4] == b"GCV2"

	def sane(le: bool) -> bool:
		w, h, n = _u32(d, 4, le), _u32(d, 8, le), _u32(d, 20, le)
		return 0 < w <= 4096 and 0 < h <= 4096 and 0 < n and 28 + 4 * n <= len(d)
	if le:
		return None if sane(True) else "GCV2 header is not the little-endian layout it declares"
	return _swapped(sane(False), sane(True), "GCV3 header")


def _gcpcm(d: bytes) -> str | None:
	if e := _need(d, 16):
		return e
	if d[:4] not in (b"GCPB", b"GCPA"):
		return f"magic {d[:4]!r}, expected b'GCPB'"

	def sane(le: bool) -> bool:
		return _u32(d, 4, le) == 48000 and _u16(d, 8, le) == 2 and _u16(d, 10, le) == 2 and _u32(d, 12, le) <= len(d) - 16
	if d[:4] == b"GCPA":
		return None if sane(True) else "GCPA header is not the little-endian layout it declares"
	return _swapped(sane(False), sane(True), "GCPB header")


LEGACY_MAGICS = {b"GCV2", b"GCPA"}


CHECKS: dict[str, Callable[[bytes], str | None]] = {
	".tpl": _tpl,
	".bti": _bti,
	".gct": _counted(b"GCWT", 4, 28, 12),
	".gsk": _counted(b"GCSK", 4, 36, 16, lambda d, le: _u32(d, 8, le) == 1),
	".gsv": _versioned(b"GCSV", 4, 1, width=4),
	".gcam": _versioned(b"GCAM", 4, 1, size_at=8),
	".gclm": _gclm,
	".gxm": _gxm,
	".thp": _thp,
	".dsp": _dsp,
	".yaz0": _yaz0,
	".szs": _yaz0,
	".gcvid": _gcvid,
	".gcpcm": _gcpcm,
	".gcflare": _versioned(b"GCFL", 4, 1),
	".gcimp": _versioned(b"GCIM", 4, 1),
}


def check_bytes(name: str, data: bytes) -> Finding:
	"""Check one file's byte order from its header. Unknown extensions pass as 'unchecked'."""
	ext = os.path.splitext(name)[1].lower()
	if data[:4] == b"Yaz0" and ext not in (".yaz0", ".szs"):
		ext = ".yaz0"	# squeeze can Yaz0 any file in place
	order = FORMATS.get(ext)
	if order is None:
		return Finding(name, "unchecked", True)
	if data[:4] in LEGACY_MAGICS:
		order = LITTLE_LEGACY
	fn = CHECKS.get(ext)
	err = fn(data) if fn else None
	return Finding(name, order, err is None, err or "")


def check_file(path: Path, rel: str | None = None) -> Finding:
	p = Path(path)
	ext = p.suffix.lower()
	if ext not in FORMATS:
		return Finding(rel or str(p), "unchecked", True)
	if ext not in CHECKS:	# little-endian by specification, or raw big-endian (.cmp): no header to read
		return Finding(rel or str(p), FORMATS[ext], True)
	head = p.read_bytes()	# staged files are capped at 10 MiB
	return check_bytes(rel or str(p), head)


def check_tree(root: Path) -> list[Finding]:
	"""Every staged file with a known byte order under root (or root itself, if a file)."""
	root = Path(root)
	if root.is_file():
		return [check_file(root, root.name)]
	out = []
	for dirpath, _dirs, files in os.walk(root):
		for fn in sorted(files):
			p = Path(dirpath) / fn
			if p.suffix.lower() in FORMATS:
				out.append(check_file(p, p.relative_to(root).as_posix()))
	return out


def errors(findings: list[Finding]) -> list[str]:
	return [str(f) for f in findings if not f.ok]


class ByteOrderError(ValueError):
	pass


def enforce(paths: list[Path], root: Path | None = None) -> None:
	"""Raise ByteOrderError if any of the files GxBake just wrote is byte-swapped."""
	bad = []
	for p in paths:
		p = Path(p)
		if p.is_file() and p.suffix.lower() in FORMATS:
			rel = p.relative_to(root).as_posix() if root and p.is_relative_to(root) else str(p)
			f = check_file(p, rel)
			if not f.ok:
				bad.append(str(f))
	if bad:
		raise ByteOrderError("byte order check failed:\n  " + "\n  ".join(bad))
