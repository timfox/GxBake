"""Channel packing: put a material's single-channel maps into the fewest GX bytes.

The PC trick (a well-known GDC talk) is to drop ambient occlusion into the
alpha of the colour map, one RGBA texture instead of an RGB and a grey one.
On Flipper that exact move usually loses: the colour map is 4 bpp CMPR, and
CMPR has only a 1-bit alpha, so an alpha with grades forces RGB5A3 (16 bpp,
and the colour drops to 4 bits a channel) or RGBA8 (32 bpp). CMPR plus a
separate I4 is 8 bpp. So this module does not assume a layout: it tries every
way of grouping the channels into GX containers and keeps the smallest one
whose every channel stays above its quality floor.

Containers tried for a group of scalar channels:

	1 channel    I4 (4 bpp)  I8 (8)  CMPR green (4)  RGB565 green (16)
	2 channels   IA4 (8)  IA8 (16)  CMPR G+R (4)  RGB565 G+R (16)
	3 channels   CMPR R/G/B (4)  RGB565 (16)
	4 channels   RGBA8 (32)
	+ the colour map: alone as CMPR or RGB565; with one channel in its alpha
	  as RGB5A3 or RGBA8, or as CMPR when that channel is the 1-bit cut-out
	  (alpha test) mask, which then costs no bytes at all.

TEV reads any one component of a texture through a swap table
(GX_SetTevSwapModeTable), so a channel in green or alpha costs no extra
stage. Two tricks add precision for nothing:

* **Range remap.** A channel that only spans lo..hi (AO is often 0.55..1)
  is stretched to the full 0..255 before quantising, and one TEV stage
  undoes it: `out = d + c*b` with d = konstant lo, b = register (hi - lo),
  c = the texture component.
  An I4 AO map that spans 0.6..1 gets 16 levels across that range instead of
  about 6.
* **Flat channels cost nothing.** A channel that is the same everywhere (a
  metallic map of all zeros) becomes a TEV konstant and no texture.

Errors are measured per channel, on the value TEV would produce (the 8-bit
konstants included), against the 8-bit source. Mip chains scale every layout
by the same 4/3, so the choice is made on the top level.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field

import numpy as np

from . import gxtex

# component letters: I = intensity (R=G=B on decode), A = alpha, R/G/B colour
GROUP_FORMATS: dict[int, tuple[tuple[str, tuple[str, ...]], ...]] = {
	1: (("I4", ("I",)), ("I8", ("I",)), ("CMPR", ("G",)), ("RGB565", ("G",))),
	2: (("IA4", ("I", "A")), ("IA8", ("I", "A")), ("CMPR", ("G", "R")), ("RGB565", ("G", "R"))),
	3: (("CMPR", ("G", "R", "B")), ("RGB565", ("G", "R", "B"))),
	4: (("RGBA8", ("G", "R", "B", "A")),),
}
BASE_ALONE = ("CMPR", "RGB565")
BASE_WITH_ALPHA = ("CMPR", "RGB5A3", "RGBA8")	# CMPR only for 1-bit masks
SWAP = {	# GX_SetTevSwapModeTable(table, r, g, b, a) that broadcasts the component
	"I": "GX_CH_RED, GX_CH_RED, GX_CH_RED, GX_CH_ALPHA",
	"R": "GX_CH_RED, GX_CH_RED, GX_CH_RED, GX_CH_ALPHA",
	"G": "GX_CH_GREEN, GX_CH_GREEN, GX_CH_GREEN, GX_CH_ALPHA",
	"B": "GX_CH_BLUE, GX_CH_BLUE, GX_CH_BLUE, GX_CH_ALPHA",
	"A": "GX_CH_ALPHA, GX_CH_ALPHA, GX_CH_ALPHA, GX_CH_ALPHA",
}
_COMP = {"I": 0, "R": 0, "G": 1, "B": 2, "A": 3}


@dataclass
class Channel:
	name: str
	data: "np.ndarray"	# H×W float 0..1
	min_db: float = 40.0
	remap: bool = True
	cutout: bool = False	# the colour map's own alpha test: its colour under alpha 0 is never seen


@dataclass
class Placement:
	channel: str
	texture: int	# index into Layout.textures, -1 for a konstant
	component: str	# I/A/R/G/B, or K for a konstant
	lo: int	# 8-bit konstants of the TEV lerp (lo == hi for a flat channel)
	hi: int
	db: float


@dataclass
class PackedTexture:
	name: str
	fmt: str
	channels: list[str]	# what each component holds, in component order
	tex: gxtex.GxTexture

	@property
	def size(self) -> int:
		return len(self.tex.data)


@dataclass
class Layout:
	textures: list[PackedTexture]
	placements: list[Placement]
	base_db: float | None = None
	label: str = ""

	@property
	def bytes(self) -> int:
		return sum(t.size for t in self.textures)

	def describe(self) -> str:
		parts = []
		for t in self.textures:
			parts.append(f"{t.fmt}[{'+'.join(t.channels)}]")
		konst = [p.channel for p in self.placements if p.component == "K"]
		if konst:
			parts.append("konst[" + "+".join(konst) + "]")
		return " ".join(parts)


@dataclass
class PackResult:
	best: Layout
	separate: Layout	# every channel on its own texture, no remap: the usual pipeline
	alpha_trick: Layout | None	# the PC trick as-is: one channel in the colour map's alpha
	tried: list[Layout] = field(default_factory=list)

	def manifest(self) -> dict:
		b = self.best
		return {
			"bytes": b.bytes,
			"textures": [{"index": i, "name": t.name, "format": t.fmt, "width": t.tex.width, "height": t.tex.height,
				"components": t.channels, "bytes": t.size} for i, t in enumerate(b.textures)],
			"channels": {p.channel: {"texture": p.texture, "component": p.component, "lo": p.lo, "hi": p.hi,
				"db": None if p.db == float("inf") else round(p.db, 2),
				"swap": SWAP.get(p.component, "")} for p in b.placements},
			"base_db": None if b.base_db in (None, float("inf")) else round(b.base_db, 2),
			"separate_bytes": self.separate.bytes,
			"alpha_trick_bytes": self.alpha_trick.bytes if self.alpha_trick else None,
		}


def _u8(x: "np.ndarray") -> "np.ndarray":
	return np.clip(np.round(x * 255), 0, 255).astype(np.uint8)


def _db(a: "np.ndarray", b: "np.ndarray") -> float:
	d = a.astype(np.float64) - b.astype(np.float64)
	mse = float((d * d).mean()) if d.size else 0.0
	return float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)


@dataclass
class _Prepared:
	ch: Channel
	src8: "np.ndarray"	# what quality is measured against
	stored: "np.ndarray"	# 0..255 the texture holds
	lo: int
	hi: int
	flat: bool
	binary: bool


def _prepare(ch: Channel) -> _Prepared:
	src8 = _u8(np.asarray(ch.data, np.float32))
	lo, hi = int(src8.min()), int(src8.max())
	if lo == hi:
		return _Prepared(ch, src8, src8, lo, hi, True, True)
	binary = bool(np.isin(src8, (lo, hi)).all())
	if ch.remap:
		stored = np.clip(np.round((src8.astype(np.float32) - lo) * 255 / (hi - lo)), 0, 255).astype(np.uint8)
	else:
		stored, lo, hi = src8, 0, 255
	return _Prepared(ch, src8, stored, lo, hi, False, binary)


def _tev(p: _Prepared, got: "np.ndarray") -> "np.ndarray":
	"""What TEV's lerp K_lo + (K_hi - K_lo) * tex/255 gives (8-bit, rounded)."""
	if p.lo == 0 and p.hi == 255:
		return got
	return np.clip(np.round(p.lo + (p.hi - p.lo) * got.astype(np.float32) / 255), 0, 255).astype(np.uint8)


def _component(rgba: "np.ndarray", comp: str) -> "np.ndarray":
	return rgba[..., _COMP[comp]]


class Packer:
	def __init__(self, channels: list[Channel], base: "np.ndarray | None" = None, base_db: float = 38.0,
			name: str = "mat"):
		if not channels and base is None:
			raise ValueError("nothing to pack")
		shapes = {np.asarray(c.data).shape for c in channels}
		if base is not None:
			shapes.add(base.shape[:2])
		if len(shapes) > 1:
			raise ValueError(f"every map must be the same size (got {sorted(shapes)}); resize first")
		self.name = name
		self.base = None if base is None else np.ascontiguousarray(base[..., :3]).astype(np.uint8)
		self.base_db = base_db
		self.prep = {c.name: _prepare(c) for c in channels}
		self._cache: dict = {}

	# -- one container ----------------------------------------------------------------------------

	def _encode_group(self, names: tuple[str, ...], fmt: str, comps: tuple[str, ...]) -> "tuple[gxtex.GxTexture, list[Placement]] | None":
		key = (names, fmt)
		if key in self._cache:
			return self._cache[key]
		first = self.prep[names[0]].stored
		h, w = first.shape
		rgba = np.zeros((h, w, 4), np.uint8)
		rgba[..., 3] = 255
		for n, c in zip(names, comps):
			v = self.prep[n].stored
			if c == "I":
				rgba[..., 0] = rgba[..., 1] = rgba[..., 2] = v
			else:
				rgba[..., _COMP[c]] = v
		res = self._measure(names, fmt, comps, rgba)
		self._cache[key] = res
		return res

	def _measure(self, names, fmt, comps, rgba):
		tex = gxtex.encode(rgba, fmt)
		dec = tex.decode()
		places = []
		for n, c in zip(names, comps):
			p = self.prep[n]
			db = _db(p.src8, _tev(p, _component(dec, c)))
			if db < p.ch.min_db:
				return None
			places.append(Placement(n, 0, c, p.lo, p.hi, db))
		return tex, places

	def _best_group(self, names: tuple[str, ...]):
		"""Cheapest container for a group, trying every channel-to-component order.
		Ties go to the layout with the best worst channel."""
		best = None
		for fmt, comps in GROUP_FORMATS.get(len(names), ()):
			orders = [names] if fmt in ("I4", "I8") else list(itertools.permutations(names))
			for order in orders:
				got = self._encode_group(tuple(order), fmt, comps)
				if got is None:
					continue
				tex, places = got
				key = (len(tex.data), -min(p.db for p in places))
				if best is None or key < best[0]:
					best = (key, tex, places, tuple(order))
		return None if best is None else best[1:]

	def _base(self, alpha: str | None):
		key = ("__base__", alpha)
		if key in self._cache:
			return self._cache[key]
		h, w = self.base.shape[:2]
		rgba = np.dstack([self.base, np.full((h, w), 255, np.uint8)])
		fmts = BASE_ALONE
		if alpha is not None:
			p = self.prep[alpha]
			rgba[..., 3] = p.stored
			fmts = BASE_WITH_ALPHA if p.binary and p.ch.cutout else BASE_WITH_ALPHA[1:]
		best = None
		for fmt in fmts:
			tex = gxtex.encode(rgba, fmt)
			dec = tex.decode()
			seen = None
			if alpha is not None and self.prep[alpha].ch.cutout:
				seen = self.prep[alpha].src8 >= 128	# colour under a cut-out texel is never drawn
			cdb = gxtex.psnr(self.base, dec[..., :3], seen)
			if cdb < self.base_db:
				continue
			places = []
			if alpha is not None:
				p = self.prep[alpha]
				adb = _db(p.src8, _tev(p, dec[..., 3]))
				if adb < p.ch.min_db:
					continue
				places.append(Placement(alpha, 0, "A", p.lo, p.hi, adb))
			if best is None or len(tex.data) < len(best[0].data):
				best = (tex, places, cdb)
		self._cache[key] = best
		return best

	# -- whole layouts ------------------------------------------------------------------------------

	def _assemble(self, base_choice, base_alpha, groups) -> Layout:
		textures, places = [], []
		base_db = None
		if base_choice is not None:
			tex, pl, base_db = base_choice
			comps = ["colour"] + ([base_alpha] if base_alpha else [])
			textures.append(PackedTexture(f"{self.name}_base", tex.fmt, comps, tex))
			for p in pl:
				places.append(Placement(p.channel, 0, p.component, p.lo, p.hi, p.db))
		for tex, pl, order in groups:
			i = len(textures)
			textures.append(PackedTexture(f"{self.name}_" + "_".join(order), tex.fmt, list(order), tex))
			for p in pl:
				places.append(Placement(p.channel, i, p.component, p.lo, p.hi, p.db))
		for n, p in self.prep.items():
			if p.flat:
				places.append(Placement(n, -1, "K", p.lo, p.hi, float("inf")))
		return Layout(textures, places, base_db)

	def pack(self, max_group: int = 4) -> PackResult:
		live = [n for n, p in self.prep.items() if not p.flat]
		alphas: list[str | None] = [None] + (live if self.base is not None else [])
		tried: list[Layout] = []
		for alpha in alphas:
			base_choice = self._base(alpha) if self.base is not None else None
			if self.base is not None and base_choice is None:
				continue
			rest = [n for n in live if n != alpha]
			for part in _partitions(rest, max_group):
				groups = []
				for block in part:
					g = self._best_group(tuple(block))
					if g is None:
						break
					groups.append(g)
				else:
					lay = self._assemble(base_choice, alpha, groups)
					lay.label = "alpha:" + alpha if alpha else ""
					tried.append(lay)
		if not tried:
			raise ValueError("no layout keeps every channel above its floor (lower --db or check the maps)")
		tried.sort(key=lambda l: (l.bytes, -min((p.db for p in l.placements), default=0)))
		return PackResult(tried[0], self._separate(), self._alpha_trick(), tried)

	def _separate(self) -> Layout:
		"""The usual pipeline: the colour map alone, each other map as its own I4/I8, no remap or konstants."""
		textures, places = [], []
		base_db = None
		if self.base is not None:
			b = self._base(None)
			if b is not None:
				textures.append(PackedTexture(f"{self.name}_base", b[0].fmt, ["colour"], b[0]))
				base_db = b[2]
		for n, p in self.prep.items():
			src = p.src8
			rgba = np.dstack([src, src, src, np.full(src.shape, 255, np.uint8)])
			pick = None
			for fmt in ("I4", "I8"):
				tex = gxtex.encode(rgba, fmt)
				db = _db(src, tex.decode()[..., 0])
				if db >= p.ch.min_db or fmt == "I8":
					pick = (tex, db)
					break
			i = len(textures)
			textures.append(PackedTexture(f"{self.name}_{n}", pick[0].fmt, [n], pick[0]))
			places.append(Placement(n, i, "I", 0, 255, pick[1]))
		return Layout(textures, places, base_db, "separate")

	def _alpha_trick(self) -> Layout | None:
		"""One RGBA: the colour map with the first channel (AO if there is one) in alpha, as on PC."""
		if self.base is None or not self.prep:
			return None
		name = "ao" if "ao" in self.prep else next(iter(self.prep))
		h, w = self.base.shape[:2]
		src = self.prep[name].src8
		rgba = np.dstack([self.base, src])
		pick = None
		for fmt in ("RGB5A3", "RGBA8"):
			tex = gxtex.encode(rgba, fmt)
			dec = tex.decode()
			cdb, adb = gxtex.psnr(self.base, dec[..., :3]), _db(src, dec[..., 3])
			pick = (tex, cdb, adb)
			if cdb >= self.base_db and adb >= self.prep[name].ch.min_db:
				break
		tex, cdb, adb = pick
		textures = [PackedTexture(f"{self.name}_base", tex.fmt, ["colour", name], tex)]
		places = [Placement(name, 0, "A", 0, 255, adb)]
		sep = self._separate()
		for t in sep.textures[1:]:
			if t.channels != [name]:
				places += [Placement(p.channel, len(textures), "I", 0, 255, p.db) for p in sep.placements if p.channel in t.channels]
				textures.append(t)
		return Layout(textures, places, cdb, "alpha trick")


def _partitions(items: list[str], max_block: int):
	"""Every set partition of items into blocks of at most max_block."""
	if not items:
		yield []
		return
	first, rest = items[0], items[1:]
	for k in range(0, min(max_block, len(items))):
		for others in itertools.combinations(rest, k):
			block = [first, *others]
			remaining = [x for x in rest if x not in others]
			for tail in _partitions(remaining, max_block):
				yield [block, *tail]


CUTOUT_NAMES = ("alpha", "opacity", "cutout")


def load_channel(name: str, spec: str, min_db: float = 40.0, remap: bool = True, root=None) -> Channel:
	"""A channel from "IMAGE[:r|g|b|a][:invert][@DB]" (no component: the image's luma)."""
	from pathlib import Path

	from .images import load_rgba

	db = min_db
	if "@" in spec:
		spec, d = spec.rsplit("@", 1)
		db = float(d)
	parts = spec.split(":")
	path, comp, invert = Path(parts[0]), None, False
	if root is not None and not path.is_absolute():
		path = Path(root) / path
	for x in parts[1:]:
		if x.lower() in ("r", "g", "b", "a"):
			comp = "rgba".index(x.lower())
		elif x.lower() == "invert":
			invert = True
		elif x:
			raise ValueError(f"'{spec}': unknown option '{x}' (use :r :g :b :a :invert @DB)")
	rgba = load_rgba(path).astype(np.float32) / 255
	v = rgba[..., comp] if comp is not None else rgba[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)
	if invert:
		v = 1 - v
	return Channel(name, v, db, remap, cutout=name.lower() in CUTOUT_NAMES)


# a PBR set's channels → what chanpack stores (name, invert); roughness is kept as gloss
SET_CHANNELS = {"ao": ("ao", False), "roughness": ("gloss", True), "gloss": ("gloss", False),
	"metallic": ("metal", False), "height": ("height", False), "opacity": ("alpha", False),
	"specular": ("spec", False)}


def from_set(chans: dict, min_db: float = 40.0, remap: bool = True) -> "tuple[np.ndarray | None, list[Channel]]":
	"""A material set as pbr.find_sets groups it ({channel: path}) → (colour map, scalar channels).
	Packed maps (ORM, RMA, Unity mask maps) are split; normal and emissive maps are left out."""
	from pathlib import Path

	from .images import load_rgba
	from .pbr import PACKED

	base = load_rgba(Path(chans["albedo"]))[..., :3] if "albedo" in chans else None
	got: dict[str, Channel] = {}
	for key, path in chans.items():
		if key in PACKED:
			rgba = load_rgba(Path(path)).astype(np.float32) / 255
			for ch, (comp, inv) in PACKED[key].items():
				name, inv2 = SET_CHANNELS[ch]
				v = rgba[..., comp]
				if inv != inv2:
					v = 1 - v
				got.setdefault(name, Channel(name, v, min_db, remap, cutout=name in CUTOUT_NAMES))
		elif key in SET_CHANNELS:
			name, inv = SET_CHANNELS[key]
			c = load_channel(name, str(path) + (":invert" if inv else ""), min_db, remap)
			got[name] = c
	out = list(got.values())
	if base is not None:
		fit_to(out, base.shape[1], base.shape[0])
	elif out:
		h, w = out[0].data.shape
		fit_to(out, w, h)
	return base, out


def fit_to(channels: list[Channel], w: int, h: int) -> None:
	"""Resize every channel to w×h (bilinear) in place."""
	from PIL import Image

	for c in channels:
		if c.data.shape != (h, w):
			c.data = np.asarray(Image.fromarray(np.asarray(c.data, np.float32)).resize((w, h), Image.Resampling.BILINEAR))


def pack(channels: list[Channel], base: "np.ndarray | None" = None, base_db: float = 38.0, name: str = "mat",
		max_group: int = 4) -> PackResult:
	return Packer(channels, base, base_db, name).pack(max_group)


def tev_recipe(result: PackResult) -> str:
	"""C-ish notes for the port: which texture, which swap, which konstant lerp per channel."""
	lines = []
	for p in result.best.placements:
		if p.component == "K":
			lines.append(f"/* {p.channel}: flat, no texture: GX_SetTevKColor(..., ({p.lo},{p.lo},{p.lo},{p.lo})) */")
			continue
		t = result.best.textures[p.texture]
		lines.append(f"/* {p.channel}: GX_TEXMAP{p.texture} ({t.fmt}) component {p.component}; "
			f"swap {SWAP[p.component]} */")
		if (p.lo, p.hi) != (0, 255):
			lines.append(f"/*   remapped {p.lo}..{p.hi}: lo + tex*(hi-lo) in one stage: GX_SetTevKColor(kreg, lo); "
				f"GX_SetTevColor(GX_TEVREG1, hi-lo={p.hi - p.lo}); "
				f"GX_SetTevColorIn(stage, GX_CC_ZERO, GX_CC_C1, GX_CC_TEXC, GX_CC_KONST) */")
	return "\n".join(lines)


def to_tpl(result: PackResult) -> bytes:
	from .tpl import TplImage, write_tpl

	return write_tpl([TplImage([t.tex], name=t.name) for t in result.best.textures])


def manifest_json(result: PackResult) -> str:
	return json.dumps(result.manifest(), indent=2)
