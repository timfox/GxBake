"""Procedural lens flares for GX: element textures, a layout file and a C helper to draw them.

A flare is a few greyscale shapes (glow, halo, ring, star burst, anamorphic
streak, aperture-shaped ghosts, a spectral ring) and a list of elements placed
along the line from the light through the screen centre. Shapes are white, so
they land in I4/I8 and each element's colour comes from the TEV (konst or
vertex colour); only the spectral ring is coloured. One flare is written as:

- NAME.tpl: the shapes, in the order the layout's `shape` indices use
- NAME.gcflare: the layout (big-endian, read in place by port/gc_flare.c)
- NAME.flare.json: the same layout, readable
- optionally NAME_<shape>.spr: additive GoldSrc sprites, and a preview PNG

Placement (the same in `layout()` and gc_flare_layout):
  pos 0 is the light, 1 the screen centre, 2 the light mirrored through it;
  half-height = scale × base_size × screen_h / 2, half-width = that × aspect;
  rotation follows the light→centre axis when the element asks for it;
  alpha = element alpha × visibility × edge fade, where the edge fade falls
  from 1 to 0 over the last `fade_edge` of the way to the screen border.

Visibility (0..1) is the game's: an occlusion query, a Z peek, or a ray test.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import procgen as pg

MAGIC = b"GCFL"
VERSION = 1
HEADER = 20
ELEMENT = 24
F_ROTATE = 1	# element turns with the light→centre axis

SHAPES = ("glow", "halo", "ring", "star", "streak", "ghost", "disc", "spectral", "iris")


@dataclass
class Shape:
	kind: str
	size: int = 64
	sides: int = 6	# ghost / iris: aperture blades
	rays: int = 8	# star
	seed: int = 0

	@property
	def key(self) -> str:
		if self.kind in ("ghost", "iris"):
			return f"{self.kind}{self.sides}"
		if self.kind == "star":
			return f"star{self.rays}"
		return self.kind


@dataclass
class Element:
	shape: int	# index into Flare.shapes
	pos: float	# 0 light, 1 centre, 2 mirrored
	scale: float
	colour: tuple[int, int, int, int] = (255, 255, 255, 255)
	rotation: float = 0.0	# degrees
	aspect: float = 1.0	# quad width / height
	rotate: bool = False	# follow the light axis


@dataclass
class Flare:
	name: str
	shapes: list[Shape]
	elements: list[Element]
	fade_edge: float = 0.2
	base_size: float = 0.5	# fraction of screen height for scale 1
	notes: list[str] = field(default_factory=list)


# -- shapes ---------------------------------------------------------------------------------------------


def render_shape(s: Shape) -> np.ndarray:
	"""Shape → RGBA8 (white intensity, opaque: additive), except the spectral ring (colour)."""
	ss = 2
	if s.kind == "streak":
		w, h = s.size * 2, max(8, s.size // 4)
		x, y = pg.coords(h, ss, w / h)
		x = x / (w / h)
		g = np.exp(-0.5 * (y / 0.28) ** 2) * (1 - np.abs(x)) ** 2.5 + pg.glow(np.sqrt(x * x * 4 + y * y), 0.05) * 0.6
		g = np.clip(g, 0, 1) * (1 - pg.smoothstep(0.8, 1.0, np.abs(y)))
		return pg.rgba(pg.downsample(g, ss), (255, 255, 255), "opaque")
	x, y = pg.coords(s.size, ss)
	r = pg.radial(x, y)
	if s.kind == "glow":
		g = pg.glow(r, 0.06, 1.8)
	elif s.kind == "halo":
		g = pg.ring(r, 0.65, 0.18) * 0.7 + pg.gaussian(r, 0.35) * 0.25
	elif s.kind == "ring":
		g = pg.ring(r, 0.85, 0.035)
	elif s.kind == "disc":
		g = 1 - pg.smoothstep(0.7, 0.95, r)
		g = g * (0.65 + 0.35 * pg.smoothstep(0.3, 0.9, r))	# a little brighter at the rim, like out-of-focus bokeh
	elif s.kind in ("ghost", "iris"):
		d = pg.polygon_dist(x, y, max(3, s.sides), math.pi / 2)
		fill = 1 - pg.smoothstep(0.78, 0.92, d)
		rim = pg.ring(d, 0.86, 0.035) * (0.9 if s.kind == "iris" else 0.4)
		g = fill * (0.35 if s.kind == "iris" else 0.55) + rim
		g = g * (1 - pg.smoothstep(0.94, 1.0, r))
	elif s.kind == "star":
		g = pg.rays(x, y, s.rays, sharpness=40.0, seed=s.seed, jitter=0.45) + pg.glow(r, 0.04, 2.0) * 0.7
		g = g * (1 - pg.smoothstep(0.9, 1.0, r))
	elif s.kind == "spectral":
		t = np.clip((r - 0.62) / 0.3, 0, 1)
		band = np.exp(-0.5 * ((r - 0.77) / 0.075) ** 2)
		rgb = pg.colourize(t, pg.RAMPS["rainbow"]) / 255
		rgb = rgb * band[..., None] * 0.8
		out = np.empty(r.shape[:2] + (3,))
		out[:] = rgb
		lo = pg.downsample(out, ss)
		res = np.empty(lo.shape[:2] + (4,), np.uint8)
		res[..., :3] = np.clip(np.round(lo * 255), 0, 255)
		res[..., 3] = 255
		return res
	else:
		raise ValueError(f"unknown flare shape {s.kind!r} (one of {', '.join(SHAPES)})")
	g = g * (1 - pg.smoothstep(0.9, 1.0, r))	# nothing reaches the edge: no square outline when scaled up
	return pg.rgba(np.clip(pg.downsample(g, ss), 0, 1), (255, 255, 255), "opaque")


# -- presets -----------------------------------------------------------------------------------------------


def _c(hexs: str, a: int = 255) -> tuple[int, int, int, int]:
	return (int(hexs[0:2], 16), int(hexs[2:4], 16), int(hexs[4:6], 16), a)


def _preset_sun(aperture: int, seed: int) -> Flare:
	sh = [Shape("glow", 128), Shape("star", 128, rays=12, seed=seed), Shape("halo", 128), Shape("ghost", 64, aperture),
		Shape("disc", 64), Shape("spectral", 128)]
	e = [Element(0, 0.0, 0.9, _c("fff4dc")), Element(1, 0.0, 0.8, _c("fff0d0", 200), rotate=False),
		Element(2, 0.0, 1.6, _c("ffd8a0", 70)),
		Element(3, 0.45, 0.10, _c("9cc4ff", 90)), Element(4, 0.7, 0.05, _c("ffb070", 120)),
		Element(3, 1.25, 0.16, _c("a0ffb0", 70)), Element(4, 1.45, 0.08, _c("ff90c0", 90)),
		Element(3, 1.7, 0.28, _c("80a0ff", 55)), Element(5, 2.0, 0.9, _c("ffffff", 60)),
		Element(4, 2.15, 0.2, _c("ffe0a0", 50))]
	return Flare("sun", sh, e, 0.18, 0.5)


def _preset_lamp(aperture: int, seed: int) -> Flare:
	sh = [Shape("glow", 64), Shape("star", 64, rays=6, seed=seed), Shape("ring", 64)]
	e = [Element(0, 0.0, 0.5, _c("ffe2b0")), Element(1, 0.0, 0.45, _c("ffe2b0", 150)),
		Element(2, 0.0, 0.7, _c("ffd090", 60))]
	return Flare("lamp", sh, e, 0.1, 0.4)


def _preset_anamorphic(aperture: int, seed: int) -> Flare:
	sh = [Shape("glow", 64), Shape("streak", 128), Shape("disc", 64), Shape("ring", 64)]
	e = [Element(0, 0.0, 0.5, _c("bfe0ff")), Element(1, 0.0, 0.16, _c("6ab0ff"), aspect=8.0),
		Element(1, 0.0, 0.06, _c("ffffff", 200), aspect=14.0),
		Element(2, 0.6, 0.08, _c("4080ff", 70), aspect=1.6), Element(2, 1.4, 0.14, _c("40a0ff", 60), aspect=1.6),
		Element(3, 1.9, 0.45, _c("5090ff", 40), aspect=1.6)]
	return Flare("anamorphic", sh, e, 0.2, 0.5)


def _preset_scifi(aperture: int, seed: int) -> Flare:
	sh = [Shape("glow", 128), Shape("streak", 128), Shape("iris", 64, aperture), Shape("ring", 128), Shape("spectral", 64)]
	e = [Element(0, 0.0, 0.7, _c("e0f0ff")), Element(1, 0.0, 0.1, _c("ffffff", 220), aspect=10.0, rotate=True, rotation=90),
		Element(1, 0.0, 0.1, _c("80c0ff", 200), aspect=12.0)]
	g = pg.rng(seed + 1)
	for i in range(7):
		pos = 0.3 + i * 0.27 + g.uniform(-0.05, 0.05)
		col = ("80c0ff", "c080ff", "80ffd0", "ffd080")[i % 4]
		e.append(Element(2, pos, float(g.uniform(0.05, 0.2)), _c(col, int(g.uniform(50, 110))), rotate=True))
	e += [Element(3, 1.0, 1.2, _c("6090ff", 30)), Element(4, 1.8, 0.5, _c("ffffff", 80))]
	return Flare("scifi", sh, e, 0.2, 0.5)


def _preset_subtle(aperture: int, seed: int) -> Flare:
	sh = [Shape("glow", 64), Shape("ghost", 32, aperture)]
	e = [Element(0, 0.0, 0.45, _c("fff0e0", 220)), Element(1, 1.3, 0.06, _c("c0d0ff", 60)),
		Element(1, 1.6, 0.11, _c("d0ffd0", 45))]
	return Flare("subtle", sh, e, 0.2, 0.5)


def _preset_random(aperture: int, seed: int) -> Flare:
	g = pg.rng(seed)
	sides = aperture or int(g.choice([5, 6, 7, 8]))
	sh = [Shape("glow", 128), Shape("star", 128, rays=int(g.choice([6, 8, 10, 12, 16])), seed=seed),
		Shape("ghost", 64, sides), Shape("disc", 64), Shape("ring", 64)]
	warm = g.random() < 0.6
	core = "fff0d8" if warm else "e0f0ff"
	e = [Element(0, 0.0, float(g.uniform(0.6, 1.0)), _c(core)), Element(1, 0.0, float(g.uniform(0.5, 0.9)), _c(core, 170))]
	palette = ["9cc4ff", "ffb070", "a0ffb0", "ff90c0", "80a0ff", "ffe0a0", "c0a0ff"]
	for _ in range(int(g.integers(4, 9))):
		e.append(Element(int(g.choice([2, 2, 3, 4])), float(g.uniform(0.3, 2.2)), float(g.uniform(0.04, 0.3)),
			_c(str(g.choice(palette)), int(g.uniform(40, 120)))))
	e.sort(key=lambda x: x.pos)
	return Flare(f"random{seed}", sh, e, 0.2, 0.5)


PRESETS = {"sun": _preset_sun, "lamp": _preset_lamp, "anamorphic": _preset_anamorphic, "scifi": _preset_scifi,
	"subtle": _preset_subtle, "random": _preset_random}


def preset(name: str, aperture: int = 6, seed: int = 0) -> Flare:
	if name not in PRESETS:
		raise ValueError(f"unknown flare preset {name!r} (one of {', '.join(PRESETS)})")
	f = PRESETS[name](aperture, seed)
	return f


# -- definitions (JSON / TOML) -----------------------------------------------------------------------------


def _colour(v) -> tuple[int, int, int, int]:
	if isinstance(v, str):
		h = v.strip().lstrip("#")
		if len(h) in (6, 8):
			return tuple(int(h[i:i + 2], 16) for i in range(0, len(h), 2)) + ((255,) if len(h) == 6 else ())
		raise ValueError(f"flare colour {v!r}: RRGGBB or RRGGBBAA")
	c = [int(x) for x in v]
	return tuple(c + [255] * (4 - len(c)))[:4]


def from_dict(d: dict, name: str = "flare") -> Flare:
	"""{"shapes": [{"kind": "glow", "size": 128}, ...] or ["glow", "ghost6", ...],
	"elements": [{"shape": 0 or "glow", "pos": 0, "scale": 0.8, "colour": "ffeedd", "alpha": 255,
	"rotation": 0, "aspect": 1, "rotate": false}], "fade_edge": 0.2, "base_size": 0.5}"""
	if "preset" in d:
		base = preset(str(d["preset"]), int(d.get("aperture", 6)), int(d.get("seed", 0)))
		base.name = str(d.get("name", name))
		return base
	shapes: list[Shape] = []
	for s in d.get("shapes", []):
		if isinstance(s, str):
			kind = s.rstrip("0123456789")
			num = int(s[len(kind):] or 0)
			s = {"kind": kind, **({"sides": num} if kind in ("ghost", "iris") and num else {}),
				**({"rays": num} if kind == "star" and num else {})}
		if s.get("kind") not in SHAPES:
			raise ValueError(f"unknown flare shape {s.get('kind')!r} (one of {', '.join(SHAPES)})")
		shapes.append(Shape(s["kind"], int(s.get("size", 64)), int(s.get("sides", 6)), int(s.get("rays", 8)),
			int(s.get("seed", 0))))
	keys = [s.key for s in shapes]
	elements = []
	for e in d.get("elements", []):
		ref = e.get("shape", 0)
		if isinstance(ref, str):
			if ref not in keys and ref.rstrip("0123456789") in SHAPES:
				kind = ref.rstrip("0123456789")
				num = int(ref[len(kind):] or 0)
				shapes.append(Shape(kind, 64, num or 6, num or 8))
				keys.append(shapes[-1].key)
			if ref not in keys:
				raise ValueError(f"element shape {ref!r} is not one of {', '.join(keys)}")
			ref = keys.index(ref)
		if not 0 <= int(ref) < len(shapes):
			raise ValueError(f"element shape index {ref} out of range")
		col = _colour(e.get("colour", e.get("color", "ffffff")))
		if "alpha" in e:
			col = col[:3] + (int(e["alpha"]),)
		elements.append(Element(int(ref), float(e.get("pos", 0)), float(e.get("scale", 0.2)), col,
			float(e.get("rotation", 0)), float(e.get("aspect", 1)), bool(e.get("rotate", False))))
	if not shapes or not elements:
		raise ValueError("a flare needs at least one shape and one element")
	return Flare(str(d.get("name", name)), shapes, elements, float(d.get("fade_edge", 0.2)), float(d.get("base_size", 0.5)))


def load(spec: str, aperture: int = 6, seed: int = 0) -> Flare:
	"""A preset name, 'random:SEED', or a .json/.toml definition file."""
	p = Path(spec)
	if p.suffix.lower() in (".json", ".toml"):
		if p.suffix.lower() == ".json":
			d = json.loads(p.read_text(encoding="utf-8"))
		else:
			import tomllib

			d = tomllib.loads(p.read_text(encoding="utf-8"))
		return from_dict(d, p.stem)
	name, _, arg = spec.partition(":")
	if name == "random" and arg:
		seed = int(arg)
	f = preset(name, aperture, seed)
	return f


def to_dict(f: Flare) -> dict:
	return {"name": f.name, "fade_edge": f.fade_edge, "base_size": f.base_size,
		"shapes": [{"kind": s.kind, "size": s.size, "sides": s.sides, "rays": s.rays, "seed": s.seed, "key": s.key}
			for s in f.shapes],
		"elements": [{"shape": e.shape, "pos": e.pos, "scale": e.scale, "colour": "%02x%02x%02x" % e.colour[:3],
			"alpha": e.colour[3], "rotation": e.rotation, "aspect": e.aspect, "rotate": e.rotate} for e in f.elements]}


# -- binary layout -----------------------------------------------------------------------------------------


def to_bytes(f: Flare) -> bytes:
	out = bytearray(MAGIC + struct.pack(">HHHH", VERSION, len(f.elements), len(f.shapes), 0)
		+ struct.pack(">ff", f.fade_edge, f.base_size))
	assert len(out) == HEADER
	for e in f.elements:
		out += struct.pack(">BB4B2x", e.shape, F_ROTATE if e.rotate else 0, *e.colour)
		out += struct.pack(">4f", e.pos, e.scale, e.rotation, e.aspect)
	return bytes(out)


def from_bytes(data: bytes) -> Flare:
	if data[:4] != MAGIC or len(data) < HEADER:
		raise ValueError("not a .gcflare")
	ver, ne, ns, _fl = struct.unpack_from(">HHHH", data, 4)
	if ver != VERSION or len(data) < HEADER + ne * ELEMENT:
		raise ValueError(".gcflare: wrong version or truncated")
	fade, base = struct.unpack_from(">ff", data, 12)
	els = []
	for i in range(ne):
		o = HEADER + i * ELEMENT
		shape, flags, r, g, b, a = struct.unpack_from(">BB4B", data, o)
		pos, scale, rot, aspect = struct.unpack_from(">4f", data, o + 8)
		els.append(Element(shape, pos, scale, (r, g, b, a), rot, aspect, bool(flags & F_ROTATE)))
	return Flare("flare", [Shape("glow")] * ns, els, fade, base)


# -- placement (mirrored by port/gc_flare.c) ------------------------------------------------------------------


@dataclass
class Quad:
	shape: int
	x: float
	y: float
	hw: float
	hh: float
	angle: float	# radians from +x toward +y (y down: clockwise on screen)
	rgba: tuple[float, float, float, float]	# 0..1


def _f32(v: float) -> float:
	return struct.unpack(">f", struct.pack(">f", v))[0]


def corners(q: Quad) -> list[tuple[float, float]]:
	"""Top-left, top-right, bottom-right, bottom-left (before rotation), as gc_flare_corners gives them."""
	c, s = math.cos(q.angle), math.sin(q.angle)
	out = []
	for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
		px, py = sx * q.hw, sy * q.hh
		out.append((q.x + px * c - py * s, q.y + px * s + py * c))
	return out


def edge_fade(f: Flare, lx: float, ly: float, sw: float, sh: float) -> float:
	ex = abs(lx - sw * 0.5) / (sw * 0.5)
	ey = abs(ly - sh * 0.5) / (sh * 0.5)
	e = max(ex, ey)
	if e >= 1.0:
		return 0.0
	if f.fade_edge <= 0:
		return 1.0
	return min(1.0, (1.0 - e) / f.fade_edge)


def layout(f: Flare, lx: float, ly: float, sw: float, sh: float, visibility: float = 1.0) -> list[Quad]:
	"""Screen quads for a light at (lx, ly) pixels (y down) on an sw×sh screen. Quads with no
	alpha are left out."""
	cx, cy = sw * 0.5, sh * 0.5
	fade = edge_fade(f, lx, ly, sw, sh) * max(0.0, min(1.0, visibility))
	out = []
	if fade <= 0:
		return out
	axis = math.atan2(cy - ly, cx - lx)
	for e in f.elements:
		a = e.colour[3] / 255.0 * fade
		if a <= 0:
			continue
		hh = e.scale * f.base_size * sh * 0.5
		ang = math.radians(e.rotation) + (axis if e.rotate else 0.0)
		out.append(Quad(e.shape, lx + (cx - lx) * e.pos, ly + (cy - ly) * e.pos, hh * e.aspect, hh, ang,
			(e.colour[0] / 255.0, e.colour[1] / 255.0, e.colour[2] / 255.0, a)))
	return out


def composite(f: Flare, shapes: list[np.ndarray], lx: float, ly: float, w: int = 640, h: int = 480,
		visibility: float = 1.0, background: np.ndarray | None = None) -> np.ndarray:
	"""Draw the flare additively the way GX would (for previews): RGB uint8 h×w."""
	from PIL import Image

	if background is None:
		yy = np.linspace(0, 1, h)[:, None, None]
		img = np.broadcast_to(np.array([12, 18, 40]) * (1 - yy) + np.array([40, 50, 70]) * yy, (h, w, 3)).astype(np.float64).copy()
	else:
		img = background.astype(np.float64).copy()
	for q in layout(f, lx, ly, w, h, visibility):
		src = shapes[q.shape]
		tw, th = max(1, round(q.hw * 2)), max(1, round(q.hh * 2))
		pic = Image.fromarray(src).convert("RGB").resize((tw, th), Image.Resampling.BILINEAR)
		if abs(q.angle) > 1e-4:
			pic = pic.rotate(-math.degrees(q.angle), resample=Image.Resampling.BILINEAR, expand=True)
		a = np.asarray(pic, np.float64) * np.array(q.rgba[:3]) * q.rgba[3]
		ph, pw = a.shape[:2]
		x0, y0 = round(q.x - pw / 2), round(q.y - ph / 2)
		xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x0 + pw), min(h, y0 + ph)
		if xa < xb and ya < yb:
			img[ya:yb, xa:xb] += a[ya - y0:yb - y0, xa - x0:xb - x0]
	return np.clip(img, 0, 255).astype(np.uint8)


def textures(f: Flare) -> list[np.ndarray]:
	return [render_shape(s) for s in f.shapes]


def describe(f: Flare) -> dict:
	return {"name": f.name, "shapes": [s.key for s in f.shapes], "elements": len(f.elements),
		"bytes": len(to_bytes(f))}
