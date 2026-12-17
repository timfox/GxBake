"""The starter kit: small procedural assets any GameCube-era game can use as they are.

Every asset is generated from a seed (same seed, same bytes), is sized for GX
memory, and comes out as GX textures through `autotex`, so `--budget` and the
build manifest treat it like any other texture. A kit is written as one TPL
(`kit.tpl`), a C header with an index per asset (`kit.h`) and a JSON sidecar
that says how to draw each one (blend mode, wrap, flipbook layout). It can also
write each asset as a GoldSrc sprite (.spr) and as a plain PNG for other engines.

Conventions that keep them cheap on GX:
- Tintable assets are white. Additive ones (`add`) store brightness as
  intensity with no alpha, so they land in I4/I8 and the TEV multiplies by the
  vertex or konst colour. Alpha-blended ones (`alpha`) store white plus graded
  alpha, so they land in IA4/IA8. Cut-outs (`cutout`) keep a hard alpha.
- Coloured assets (fire, fractals, skies) choose among the colour formats.
- Flipbooks and variants are packed into one sheet, frames left to right then
  down; the sidecar and header give columns, rows, count and fps.
- Tiles (`wrap = "repeat"`) are seamless.

An asset is named alone (`glow`) or with parameters (`snowflake:style=lace,variants=8`).
`gxbake kit --list` shows them all with their parameters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import procgen as pg

BLENDS = ("add", "alpha", "cutout", "opaque", "multiply")


@dataclass
class Asset:
	name: str
	group: str
	help: str
	make: Callable[[int, int, dict], list[np.ndarray]]	# (size, seed, params) -> RGBA8 frames
	blend: str = "alpha"
	wrap: str = "clamp"
	size: int = 64	# frame size (square unless the maker says otherwise)
	frames: int = 1	# frames a default flipbook has
	fps: float = 0.0
	role: str = "auto"	# autotex role
	params: dict = field(default_factory=dict)	# name -> (default, help)


@dataclass
class Made:
	"""One generated asset: its frames packed into one sheet, and how to draw it."""
	asset: Asset
	key: str	# output name (asset name, or name_<n> when the same asset is asked for twice)
	sheet: np.ndarray	# RGBA8
	frames: list[np.ndarray]
	cols: int
	rows: int
	params: dict

	def info(self) -> dict:
		h, w = self.frames[0].shape[:2]
		return {"name": self.key, "asset": self.asset.name, "blend": self.asset.blend, "wrap": self.asset.wrap,
			"frame": [w, h], "frames": len(self.frames), "cols": self.cols, "rows": self.rows,
			"fps": float(self.params.get("fps", self.asset.fps)) if len(self.frames) > 1 else 0.0,
			"params": {k: v for k, v in self.params.items() if k not in ("size",)}}


# -- helpers ------------------------------------------------------------------------------------------


def _white(alpha: np.ndarray) -> np.ndarray:
	return pg.rgba(alpha, (255, 255, 255), "grey")


def _add(grey: np.ndarray, colour=(255, 255, 255)) -> np.ndarray:
	"""Additive: brightness premultiplied into RGB, opaque (black adds nothing)."""
	return pg.rgba(grey, colour, "opaque")


def _blend_out(grey: np.ndarray, blend: str, colour=(255, 255, 255)) -> np.ndarray:
	if blend == "add":
		return _add(grey, colour)
	if blend == "cutout":
		return pg.rgba((grey >= 0.5).astype(np.float64), colour, "grey")
	return pg.rgba(grey, colour, "grey")


def _colour(params: dict, default=(255, 255, 255)) -> tuple[int, int, int]:
	c = params.get("colour", params.get("color"))
	if c is None:
		return default
	if isinstance(c, str):
		c = c.strip().lstrip("#")
		if len(c) == 6 and all(ch in "0123456789abcdefABCDEF" for ch in c):
			return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))
		parts = [int(float(x)) for x in c.replace(" ", ",").split(",") if x]
		if len(parts) == 3:
			return tuple(max(0, min(255, p)) for p in parts)
		raise ValueError(f"colour {c!r}: use RRGGBB or r,g,b")
	return tuple(int(x) for x in c)


def _ramp(params: dict, default: str) -> list:
	name = str(params.get("ramp", default))
	if name not in pg.RAMPS:
		raise ValueError(f"unknown ramp {name!r} (one of {', '.join(pg.RAMPS)})")
	return pg.RAMPS[name]


def _rgb_opaque(rgb: np.ndarray) -> np.ndarray:
	out = np.empty(rgb.shape[:2] + (4,), np.uint8)
	out[..., :3] = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
	out[..., 3] = 255
	return out


def _variants(params: dict, one: Callable[[int], np.ndarray], seed: int) -> list[np.ndarray]:
	return [one(seed + i * 7919) for i in range(max(1, int(params.get("variants", 1))))]


# -- particles and effects -------------------------------------------------------------------------------


def _glow(size, seed, p):
	x, y = pg.coords(size, 2)
	g = pg.glow(pg.radial(x, y), float(p.get("core", 0.12)), float(p.get("falloff", 2.0)))
	return [_add(pg.downsample(g, 2), _colour(p))]


def _spark(size, seed, p):
	x, y = pg.coords(size, 2)
	stretch = float(p.get("stretch", 6.0))
	r = np.sqrt(x * x + (y * stretch) ** 2)
	g = pg.glow(r, 0.10, 2.2) * (1 - pg.smoothstep(0.85, 1.0, np.abs(x)))
	return [_add(pg.downsample(g, 2), _colour(p))]


def _flash(size, seed, p):
	def one(s):
		x, y = pg.coords(size, 2)
		r = pg.radial(x, y)
		n = int(p.get("rays", 5))
		body = pg.glow(r, 0.18, 2.0)
		burst = pg.rays(x, y, n, sharpness=6.0, seed=s, jitter=0.5, rotation=pg.rng(s).random() * math.pi)
		return _add(pg.downsample(np.clip(body * 0.8 + burst, 0, 1), 2), _colour(p))
	return _variants({"variants": p.get("variants", 4)}, one, seed)


def _puff(size, seed, p):
	def one(s):
		x, y = pg.coords(size, 1)
		r = pg.radial(x, y)
		n = pg.fbm_tile(size, s, 5, 4)
		a = pg.gaussian(r, 0.42) * (0.35 + 0.9 * n)
		return _white(np.clip(a * float(p.get("density", 1.0)), 0, 1) * pg.tile_mask(x, y))
	return _variants(p, one, seed)


def _smoke(size, seed, p):
	n = int(p.get("frames", 16))
	x, y = pg.coords(size, 1)
	r = pg.radial(x, y)
	base = pg.domain_warp(size, seed, 0.2, 6, 3)
	frames = []
	for i in range(n):
		t = i / max(n - 1, 1)
		sh = int(t * size * 0.5)
		cloud = np.roll(base, (-sh, sh // 3), (0, 1))
		spread = 0.28 + 0.22 * t
		a = pg.gaussian(r, spread) * (0.3 + cloud) * (1 - t) ** 1.2
		frames.append(_white(np.clip(a * 1.3, 0, 1) * pg.tile_mask(x, y)))
	return frames


def _fire(size, seed, p):
	n = int(p.get("frames", 16))
	ramp = _ramp(p, "fire")
	x, y = pg.coords(size, 1)
	h = size * 4
	noise = pg.fbm_tile(size, seed, 5, 3, 0.55, height=h)	# a tall tile scrolling up: loops after n frames
	warp = pg.fbm_tile(size, seed + 5, 3, 2, height=h)
	up = (y + 1) / 2	# 0 at the base, 1 at the top
	frames = []
	for i in range(n):
		off = int(i * h / n)
		nz = np.roll(noise, -off, 0)[:size]
		wz = np.roll(warp, -off, 0)[:size] - 0.5
		width = 0.55 * (1 - up) ** 0.7 + 0.04	# a teardrop that narrows upward
		xs = x + wz * 0.5 * up
		body = np.exp(-0.5 * (xs / width) ** 2) * pg.smoothstep(-1.0, -0.75, y)
		heat = np.clip(body * (1.25 - up * 0.9) * (0.55 + 0.9 * nz) - up * 0.25, 0, 1) ** 1.2
		frames.append(_rgb_opaque(pg.colourize(heat, ramp)))
	return frames


def _explosion(size, seed, p):
	n = int(p.get("frames", 16))
	x, y = pg.coords(size, 1)
	r = pg.radial(x, y)
	n1 = pg.domain_warp(size, seed, 0.25, 6, 3)
	ramp = _ramp(p, "fire")
	frames = []
	for i in range(n):
		t = i / max(n - 1, 1)
		rad = 0.25 + 0.65 * t ** 0.5
		body = (1 - pg.smoothstep(rad * 0.55, rad, r + (n1 - 0.5) * 0.35)) * pg.tile_mask(x, y)
		heat = np.clip(body * (1.1 - 1.2 * t) * (0.6 + 0.7 * n1) + (1 - t) * pg.glow(r, 0.1) * 0.8, 0, 1)
		rgb = pg.colourize(heat, ramp)
		smoke = (1 - np.clip(heat * 2, 0, 1)) * body * t	# cooling to grey smoke at the edge and the end
		rgb = rgb * (1 - smoke[..., None]) + 60 * smoke[..., None]
		alpha = np.clip(body * (1.0 - 0.6 * t ** 2), 0, 1)
		out = pg.rgba(np.ones_like(alpha), (0, 0, 0), "map", alpha)
		out[..., :3] = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
		frames.append(out)
	return frames


def _shockwave(size, seed, p):
	x, y = pg.coords(size, 2)
	r = pg.radial(x, y)
	g = pg.ring(r, 0.78, float(p.get("width", 0.06))) * (1 - pg.smoothstep(0.92, 1.0, r))
	inner = pg.ring(r, 0.7, 0.12) * 0.25
	return [_add(pg.downsample(np.clip(g + inner, 0, 1), 2), _colour(p))]


def _dust(size, seed, p):
	g = pg.rng(seed)
	x, y = pg.coords(size, 2)
	a = np.zeros_like(x)
	for _ in range(int(p.get("specks", 24))):
		cx, cy = g.normal(0, 0.35, 2)
		rad = g.uniform(0.02, 0.07)
		a = np.maximum(a, pg.gaussian(np.hypot(x - cx, y - cy), rad) * g.uniform(0.4, 1.0))
	return [_white(pg.downsample(a * pg.tile_mask(x, y), 2))]


def _bubble(size, seed, p):
	x, y = pg.coords(size, 2)
	r = pg.radial(x, y)
	rim = pg.ring(r, 0.85, 0.07) + (r < 0.85) * 0.08
	hl = pg.gaussian(np.hypot(x + 0.35, y - 0.35), 0.12)
	return [_white(pg.downsample(np.clip(rim + hl, 0, 1) * (r < 0.98), 2))]


def _rain(size, seed, p):
	w = max(8, size // 8)
	x, y = pg.coords(size, 2, w / size)
	streak = pg.gaussian(np.abs(x) * size / w, 0.35) * (1 - pg.smoothstep(0.4, 1.0, np.abs(y)))
	return [_white(pg.downsample(streak * 0.8, 2))]


def _snowflake(size, seed, p):
	style = str(p.get("style", "branch"))
	if style == "branch":
		return _variants(p, lambda s: _blend_out(pg.snowflake_branch(size, s, int(p.get("depth", 3))), "alpha", _colour(p)), seed)
	if style == "koch":
		return [_blend_out(pg.koch_snowflake(size, int(p.get("depth", 4))), "alpha", _colour(p))]
	if style not in ("crystal", "random") and style not in pg.CRYSTALS:
		raise ValueError(f"snowflake style {style!r}: branch, koch, random or one of {', '.join(pg.CRYSTALS)}")
	st = "" if style in ("crystal", "random") else style
	return _variants(p, lambda s: _blend_out(pg.snowflake_crystal(size, s, st), "alpha", _colour(p)), seed)


def _sparkle(size, seed, p):
	g = pg.star_sprite(size, int(p.get("points", 4)), float(p.get("core", 0.05)), float(p.get("spikes", 1.0)), seed)
	return [_add(g, _colour(p))]


def _star(size, seed, p):
	g = pg.star_shape(size, int(p.get("points", 5)), float(p.get("inner", 0.45)))
	return [_blend_out(g, "cutout" if p.get("hard") else "alpha", _colour(p))]


def _beam(size, seed, p):
	w = size
	h = size * int(p.get("aspect", 4))
	x, y = pg.coords(h, 1, w / h)
	x = x / (w / h)
	t = (1 - y) / 2	# 0 at the source (top), 1 at the far end
	spread = 0.15 + 0.85 * t
	a = pg.gaussian(np.abs(x) / spread, 0.45) * (1 - t) ** 1.3 * pg.smoothstep(0.0, 0.05, t)
	return [_add(np.clip(a, 0, 1), _colour(p))]


# -- decals -----------------------------------------------------------------------------------------------


def _blob_shadow(size, seed, p):
	x, y = pg.coords(size, 2)
	a = (1 - pg.smoothstep(0.2, 0.95, pg.radial(x, y))) * float(p.get("strength", 0.8))
	return [pg.rgba(pg.downsample(a, 2), (0, 0, 0), "grey")]


def _scorch(size, seed, p):
	def one(s):
		x, y = pg.coords(size, 1)
		r = pg.radial(x, y)
		n = pg.fbm_tile(size, s, 6, 4)
		a = np.clip((1 - pg.smoothstep(0.3, 0.9, r + (n - 0.5) * 0.6)) * (0.6 + 0.5 * n), 0, 1) * pg.tile_mask(x, y)
		return pg.rgba(np.ones_like(a), (20, 16, 12), "map", a)
	return _variants(p, one, seed)


def _bullet_hole(size, seed, p):
	def one(s):
		g = pg.rng(s)
		x, y = pg.coords(size, 2)
		r = pg.radial(x, y)
		hole = 1 - pg.smoothstep(0.12, 0.18, r)
		ang = np.arctan2(y, x)
		cracks = np.zeros_like(x)
		for _ in range(g.integers(4, 8)):
			a0 = g.uniform(0, 2 * math.pi)
			ln = g.uniform(0.4, 0.85)
			d = np.abs(np.angle(np.exp(1j * (ang - a0)))) * r
			cracks = np.maximum(cracks, (1 - pg.smoothstep(0.004, 0.02, d)) * (r < ln) * (1 - r / ln))
		ring = pg.ring(r, 0.2, 0.05) * 0.5
		a = np.clip(hole + cracks * 0.8 + ring, 0, 1)
		shade = np.clip(1 - hole * 0.9 - ring * 0.4, 0, 1)
		out = pg.rgba(pg.downsample(shade * 0.35, 2), (255, 255, 255), "map", pg.downsample(a, 2))
		return out
	return _variants(p, one, seed)


def _splat(size, seed, p):
	def one(s):
		g = pg.rng(s)
		x, y = pg.coords(size, 2)
		n = pg.fbm_tile(size * 2, s, 4, 4)
		a = (pg.radial(x, y) + (n - 0.5) * 0.5 < 0.4).astype(np.float64)
		for _ in range(int(p.get("drops", 9))):
			ang, dist = g.uniform(0, 2 * math.pi), g.uniform(0.45, 0.85)
			rad = g.uniform(0.03, 0.08) * (1.1 - dist)
			a = np.maximum(a, (np.hypot(x - math.cos(ang) * dist, y - math.sin(ang) * dist) < rad))
		return _blend_out(pg.downsample(a, 2), "alpha", _colour(p))
	return _variants(p, one, seed)


# -- tiles -------------------------------------------------------------------------------------------------


def _noise(size, seed, p):
	kind = str(p.get("kind", "fbm"))
	if kind == "fbm":
		g = pg.fbm_tile(size, seed, int(p.get("octaves", 5)), int(p.get("cells", 4)))
	elif kind == "worley":
		g = pg.worley_tile(size, int(p.get("points", 24)), seed)
	elif kind == "cells":
		g = pg.worley_tile(size, int(p.get("points", 24)), seed, second=True)
	elif kind == "warp":
		g = pg.domain_warp(size, seed, 0.18, 6, int(p.get("cells", 4)))
	else:
		raise ValueError(f"noise kind {kind!r}: fbm, worley, cells or warp")
	return [pg.rgba(g, (255, 255, 255), "opaque")]


def _clouds(size, seed, p):
	n = pg.domain_warp(size, seed, 0.2, 6, int(p.get("cells", 3)))
	cover = float(p.get("cover", 0.5))
	a = pg.smoothstep(1 - cover - 0.1, 1 - cover + 0.35, n)
	return [_white(a)]


def _caustics(size, seed, p):
	n = int(p.get("frames", 8))
	pts = int(p.get("points", 12))
	g = pg.rng(seed)
	base = g.random((pts, 2))
	orbit = g.uniform(0.02, 0.06, (pts, 1)) * np.array([[1, 1]])
	phase = g.uniform(0, 2 * math.pi, (pts, 1))
	yy, xx = np.mgrid[0:size, 0:size]
	q = np.stack(((xx + 0.5) / size, (yy + 0.5) / size), -1).reshape(-1, 1, 2)
	frames = []
	for i in range(n):
		t = 2 * math.pi * i / n
		pp = (base + orbit * np.concatenate((np.cos(t + phase), np.sin(t + phase)), 1)) % 1.0
		d = np.abs(q - pp[None])
		d = np.minimum(d, 1 - d)
		dist = np.sort(np.sqrt((d ** 2).sum(-1)), axis=1)
		edge = (dist[:, 1] - dist[:, 0]).reshape(size, size)
		c = np.clip(1 - edge * pts ** 0.5 * 3.2, 0, 1) ** 3
		frames.append(_add(c, _colour(p)))
	return frames


def _water_normal(size, seed, p):
	h = pg.fbm_tile(size, seed, 5, int(p.get("cells", 4)), 0.55)
	k = float(p.get("strength", 3.0))
	dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * k
	dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * k
	n = np.stack((-dx, dy, np.ones_like(h)), -1)
	n /= np.linalg.norm(n, axis=-1, keepdims=True)
	return [_rgb_opaque((n * 0.5 + 0.5) * 255)]


def _starfield(size, seed, p):
	return [_rgb_opaque(pg.starfield_tile(size, seed, float(p.get("density", 1.0)), float(p.get("nebula", 0.0))) * 255)]


def _grass(size, seed, p):
	from PIL import Image, ImageDraw

	g = pg.rng(seed)
	S = size * 3
	img = Image.new("L", (S, S), 0)
	d = ImageDraw.Draw(img)
	for _ in range(int(p.get("blades", 14))):
		x0 = g.uniform(0.15, 0.85) * S
		hgt = g.uniform(0.5, 0.97) * S
		lean = g.uniform(-0.25, 0.25) * S
		w = g.uniform(0.025, 0.05) * S
		d.polygon([(x0 - w, S), (x0 + w, S), (x0 + lean, S - hgt)], fill=255)
	a = pg.downsample(np.asarray(img, np.float64) / 255, 3)
	shade = 0.55 + 0.45 * (1 - (np.arange(size)[:, None] / size))	# darker at the root
	out = pg.rgba(np.broadcast_to(shade, a.shape), _colour(p, (110, 170, 60)), "map", (a >= 0.5).astype(np.float64))
	return [out]


# -- ramps and lookups -----------------------------------------------------------------------------------


def _toon_ramp(size, seed, p):
	bands = int(p.get("bands", 3))
	t = (np.arange(size) + 0.5) / size
	v = np.floor(t * bands) / max(bands - 1, 1)
	v = 0.25 + 0.75 * v
	row = np.tile(v, (8, 1))
	return [pg.rgba(row, (255, 255, 255), "opaque")]


def _spec_ramp(size, seed, p):
	t = (np.arange(size) + 0.5) / size
	row = np.tile(t ** float(p.get("power", 16)), (8, 1))
	return [pg.rgba(row, (255, 255, 255), "opaque")]


def _fog_ramp(size, seed, p):
	t = (np.arange(size) + 0.5) / size
	row = np.tile(1 - np.exp(-t * float(p.get("density", 3.0))), (8, 1))
	return [pg.rgba(normalize_row(row), (255, 255, 255), "opaque")]


def normalize_row(a: np.ndarray) -> np.ndarray:
	return a / max(float(a.max()), 1e-9)


def _vignette(size, seed, p):
	x, y = pg.coords(size, 1)
	v = 1 - pg.smoothstep(float(p.get("inner", 0.5)), 1.45, pg.radial(x, y))
	return [pg.rgba(v, (255, 255, 255), "opaque")]


def _dither(size, seed, p):
	n = int(p.get("order", 8))
	m = np.array([[0]])
	while m.shape[0] < n:
		m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
	v = (m + 0.5) / m.size
	reps = max(1, size // n)
	return [pg.rgba(np.tile(v, (reps, reps)), (255, 255, 255), "opaque")]


def _matcap(size, seed, p):
	"""Lit sphere for GX_TG_NRM sphere mapping: a studio key, fill and rim on a glossy ball."""
	x, y = pg.coords(size, 2)
	r2 = x * x + y * y
	inside = r2 <= 1
	z = np.sqrt(np.clip(1 - r2, 0, 1))
	n = np.stack((x, y, z), -1)
	key = np.array([-0.5, 0.6, 0.62])
	key /= np.linalg.norm(key)
	diff = np.clip(n @ key, 0, 1)
	h = key + np.array([0, 0, 1.0])
	h /= np.linalg.norm(h)
	spec = np.clip(n @ h, 0, 1) ** float(p.get("gloss", 60))
	rim = (1 - z) ** 3 * 0.6
	v = np.clip(0.08 + 0.6 * diff + spec + rim, 0, 1) * inside
	col = np.array(_colour(p, (200, 205, 215)), np.float64)
	rgb = pg.downsample(v, 2)[..., None] * col + pg.downsample(spec * inside, 2)[..., None] * (255 - col)
	return [_rgb_opaque(rgb)]


# -- debug --------------------------------------------------------------------------------------------------


def _checker(size, seed, p):
	n = int(p.get("cells", 8))
	y, x = np.mgrid[0:size, 0:size]
	c = ((x * n // size) + (y * n // size)) % 2
	return [pg.rgba(0.25 + 0.6 * c, (255, 255, 255), "opaque")]


def _uv_grid(size, seed, p):
	n = int(p.get("cells", 8))
	y, x = np.mgrid[0:size, 0:size]
	u, v = (x + 0.5) / size, (y + 0.5) / size
	rgb = np.stack((u, v, 1 - u * 0.5 - v * 0.5), -1) * 200 + 30
	cell = size // n
	line = ((x % cell) == 0) | ((y % cell) == 0)
	rgb[line] = 255
	chk = ((x // cell) + (y // cell)) % 2 == 0
	rgb[chk & ~line] *= 0.8
	return [_rgb_opaque(rgb)]


# -- fractals --------------------------------------------------------------------------------------------

_VIEWS = {"mandelbrot": ((-0.6, 0.0), 1.0), "julia": ((0.0, 0.0), 1.0),
	"burning_ship": ((-0.45, -0.55), 0.8), "tricorn": ((-0.3, 0.0), 0.95)}


def _fractal(size, seed, p):
	kind = str(p.get("kind", "mandelbrot"))
	centre, zoom = _VIEWS.get(kind, ((0.0, 0.0), 1.0))
	if "x" in p or "y" in p:
		centre = (float(p.get("x", centre[0])), float(p.get("y", centre[1])))
	zoom = float(p.get("zoom", zoom))
	c = (float(p.get("cx", -0.8)), float(p.get("cy", 0.156)))
	if kind == "julia" and "cx" not in p and seed:
		ang = pg.rng(seed).uniform(0, 2 * math.pi)	# seeds walk the edge of the main cardioid
		w = 0.5 * np.exp(1j * ang) - 0.25 * np.exp(2j * ang)
		c = (float(w.real) * 1.02, float(w.imag) * 1.02)
	v = pg.escape_time(size, kind, centre, zoom, c, int(p.get("iterations", 200)))
	return [_rgb_opaque(pg.colourize(v, _ramp(p, "fire")))]


def _sierpinski(size, seed, p):
	if str(p.get("kind", "carpet")) == "triangle":
		return [_blend_out(pg.sierpinski_triangle(size, int(p.get("depth", 6))), "cutout", _colour(p))]
	return [pg.rgba(pg.sierpinski_carpet(size, int(p.get("depth", 4))), _colour(p), "opaque")]


# -- registry ------------------------------------------------------------------------------------------------

_C = {"colour": ("ffffff", "tint baked in (RRGGBB); white tints best in TEV")}
_V = {"variants": (1, "how many seeded variants to pack into the sheet")}
_F = {"frames": (16, "flipbook frames"), "fps": (15, "playback rate written to the sidecar")}

ASSETS: dict[str, Asset] = {a.name: a for a in [
	Asset("glow", "fx", "soft round glow (lights, pickups, halos)", _glow, "add", size=64,
		params={**_C, "core": (0.12, "core size"), "falloff": (2.0, "skirt power")}),
	Asset("spark", "fx", "stretched spark streak; stretch it along velocity", _spark, "add", size=64,
		params={**_C, "stretch": (6.0, "length / width")}),
	Asset("flash", "fx", "muzzle flash stars (4 variants)", _flash, "add", size=64,
		params={**_C, "rays": (5, "spikes"), "variants": (4, "variants")}),
	Asset("puff", "fx", "soft cloud puff", _puff, "alpha", size=64, params={**_V, "density": (1.0, "opacity")}),
	Asset("smoke", "fx", "rising, fading smoke flipbook", _smoke, "alpha", size=64, frames=16, fps=15, params=_F),
	Asset("fire", "fx", "looping flame flipbook", _fire, "add", size=64, frames=16, fps=20, role="color",
		params={**_F, "ramp": ("fire", "colour ramp")}),
	Asset("explosion", "fx", "fireball to smoke flipbook", _explosion, "alpha", size=64, frames=16, fps=20, role="color",
		params={**_F, "ramp": ("fire", "colour ramp")}),
	Asset("shockwave", "fx", "expanding ring (scale it up over time)", _shockwave, "add", size=128,
		params={**_C, "width": (0.06, "ring width")}),
	Asset("dust", "fx", "cluster of dust specks", _dust, "alpha", size=64, params={"specks": (24, "specks")}),
	Asset("bubble", "fx", "bubble with rim and highlight", _bubble, "alpha", size=32),
	Asset("rain", "fx", "rain streak (tall and thin)", _rain, "alpha", size=64),
	Asset("snowflake", "fx", "snowflakes: branch (stylised), crystal growth (Reiter) styles, or koch", _snowflake, "alpha",
		size=64, params={**_C, **_V, "style": ("branch", "branch | koch | random | " + " | ".join(pg.CRYSTALS)),
			"depth": (3, "branch levels")}),
	Asset("sparkle", "fx", "twinkling star with diffraction spikes", _sparkle, "add", size=64,
		params={**_C, "points": (4, "spikes"), "core": (0.05, "core size"), "spikes": (1.0, "spike strength")}),
	Asset("star", "fx", "filled n-point star (pickups, UI)", _star, "alpha", size=64,
		params={**_C, "points": (5, "points"), "inner": (0.45, "inner radius"), "hard": (0, "1 = cut-out alpha")}),
	Asset("beam", "fx", "light shaft / cone, bright at the top", _beam, "add", size=32,
		params={**_C, "aspect": (4, "height / width")}),
	Asset("blob_shadow", "decal", "round contact shadow", _blob_shadow, "alpha", size=64,
		params={"strength": (0.8, "darkness")}),
	Asset("scorch", "decal", "burn mark", _scorch, "alpha", size=64, params=_V),
	Asset("bullet_hole", "decal", "bullet hole with cracks", _bullet_hole, "alpha", size=32, params=_V),
	Asset("splat", "decal", "paint splat with droplets (tint it)", _splat, "alpha", size=64,
		params={**_C, **_V, "drops": (9, "droplets")}),
	Asset("noise", "tile", "seamless noise: fbm, worley, cells or warp", _noise, "opaque", "repeat", size=128, role="mask",
		params={"kind": ("fbm", "fbm | worley | cells | warp"), "cells": (4, "base cells"), "octaves": (5, "fbm octaves"),
			"points": (24, "worley points")}),
	Asset("clouds", "tile", "seamless cloud layer (white with alpha) for a scrolling sky", _clouds, "alpha", "repeat",
		size=128, params={"cover": (0.5, "sky cover 0-1"), "cells": (3, "cloud scale")}),
	Asset("caustics", "tile", "seamless looping water caustics flipbook", _caustics, "add", "repeat", size=64,
		frames=8, fps=10, params={**_C, "frames": (8, "frames"), "points": (12, "cells per tile"), "fps": (10, "fps")}),
	Asset("water_normal", "tile", "seamless water normal map", _water_normal, "opaque", "repeat", size=64, role="normal",
		params={"strength": (3.0, "bumpiness"), "cells": (4, "wave scale")}),
	Asset("starfield", "tile", "seamless night sky; nebula=0.6 adds colour clouds", _starfield, "opaque", "repeat",
		size=256, role="color", params={"density": (1.0, "star density"), "nebula": (0.0, "nebula strength")}),
	Asset("grass", "foliage", "grass tuft cut-out for billboards", _grass, "cutout", size=64,
		params={"colour": ("6eaa3c", "blade colour"), "blades": (14, "blades")}),
	Asset("toon_ramp", "lookup", "banded lighting ramp (N·L along x)", _toon_ramp, "opaque", size=64, role="mask",
		params={"bands": (3, "bands")}),
	Asset("spec_ramp", "lookup", "specular power ramp (N·H along x)", _spec_ramp, "opaque", size=64, role="mask",
		params={"power": (16, "exponent")}),
	Asset("fog_ramp", "lookup", "exponential fog ramp (distance along x)", _fog_ramp, "opaque", size=64, role="mask",
		params={"density": (3.0, "density")}),
	Asset("vignette", "lookup", "screen vignette (multiply)", _vignette, "multiply", size=64, role="mask",
		params={"inner": (0.5, "where darkening starts")}),
	Asset("dither", "lookup", "ordered (Bayer) dither threshold tile", _dither, "opaque", "repeat", size=16, role="mask",
		params={"order": (8, "matrix size: 2, 4 or 8")}),
	Asset("matcap", "lookup", "lit chrome ball for GX_TG_NRM sphere mapping", _matcap, "opaque", size=128, role="color",
		params={"colour": ("c8cdd7", "base colour"), "gloss": (60, "highlight power")}),
	Asset("checker", "debug", "checkerboard", _checker, "opaque", "repeat", size=64, role="mask",
		params={"cells": (8, "cells per side")}),
	Asset("uv_grid", "debug", "UV gradient grid for spotting stretched mapping", _uv_grid, "opaque", "repeat", size=128,
		role="color", params={"cells": (8, "cells per side")}),
	Asset("fractal", "fractal", "escape-time fractal: mandelbrot, julia, burning_ship, tricorn", _fractal, "opaque",
		size=128, role="color", params={"kind": ("mandelbrot", " | ".join(pg.FRACTALS)), "ramp": ("fire", " | ".join(pg.RAMPS)),
			"zoom": (1.0, "zoom"), "x": (None, "centre x"), "y": (None, "centre y"), "cx": (-0.8, "julia c real"),
			"cy": (0.156, "julia c imaginary"), "iterations": (200, "iterations")}),
	Asset("sierpinski", "fractal", "Sierpinski carpet (seamless) or triangle", _sierpinski, "opaque", "repeat", size=128,
		role="mask", params={**_C, "kind": ("carpet", "carpet | triangle"), "depth": (4, "levels")}),
]}

# Ready-made bundles: `gxbake kit @weather` etc.
BUNDLES = {
	"basic": ["glow", "spark", "puff", "smoke", "blob_shadow", "sparkle"],
	"combat": ["flash", "spark", "explosion", "smoke", "shockwave", "scorch", "bullet_hole"],
	"weather": ["rain", "snowflake:variants=4", "snowflake:style=random,variants=4", "clouds", "puff"],
	"water": ["caustics", "water_normal", "bubble", "puff"],
	"night": ["starfield:nebula=0.6", "sparkle", "glow", "snowflake:style=koch"],
	"lookups": ["toon_ramp", "spec_ramp", "fog_ramp", "vignette", "dither", "matcap"],
	"debug": ["checker", "uv_grid"],
	"fractals": ["fractal", "fractal:kind=julia,ramp=ice", "fractal:kind=burning_ship,ramp=magma", "sierpinski"],
	"all": list(ASSETS),
}


def parse_spec(spec: str) -> tuple[str, dict]:
	"""'name' or 'name:key=val,key=val' → (name, params)."""
	name, _, rest = spec.partition(":")
	name = name.strip().lower().replace("-", "_")
	params: dict = {}
	for part in filter(None, (s.strip() for s in rest.split(","))):
		k, eq, v = part.partition("=")
		if not eq:
			raise ValueError(f"{spec}: parameters are key=value")
		params[k.strip().lower()] = v.strip()
	return name, params


def expand_specs(specs: list[str]) -> list[str]:
	out = []
	for s in specs:
		if s.startswith("@"):
			b = s[1:].lower()
			if b not in BUNDLES:
				raise ValueError(f"unknown bundle {s!r} (one of {', '.join('@' + k for k in BUNDLES)})")
			out += BUNDLES[b]
		elif s.lower() == "all":
			out += BUNDLES["all"]
		else:
			out.append(s)
	return out


def _num(v):
	if isinstance(v, str):
		try:
			f = float(v)
			return int(f) if f.is_integer() and "." not in v else f
		except ValueError:
			return v
	return v


def sheet_layout(n: int, w: int, h: int) -> tuple[int, int]:
	"""Columns and rows for n frames: power-of-two columns, sheet as square as it can be."""
	if n <= 1:
		return 1, 1
	best = None
	cols = 1
	while cols <= n:
		rows = -(-n // cols)
		rows_p2 = 1 << (rows - 1).bit_length()
		sw, sh = cols * w, rows_p2 * h
		score = (sw * sh, abs(math.log2(sw / sh)))
		if best is None or score < best[0]:
			best = (score, cols, rows)
		cols *= 2
	return best[1], best[2]


def pack_sheet(frames: list[np.ndarray]) -> tuple[np.ndarray, int, int]:
	h, w = frames[0].shape[:2]
	cols, rows = sheet_layout(len(frames), w, h)
	rows_p2 = 1 << (rows - 1).bit_length() if rows > 1 else 1
	sheet = np.zeros((rows_p2 * h, cols * w, 4), np.uint8)
	for i, f in enumerate(frames):
		r, c = divmod(i, cols)
		sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = f
	return sheet, cols, rows


def make(spec: str, seed: int = 0, size: int = 0, overrides: dict | None = None) -> Made:
	"""Generate one asset from a spec string."""
	name, params = parse_spec(spec)
	if name not in ASSETS:
		raise ValueError(f"unknown kit asset {name!r} (gxbake kit --list)")
	a = ASSETS[name]
	params = {**(overrides or {}), **{k: _num(v) for k, v in params.items()}}
	unknown = set(params) - set(a.params) - {"seed", "size", "colour", "color", "variants", "frames", "fps"}
	if unknown:
		raise ValueError(f"{name}: unknown parameter(s) {', '.join(sorted(unknown))} "
			f"(it takes {', '.join(a.params) or 'seed, size'})")
	seed = int(params.get("seed", seed))
	sz = int(params.get("size", size or a.size))
	if sz < 4 or sz > 1024:
		raise ValueError(f"{name}: size {sz} out of range 4-1024")
	frames = a.make(sz, seed, params)
	if not frames:
		raise ValueError(f"{name}: generated nothing")
	sheet, cols, rows = pack_sheet(frames)
	return Made(a, name, sheet, frames, cols, rows, {"seed": seed, "size": sz, **params})


def make_all(specs: list[str], seed: int = 0, size: int = 0, overrides: dict | None = None) -> list[Made]:
	out: list[Made] = []
	used: dict[str, int] = {}
	for s in expand_specs(specs):
		m = make(s, seed, size, overrides)
		n = used.get(m.key, 0)
		used[m.key] = n + 1
		if n:
			m.key = f"{m.key}_{n + 1}"
		out.append(m)
	return out


def listing() -> list[dict]:
	return [{"name": a.name, "group": a.group, "blend": a.blend, "wrap": a.wrap, "size": a.size,
		"frames": a.frames, "help": a.help, "params": {k: v[1] + (f" (default {v[0]})" if v[0] is not None else "")
			for k, v in a.params.items()}} for a in ASSETS.values()]


def c_header(made: list[Made], guard: str) -> str:
	"""Defines per asset: TPL index, flipbook layout and blend, for C code that draws them."""
	from .build import safe_name

	g = safe_name(guard).upper()
	lines = ["/* generated by gxbake kit: TPL image indices and how to draw each asset */",
		f"#ifndef {g}_H", f"#define {g}_H", "",
		"/* blend: 0 add, 1 alpha, 2 cutout, 3 opaque, 4 multiply */"]
	for i, m in enumerate(made):
		n = safe_name(m.key).upper()
		inf = m.info()
		lines += [f"#define {g}_{n} {i}", f"#define {g}_{n}_FRAMES {inf['frames']}",
			f"#define {g}_{n}_COLS {inf['cols']}", f"#define {g}_{n}_ROWS {inf['rows']}",
			f"#define {g}_{n}_BLEND {BLENDS.index(m.asset.blend)}"]
		if inf["fps"]:
			lines.append(f"#define {g}_{n}_FPS {inf['fps']:g}f")
	lines += [f"#define {g}_COUNT {len(made)}", "", "#endif", ""]
	return "\n".join(lines)


def frame_uv(info: dict, frame: int, sheet_w: int, sheet_h: int) -> tuple[float, float, float, float]:
	"""u0, v0, u1, v1 of flipbook frame `frame` (wraps) in a sheet of the given size."""
	n = max(1, info["frames"])
	f = frame % n
	c, r = f % info["cols"], f // info["cols"]
	fw, fh = info["frame"]
	return c * fw / sheet_w, r * fh / sheet_h, (c + 1) * fw / sheet_w, (r + 1) * fh / sheet_h
