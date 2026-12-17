"""Procedural skies: time of day, sun, moon, clouds and stars, straight into the port's sky sides.

A procedural sky is a `skybox.SkySource` like a panorama is, but it is
computed for each direction the side renderer asks for, so there is no
panorama to resample and no seam: the clouds lie on a flat layer overhead
sampled from a tileable noise tile, and the stars are hashed from the
direction itself.

Named in place of a file wherever a sky is read: `gxbake sky @sunset -o out`,
`[[sky]] inputs = ["@night:moon=0.6,seed=4"]`, and the app's Generate tab.
A spec is `@preset` with optional `key=value` parameters after a colon:

  sun        sun elevation in degrees (negative: below the horizon)
  azimuth    engine yaw the sun stands at (270 = the ft side, 0 = rt)
  clouds     cloud cover 0..1;  cloud_scale  bigger = bigger clouds;  cloud_height
  haze       horizon haze 0..1 (thicker air: paler, warmer horizon)
  stars      star brightness 0..1 (they fade in as the sun sets)
  moon       moon phase 0 (new) .. 1 (full); moon_el / moon_az place it
  zenith, horizon, ground   colour overrides (RRGGBB)
  seed       clouds and stars

The sky model is a hand-tuned analytic one (a zenith-to-horizon gradient whose
colours follow the sun's height, Rayleigh-like reddening near the horizon, a
Mie-like halo and a sun disc), chosen to read well at 128² in CMPR rather than
to be physically exact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np

from . import procgen as pg


@dataclass
class SkyParams:
	sun: float = 35.0
	azimuth: float = 270.0
	clouds: float = 0.35
	cloud_scale: float = 1.0
	cloud_height: float = 1.0
	haze: float = 0.3
	stars: float = 0.0
	moon: float = 0.0
	moon_el: float = 40.0
	moon_az: float = 90.0
	zenith: str = ""
	horizon: str = ""
	ground: str = ""
	seed: int = 0


PRESETS: dict[str, dict] = {
	"day": {"sun": 50, "clouds": 0.35, "haze": 0.25},
	"morning": {"sun": 14, "azimuth": 0, "clouds": 0.25, "haze": 0.45},
	"sunset": {"sun": 3, "clouds": 0.45, "haze": 0.6},
	"dusk": {"sun": -5, "clouds": 0.3, "haze": 0.5, "stars": 0.5, "moon": 0.3, "moon_el": 25},
	"night": {"sun": -30, "clouds": 0.15, "stars": 1.0, "moon": 0.85},
	"overcast": {"sun": 40, "clouds": 0.95, "haze": 0.7},
	"storm": {"sun": 25, "clouds": 1.0, "haze": 0.8, "zenith": "2a3038", "horizon": "59606a"},
	"alien": {"sun": 20, "clouds": 0.4, "haze": 0.4, "zenith": "3a0f4a", "horizon": "e0703a", "ground": "2a1a20",
		"moon": 1.0, "moon_el": 30, "moon_az": 200},
}


def parse(spec: str) -> tuple[str, SkyParams]:
	"""'@sunset' or '@sunset:sun=6,clouds=0.7' → (name, params)."""
	s = spec[1:] if spec.startswith("@") else spec
	name, _, rest = s.partition(":")
	name = name.strip().lower() or "day"
	if name not in PRESETS:
		raise ValueError(f"unknown sky preset {name!r} (one of {', '.join(PRESETS)})")
	vals = dict(PRESETS[name])
	known = {f.name: f.type for f in fields(SkyParams)}
	for part in filter(None, (p.strip() for p in rest.split(","))):
		k, eq, v = part.partition("=")
		k = k.strip().lower()
		if not eq or k not in known:
			raise ValueError(f"sky parameter {part!r}: key=value with key one of {', '.join(known)}")
		vals[k] = v.strip() if k in ("zenith", "horizon", "ground") else (int(float(v)) if k == "seed" else float(v))
	return name, SkyParams(**vals)


def _hex(c: str, default) -> np.ndarray:
	if not c:
		return np.asarray(default, np.float64)
	c = c.lstrip("#")
	if len(c) != 6:
		raise ValueError(f"colour {c!r}: use RRGGBB")
	return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], np.float64)


def _mix(a, b, t):
	return a + (b - a) * t


def _palette(sun_el: float, haze: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	"""(zenith, horizon, sun colour, ground) for a sun height in degrees."""
	day_z, day_h = np.array([40, 95, 190.0]), np.array([170, 205, 235.0])
	gold_z, gold_h = np.array([55, 80, 150.0]), np.array([250, 150, 80.0])
	dusk_z, dusk_h = np.array([18, 24, 60.0]), np.array([110, 70, 95.0])
	night_z, night_h = np.array([3, 5, 14.0]), np.array([12, 18, 34.0])
	e = sun_el
	if e >= 20:
		z, h = day_z, day_h
	elif e >= 2:
		t = (e - 2) / 18
		z, h = _mix(gold_z, day_z, t), _mix(gold_h, day_h, t ** 0.7)
	elif e >= -8:
		t = (e + 8) / 10
		z, h = _mix(dusk_z, gold_z, t), _mix(dusk_h, gold_h, t)
	elif e >= -18:
		t = (e + 18) / 10
		z, h = _mix(night_z, dusk_z, t), _mix(night_h, dusk_h, t)
	else:
		z, h = night_z, night_h
	h = _mix(h, np.array([235, 225, 215.0]) * max(0.15, min(1.0, (e + 10) / 30)), haze * 0.35)
	warm = np.clip((25 - e) / 25, 0, 1)
	sun_c = _mix(np.array([255, 250, 235.0]), np.array([255, 150, 70.0]), warm)
	ground = (h * 0.3 + np.array([22, 20, 16.0])) * max(0.12, min(1.0, (e + 12) / 40))
	return z, h, sun_c, ground


def _dir(el: float, az: float) -> np.ndarray:
	e, a = math.radians(el), math.radians(az)
	return np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])


def _hash3(i: np.ndarray, seed: int) -> np.ndarray:
	"""Integer lattice cell → three uniform floats in 0..1 (deterministic, vectorised)."""
	h = (i[..., 0].astype(np.uint64) * np.uint64(73856093)) ^ (i[..., 1].astype(np.uint64) * np.uint64(19349663)) \
		^ (i[..., 2].astype(np.uint64) * np.uint64(83492791)) ^ np.uint64((seed * 2654435761) & 0xFFFFFFFF)
	out = []
	for k in range(3):
		h = (h ^ (h >> np.uint64(13))) * np.uint64(0x5BD1E995) & np.uint64(0xFFFFFFFF)
		h = h ^ (h >> np.uint64(15)) ^ np.uint64(k * 0x9E3779B9 & 0xFFFFFFFF)
		out.append((h & np.uint64(0xFFFFFF)).astype(np.float64) / float(0xFFFFFF))
	return np.stack(out, -1)


def _stars(d: np.ndarray, seed: int, cells: int = 160) -> np.ndarray:
	"""Point stars hashed from the direction: brightness per direction (0..~2)."""
	p = d * cells
	i = np.floor(p).astype(np.int64)
	r = _hash3(i, seed)
	centre = i + 0.15 + 0.7 * r	# one candidate star per lattice cell, inside it
	dist = np.linalg.norm(p - centre, axis=-1)
	on = r[..., 0] < 0.035	# only a few cells hold a star
	mag = 0.25 + 1.6 * r[..., 1] ** 6	# few bright, many faint
	return np.where(on, mag * np.exp(-(dist / 0.18) ** 2), 0.0)


class ProceduralSky:
	def __init__(self, params: SkyParams):
		self.p = params
		self.sun = _dir(params.sun, params.azimuth)
		self.moon = _dir(params.moon_el, params.moon_az)
		z, h, sc, gr = _palette(params.sun, params.haze)
		self.zenith = _hex(params.zenith, z)
		self.horizon = _hex(params.horizon, h)
		self.sun_c = sc
		self.ground = _hex(params.ground, gr)
		self.tile = pg.domain_warp(256, params.seed + 101, 0.22, 6, 4) * 0.6 + pg.fbm_tile(256, params.seed + 7, 6, 8) * 0.4
		self.day = float(np.clip((params.sun + 6) / 18, 0, 1))	# 0 at night, 1 in daylight

	def __call__(self, dirs) -> np.ndarray:
		p = self.p
		d = np.asarray(dirs, np.float64)
		d = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-12)
		z = d[..., 2]
		up = np.clip(z, 0, 1)
		# gradient: horizon colour fades into the zenith colour, faster when the air is clear
		t = up ** (0.45 + 0.4 * (1 - p.haze))
		col = _mix(self.horizon, self.zenith, t[..., None])
		cosg = np.clip(d @ self.sun, -1, 1)
		# reddened horizon glow toward the sun when it is low
		low = math.exp(-max(p.sun, -6) / 12) if p.sun < 30 else 0.0
		glow = np.clip(cosg, 0, 1) ** 4 * (1 - up) ** 3 * low
		col = col + glow[..., None] * self.sun_c * 0.55 * min(1.0, self.day + 0.3)
		# Mie halo and the disc (only while the sun is up)
		if p.sun > -2:
			halo = np.clip(cosg, 0, 1) ** 220 * 0.9 + np.clip(cosg, 0, 1) ** 24 * 0.18 * (0.5 + p.haze)
			disc = pg.smoothstep(math.cos(math.radians(1.6)), math.cos(math.radians(1.1)), cosg)
			vis = pg.smoothstep(-2.0, 1.0, p.sun) * (1 - 0.85 * min(1.0, p.clouds) ** 2)
			col = col + (halo[..., None] * self.sun_c + disc[..., None] * np.array([255, 252, 240.0]) * 1.4) * vis
		# stars and moon at night
		night = 1 - self.day
		if p.stars > 0 and night > 0:
			s = _stars(d, p.seed) * pg.smoothstep(0.0, 0.25, z) * p.stars * night
			col = col + s[..., None] * np.array([235, 240, 255.0])
		if p.moon > 0:
			cm = np.clip(d @ self.moon, -1, 1)
			ang = np.arccos(cm)
			rad = math.radians(2.2)
			inside = ang < rad
			# phase: light the side facing a virtual sun across the moon
			right = np.cross(self.moon, np.array([0.0, 0.0, 1.0]))
			right /= max(np.linalg.norm(right), 1e-9)
			x = (d @ right) / max(math.sin(rad), 1e-6)
			lit = pg.smoothstep(1 - 2 * p.moon - 0.08, 1 - 2 * p.moon + 0.08, -x)
			mo = inside * (0.25 + 0.75 * lit) * (0.35 + 0.65 * night)
			col = col * (1 - inside[..., None] * 0.9) + mo[..., None] * np.array([235, 235, 225.0])
			col = col + (np.clip(cm, 0, 1) ** 600 * 0.35 * night)[..., None] * np.array([200, 210, 230.0])
		# clouds on a flat layer overhead
		if p.clouds > 0:
			k = 0.35 / max(p.cloud_scale, 1e-3) / max(p.cloud_height, 1e-3)
			zz = np.maximum(z, 0.02)
			u, v = d[..., 0] / zz * k, d[..., 1] / zz * k
			n = self.tile.shape[0]
			x = (u * n).astype(np.int64) % n
			y = (v * n).astype(np.int64) % n
			c = self.tile[y, x]
			cover = pg.smoothstep(0.95 - 1.05 * p.clouds, 1.2 - p.clouds, c)
			cover = cover * pg.smoothstep(0.0, 0.18, z)	# thin out toward the horizon (no smearing)
			lit_c = _mix(self.horizon * 0.45 + 40, np.array([255, 255, 255.0]), self.day) * (0.6 + 0.4 * self.day)
			lit_c = lit_c + glow[..., None] * self.sun_c * 0.8 + (np.clip(cosg, 0, 1) ** 8)[..., None] * self.sun_c * 0.3 * self.day
			shade = (0.75 + 0.25 * c)[..., None]
			cc = lit_c * shade * (1 - 0.45 * pg.smoothstep(0.8, 1.0, p.clouds))
			col = _mix(col, cc, cover[..., None] * 0.95)
		# below the horizon: a soft ground colour, with haze blending the seam
		g = pg.smoothstep(0.0, -0.08, z)[..., None]
		col = _mix(col, _mix(self.horizon, self.ground, 0.75), g)
		return np.clip(col, 0, 255)


def source(spec: str, name: str | None = None):
	"""A skybox.SkySource for a '@preset:params' spec."""
	from .skybox import SkySource

	preset, params = parse(spec)
	stem = name or (f"{preset}" if ":" not in spec else f"{preset}{params.seed}" if params.seed else preset)
	return SkySource("procedural", stem, ProceduralSky(params), [])


def is_spec(raw: str) -> bool:
	return isinstance(raw, str) and raw.startswith("@")
