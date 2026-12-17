"""Procedural pictures: noise, soft shapes, snowflakes, stars and fractals.

Everything here is a pure function of its arguments and a seed, returns float
arrays in 0..1 (or RGBA uint8 once coloured) and uses numpy only, so the same
seed gives the same bytes on every machine. `kit`, `flare` and the sky helpers
build on these.

Tileable noise (`value_tile`, `fbm_tile`, `worley_tile`) wraps at the image
edge, so a texture made from it repeats without a seam under GX_REPEAT.

Snowflakes come two ways:
- `snowflake_crystal`: Reiter's hexagonal cellular automaton (2005), a vapour
  diffusion and freezing model that grows dendrites, plates and sectored
  plates depending on (alpha, beta, gamma), with true six-fold symmetry.
- `snowflake_branch`: a random branching skeleton drawn in one 30° wedge and
  mirrored twelve times. Faster, and stylised the way games draw them.

Fractals: escape-time Mandelbrot, Julia and Burning Ship with smooth
(normalised iteration count) colouring, plus Sierpinski carpets and the Koch
snowflake outline.
"""

from __future__ import annotations

import math

import numpy as np

# -- basics ---------------------------------------------------------------------------------------------


def rng(seed: int) -> np.random.Generator:
	return np.random.default_rng(int(seed) & 0xFFFFFFFF)


def smoothstep(e0: float, e1: float, x):
	t = np.clip((np.asarray(x, np.float64) - e0) / (e1 - e0 if e1 != e0 else 1e-9), 0.0, 1.0)
	return t * t * (3 - 2 * t)


def coords(size: int, ss: int = 1, aspect: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
	"""Pixel-centre coordinates in -1..1 (y up), `ss`× supersampled. aspect = width / height."""
	w, h = max(1, round(size * aspect)) * ss, size * ss
	x = (np.arange(w) + 0.5) / w * 2 - 1
	y = 1 - (np.arange(h) + 0.5) / h * 2
	return np.meshgrid(x * aspect, y)


def downsample(a: np.ndarray, ss: int) -> np.ndarray:
	"""Box filter an ss× supersampled array (H×W or H×W×C) back down."""
	if ss <= 1:
		return a
	h, w = a.shape[0] // ss, a.shape[1] // ss
	a = a[:h * ss, :w * ss]
	return a.reshape(h, ss, w, ss, *a.shape[2:]).mean(axis=(1, 3))


def normalize(a: np.ndarray) -> np.ndarray:
	lo, hi = float(a.min()), float(a.max())
	return np.zeros_like(a, np.float64) if hi - lo < 1e-12 else (a - lo) / (hi - lo)


def rgba(grey: np.ndarray, colour=(255, 255, 255), alpha: str = "grey", alpha_map: np.ndarray | None = None) -> np.ndarray:
	"""Float 0..1 picture → RGBA8. alpha: grey (white on clear, tint in TEV), opaque, or map."""
	g = np.clip(grey, 0, 1)
	out = np.empty(g.shape + (4,), np.uint8)
	c = np.asarray(colour, np.float64)
	if alpha == "grey":
		out[..., :3] = np.round(c).astype(np.uint8)
		out[..., 3] = np.round(g * 255).astype(np.uint8)
	else:
		out[..., :3] = np.round(g[..., None] * c).astype(np.uint8)
		a = np.ones_like(g) if alpha == "opaque" else np.clip(alpha_map, 0, 1)
		out[..., 3] = np.round(a * 255).astype(np.uint8)
	return out


def colourize(t: np.ndarray, ramp: list[tuple[float, tuple[int, int, int]]]) -> np.ndarray:
	"""t in 0..1 through a colour ramp [(pos, (r, g, b)), ...] → H×W×3 float 0..255."""
	pos = np.array([p for p, _c in ramp], np.float64)
	cols = np.array([c for _p, c in ramp], np.float64)
	t = np.clip(t, 0, 1)
	return np.stack([np.interp(t, pos, cols[:, k]) for k in range(3)], -1)


RAMPS: dict[str, list[tuple[float, tuple[int, int, int]]]] = {
	"grey": [(0, (0, 0, 0)), (1, (255, 255, 255))],
	"fire": [(0, (0, 0, 0)), (0.3, (120, 10, 0)), (0.6, (255, 120, 0)), (0.85, (255, 230, 90)), (1, (255, 255, 255))],
	"ice": [(0, (0, 0, 10)), (0.4, (20, 60, 140)), (0.75, (120, 200, 255)), (1, (255, 255, 255))],
	"toxic": [(0, (0, 0, 0)), (0.5, (30, 140, 20)), (0.85, (180, 255, 60)), (1, (255, 255, 220))],
	"magma": [(0, (0, 0, 4)), (0.35, (90, 20, 110)), (0.65, (230, 80, 60)), (0.9, (252, 200, 120)), (1, (252, 253, 191))],
	"rainbow": [(0, (255, 0, 0)), (0.17, (255, 160, 0)), (0.33, (255, 255, 0)), (0.5, (0, 220, 0)),
		(0.67, (0, 120, 255)), (0.83, (90, 0, 200)), (1, (255, 0, 160))],
	"gold": [(0, (0, 0, 0)), (0.4, (110, 60, 10)), (0.75, (230, 180, 70)), (1, (255, 250, 220))],
	"sky": [(0, (6, 8, 30)), (0.5, (40, 70, 150)), (1, (200, 225, 255))],
}


# -- tileable noise -----------------------------------------------------------------------------------


def value_tile(size: int, cells: int, seed: int, height: int | None = None) -> np.ndarray:
	"""Smooth value noise on a `cells`-periodic lattice: tiles seamlessly at size×height."""
	h = height or size
	lat = rng(seed).random((cells, cells))
	y = (np.arange(h) + 0.5) / h * cells
	x = (np.arange(size) + 0.5) / size * cells
	xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
	xf, yf = x - xi, y - yi
	sx, sy = xf * xf * (3 - 2 * xf), yf * yf * (3 - 2 * yf)
	x0, x1 = xi % cells, (xi + 1) % cells
	y0, y1 = yi % cells, (yi + 1) % cells
	a = lat[np.ix_(y0, x0)] * (1 - sx) + lat[np.ix_(y0, x1)] * sx
	b = lat[np.ix_(y1, x0)] * (1 - sx) + lat[np.ix_(y1, x1)] * sx
	return a * (1 - sy[:, None]) + b * sy[:, None]


def fbm_tile(size: int, seed: int, octaves: int = 5, cells: int = 4, gain: float = 0.5,
		height: int | None = None) -> np.ndarray:
	"""Fractal (octave-summed) value noise, normalised to 0..1; tiles."""
	total = np.zeros((height or size, size))
	amp, norm = 1.0, 0.0
	for o in range(octaves):
		c = cells << o
		if c > size:
			break
		total += amp * value_tile(size, c, seed * 131 + o, height)
		norm += amp
		amp *= gain
	return normalize(total / max(norm, 1e-9))


def worley_tile(size: int, points: int, seed: int, second: bool = False) -> np.ndarray:
	"""Cellular noise: distance to the nearest (or F2 − F1 with `second`) of `points` feature
	points, measured on the torus so it tiles. 0..1."""
	pts = rng(seed).random((points, 2))
	y, x = np.mgrid[0:size, 0:size]
	p = np.stack(((x + 0.5) / size, (y + 0.5) / size), -1).reshape(-1, 1, 2)
	d = np.abs(p - pts[None])
	d = np.minimum(d, 1 - d)
	dist = np.sqrt((d ** 2).sum(-1))
	dist.sort(axis=1)
	f = (dist[:, 1] - dist[:, 0]) if second and points > 1 else dist[:, 0]
	return normalize(f.reshape(size, size))


def domain_warp(size: int, seed: int, strength: float = 0.15, octaves: int = 5, cells: int = 4) -> np.ndarray:
	"""fbm sampled through another fbm (wispy, smoke-like); tiles."""
	wx = fbm_tile(size, seed + 11, 4, cells) - 0.5
	wy = fbm_tile(size, seed + 23, 4, cells) - 0.5
	base = fbm_tile(size, seed, octaves, cells)
	y, x = np.mgrid[0:size, 0:size]
	sx = (x + wx * strength * size).astype(int) % size
	sy = (y + wy * strength * size).astype(int) % size
	return base[sy, sx]


def tile_mask(rx: np.ndarray, ry: np.ndarray, width: float = 0.08) -> np.ndarray:
	"""1 in the middle, falling to 0 at the image edge (for blobs that must not touch it)."""
	r = np.maximum(np.abs(rx), np.abs(ry))
	return 1 - smoothstep(1 - width, 1.0, r)


# -- soft shapes ---------------------------------------------------------------------------------------


def radial(x: np.ndarray, y: np.ndarray) -> np.ndarray:
	return np.sqrt(x * x + y * y)


def glow(r: np.ndarray, core: float = 0.08, falloff: float = 2.2) -> np.ndarray:
	"""Bright core with an inverse-power skirt that reaches exactly 0 at r = 1."""
	g = 1.0 / (1.0 + (r / max(core, 1e-4)) ** falloff)
	edge = 1.0 / (1.0 + (1 / max(core, 1e-4)) ** falloff)
	return np.clip((g - edge) / (1 - edge), 0, 1)


def gaussian(r: np.ndarray, sigma: float) -> np.ndarray:
	return np.exp(-0.5 * (r / max(sigma, 1e-6)) ** 2)


def ring(r: np.ndarray, radius: float, width: float) -> np.ndarray:
	return np.exp(-0.5 * ((r - radius) / max(width, 1e-6)) ** 2)


def polygon_dist(x: np.ndarray, y: np.ndarray, sides: int, rotation: float = 0.0) -> np.ndarray:
	"""'Radius' of a regular n-gon through (x, y): 1 on an n-gon with circumradius 1."""
	a = np.arctan2(y, x) - rotation
	seg = 2 * math.pi / sides
	k = np.mod(a, seg) - seg / 2
	return radial(x, y) * np.cos(k) / math.cos(math.pi / sides)


def rays(x: np.ndarray, y: np.ndarray, count: int, sharpness: float = 24.0, seed: int = 0,
		jitter: float = 0.0, rotation: float = 0.0) -> np.ndarray:
	"""Star-burst rays: `count` spokes whose brightness falls along r. jitter varies their length."""
	a = np.arctan2(y, x) - rotation
	spokes = np.abs(np.cos(a * count / 2)) ** sharpness
	r = radial(x, y)
	if jitter > 0:
		lens = 1 - jitter * rng(seed).random(count)
		idx = np.round(np.mod(a, 2 * math.pi) / (2 * math.pi) * count).astype(int) % count
		reach = lens[idx]
	else:
		reach = 1.0
	return spokes * np.clip(1 - r / reach, 0, 1) ** 1.5


def hex_to_xy(q: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	return q + r * 0.5, r * (math.sqrt(3) / 2)


# -- snowflakes ----------------------------------------------------------------------------------------

# Reiter parameter sets (alpha = diffusion, beta = background vapour, gamma = vapour added to
# receptive cells) that grow recognisable shapes, picked by `style` or at random from the seed.
CRYSTALS = {
	"dendrite": (1.0, 0.40, 0.0010),
	"fern": (1.0, 0.30, 0.0005),
	"stellar": (1.0, 0.65, 0.0010),
	"broad": (1.0, 0.50, 0.0100),
	"needle": (2.67, 0.50, 0.0001),
	"feather": (1.0, 0.70, 0.0005),
	"lace": (1.0, 0.95, 0.0),
}


def reiter(radius: int, alpha: float, beta: float, gamma: float, steps: int = 0, reach: float = 0.6) -> np.ndarray:
	"""Grow a Reiter snowflake on a hex grid of `radius` cells until its tips reach `reach` of the
	way out (the rest is the vapour field around it). Returns the state s (≥1 = ice) on an
	axial-coordinate (2R+1)² array; cells outside the hexagon are NaN."""
	n = 2 * radius + 1
	q, r = np.meshgrid(np.arange(n) - radius, np.arange(n) - radius)
	hexr = np.maximum(np.maximum(np.abs(q), np.abs(r)), np.abs(q + r))
	inside = hexr <= radius
	edge = hexr == radius
	s = np.full((n, n), float(beta))
	s[radius, radius] = 1.0
	nbrs = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, -1), (-1, 1))

	def nsum(a):
		p = np.pad(a, 1)
		return sum(p[1 + dy:1 + dy + n, 1 + dx:1 + dx + n] for dy, dx in nbrs)

	stop = max(2, int(radius * reach))
	for _ in range(steps or radius * 400):
		frozen = s >= 1
		if (frozen & (hexr >= stop)).any():
			break
		receptive = frozen | (nsum(frozen.astype(np.float64)) > 0)
		u = np.where(receptive, 0.0, s)
		v = np.where(receptive, s + gamma, 0.0)
		u = u + alpha / 12.0 * (nsum(u) - 6 * u)
		s = u + v
		s[edge | ~inside] = beta
	s[~inside] = np.nan
	return s


def snowflake_crystal(size: int, seed: int = 0, style: str = "", radius: int = 0, ss: int = 2) -> np.ndarray:
	"""Reiter snowflake rendered to a size² picture (0..1): ice brightness with brighter ridges."""
	g = rng(seed)
	if style and style not in CRYSTALS:
		raise ValueError(f"unknown snowflake style {style!r} (one of {', '.join(CRYSTALS)})")
	a, b, c = CRYSTALS[style] if style else CRYSTALS[sorted(CRYSTALS)[g.integers(len(CRYSTALS))]]
	if seed and not style:	# random style: a little variety around the chosen set
		b = float(np.clip(b * (1 + g.normal(0, 0.04)), 0.2, 0.97))
	if seed:
		c = float(max(0.0, c * (1 + g.normal(0, 0.2))))
	radius = radius or max(40, min(110, size // 2))
	s = reiter(radius, a, b, c)
	ice = np.nan_to_num(s, nan=0.0) >= 1
	n = s.shape[0]
	q, r = np.meshgrid(np.arange(n) - radius, np.arange(n) - radius)
	ext = max(1.0, float(np.max(np.maximum(np.maximum(np.abs(q), np.abs(r)), np.abs(q + r))[ice])))
	x, y = coords(size, ss)
	k = (ext + 1) / 0.97	# cells per unit: the flake's tips land just inside the square
	rr = y * k / (math.sqrt(3) / 2)
	qq = x * k - rr * 0.5
	qi, ri = np.round(qq).astype(int) + radius, np.round(rr).astype(int) + radius
	ok = (qi >= 0) & (qi < n) & (ri >= 0) & (ri < n)
	val = np.zeros_like(x)
	val[ok] = np.nan_to_num(s[ri[ok], qi[ok]], nan=0.0)
	ice_px = val >= 1
	top = float(np.nanmax(np.where(ice, s, np.nan))) if ice.any() else 1.0
	shade = np.where(ice_px, 0.5 + 0.5 * np.clip((val - 1) / max(top - 1, 1e-6), 0, 1) ** 0.6, 0.0)
	return np.clip(downsample(shade, ss), 0, 1)


def snowflake_branch(size: int, seed: int = 0, depth: int = 3, branches: int = 4, width: float = 0.045,
		ss: int = 3) -> np.ndarray:
	"""Stylised six-arm flake: one random branching arm, mirrored into 12 wedges. 0..1."""
	from PIL import Image, ImageDraw

	g = rng(seed)
	S = size * ss
	img = Image.new("L", (S, S), 0)
	d = ImageDraw.Draw(img)
	c = S / 2
	unit = S * 0.47
	segs: list[tuple[float, float, float, float, float]] = []	# x0, y0, x1, y1, width (arm space: +x)

	def arm(x0, y0, ang, length, w, level):
		x1, y1 = x0 + math.cos(ang) * length, y0 + math.sin(ang) * length
		segs.append((x0, y0, x1, y1, w))
		if level >= depth:
			return
		for i in range(branches):
			t = (i + 1) / (branches + 1) + g.uniform(-0.06, 0.06)
			bx, by = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
			spread = math.radians(g.choice([45, 60, 60, 60, 75]))
			sub = length * (1 - t) * g.uniform(0.35, 0.7)
			arm(bx, by, ang + spread, sub, w * 0.7, level + 1)

	arm(0, 0, 0, 1.0, width, 1)
	tip = g.random() < 0.5
	for k in range(6):
		rot = k * math.pi / 3
		for mirror in (1, -1):
			cr, sr = math.cos(rot), math.sin(rot)
			for x0, y0, x1, y1, w in segs:
				pts = []
				for px, py in ((x0, y0 * mirror), (x1, y1 * mirror)):
					pts.append((c + (px * cr - py * sr) * unit, c - (px * sr + py * cr) * unit))
				d.line(pts, fill=255, width=max(1, round(w * unit)))
			if tip:
				tx, ty = c + cr * unit * 0.98, c - sr * unit * 0.98
				rad = width * unit * 1.6
				d.regular_polygon((tx, ty, rad), 6, rotation=math.degrees(rot), fill=255)
	d.regular_polygon((c, c, width * unit * 3.2), 6, fill=255)
	a = np.asarray(img, np.float64) / 255
	return np.clip(downsample(a, ss), 0, 1)


# -- stars -------------------------------------------------------------------------------------------


def star_sprite(size: int, points: int = 4, core: float = 0.05, spikes: float = 1.0, seed: int = 0,
		ss: int = 2) -> np.ndarray:
	"""A twinkling star: hot core, soft halo and `points` diffraction spikes. 0..1."""
	x, y = coords(size, ss)
	r = radial(x, y)
	body = glow(r, core, 2.4)
	spike = rays(x, y, points, sharpness=120.0, seed=seed, rotation=math.pi / 2 if points % 2 else 0.0) * spikes
	thin = rays(x, y, points, sharpness=600.0, rotation=math.pi / points, seed=seed) * spikes * 0.35 if points >= 4 else 0
	return np.clip(downsample(body + spike + thin, ss), 0, 1)


def star_shape(size: int, points: int = 5, inner: float = 0.45, ss: int = 3) -> np.ndarray:
	"""A filled n-point star (pickups, UI, hit sparks), point up. 0..1 coverage."""
	from PIL import Image, ImageDraw

	S = size * ss
	poly = []
	for k in range(points * 2):
		a = math.pi / 2 + k * math.pi / points
		rad = (0.96 if k % 2 == 0 else 0.96 * inner) * S / 2
		poly.append((S / 2 + math.cos(a) * rad, S / 2 - math.sin(a) * rad))
	img = Image.new("L", (S, S), 0)
	ImageDraw.Draw(img).polygon(poly, fill=255)
	return downsample(np.asarray(img, np.float64) / 255, ss)


def starfield_tile(size: int, seed: int = 0, density: float = 1.0, nebula: float = 0.0) -> np.ndarray:
	"""Night-sky tile (RGB float 0..1): many faint stars, few bright ones, star colour by temperature.
	Tiles seamlessly; nebula > 0 adds a domain-warped colour cloud."""
	g = rng(seed)
	img = np.zeros((size, size, 3))
	n = int(size * size / 180 * density)
	xs, ys = g.random(n) * size, g.random(n) * size
	mag = g.pareto(2.2, n) * 0.18 + 0.05	# a few very bright, most faint
	temps = [(1.0, 0.75, 0.55), (1.0, 0.9, 0.75), (1.0, 1.0, 1.0), (0.8, 0.88, 1.0), (0.65, 0.75, 1.0)]
	ti = g.choice(len(temps), n, p=[0.12, 0.2, 0.36, 0.2, 0.12])
	yy, xx = np.mgrid[-2:3, -2:3]
	for x, y, m, t in zip(xs, ys, np.minimum(mag, 3.0), ti):
		ix, iy = int(x), int(y)
		fx, fy = x - ix - 0.5, y - iy - 0.5
		sig = 0.45 + 0.35 * min(m, 1.5)
		k = np.exp(-((xx - fx) ** 2 + (yy - fy) ** 2) / (2 * sig * sig)) * m
		rows = (iy + yy) % size
		cols = (ix + xx) % size
		img[rows, cols] += k[..., None] * np.array(temps[t])
	if nebula > 0:
		cloud = domain_warp(size, seed + 7, 0.25, 6, 3) ** 2.2
		hue = fbm_tile(size, seed + 9, 3, 2)
		tint = colourize(hue, [(0, (90, 30, 140)), (0.5, (30, 70, 160)), (1, (170, 40, 90))]) / 255
		img += tint * cloud[..., None] * nebula
	return np.clip(img, 0, 1)


# -- fractals ----------------------------------------------------------------------------------------

FRACTALS = ("mandelbrot", "julia", "burning_ship", "tricorn")


def escape_time(size: int, kind: str = "mandelbrot", centre=(-0.5, 0.0), zoom: float = 1.0,
		c=(-0.8, 0.156), iterations: int = 200, ss: int = 2, aspect: float = 1.0) -> np.ndarray:
	"""Smooth escape-time value (0..1, 0 inside the set) for an escape-time fractal."""
	if kind not in FRACTALS:
		raise ValueError(f"unknown fractal {kind!r} (one of {', '.join(FRACTALS)})")
	x, y = coords(size, ss, aspect)
	span = 1.5 / zoom
	p = (centre[0] + x * span) + 1j * (centre[1] - y * span if kind == "burning_ship" else centre[1] + y * span)
	if kind == "julia":
		z, cc = p.copy(), complex(*c)
	else:
		z, cc = np.zeros_like(p), p
	out = np.zeros(p.shape)
	alive = np.ones(p.shape, bool)
	for i in range(iterations):
		if kind == "burning_ship":
			z[alive] = (np.abs(z[alive].real) + 1j * np.abs(z[alive].imag)) ** 2 + (cc[alive] if np.ndim(cc) else cc)
		elif kind == "tricorn":
			z[alive] = np.conj(z[alive]) ** 2 + cc[alive]
		else:
			z[alive] = z[alive] ** 2 + (cc[alive] if np.ndim(cc) else cc)
		esc = alive & (np.abs(z) > 4.0)
		if esc.any():
			az = np.abs(z[esc])
			out[esc] = i + 1 - np.log2(np.log(az) / math.log(2))
			alive &= ~esc
		if not alive.any():
			break
	val = np.where(alive, 0.0, out)
	esc = val[~alive]
	if esc.size:
		lo, hi = np.percentile(esc, 1), np.percentile(esc, 99.5)
		val = np.where(alive, 0.0, np.clip((val - lo) / max(hi - lo, 1e-9), 0, 1) ** 0.5)
	return downsample(val, ss)


def sierpinski_carpet(size: int, depth: int = 4) -> np.ndarray:
	"""Menger/Sierpinski carpet, 1 = solid; a pattern that tiles."""
	y, x = np.mgrid[0:size, 0:size]
	solid = np.ones((size, size), bool)
	for k in range(depth):
		scale = 3 ** (k + 1)
		cx = (x * scale // size) % 3
		cy = (y * scale // size) % 3
		solid &= ~((cx == 1) & (cy == 1))
	return solid.astype(np.float64)


def sierpinski_triangle(size: int, depth: int = 7, ss: int = 2) -> np.ndarray:
	"""Sierpinski triangle (Pascal's triangle mod 2 on a lattice), 1 = solid."""
	n = size * ss
	y, x = np.mgrid[0:n, 0:n]
	rows = 2 ** depth
	r = (y * rows // n).astype(np.int64)
	half = n / 2
	k = np.floor((x - (half - (r + 0.5) * n / rows / 2)) / (n / rows)).astype(np.int64)
	inside = (k >= 0) & (k <= r)
	kk = np.clip(k, 0, None)
	val = inside & ((kk & (r - kk)) == 0)
	return downsample(val.astype(np.float64), ss)


def koch_snowflake(size: int, depth: int = 4, fill: bool = True, line: float = 0.012, ss: int = 3) -> np.ndarray:
	"""The Koch snowflake curve (filled, or its outline). 0..1."""
	from PIL import Image, ImageDraw

	pts = [complex(math.cos(math.radians(90 + 120 * k)), math.sin(math.radians(90 + 120 * k))) for k in range(3)]
	for _ in range(depth):
		nxt = []
		rot = complex(math.cos(-math.pi / 3), math.sin(-math.pi / 3))
		for i, a in enumerate(pts):
			b = pts[(i + 1) % len(pts)]
			d = (b - a) / 3
			nxt += [a, a + d, a + d + d * rot, a + 2 * d]
		pts = nxt
	S = size * ss
	scale = S * 0.47 / max(abs(p) for p in pts)
	poly = [(S / 2 + p.real * scale, S / 2 - p.imag * scale) for p in pts]
	img = Image.new("L", (S, S), 0)
	d = ImageDraw.Draw(img)
	if fill:
		d.polygon(poly, fill=255)
	else:
		d.line(poly + [poly[0]], fill=255, width=max(1, round(line * S)))
	return downsample(np.asarray(img, np.float64) / 255, ss)
