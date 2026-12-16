"""Normal, displacement, ambient-occlusion and specular maps from one picture.

A native port of NormalMap-Online by Christian Petry (MIT,
https://github.com/cpetry/NormalMap-Online). The web app runs each map as a
WebGL fragment shader followed by a two-pass 9-tap blur/sharpen; this module
does the same arithmetic in numpy so it runs in the CLI, the desktop app and
`gxbake build` without a browser or GPU.

Sources
	height   a greyscale (or colour) height/bump picture; white stands out
	pictures four photos of the same surface lit from above, left, right and
	         below (photometric normals); their average luminance is the height

Maps (all H×W×4 float32 RGBA in [0, 1])
	normal        Sobel or Scharr gradient of the height, `strength` and
	              `level` set the slope scale, wraps at the edges so tiles stay
	              seamless
	displacement  the height with contrast (−1…1) and optional invert
	ao            how far each height sits from `mean` within `range`, square-
	              root falloff, mixed towards white by 1 − `strength`
	specular      same distance measure with no/linear/square falloff, times
	              `strength`

Every map has a `blur_sharp` setting (−32…32, as in the web app): negative
blurs with the app's 9-tap Gaussian, positive sharpens (2·src − blur, once per
axis). Offsets are `|blur_sharp| / 5` pixels apart and wrap.

`exact=True` reproduces the web app bit for bit (8-bit render targets between
passes, nearest-texel blur taps, and its swapped blur radius on non-square
pictures). The default keeps float precision until the end, which gives
smoother gradients from 16-bit height maps and differs from the app by at most
one 8-bit step on 8-bit sources.

Orientation, for a height where white stands out: `convention="opengl"`
(the default) gives the usual tangent-space map, red = facing right, green =
facing up, which is what `gxbake pbr` and the GX indirect preset read.
`"directx"` flips green. `"nmo"` is the web app's own output, whose red is
mirrored (it grows towards the right-hand neighbour's height; checked against
the app's shaders on a GPU); use it with `exact=True` to match the app.
`invert_r`, `invert_g` and `invert_height` flip on top of that, as the app's
check boxes do. `z_range="full"` (the app's default
"-1 to +1" box) stores Z as 0…1 straight into blue; `"half"` stores it as
0.5…1 like X and Y.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import numpy as np

MAPS = ("normal", "displacement", "ao", "specular")
FILTERS = ("sobel", "scharr")
FALLOFFS = ("none", "linear", "square")
Z_RANGES = ("full", "half")
CONVENTIONS = ("opengl", "directx", "nmo")
CHANNELS = ("luma", "r", "g", "b", "a", "average")
# suffixes pbr.find_sets recognises, so generated maps feed straight into `gxbake pbr` / packing
SUFFIX = {"normal": "normal", "displacement": "height", "ao": "ao", "specular": "specular"}
# 9-tap weights of the app's Horizontal/VerticalBlurShader (σ ≈ 2.7 taps)
_TAPS = ((-4, 0.051), (-3, 0.0918), (-2, 0.12245), (-1, 0.1531), (0, 0.1633),
	(1, 0.1531), (2, 0.12245), (3, 0.0918), (4, 0.051))
_LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)	# Filters.grayscale (Rec. 709)
_LUMA601 = np.array([0.299, 0.587, 0.114], np.float32)	# NormalToHeightShader


@dataclass
class NormalOptions:
	strength: float = 2.5	# 0.01 … 5
	level: float = 7.0	# 4 … 10: detail level (higher = flatter)
	blur_sharp: float = 0.0	# −32 … 32
	filter: str = "sobel"	# sobel | scharr
	invert_r: bool = False
	invert_g: bool = False
	invert_height: bool = False
	z_range: str = "full"	# full: B = Z (app default) | half: B = Z·½+½
	convention: str = "opengl"	# opengl (Y+ up) | directx (Y+ down) | nmo (the web app's own: X mirrored)

	@property
	def flips(self) -> tuple[float, float]:
		"""Sign for X and Y after the invert boxes and the convention (see the module notes)."""
		fx = -1.0 if self.invert_r != (self.convention in ("opengl", "directx")) else 1.0
		fy = -1.0 if self.invert_g != (self.convention == "directx") else 1.0
		return fx, fy

	@property
	def dz(self) -> float:
		return 1.0 / max(self.strength, 1e-4) * (1.0 + 2.0 ** self.level)


@dataclass
class DisplacementOptions:
	contrast: float = -0.5	# −1 … 1
	invert: bool = False
	blur_sharp: float = 0.0


@dataclass
class AOOptions:
	strength: float = 0.5	# 0 … 1
	mean: float = 1.0	# 0 … 1: the height that is fully open
	range: float = 1.0	# 0 … 1
	invert: bool = False
	blur_sharp: float = 0.0


@dataclass
class SpecularOptions:
	strength: float = 1.0	# 0 … 1
	mean: float = 1.0	# 0 … 1: the height that is shiniest
	range: float = 1.0	# 0 … 1
	falloff: str = "linear"	# none | linear | square
	invert: bool = False
	blur_sharp: float = 0.0


@dataclass
class MapOptions:
	normal: NormalOptions = field(default_factory=NormalOptions)
	displacement: DisplacementOptions = field(default_factory=DisplacementOptions)
	ao: AOOptions = field(default_factory=AOOptions)
	specular: SpecularOptions = field(default_factory=SpecularOptions)
	maps: tuple[str, ...] = MAPS
	channel: str = "luma"	# how a colour picture becomes a height: luma | r | g | b | a | average
	exact: bool = False	# bit-match NormalMap-Online (8-bit between passes, its blur quirks)

	def to_dict(self) -> dict:
		d = asdict(self)
		d["maps"] = list(self.maps)
		return d

	@classmethod
	def from_dict(cls, d: dict | None) -> "MapOptions":
		"""Build from a manifest/JSON table; unknown keys raise so typos are not silently ignored.
		Flat keys like "strength" or "ao_strength" are accepted as well as nested tables."""
		o = cls()
		if not d:
			return o
		subs = {"normal": NormalOptions, "displacement": DisplacementOptions, "ao": AOOptions, "specular": SpecularOptions}
		alias = {"disp": "displacement", "height": "displacement", "spec": "specular", "occlusion": "ao"}
		for k, v in d.items():
			k2 = alias.get(k, k)
			if k2 in subs and isinstance(v, dict):
				cur = getattr(o, k2)
				names = {f.name for f in fields(cur)}
				bad = set(v) - names
				if bad:
					raise ValueError(f"unknown {k2} setting(s): {', '.join(sorted(bad))}")
				setattr(o, k2, replace(cur, **v))
			elif k2 == "maps":
				o.maps = parse_maps(v)
			elif k2 in ("channel", "exact"):
				setattr(o, k2, v)
			else:
				pre, _, rest = k2.partition("_")
				pre = alias.get(pre, pre)
				if pre in subs and rest in {f.name for f in fields(subs[pre])}:
					setattr(o, pre, replace(getattr(o, pre), **{rest: v}))
				elif k2 in {f.name for f in fields(NormalOptions)}:
					o.normal = replace(o.normal, **{k2: v})
				else:
					raise ValueError(f"unknown maps setting: {k}")
		o.validate()
		return o

	def validate(self) -> None:
		if self.normal.filter not in FILTERS:
			raise ValueError(f"normal filter must be one of {FILTERS}")
		if self.normal.convention not in CONVENTIONS:
			raise ValueError(f"normal convention must be one of {CONVENTIONS}")
		if self.normal.z_range not in Z_RANGES:
			raise ValueError(f"z_range must be one of {Z_RANGES}")
		if self.specular.falloff not in FALLOFFS:
			raise ValueError(f"specular falloff must be one of {FALLOFFS}")
		if self.channel not in CHANNELS:
			raise ValueError(f"channel must be one of {CHANNELS}")
		bad = [m for m in self.maps if m not in MAPS]
		if bad:
			raise ValueError(f"unknown map(s): {', '.join(bad)}")


def parse_maps(v) -> tuple[str, ...]:
	items = v.replace(",", " ").split() if isinstance(v, str) else list(v)
	alias = {"disp": "displacement", "height": "displacement", "spec": "specular", "occlusion": "ao", "nrm": "normal"}
	if items in (["all"], []):
		return MAPS
	out = []
	for m in items:
		m = alias.get(m.lower(), m.lower())
		if m not in MAPS:
			raise ValueError(f"unknown map {m!r} (choose from {', '.join(MAPS)})")
		if m not in out:
			out.append(m)
	return tuple(out)


# -- helpers --------------------------------------------------------------------------------------------


def _q8(a: "np.ndarray") -> "np.ndarray":
	"""What an RGBA8 render target stores."""
	return np.round(np.clip(a, 0, 1) * 255) / 255


def to_float(img) -> "np.ndarray":
	"""uint8/uint16/float array (H×W, H×W×1/2/3/4) or a path → H×W×4 float32 RGBA."""
	if isinstance(img, (str, Path)):
		img = load(Path(img))
	a = np.asarray(img)
	if a.dtype == np.uint8:
		a = a.astype(np.float32) / 255
	elif a.dtype == np.uint16:
		a = a.astype(np.float32) / 65535
	else:
		a = a.astype(np.float32)
	if a.ndim == 2:
		a = a[..., None]
	c = a.shape[2]
	if c == 1:
		a = np.concatenate([a, a, a, np.ones_like(a)], -1)
	elif c == 2:
		a = np.concatenate([a[..., :1]] * 3 + [a[..., 1:2]], -1)
	elif c == 3:
		a = np.concatenate([a, np.ones_like(a[..., :1])], -1)
	return np.ascontiguousarray(a[..., :4], np.float32)


def load(path: Path) -> "np.ndarray":
	"""Any picture GxBake reads, keeping 16-bit greyscale precision where Pillow gives it."""
	from PIL import Image

	path = Path(path)
	try:
		with Image.open(path) as im:
			if im.mode in ("I;16", "I;16B", "I;16L", "I"):
				a = np.asarray(im, dtype=np.float64)
				a = a / (65535.0 if a.max() > 255 or im.mode.startswith("I;16") else 255.0)
				return to_float(a.astype(np.float32))
	except Exception:	# noqa: BLE001 - not a Pillow format: the registry below handles it
		pass
	if path.suffix.lower() in (".exr", ".hdr", ".pfm"):
		from .hdr import read

		f = read(path)
		f = f / max(float(f.max()), 1e-6)
		return to_float(f.astype(np.float32))
	from .images import load_rgba

	return to_float(load_rgba(path))


def height_of(rgba: "np.ndarray", channel: str = "luma", exact: bool = False) -> "np.ndarray":
	"""H×W×4 → H×W height in [0, 1]."""
	if channel == "luma":
		h = rgba[..., :3] @ _LUMA
		return np.round(h * 255) / 255 if exact else h
	if channel == "average":
		return rgba[..., :3].mean(-1)
	return rgba[..., "rgba".index(channel)]


def _wrap_offsets(n: int, d: float, exact: bool, axis_sign: int) -> list[tuple[np.ndarray, float]]:
	"""Index arrays for the 9 taps along an axis of length n, taps d texels apart."""
	idx = np.arange(n)
	out = []
	for k, w in _TAPS:
		if exact:	# GL nearest filter: floor of the sample position from the texel centre
			o = math.floor(0.5 + k * d)
			out.append(((idx + axis_sign * o) % n, w))
		else:
			out.append((k * d, w))
	return out


def _shift(a: "np.ndarray", off: float, axis: int) -> "np.ndarray":
	"""Wrapped shift by a fractional texel offset (linear interpolation)."""
	lo = math.floor(off)
	t = off - lo
	s0 = np.roll(a, -lo, axis=axis)
	if t < 1e-6:
		return s0
	s1 = np.roll(a, -(lo + 1), axis=axis)
	return s0 * (1 - t) + s1 * t


def blur_sharp(rgba: "np.ndarray", amount: float, exact: bool = False) -> "np.ndarray":
	"""The app's vertical-then-horizontal 9-tap pass. amount < 0 blurs, > 0 sharpens."""
	if amount == 0 and not exact:
		return rgba
	h, w = rgba.shape[:2]
	if exact:	# the app scales v by 1/width and h by 1/height: d is in texels of the other axis
		dv = abs(amount) / 5 * h / w
		dh = abs(amount) / 5 * w / h
	else:
		dv = dh = abs(amount) / 5
	sharpen = amount > 0
	a = rgba
	for axis, d, sign in ((0, dv, -1), (1, dh, 1)):	# GL v runs up the image: −row
		acc = np.zeros_like(a)
		if exact:
			for ix, wt in _wrap_offsets(a.shape[axis], d, True, sign):
				acc += wt * np.take(a, ix, axis=axis)
		else:
			for off, wt in _wrap_offsets(a.shape[axis], d, False, sign):
				acc += wt * _shift(a, off, axis)
		a = (2 * a - acc) if sharpen else acc
		a = _q8(a) if exact else np.clip(a, 0, 1)
	return a.astype(np.float32)


def _finish(rgba: "np.ndarray", amount: float, exact: bool) -> "np.ndarray":
	rgba = _q8(rgba) if exact else np.clip(rgba, 0, 1)
	return blur_sharp(rgba, amount, exact).astype(np.float32)


# -- the maps -------------------------------------------------------------------------------------------


def normal_from_height(height: "np.ndarray", opts: NormalOptions | None = None, alpha: "np.ndarray | None" = None,
		exact: bool = False) -> "np.ndarray":
	"""NormalMapShader: 3×3 Sobel/Scharr on a wrapping height field."""
	o = opts or NormalOptions()
	hgt = np.abs(height.astype(np.float32))

	def at(dx, dy):	# height at (x+dx, row+dy), wrapping
		return np.roll(np.roll(hgt, -dy, axis=0), -dx, axis=1)

	# the shader's "tl/l/bl" sit at x+1 and "t" at row+1 (its step is negated: "my orientation")
	tl, l, bl = at(1, 1), at(1, 0), at(1, -1)
	tr, r, br = at(-1, 1), at(-1, 0), at(-1, -1)
	t, b = at(0, 1), at(0, -1)
	if o.filter == "sobel":
		dx = tl + 2 * l + bl - tr - 2 * r - br
		dy = tl + 2 * t + tr - bl - 2 * b - br
	else:
		dx = 3 * tl + 10 * l + 3 * bl - 3 * tr - 10 * r - 3 * br
		dy = 3 * tl + 10 * t + 3 * tr - 3 * bl - 10 * b - 3 * br
	ih = -1.0 if o.invert_height else 1.0
	fx, fy = o.flips
	nx = dx * fx * ih * 255
	ny = dy * fy * ih * 255
	return _encode_normal(nx, ny, np.full_like(nx, o.dz), o, alpha, exact)


def _encode_normal(nx, ny, nz, o: NormalOptions, alpha, exact: bool, flip: bool = False) -> "np.ndarray":
	inv = 1 / np.sqrt(nx * nx + ny * ny + nz * nz).clip(1e-12)
	nx, ny, nz = nx * inv, ny * inv, nz * inv
	a = np.ones_like(nx) if alpha is None else alpha.astype(np.float32)
	if o.z_range == "full":
		x, y, z = nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz
	else:
		x, y, z = nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5
	if flip:	# NormalMapFromPicturesShader outputs 1 − encoded
		x, y = 1 - x, 1 - y
		z = 1 - z if o.z_range == "half" else z
	return _finish(np.stack([x, y, z, a], -1), o.blur_sharp, exact)


def normal_from_pictures(above, left, right, below, opts: NormalOptions | None = None, exact: bool = False) -> "np.ndarray":
	"""NormalMapFromPicturesShader: photometric normals from four lighting directions.
	Each picture is H×W×4 float RGBA (see `to_float`); left/right give X (red), above/below give Y (green)."""
	o = opts or NormalOptions()
	ar = (1 - left[..., 0]) * 0.5
	ag = (1 - above[..., 1]) * 0.5
	br = right[..., 0] * 0.5 + 0.5
	bg = below[..., 1] * 0.5 + 0.5

	def overlay(a, b):
		return np.where(a <= 0.5, b * a * 2, 1 - 2 * (1 - a) * (1 - b))

	r, g = overlay(ar, br), overlay(ag, bg)
	ih = -1.0 if o.invert_height else 1.0
	fx, fy = o.flips
	nx = (r - 0.5) * fx * ih * 255
	ny = (g - 0.5) * fy * ih * 255
	return _encode_normal(nx, ny, np.full_like(nx, o.dz), o, None, exact, flip=True)


def height_from_pictures(above, left, right, below, exact: bool = False) -> "np.ndarray":
	"""NormalToHeightShader: Rec. 601 luminance of the four pictures' average. Returns H×W×4
	(grey, average alpha), upright (the app renders it upside down and flips it back later)."""
	s = (above + left + right + below) / 4
	g = s[..., :3] @ _LUMA601
	out = np.stack([g, g, g, s[..., 3]], -1)
	return _q8(out) if exact else out.astype(np.float32)


def displacement(height: "np.ndarray", opts: DisplacementOptions | None = None, alpha=None, exact: bool = False) -> "np.ndarray":
	"""DisplacementShader: contrast around mid-grey, optional invert."""
	o = opts or DisplacementOptions()
	c = min(max(o.contrast, -1.0), 0.999)
	v = (c + 1) / (1 - c) * (height - 0.5) + 0.5
	if o.invert:
		v = 1 - v
	return _finish(_grey(v, alpha), o.blur_sharp, exact)


def _closeness(height, mean, rng):
	rng = max(rng, 1e-6)
	return (rng - np.abs(height - mean)) / rng


def ambient_occlusion(height: "np.ndarray", opts: AOOptions | None = None, alpha=None, exact: bool = False) -> "np.ndarray":
	"""AmbientOcclusionShader: sqrt of how close each height is to `mean`, lifted towards white."""
	o = opts or AOOptions()
	p = _closeness(height, o.mean, o.range)
	v = np.where(p > 0, np.sqrt(np.maximum(p, 0)), 0)
	v = v + (1 - v) * (1 - o.strength)
	if o.invert:
		v = 1 - v
	return _finish(_grey(v, alpha), o.blur_sharp, exact)


def specular(height: "np.ndarray", opts: SpecularOptions | None = None, alpha=None, exact: bool = False) -> "np.ndarray":
	"""SpecularShader: closeness to `mean` with no/linear/square-root falloff, times strength."""
	o = opts or SpecularOptions()
	p = _closeness(height, o.mean, o.range)
	if o.falloff == "none":
		v = (p > 0).astype(np.float32)
	elif o.falloff == "linear":
		v = np.maximum(p, 0)
	else:
		v = np.sqrt(np.maximum(p, 0))
	v = v * o.strength
	if o.invert:
		v = 1 - v
	return _finish(_grey(v, alpha), o.blur_sharp, exact)


def _grey(v, alpha) -> "np.ndarray":
	v = v.astype(np.float32)
	a = np.ones_like(v) if alpha is None else alpha.astype(np.float32)
	return np.stack([v, v, v, a], -1)


# -- the whole set --------------------------------------------------------------------------------------


@dataclass
class MapSet:
	"""What `generate` returns: each requested map as H×W×4 float32, plus the height it used."""
	height: "np.ndarray"	# H×W float [0, 1]
	maps: dict[str, "np.ndarray"]
	source: str = "height"	# height | pictures

	def u8(self, name: str) -> "np.ndarray":
		return np.round(np.clip(self.maps[name], 0, 1) * 255).astype(np.uint8)

	def u16(self, name: str) -> "np.ndarray":
		return np.round(np.clip(self.maps[name], 0, 1) * 65535).astype(np.uint16)


def generate(height_image=None, opts: MapOptions | None = None, pictures: dict | None = None) -> MapSet:
	"""Make the maps from a height picture, or from four lit photos
	(`pictures={"above":…, "left":…, "right":…, "below":…}`, each a path or array)."""
	o = opts or MapOptions()
	o.validate()
	maps: dict[str, np.ndarray] = {}
	if pictures:
		missing = {"above", "left", "right", "below"} - set(pictures)
		if missing:
			raise ValueError(f"pictures mode needs above, left, right and below (missing {', '.join(sorted(missing))})")
		p = {k: to_float(v) for k, v in pictures.items()}
		shapes = {v.shape for v in p.values()}
		if len(shapes) != 1:
			p = {k: _resize(v, p["above"].shape[1], p["above"].shape[0]) for k, v in p.items()}
		hp = height_from_pictures(p["above"], p["left"], p["right"], p["below"], o.exact)
		hgt = height_of(hp, "luma", o.exact) if o.exact else hp[..., 0]
		alpha = hp[..., 3]
		if "normal" in o.maps:
			maps["normal"] = normal_from_pictures(p["above"], p["left"], p["right"], p["below"], o.normal, o.exact)
		src = "pictures"
	else:
		if height_image is None:
			raise ValueError("give a height picture or four pictures")
		rgba = to_float(height_image)
		alpha = rgba[..., 3]
		hgt = height_of(rgba, o.channel, o.exact)
		if "normal" in o.maps:
			# the app feeds the shader the picture's red channel; on grey pictures that is the height
			nh = rgba[..., 0] if o.exact and o.channel == "luma" else hgt
			maps["normal"] = normal_from_height(nh, o.normal, alpha, o.exact)
		src = "height"
	if "displacement" in o.maps:
		maps["displacement"] = displacement(hgt, o.displacement, alpha, o.exact)
	if "ao" in o.maps:
		maps["ao"] = ambient_occlusion(hgt, o.ao, alpha, o.exact)
	if "specular" in o.maps:
		maps["specular"] = specular(hgt, o.specular, alpha, o.exact)
	return MapSet(hgt.astype(np.float32), {k: maps[k] for k in MAPS if k in maps}, src)


def _resize(a: "np.ndarray", w: int, h: int) -> "np.ndarray":
	from PIL import Image

	return np.dstack([np.asarray(Image.fromarray(np.ascontiguousarray(a[..., c])).resize((w, h), Image.Resampling.BILINEAR))
		for c in range(a.shape[2])]).astype(np.float32)


# -- packing and preview --------------------------------------------------------------------------------

PACKS = {
	# name: (description, [(map, source channel) for R, G, B, A])
	"normal-ao": ("normal XYZ in RGB, AO in alpha: one RGBA texture instead of two", [
		("normal", 0), ("normal", 1), ("normal", 2), ("ao", 0)]),
	"normal-spec": ("normal XYZ in RGB, specular in alpha", [
		("normal", 0), ("normal", 1), ("normal", 2), ("specular", 0)]),
	"orm": ("AO, specular, displacement in R, G, B (an ORM-style mask texture)", [
		("ao", 0), ("specular", 0), ("displacement", 0), (None, 1)]),
	"ia8-normal": ("normal X in intensity, Y in alpha: GX IA8 for indirect texturing (Z rebuilt)", [
		("normal", 0), ("normal", 0), ("normal", 0), ("normal", 1)]),
}


def pack(ms: MapSet, name: str) -> "np.ndarray":
	"""Combine maps into one H×W×4 float texture (see PACKS)."""
	if name not in PACKS:
		raise ValueError(f"unknown pack {name!r} (choose from {', '.join(PACKS)})")
	planes = []
	for src, ch in PACKS[name][1]:
		if src is None:
			planes.append(np.full(ms.height.shape, float(ch), np.float32))
			continue
		if src not in ms.maps:
			raise ValueError(f"pack {name!r} needs the {src} map")
		planes.append(ms.maps[src][..., ch])
	return np.stack(planes, -1).astype(np.float32)


def decode_normal(rgba: "np.ndarray", z_range: str = "full") -> "np.ndarray":
	n = np.empty(rgba.shape[:2] + (3,), np.float32)
	n[..., 0] = rgba[..., 0] * 2 - 1
	n[..., 1] = rgba[..., 1] * 2 - 1
	n[..., 2] = rgba[..., 2] if z_range == "full" else rgba[..., 2] * 2 - 1
	return n / np.linalg.norm(n, axis=-1, keepdims=True).clip(1e-6)


def preview(ms: MapSet, albedo=None, light=(-0.5, -0.5, 0.7), z_range: str = "full",
		gloss: float = 24.0) -> "np.ndarray":
	"""Lit H×W×3 uint8 preview: the normal map under one light (screen-space direction, Y down),
	times AO, plus a Blinn highlight scaled by the specular map; like the app's 3D view, flat."""
	h, w = ms.height.shape
	base = np.full((h, w, 3), 0.75, np.float32) if albedo is None else _resize(to_float(albedo), w, h)[..., :3]
	if "normal" in ms.maps:
		n = decode_normal(ms.maps["normal"], z_range)
		n[..., 1] = -n[..., 1]	# image Y runs down; the app's +Y points at the row below
	else:
		n = np.dstack([np.zeros((h, w)), np.zeros((h, w)), np.ones((h, w))]).astype(np.float32)
	L = np.array(light, np.float32)
	L /= np.linalg.norm(L)
	ndl = np.clip(n @ L, 0, 1)
	H = L + np.array([0, 0, 1], np.float32)
	H /= np.linalg.norm(H)
	spec = np.clip(n @ H, 0, 1) ** gloss
	ao = ms.maps["ao"][..., 0] if "ao" in ms.maps else 1
	ks = ms.maps["specular"][..., 0] if "specular" in ms.maps else 0
	c = base * (0.25 + 0.75 * ndl[..., None]) * (ao[..., None] if np.ndim(ao) else ao)
	c = c + (spec * ks)[..., None] * 0.6
	return np.round(np.clip(c, 0, 1) * 255).astype(np.uint8)


# -- writing --------------------------------------------------------------------------------------------

GREY = ("displacement", "ao", "specular")
IMAGE_FORMATS = ("png", "tga", "tif", "jpg", "bmp", "webp")


def save_image(rgba: "np.ndarray", path: Path, grey: bool = False, bits: int = 8, quality: int = 95) -> Path:
	"""Write float RGBA. Grey maps are saved as L/LA; 16 bits only for PNG/TIFF."""
	from PIL import Image

	path = Path(path)
	path.parent.mkdir(parents=True, exist_ok=True)
	ext = path.suffix.lower().lstrip(".")
	opaque = float(rgba[..., 3].min()) >= 0.999
	if bits == 16 and ext in ("png", "tif", "tiff") and grey and opaque:
		Image.fromarray(np.round(np.clip(rgba[..., 0], 0, 1) * 65535).astype(np.uint16)).save(path)
		return path
	u8 = np.round(np.clip(rgba, 0, 1) * 255).astype(np.uint8)
	if ext in ("jpg", "jpeg"):
		im = Image.fromarray(u8[..., 0] if grey else u8[..., :3])
		im.save(path, quality=quality)
		return path
	if grey:
		im = Image.fromarray(u8[..., 0]) if opaque else Image.fromarray(u8[..., [0, 3]], "LA")
	else:
		im = Image.fromarray(u8[..., :3]) if opaque else Image.fromarray(u8, "RGBA")
	im.save(path)
	return path


def write(ms: MapSet, out_dir: Path, stem: str, fmt: str = "png", bits: int = 8,
		packs: tuple[str, ...] = (), quality: int = 95) -> list[Path]:
	"""Save every map as `<stem>_<normal|height|ao|specular>.<fmt>` (names `gxbake pbr` picks up)
	and any packs as `<stem>_<pack>.png`."""
	out = []
	for name, rgba in ms.maps.items():
		out.append(save_image(rgba, Path(out_dir) / f"{stem}_{SUFFIX[name]}.{fmt}", name in GREY, bits, quality))
	for p in packs:
		out.append(save_image(pack(ms, p), Path(out_dir) / f"{stem}_{p}.png", False, 8))
	return out


def tex_jobs(ms: MapSet, stem: str, max_edge: int = 256, min_db: float = 38.0, packs: tuple[str, ...] = ()) -> list:
	"""autotex jobs for GX: normal → IA8/RGB565/RGBA8, grey maps → I4/I8, packs → RGBA formats."""
	from . import autotex

	jobs = []
	for name, rgba in ms.maps.items():
		role = "normal" if name == "normal" else "mask"
		if name == "normal":	# as pbr's indirect preset lays it out: X in I (RGB), Y in A
			rgba = rgba.copy()
			rgba[..., 1] = rgba[..., 2] = rgba[..., 0]
			rgba[..., 3] = ms.maps["normal"][..., 1]
		jobs.append(autotex.TexJob(f"{stem}_{SUFFIX[name]}"[:31], np.round(np.clip(rgba, 0, 1) * 255).astype(np.uint8),
			formats=autotex.ROLES[role], min_db=max(min_db, 40.0) if name == "normal" else min_db - 6,
			max_edge=max_edge, fixed="IA8" if name == "normal" else "", meta={"map": name}))
	for p in packs:
		rgba = np.round(pack(ms, p) * 255).astype(np.uint8)
		fmts = ("IA8",) if p == "ia8-normal" else ("RGB5A3", "RGBA8")
		jobs.append(autotex.TexJob(f"{stem}_{p}"[:31], rgba, formats=fmts, min_db=min_db, max_edge=max_edge,
			fixed="IA8" if p == "ia8-normal" else "", meta={"pack": p}))
	return jobs


# -- finding sources ------------------------------------------------------------------------------------

DIRECTIONS = ("above", "left", "right", "below")
_DIR_ALIASES = {"above": "above", "top": "above", "up": "above", "n": "above", "north": "above",
	"left": "left", "l": "left", "w": "left", "west": "left",
	"right": "right", "r": "right", "e": "right", "east": "right",
	"below": "below", "bottom": "below", "down": "below", "s": "below", "south": "below"}


def picture_direction(path: Path) -> tuple[str, str] | None:
	"""("brick", "left") for brick_left.jpg / brick-l.png / brick.west.tif; None when the name has no direction."""
	stem = Path(path).stem
	for sep in ("_", "-", ".", " "):
		base, s, tail = stem.rpartition(sep)
		if s and base and tail.lower() in _DIR_ALIASES:
			return base, _DIR_ALIASES[tail.lower()]
	return None


def group_pictures(paths: list[Path]) -> tuple[dict[str, dict[str, Path]], list[Path]]:
	"""Split files into complete four-direction photo sets (by shared stem) and everything else."""
	sets: dict[str, dict[str, Path]] = {}
	for p in paths:
		d = picture_direction(p)
		if d:
			sets.setdefault(d[0], {})[d[1]] = p
	full = {k: v for k, v in sets.items() if len(v) == 4}
	used = {p for v in full.values() for p in v.values()}
	return full, [p for p in paths if p not in used]


def is_generated(path: Path) -> bool:
	"""Skip our own outputs when a folder is fed back in."""
	stem = Path(path).stem.lower()
	return any(stem.endswith("_" + s) for s in (*SUFFIX.values(), *PACKS))
