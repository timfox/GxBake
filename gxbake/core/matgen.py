"""A full PBR material from one photo: GxBake's own generator.

Where `normalmap` reproduces NormalMap-Online exactly (a height picture in,
four maps out), this module starts from an ordinary colour photo or diffuse
texture and estimates everything a PBR set needs:

	albedo      the photo with its baked-in lighting taken out ("delight"):
	            large-scale luminance swings divided away, shadows lifted
	height      a multi-scale band-pass of luminance (dark = deep by default),
	            so lighting gradients do not become slopes
	normal      gradient of the height with a choice of edge detector
	            (sobel, scharr, prewitt, central, roberts) and strength
	bump        the fine detail of the height only, for GX emboss bump
	roughness   brightness and local texture variance, with contrast, gamma,
	            remap range and invert
	metallic    bright, unsaturated texels above a threshold (photos are
	            rarely metal: off unless the threshold is lowered)
	ao          cavities: how far the height sits below its surroundings at
	            three radii
	specular    F0 (0.04 for dielectrics up to the albedo for metals) × gloss²

Every filter takes the image edge mode `seamless`: "wrap" (the default)
treats the texture as tiling, so the maps tile too; "mirror" and
"replicate" pad the edges for photos that do not tile. `make_tileable`
cross-fades a half-offset copy into the borders first so a non-tiling photo
becomes a seamless texture.

All of this is plain numpy written for GxBake. The ideas are the standard
ones every such tool uses (luminance-as-height, Sobel normals, cavity AO,
delighting by dividing out low frequencies); no code is taken from the
projects that inspired the feature list.

An optional learned backend (`modelgen`) runs a user-supplied ONNX model for
any of these maps on the CPU; nothing is downloaded and no account or key is
needed.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import numpy as np

MAPS = ("albedo", "normal", "height", "bump", "roughness", "metallic", "ao", "specular")
DEFAULT_MAPS = ("albedo", "normal", "height", "roughness", "metallic", "ao", "specular")
SEAMLESS = ("wrap", "mirror", "replicate")
DETECTORS = ("sobel", "scharr", "prewitt", "central", "roberts")
CONVENTIONS = ("opengl", "directx")
# what each map is called on disk: the names pbr.find_sets picks up
SUFFIX = {"albedo": "albedo", "normal": "normal", "height": "height", "bump": "bump", "roughness": "roughness",
	"metallic": "metallic", "ao": "ao", "specular": "specular"}
GREY = ("height", "bump", "roughness", "metallic", "ao", "specular")


@dataclass
class AlbedoOptions:
	delight: float = 0.6	# 0 … 1: how much large-scale shading is divided out
	radius: float = 0.12	# shading scale, as a fraction of the shorter side
	shadow_lift: float = 0.3	# 0 … 1: brighten what stays darker than the local mean
	saturation: float = 1.0


@dataclass
class HeightOptions:
	fine: float = 0.35	# weights of the detail bands (≈1–4 px, 4–16 px, 16–64 px at 512²)
	medium: float = 0.45
	coarse: float = 0.2
	invert: bool = False	# default: bright = high (dark cracks and pores sink in)
	contrast: float = 1.0
	blur: float = 0.0	# pre-smoothing in pixels, against photo noise


@dataclass
class NormalOptions:
	strength: float = 4.0
	detector: str = "sobel"
	convention: str = "opengl"	# opengl (green up) | directx (green down)
	from_detail: float = 0.0	# 0 … 1: mix in the fine band's normals for extra crispness


@dataclass
class RoughnessOptions:
	base: float = 0.65	# overall level before the image steers it
	from_brightness: float = 0.5	# darker → rougher
	from_variance: float = 0.5	# busier texture → rougher
	contrast: float = 1.0
	gamma: float = 1.0
	low: float = 0.0	# remap the result into [low, high]
	high: float = 1.0
	invert: bool = False	# write gloss/smoothness instead


@dataclass
class MetallicOptions:
	threshold: float = 0.85	# 0 … 1: how bright and grey a texel must be
	softness: float = 0.08
	max_saturation: float = 0.25


@dataclass
class AOOptions:
	strength: float = 1.0
	radius: float = 1.0	# multiplies the three cavity radii


@dataclass
class GenOptions:
	maps: tuple[str, ...] = DEFAULT_MAPS
	seamless: str = "wrap"
	make_tileable: float = 0.0	# 0 … 0.5: border width cross-faded with a half-offset copy
	gamma: float = 1.0	# source gamma tweak before anything else: > 1 lifts shadows, < 1 deepens them
	albedo: AlbedoOptions = field(default_factory=AlbedoOptions)
	height: HeightOptions = field(default_factory=HeightOptions)
	normal: NormalOptions = field(default_factory=NormalOptions)
	roughness: RoughnessOptions = field(default_factory=RoughnessOptions)
	metallic: MetallicOptions = field(default_factory=MetallicOptions)
	ao: AOOptions = field(default_factory=AOOptions)
	max_edge: int = 2048	# work size; bigger photos are reduced first

	def to_dict(self) -> dict:
		d = asdict(self)
		d["maps"] = list(self.maps)
		return d

	@classmethod
	def from_dict(cls, d: dict | None) -> "GenOptions":
		o = cls()
		if not d:
			return o
		subs = {f.name: type(getattr(o, f.name)) for f in fields(o) if f.name in
			("albedo", "height", "normal", "roughness", "metallic", "ao")}
		alias = {"rough": "roughness", "metal": "metallic", "metalness": "metallic", "occlusion": "ao",
			"diffuse": "albedo", "basecolor": "albedo", "base_color": "albedo", "disp": "height", "displacement": "height"}
		for k, v in d.items():
			k2 = alias.get(k, k)
			if k2 in subs and isinstance(v, dict):
				cur = getattr(o, k2)
				bad = set(v) - {f.name for f in fields(cur)}
				if bad:
					raise ValueError(f"unknown {k2} setting(s): {', '.join(sorted(bad))}")
				setattr(o, k2, replace(cur, **v))
			elif k2 == "maps":
				o.maps = parse_maps(v)
			elif k2 in ("seamless", "make_tileable", "max_edge", "gamma"):
				setattr(o, k2, v)
			else:
				pre, _, rest = k2.partition("_")
				pre = alias.get(pre, pre)
				if pre in subs and rest in {f.name for f in fields(subs[pre])}:
					setattr(o, pre, replace(getattr(o, pre), **{rest: v}))
				else:
					raise ValueError(f"unknown material setting: {k}")
		o.validate()
		return o

	def validate(self) -> None:
		if self.seamless not in SEAMLESS:
			raise ValueError(f"seamless must be one of {SEAMLESS}")
		if self.normal.detector not in DETECTORS:
			raise ValueError(f"normal detector must be one of {DETECTORS}")
		if self.normal.convention not in CONVENTIONS:
			raise ValueError(f"normal convention must be one of {CONVENTIONS}")
		if not 0.1 <= float(self.gamma) <= 10:
			raise ValueError("gamma must be between 0.1 and 10")
		if not 0 <= float(self.make_tileable) <= 0.5:
			raise ValueError("make_tileable is a border fraction from 0 to 0.5")
		bad = [m for m in self.maps if m not in MAPS]
		if bad:
			raise ValueError(f"unknown map(s): {', '.join(bad)}")


def parse_maps(v) -> tuple[str, ...]:
	items = v.replace(",", " ").split() if isinstance(v, str) else list(v)
	alias = {"rough": "roughness", "metal": "metallic", "metalness": "metallic", "occlusion": "ao", "spec": "specular",
		"diffuse": "albedo", "basecolor": "albedo", "base_color": "albedo", "disp": "height", "displacement": "height",
		"nrm": "normal"}
	if items == ["all"]:
		return MAPS
	if not items:
		return DEFAULT_MAPS
	out = []
	for m in items:
		m = alias.get(m.lower(), m.lower())
		if m not in MAPS:
			raise ValueError(f"unknown map {m!r} (choose from {', '.join(MAPS)})")
		if m not in out:
			out.append(m)
	return tuple(out)


# -- filters with edge modes ------------------------------------------------------------------------------


def _pad(a: "np.ndarray", r: int, mode: str) -> "np.ndarray":
	if r <= 0 or mode == "wrap":
		return a
	r = min(r, max(a.shape[0], a.shape[1]) * 2)
	pw = ((r, r), (r, r)) + ((0, 0),) * (a.ndim - 2)
	if mode == "mirror":	# reflect may not pad wider than the image: repeat it
		out = a
		while out.shape[0] < a.shape[0] + 2 * r or out.shape[1] < a.shape[1] + 2 * r:
			need0 = min(out.shape[0] - 1, max(0, (a.shape[0] + 2 * r - out.shape[0] + 1) // 2))
			need1 = min(out.shape[1] - 1, max(0, (a.shape[1] + 2 * r - out.shape[1] + 1) // 2))
			out = np.pad(out, ((need0, need0), (need1, need1)) + ((0, 0),) * (a.ndim - 2), mode="symmetric")
		o0 = (out.shape[0] - a.shape[0]) // 2 - r
		o1 = (out.shape[1] - a.shape[1]) // 2 - r
		return out[o0:o0 + a.shape[0] + 2 * r, o1:o1 + a.shape[1] + 2 * r]
	return np.pad(a, pw, mode="edge")


def blur(a: "np.ndarray", sigma: float, mode: str = "wrap") -> "np.ndarray":
	"""Gaussian blur (H×W or H×W×C) through the FFT; non-wrap modes pad by 3σ first."""
	if sigma <= 0.05:
		return a.astype(np.float32)
	r = int(math.ceil(3 * sigma)) if mode != "wrap" else 0
	p = _pad(a, r, mode)
	h, w = p.shape[:2]
	wy = 2 * np.pi * np.fft.fftfreq(h)[:, None]
	wx = 2 * np.pi * np.fft.rfftfreq(w)[None, :]
	g = np.exp(-(wx ** 2 + wy ** 2) * sigma * sigma / 2)
	if p.ndim == 3:
		g = g[..., None]
	f = np.fft.irfft2(np.fft.rfft2(p, axes=(0, 1)) * g, s=(h, w), axes=(0, 1))
	if r:
		f = f[r:r + a.shape[0], r:r + a.shape[1]]
	return f.astype(np.float32)


def _neighbour(a: "np.ndarray", dy: int, dx: int, mode: str) -> "np.ndarray":
	"""a[row+dy, x+dx] with the edge mode."""
	if mode == "wrap":
		return np.roll(np.roll(a, -dy, axis=0), -dx, axis=1)
	p = _pad(a, 1, mode)
	h, w = a.shape[:2]
	return p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]


def gradient(h: "np.ndarray", detector: str = "sobel", mode: str = "wrap") -> tuple["np.ndarray", "np.ndarray"]:
	"""(dh/dx, dh/drow) in height units per pixel."""
	n = lambda dy, dx: _neighbour(h, dy, dx, mode)	# noqa: E731
	if detector == "central":
		return (n(0, 1) - n(0, -1)) / 2, (n(1, 0) - n(-1, 0)) / 2
	if detector == "roberts":	# diagonal differences, rotated back onto the axes
		a = n(1, 1) - h
		b = n(1, 0) - n(0, 1)
		return (a - b) / 2, (a + b) / 2
	c, k = {"sobel": (2.0, 8.0), "scharr": (10 / 3, 32 / 3), "prewitt": (1.0, 6.0)}[detector]
	gx = (n(-1, 1) + c * n(0, 1) + n(1, 1) - n(-1, -1) - c * n(0, -1) - n(1, -1)) / k
	gy = (n(1, -1) + c * n(1, 0) + n(1, 1) - n(-1, -1) - c * n(-1, 0) - n(-1, 1)) / k
	return gx, gy


def normals_from_height(h: "np.ndarray", strength: float, detector: str = "sobel", mode: str = "wrap",
		convention: str = "opengl") -> "np.ndarray":
	"""H×W×3 unit normals: +X right, +Y up (opengl) or down (directx), +Z out."""
	gx, gy = gradient(h, detector, mode)
	k = strength * max(h.shape) / 64	# so the look does not change with resolution
	nx = -gx * k
	ny = gy * k if convention == "opengl" else -gy * k
	n = np.stack([nx, ny, np.ones_like(nx)], -1)
	return (n / np.linalg.norm(n, axis=-1, keepdims=True)).astype(np.float32)


def encode_normals(n: "np.ndarray") -> "np.ndarray":
	return np.clip(n * 0.5 + 0.5, 0, 1).astype(np.float32)


# -- colour helpers ---------------------------------------------------------------------------------------


def srgb_to_linear(c: "np.ndarray") -> "np.ndarray":
	return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(c: "np.ndarray") -> "np.ndarray":
	c = np.clip(c, 0, 1)
	return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055).astype(np.float32)


def luminance(lin: "np.ndarray") -> "np.ndarray":
	return (lin[..., :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)).astype(np.float32)


def _norm01(a: "np.ndarray", lo_pct: float = 0.5, hi_pct: float = 99.5) -> "np.ndarray":
	lo, hi = np.percentile(a, (lo_pct, hi_pct))
	return np.clip((a - lo) / max(float(hi - lo), 1e-6), 0, 1).astype(np.float32)


def _smoothstep(e0, e1, x):
	t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0, 1)
	return t * t * (3 - 2 * t)


def make_tileable(rgb: "np.ndarray", border: float) -> "np.ndarray":
	"""Cross-fade a half-offset copy into the borders: the result wraps without a seam."""
	if border <= 0:
		return rgb
	h, w = rgb.shape[:2]
	shifted = np.roll(np.roll(rgb, h // 2, axis=0), w // 2, axis=1)

	def ramp(n):
		t = np.minimum(np.arange(n) + 0.5, n - np.arange(n) - 0.5) / max(border * n, 1)
		return np.clip(t, 0, 1)

	m = np.minimum(ramp(h)[:, None], ramp(w)[None, :])
	m = m * m * (3 - 2 * m)
	if rgb.ndim == 3:
		m = m[..., None]
	return (rgb * m + shifted * (1 - m)).astype(np.float32)


# -- the maps ---------------------------------------------------------------------------------------------


def albedo_map(lin: "np.ndarray", o: AlbedoOptions, mode: str) -> "np.ndarray":
	"""Linear RGB with large-scale shading divided out (keeps the mean brightness)."""
	lum = luminance(lin)
	sig = max(1.0, o.radius * min(lum.shape))
	low = np.maximum(blur(lum, sig, mode), 1e-4)
	gain = (float(lum.mean()) / low) ** o.delight
	out = lin * gain[..., None]
	if o.shadow_lift > 0:	# what is still darker than its neighbourhood is mostly occlusion/shadow
		l2 = luminance(out)
		near = np.maximum(blur(l2, max(1.0, sig / 8), mode), 1e-4)
		dark = np.clip(1 - l2 / near, 0, 1)
		out = out * (1 + o.shadow_lift * dark)[..., None]
	if o.saturation != 1.0:
		l3 = luminance(out)[..., None]
		out = l3 + (out - l3) * o.saturation
	return np.clip(out, 0, 1).astype(np.float32)


def height_map(lum: "np.ndarray", o: HeightOptions, mode: str) -> tuple["np.ndarray", "np.ndarray"]:
	"""(height, fine band) in [0, 1]. Each band is a difference of Gaussians normalised to unit spread,
	so a low-contrast scale still counts."""
	s = max(lum.shape) / 512
	src = blur(lum, o.blur, mode) if o.blur > 0 else lum
	bands = []
	for w, (a, b) in ((o.fine, (0.0, 2.0)), (o.medium, (2.0, 8.0)), (o.coarse, (8.0, 32.0))):
		lo = blur(src, b * s, mode)
		hi = blur(src, a * s, mode) if a > 0 else src
		d = hi - lo
		d = d / max(float(d.std()), 1e-6)
		bands.append((w, d))
	h = sum(w * d for w, d in bands)
	if o.invert:
		h = -h
	h = _norm01(h)
	if o.contrast != 1.0:
		h = np.clip((h - 0.5) * o.contrast + 0.5, 0, 1)
	fine = _norm01(-bands[0][1] if o.invert else bands[0][1])
	return h.astype(np.float32), fine


def roughness_map(lum: "np.ndarray", o: RoughnessOptions, mode: str) -> "np.ndarray":
	s = max(lum.shape) / 512
	bright = _norm01(lum)
	mean = blur(lum, 3 * s, mode)
	var = np.sqrt(np.maximum(blur(lum * lum, 3 * s, mode) - mean * mean, 0))
	var = _norm01(var)
	r = o.base + o.from_brightness * (0.5 - bright) + o.from_variance * (var - 0.5)
	r = np.clip((r - 0.5) * o.contrast + 0.5, 0, 1)
	if o.gamma != 1.0:
		r = r ** (1 / max(o.gamma, 1e-3))
	r = o.low + (o.high - o.low) * r
	return (1 - r if o.invert else r).astype(np.float32)


def metallic_map(srgb: "np.ndarray", o: MetallicOptions) -> "np.ndarray":
	mx = srgb[..., :3].max(-1)
	mn = srgb[..., :3].min(-1)
	sat = np.where(mx > 1e-4, (mx - mn) / np.maximum(mx, 1e-4), 0)
	grey = np.clip(1 - sat / max(o.max_saturation, 1e-3), 0, 1)
	score = mx * grey
	return _smoothstep(o.threshold - o.softness, o.threshold + o.softness, score).astype(np.float32)


def ao_map(height: "np.ndarray", o: AOOptions, mode: str) -> "np.ndarray":
	s = max(height.shape) / 256 * o.radius
	occ = np.zeros_like(height)
	for r, w in ((2, 0.5), (6, 0.3), (16, 0.2)):
		occ += w * np.maximum(0, blur(height, r * s, mode) - height)
	occ = occ / max(float(np.percentile(occ, 99)), 1e-4)
	return np.clip(1 - 0.6 * o.strength * occ, 0, 1).astype(np.float32)


def specular_map(albedo_lin: "np.ndarray", rough: "np.ndarray", metal: "np.ndarray") -> "np.ndarray":
	f0 = 0.04 * (1 - metal) + luminance(albedo_lin) * metal
	return np.clip(f0 * (1 - rough) ** 2 / 0.04 * 0.25, 0, 1).astype(np.float32)	# dielectric gloss → 0.25


# -- the whole set ----------------------------------------------------------------------------------------


@dataclass
class Material:
	"""Generated maps: albedo/normal H×W×3, the rest H×W, all float32 in [0, 1] (albedo sRGB)."""
	name: str
	maps: dict[str, "np.ndarray"]
	notes: list[str] = field(default_factory=list)

	def rgba8(self, name: str) -> "np.ndarray":
		a = self.maps[name]
		if a.ndim == 2:
			a = np.repeat(a[..., None], 3, -1)
		out = np.ones(a.shape[:2] + (4,), np.float32)
		out[..., :3] = a
		return np.round(np.clip(out, 0, 1) * 255).astype(np.uint8)


def load_photo(src, max_edge: int = 2048) -> "np.ndarray":
	"""A path or array → H×W×3 float32 sRGB."""
	from .normalmap import to_float

	a = to_float(src)[..., :3]
	h, w = a.shape[:2]
	if max(h, w) > max_edge:
		from PIL import Image

		k = max_edge / max(h, w)
		nw, nh = max(1, round(w * k)), max(1, round(h * k))
		a = np.dstack([np.asarray(Image.fromarray(np.ascontiguousarray(a[..., c])).resize((nw, nh), Image.Resampling.BOX))
			for c in range(3)])
	return a.astype(np.float32)


def generate(src, opts: GenOptions | None = None, name: str = "material", backend=None) -> Material:
	"""Every requested map from one photo. `backend` (see modelgen) may supply any of them; the
	rest are derived as usual (normal from a learned height, etc.)."""
	o = opts or GenOptions()
	o.validate()
	srgb = load_photo(src, o.max_edge)
	notes = []
	if o.gamma != 1.0:
		srgb = np.clip(srgb, 0, 1) ** (1.0 / o.gamma)
	if o.make_tileable > 0:
		srgb = make_tileable(srgb, float(o.make_tileable))
		notes.append(f"made tileable ({o.make_tileable:.0%} border cross-fade)")
	mode = o.seamless
	learned = backend.run(srgb, mode) if backend is not None else {}
	for k in learned:
		notes.append(f"{k} from model {getattr(backend, 'name', '')}".strip())
	want = set(o.maps)
	lin = srgb_to_linear(srgb)
	out: dict[str, np.ndarray] = {}
	alb_lin = None
	if "albedo" in learned:
		out["albedo"] = learned["albedo"]
		alb_lin = srgb_to_linear(learned["albedo"])
	elif want & {"albedo", "specular"}:
		alb_lin = albedo_map(lin, o.albedo, mode)
		out["albedo"] = linear_to_srgb(alb_lin)
	hgt = learned.get("height")
	fine = None
	if hgt is None and want & {"height", "normal", "bump", "ao"}:
		hgt, fine = height_map(luminance(lin), o.height, mode)
	elif hgt is not None:
		fine = _norm01(hgt - blur(hgt, max(hgt.shape) / 256, mode))
	if hgt is not None:
		out["height"] = hgt
	if "normal" in want:
		if "normal" in learned:
			n = learned["normal"] * 2 - 1
			if o.normal.convention == "directx":
				n[..., 1] = -n[..., 1]
			out["normal"] = encode_normals(n / np.linalg.norm(n, axis=-1, keepdims=True).clip(1e-6))
		else:
			n = normals_from_height(hgt, o.normal.strength, o.normal.detector, mode, o.normal.convention)
			if o.normal.from_detail > 0 and fine is not None:
				nf = normals_from_height(fine, o.normal.strength * 0.5, o.normal.detector, mode, o.normal.convention)
				n = n * (1 - o.normal.from_detail) + nf * o.normal.from_detail
				n = n / np.linalg.norm(n, axis=-1, keepdims=True)
			out["normal"] = encode_normals(n)
	if "bump" in want and fine is not None:
		out["bump"] = fine
	if "roughness" in learned:
		rough = learned["roughness"]
	else:
		rough = None
		if want & {"roughness", "specular"}:	# judged on the fully delit brightness: shading is not roughness
			lum = luminance(albedo_map(lin, replace(o.albedo, delight=1.0, shadow_lift=0.0), mode))
			rough = roughness_map(lum, o.roughness, mode)
	if rough is not None:
		out["roughness"] = rough
	if "metallic" in learned:
		metal = learned["metallic"]
	else:
		metal = metallic_map(srgb, o.metallic) if want & {"metallic", "specular"} else None
	if metal is not None:
		out["metallic"] = metal
	if "ao" in want:
		out["ao"] = learned["ao"] if "ao" in learned else ao_map(hgt, o.ao, mode)
	if "specular" in want:
		r = rough if not o.roughness.invert else 1 - rough
		out["specular"] = learned["specular"] if "specular" in learned else specular_map(alb_lin, r, metal)
	return Material(name, {k: out[k].astype(np.float32) for k in MAPS if k in out and k in want}, notes)


# -- writing and handing over to pbr ---------------------------------------------------------------------

IMAGE_FORMATS = ("png", "tga", "tif", "jpg", "bmp", "webp")


def write(mat: Material, out_dir: Path, stem: str | None = None, fmt: str = "png", bits: int = 8,
		quality: int = 95) -> list[Path]:
	"""`<stem>_<map>.<fmt>` per map (grey maps as L, 16-bit PNG/TIFF on request)."""
	from .normalmap import save_image

	stem = stem or mat.name
	out = []
	for k, a in mat.maps.items():
		rgba = np.ones(a.shape[:2] + (4,), np.float32)
		rgba[..., :3] = a[..., None] if a.ndim == 2 else a
		out.append(save_image(rgba, Path(out_dir) / f"{stem}_{SUFFIX[k]}.{fmt}", k in GREY, bits, quality))
	return out


def to_pbr(mat: Material, convention: str = "opengl"):
	"""A pbr.Material, ready for pbr.bake (the GX presets, .gxmat, TPL)."""
	from . import pbr

	m = pbr.Material(mat.name)
	for k, a in mat.maps.items():
		if k == "bump":
			continue
		if k == "specular":
			continue	# pbr derives its spec mask from roughness and metallic
		m.maps[k] = a
		m.sources[k] = "generated"
	m.normal_y_down = convention == "directx"
	return m


def preview(mat: Material, light=(-0.5, -0.5, 0.7)) -> "np.ndarray":
	"""Flat lit preview (H×W×3 uint8): albedo under one light, AO, a roughness-shaped highlight."""
	alb = mat.maps.get("albedo")
	h, w = next(iter(mat.maps.values())).shape[:2]
	base = srgb_to_linear(alb) if alb is not None else np.full((h, w, 3), 0.5, np.float32)
	if "normal" in mat.maps:
		n = mat.maps["normal"] * 2 - 1
		n[..., 1] = -n[..., 1]	# opengl green up → screen y down
	else:
		n = np.dstack([np.zeros((h, w)), np.zeros((h, w)), np.ones((h, w))])
	L = np.array(light, np.float32)
	L /= np.linalg.norm(L)
	ndl = np.clip(n @ L, 0, 1)
	H = L + np.array([0, 0, 1], np.float32)
	H /= np.linalg.norm(H)
	rough = mat.maps.get("roughness", np.full((h, w), 0.7, np.float32))
	shin = 2 / np.maximum(rough ** 4, 1e-3)
	spec = np.clip(n @ H, 0, 1) ** np.minimum(shin, 512) * (1 - rough)
	ao = mat.maps.get("ao", 1.0)
	c = base * (0.2 + 0.8 * ndl[..., None]) * (ao[..., None] if np.ndim(ao) else ao) + 0.5 * spec[..., None]
	return np.round(linear_to_srgb(c) * 255).astype(np.uint8)
