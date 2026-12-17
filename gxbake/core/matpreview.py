"""Look at a material in 3D, and hand it to other tools as glTF.

`render` ray-traces a sphere, cube or plane in numpy and shades it with the
material's maps (albedo, tangent-space normal, roughness, metallic, AO) under
image-based light: a panorama or HDRI (equirectangular, any format `hdr.read`
takes), or a built-in sky with a sun when none is given. Diffuse light comes
from the panorama's irradiance (cosine-convolved), reflections from blurred
copies of it picked by roughness, scaled by a split-sum Fresnel term; the
result is tone-mapped (ACES by default). It is a preview, not the GameCube's
look: `gxbake pbr` shows what TEV will draw.

`write_glb` saves the material on a sphere, cube or plane as a binary glTF
2.0 file with every map embedded (baseColor, normal, occlusion, and roughness
+ metallic packed as glTF wants: G = roughness, B = metallic), so a generated
set can be checked in Blender, a glTF viewer or an engine.
"""

from __future__ import annotations

import io
import json
import math
import struct
from pathlib import Path

import numpy as np

from .hdr import linear_to_srgb, srgb_to_linear, tonemap_float

SHAPES = ("sphere", "cube", "plane")
DEFAULT_VIEW = {"sphere": (0.0, 0.0), "cube": (35.0, 25.0), "plane": (0.0, 60.0)}	# yaw, pitch


# -- maps ---------------------------------------------------------------------------------------------


def maps_from_material(mat) -> dict:
	"""matgen.Material → the dict `render`/`write_glb` take."""
	return dict(mat.maps)


def maps_from_mapset(ms, z_range: str = "full") -> dict:
	"""normalmap.MapSet → maps: the normal re-encoded as unit XYZ·½+½, specular as gloss
	(roughness = 1 − √spec), AO as is. There is no albedo: a neutral grey is used."""
	from .normalmap import decode_normal

	out = {}
	if "normal" in ms.maps:
		out["normal"] = decode_normal(ms.maps["normal"], z_range) * 0.5 + 0.5
	if "ao" in ms.maps:
		out["ao"] = ms.maps["ao"][..., 0]
	if "specular" in ms.maps:
		out["roughness"] = np.clip(1 - np.sqrt(ms.maps["specular"][..., 0]) * 0.85, 0.08, 1)
	if "displacement" in ms.maps:
		out["height"] = ms.maps["displacement"][..., 0]
	return out


def _sample(tex: "np.ndarray", u: "np.ndarray", v: "np.ndarray") -> "np.ndarray":
	"""Bilinear, wrapping; u right, v down (image rows), both in texture repeats."""
	h, w = tex.shape[:2]
	x = (u % 1.0) * w - 0.5
	y = (v % 1.0) * h - 0.5
	x0 = np.floor(x).astype(np.int64)
	y0 = np.floor(y).astype(np.int64)
	fx = (x - x0).astype(np.float32)
	fy = (y - y0).astype(np.float32)
	x0 %= w
	y0 %= h
	x1 = (x0 + 1) % w
	y1 = (y0 + 1) % h
	if tex.ndim == 3:
		fx = fx[..., None]
		fy = fy[..., None]
	a = tex[y0, x0] * (1 - fx) + tex[y0, x1] * fx
	b = tex[y1, x0] * (1 - fx) + tex[y1, x1] * fx
	return a * (1 - fy) + b * fy


# -- environment --------------------------------------------------------------------------------------


def default_sky(w: int = 256) -> "np.ndarray":
	"""Linear H×W×3 equirect: blue sky, warm horizon, dark ground, a sun upper right."""
	h = w // 2
	d = _equirect_dirs(w, h)
	y = d[..., 1]
	sky = np.array([0.35, 0.55, 1.0], np.float32) * (0.4 + 0.6 * np.clip(y, 0, 1))[..., None]
	hor = np.array([1.0, 0.85, 0.7], np.float32) * np.exp(-np.abs(y) * 8)[..., None]
	ground = np.array([0.18, 0.15, 0.12], np.float32) * (y < 0)[..., None]
	env = np.where((y >= 0)[..., None], sky + hor, ground + hor * 0.5)
	sun = np.array([0.55, 0.6, 0.58], np.float32)
	sun /= np.linalg.norm(sun)
	c = np.clip(d @ sun, -1, 1)
	env = env + np.array([60, 55, 45], np.float32) * (c > math.cos(math.radians(2.5)))[..., None]
	env = env + np.array([1.5, 1.3, 1.0], np.float32) * (np.clip(c, 0, 1) ** 64)[..., None]
	return env.astype(np.float32)


def _equirect_dirs(w: int, h: int) -> "np.ndarray":
	u = (np.arange(w) + 0.5) / w
	v = (np.arange(h) + 0.5) / h
	phi = (u - 0.5) * 2 * np.pi	# 0 looks down −Z (towards the camera's view)
	theta = v * np.pi
	st = np.sin(theta)[:, None]
	return np.stack([np.sin(phi)[None, :] * st, np.cos(theta)[:, None] * np.ones((1, w)),
		-np.cos(phi)[None, :] * st], -1).astype(np.float32)


def _dir_to_uv(d: "np.ndarray") -> tuple["np.ndarray", "np.ndarray"]:
	u = np.arctan2(d[..., 0], -d[..., 2]) / (2 * np.pi) + 0.5
	v = np.arccos(np.clip(d[..., 1], -1, 1)) / np.pi
	return u, v


def _resize_env(env: "np.ndarray", w: int) -> "np.ndarray":
	from PIL import Image

	h = w // 2
	return np.dstack([np.asarray(Image.fromarray(np.ascontiguousarray(env[..., c])).resize((w, h), Image.Resampling.BOX))
		for c in range(3)]).astype(np.float32)


class Environment:
	"""Pre-filtered panorama: irradiance for diffuse, blur levels for reflections by roughness."""

	LEVELS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)

	def __init__(self, env: "np.ndarray | None" = None):
		from .matgen import blur

		env = default_sky() if env is None else np.asarray(env, np.float32)[..., :3]
		base = _resize_env(env, 256)
		self.levels = []
		for r in self.LEVELS:	# a crude cone blur: σ grows with roughness², latitude stretch ignored
			self.levels.append(base if r == 0 else blur(base, 1.0 + 40 * r * r, "wrap"))
		small = _resize_env(env, 32)
		dirs = _equirect_dirs(32, 16).reshape(-1, 3)
		theta = (np.arange(16) + 0.5) / 16 * np.pi
		solid = (np.sin(theta)[:, None] * np.ones((1, 32))).reshape(-1) * (2 * np.pi / 32) * (np.pi / 16)
		L = small.reshape(-1, 3) * solid[:, None]
		cos = np.clip(dirs @ dirs.T, 0, None)	# (normal, light)
		self.irradiance = (cos @ L / np.pi).reshape(16, 32, 3).astype(np.float32)

	def background(self, d: "np.ndarray") -> "np.ndarray":
		u, v = _dir_to_uv(d)
		return _sample(self.levels[1], u, v)

	def diffuse(self, n: "np.ndarray") -> "np.ndarray":
		u, v = _dir_to_uv(n)
		return _sample(self.irradiance, u, v)

	def specular(self, r: "np.ndarray", rough: "np.ndarray") -> "np.ndarray":
		u, v = _dir_to_uv(r)
		k = np.clip(rough, 0, 1) * (len(self.LEVELS) - 1)
		i0 = np.floor(k).astype(int)
		f = (k - i0)[..., None]
		out = np.zeros(r.shape[:-1] + (3,), np.float32)
		for i, lv in enumerate(self.levels):
			m0 = (i0 == i)
			m1 = (np.minimum(i0 + 1, len(self.levels) - 1) == i)
			if not (m0.any() or m1.any()):
				continue
			s = _sample(lv, u, v)
			out += s * (m0[..., None] * (1 - f) + m1[..., None] * f)
		return out


def load_environment(path) -> Environment:
	from .hdr import read

	return Environment(read(Path(path))[..., :3])


# -- geometry -----------------------------------------------------------------------------------------


def _rot(yaw: float, pitch: float) -> "np.ndarray":
	cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
	cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
	ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
	rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], np.float32)
	return rx @ ry	# object → world: spin about Y, then tip towards the camera


def _hit(shape: str, o: "np.ndarray", d: "np.ndarray"):
	"""Object-space ray hits: (mask, t, P, N, T, B, u, v). u right, v down the texture."""
	n = d.shape[0]
	t = np.full(n, np.inf, np.float32)
	P = np.zeros((n, 3), np.float32)
	N = np.zeros((n, 3), np.float32)
	T = np.zeros((n, 3), np.float32)
	u = np.zeros(n, np.float32)
	v = np.zeros(n, np.float32)
	if shape == "sphere":
		b = (o * d).sum(-1)
		c = (o * o).sum(-1) - 1.0
		disc = b * b - c
		m = disc > 0
		tt = -b - np.sqrt(np.maximum(disc, 0))
		m &= tt > 0
		t[m] = tt[m]
		P[m] = o[m] + d[m] * tt[m, None]
		N[m] = P[m]
		lon = np.arctan2(P[m, 0], P[m, 2])
		u[m] = lon / (2 * np.pi) + 0.5
		v[m] = np.arccos(np.clip(P[m, 1], -1, 1)) / np.pi
		T[m] = np.stack([np.cos(lon), np.zeros_like(lon), -np.sin(lon)], -1)
		return m, t, P, N, T, u, v
	if shape == "plane":
		s = 1.0
		with np.errstate(divide="ignore", invalid="ignore"):
			tt = -o[:, 1] / d[:, 1]
		Q = o + d * tt[:, None]
		m = (tt > 0) & (np.abs(Q[:, 0]) <= s) & (np.abs(Q[:, 2]) <= s) & np.isfinite(tt)
		t[m] = tt[m]
		P[m] = Q[m]
		N[m] = (0, 1, 0)
		T[m] = (1, 0, 0)
		u[m] = (Q[m, 0] + s) / (2 * s)
		v[m] = (Q[m, 2] + s) / (2 * s)
		return m, t, P, N, T, u, v
	# cube: slab test
	s = 0.75
	with np.errstate(divide="ignore", invalid="ignore"):
		inv = 1.0 / d
		t0 = (-s - o) * inv
		t1 = (s - o) * inv
	tmin = np.nanmax(np.minimum(t0, t1), axis=1)
	tmax = np.nanmin(np.maximum(t0, t1), axis=1)
	m = (tmax >= tmin) & (tmin > 0)
	t[m] = tmin[m]
	P[m] = o[m] + d[m] * tmin[m, None]
	a = np.abs(P[m]) / s
	axis = np.argmax(a, -1)
	sign = np.sign(P[m][np.arange(len(axis)), axis])
	Nm = np.zeros((len(axis), 3), np.float32)
	Nm[np.arange(len(axis)), axis] = sign
	N[m] = Nm
	Pm = P[m] / s
	um = np.zeros(len(axis), np.float32)
	vm = np.zeros(len(axis), np.float32)
	Tm = np.zeros((len(axis), 3), np.float32)
	for ax, sg, tu, tv, tang in (
			(2, 1, (0, 1), (1, -1), (1, 0, 0)), (2, -1, (0, -1), (1, -1), (-1, 0, 0)),
			(0, 1, (2, -1), (1, -1), (0, 0, -1)), (0, -1, (2, 1), (1, -1), (0, 0, 1)),
			(1, 1, (0, 1), (2, 1), (1, 0, 0)), (1, -1, (0, 1), (2, -1), (1, 0, 0))):
		k = (axis == ax) & (sign == sg)
		um[k] = (Pm[k, tu[0]] * tu[1] + 1) / 2
		vm[k] = (Pm[k, tv[0]] * tv[1] + 1) / 2
		Tm[k] = tang
	u[m], v[m], T[m] = um, vm, Tm
	return m, t, P, N, T, u, v


# -- shading ------------------------------------------------------------------------------------------


def render(maps: dict, shape: str = "sphere", size: int = 384, env: "Environment | None" = None,
		yaw: float | None = None, pitch: float | None = None, tile: float = 1.0, convention: str = "opengl",
		exposure: float = 0.0, tonemap: str = "aces", ss: int = 2, background: bool = True,
		normal_strength: float = 1.0) -> "np.ndarray":
	"""H×W×3 uint8 picture of the material on `shape`."""
	if shape not in SHAPES:
		raise ValueError(f"shape must be one of {SHAPES}")
	env = env or Environment()
	dy, dp = DEFAULT_VIEW[shape]
	R = _rot(dy if yaw is None else yaw, dp if pitch is None else pitch)
	n = size * ss
	fov = math.radians(32)
	xs = (np.arange(n) + 0.5) / n * 2 - 1
	gx, gy = np.meshgrid(xs, -xs)
	dirs = np.stack([gx * math.tan(fov / 2), gy * math.tan(fov / 2), -np.ones_like(gx)], -1).reshape(-1, 3)
	dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
	cam = np.array([0, 0, 4.2 if shape != "plane" else 4.6], np.float32)
	o_obj = np.broadcast_to(cam @ R, dirs.shape).astype(np.float32)	# Rᵀ·cam
	d_obj = (dirs @ R).astype(np.float32)
	m, _t, _P, N, T, u, v = _hit(shape, o_obj, d_obj)
	out = env.background(dirs) if background else np.full((dirs.shape[0], 3), 0.18, np.float32)
	if m.any():
		uu, vv = u[m] * tile, v[m] * tile
		Nw = N[m] @ R.T
		Tw = T[m] @ R.T
		Bw = np.cross(Nw, Tw)	# texture "up"
		if "normal" in maps:
			tn = _sample(maps["normal"][..., :3].astype(np.float32), uu, vv) * 2 - 1
			if convention == "directx":
				tn[:, 1] = -tn[:, 1]
			tn[:, :2] *= normal_strength
			Nw = Tw * tn[:, :1] + Bw * tn[:, 1:2] + Nw * np.maximum(tn[:, 2:3], 1e-3)
			Nw /= np.linalg.norm(Nw, axis=-1, keepdims=True)
		alb = srgb_to_linear(_sample(maps["albedo"][..., :3].astype(np.float32), uu, vv)) if "albedo" in maps \
			else np.full((len(uu), 3), 0.5, np.float32)
		rough = _sample(maps["roughness"].astype(np.float32), uu, vv) if "roughness" in maps else np.full(len(uu), 0.5, np.float32)
		metal = _sample(maps["metallic"].astype(np.float32), uu, vv) if "metallic" in maps else np.zeros(len(uu), np.float32)
		ao = _sample(maps["ao"].astype(np.float32), uu, vv) if "ao" in maps else np.ones(len(uu), np.float32)
		V = -dirs[m]
		nov = np.clip((Nw * V).sum(-1), 1e-4, 1)
		Rf = 2 * nov[:, None] * Nw - V
		f0 = 0.04 * (1 - metal[:, None]) + alb * metal[:, None]
		# split-sum environment BRDF, analytic fit (Karis 2014, "mobile" approximation)
		r = rough[:, None] * np.array([-1, -0.0275, -0.572, 0.022], np.float32) + np.array([1, 0.0425, 1.04, -0.04], np.float32)
		a004 = np.minimum(r[:, 0] * r[:, 0], np.exp2(-9.28 * nov)) * r[:, 0] + r[:, 1]
		ab0 = -1.04 * a004 + r[:, 2]
		ab1 = 1.04 * a004 + r[:, 3]
		spec = env.specular(Rf, rough) * (f0 * ab0[:, None] + ab1[:, None])
		diff = env.diffuse(Nw) * alb * (1 - metal[:, None])
		out[m] = (diff + spec) * ao[:, None]
	img = out.reshape(n, n, 3)
	img = tonemap_float(img, tonemap, exposure, auto=False)
	img = linear_to_srgb(img)
	if ss > 1:
		img = img.reshape(size, ss, size, ss, 3).mean(axis=(1, 3))
	return np.round(np.clip(img, 0, 1) * 255).astype(np.uint8)


# -- glTF ---------------------------------------------------------------------------------------------


def _mesh(shape: str, segs: int = 64) -> tuple:
	"""(positions, normals, uvs, tangents, indices) with CCW front faces; uv v runs down the image."""
	if shape == "sphere":
		rings = segs // 2
		lat = np.pi / 2 - np.arange(rings + 1) / rings * np.pi
		lon = (np.arange(segs + 1) / segs - 0.5) * 2 * np.pi
		LA, LO = np.meshgrid(lat, lon, indexing="ij")
		P = np.stack([np.sin(LO) * np.cos(LA), np.sin(LA), np.cos(LO) * np.cos(LA)], -1).reshape(-1, 3)
		UV = np.stack([np.broadcast_to(np.arange(segs + 1) / segs, LA.shape),
			np.broadcast_to((np.arange(rings + 1) / rings)[:, None], LA.shape)], -1).reshape(-1, 2)
		T = np.stack([np.cos(LO), np.zeros_like(LO), -np.sin(LO)], -1).reshape(-1, 3)
		idx = []
		for i in range(rings):
			for j in range(segs):
				a, b = i * (segs + 1) + j, (i + 1) * (segs + 1) + j
				idx += [a, b, a + 1, a + 1, b, b + 1]
		return P, P.copy(), UV, T, np.array(idx, np.uint32)
	faces = [((0, 0, 1), (1, 0, 0), (0, 1, 0))] if shape == "plane" else [
		((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (-1, 0, 0), (0, 1, 0)), ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
		((-1, 0, 0), (0, 0, 1), (0, 1, 0)), ((0, 1, 0), (1, 0, 0), (0, 0, -1)), ((0, -1, 0), (1, 0, 0), (0, 0, 1))]
	P, Nn, UV, T, idx = [], [], [], [], []
	for nrm, tu, tv in faces:
		nrm, tu, tv = (np.array(x, np.float32) for x in (nrm, tu, tv))
		base = len(P)
		for cu, cv in ((0, 0), (1, 0), (1, 1), (0, 1)):	# uv corners: (0,0) top-left
			p = (nrm if shape != "plane" else 0) + tu * (cu * 2 - 1) + tv * (1 - cv * 2)
			P.append(p * (0.75 if shape == "cube" else 1.0))
			Nn.append(nrm)
			UV.append((cu, cv))
			T.append(tu)
		idx += [base, base + 3, base + 2, base, base + 2, base + 1]
	return (np.array(P, np.float32), np.array(Nn, np.float32), np.array(UV, np.float32), np.array(T, np.float32),
		np.array(idx, np.uint32))


def _png(a: "np.ndarray") -> bytes:
	from PIL import Image

	b = io.BytesIO()
	Image.fromarray(a).save(b, "PNG")
	return b.getvalue()


def _u8(a):
	return np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)


def glb_bytes(maps: dict, shape: str = "sphere", name: str = "material", tile: float = 1.0) -> bytes:
	"""A binary glTF 2.0 file: one mesh with the material, every map embedded as PNG."""
	if shape not in SHAPES:
		raise ValueError(f"shape must be one of {SHAPES}")
	P, Nn, UV, T, idx = _mesh(shape)
	UV = (UV * tile).astype(np.float32)
	T4 = np.concatenate([T, np.ones((len(T), 1), np.float32)], -1)	# w = +1: bitangent = N × T (texture up)
	bin_ = bytearray()
	views, accessors = [], []

	def add(data: bytes, target=None) -> int:
		while len(bin_) % 4:
			bin_.append(0)
		views.append({"buffer": 0, "byteOffset": len(bin_), "byteLength": len(data), **({"target": target} if target else {})})
		bin_.extend(data)
		return len(views) - 1

	def acc(arr: "np.ndarray", typ: str, comp: int, target: int, minmax: bool = False) -> int:
		v = add(arr.tobytes(), target)
		a = {"bufferView": v, "componentType": comp, "count": len(arr), "type": typ}
		if minmax:
			a["min"] = arr.min(0).tolist()
			a["max"] = arr.max(0).tolist()
		accessors.append(a)
		return len(accessors) - 1

	f4 = np.dtype("<f4")	# glTF buffers are little-endian whatever the host
	attrs = {"POSITION": acc(P.astype(f4), "VEC3", 5126, 34962, True),
		"NORMAL": acc(Nn.astype(f4), "VEC3", 5126, 34962),
		"TANGENT": acc(T4.astype(f4), "VEC4", 5126, 34962),
		"TEXCOORD_0": acc(UV.astype(f4), "VEC2", 5126, 34962)}
	ind = acc(idx.astype("<u4"), "SCALAR", 5125, 34963)
	images, textures = [], []

	def tex(a: "np.ndarray") -> int:
		v = add(_png(a))
		images.append({"bufferView": v, "mimeType": "image/png"})
		textures.append({"sampler": 0, "source": len(images) - 1})
		return len(textures) - 1

	pbr: dict = {"metallicFactor": 1.0 if "metallic" in maps else 0.0, "roughnessFactor": 1.0 if "roughness" in maps else 0.5}
	mat: dict = {"name": name, "pbrMetallicRoughness": pbr}
	if "albedo" in maps:
		pbr["baseColorTexture"] = {"index": tex(_u8(maps["albedo"][..., :3]))}
	if "normal" in maps:
		mat["normalTexture"] = {"index": tex(_u8(maps["normal"][..., :3]))}
	any_map = next(iter(maps.values()))
	hw = any_map.shape[:2]
	if "roughness" in maps or "metallic" in maps or "ao" in maps:
		orm = np.zeros(hw + (3,), np.float32)
		orm[..., 0] = maps.get("ao", np.ones(hw, np.float32))
		orm[..., 1] = maps.get("roughness", np.full(hw, 0.5, np.float32))
		orm[..., 2] = maps.get("metallic", np.zeros(hw, np.float32))
		i = tex(_u8(orm))
		if "roughness" in maps or "metallic" in maps:
			pbr["metallicRoughnessTexture"] = {"index": i}
		if "ao" in maps:
			mat["occlusionTexture"] = {"index": i}
	doc = {"asset": {"version": "2.0", "generator": "GxBake"}, "scene": 0, "scenes": [{"nodes": [0]}],
		"nodes": [{"mesh": 0, "name": name}],
		"meshes": [{"name": name, "primitives": [{"attributes": attrs, "indices": ind, "material": 0}]}],
		"materials": [mat], "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
		"textures": textures, "images": images, "accessors": accessors, "bufferViews": views,
		"buffers": [{"byteLength": len(bin_)}]}
	while len(bin_) % 4:
		bin_.append(0)
	doc["buffers"][0]["byteLength"] = len(bin_)
	js = json.dumps(doc, separators=(",", ":")).encode()
	js += b" " * (-len(js) % 4)
	total = 12 + 8 + len(js) + 8 + len(bin_)
	return (struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
		+ struct.pack("<II", len(bin_), 0x004E4942) + bytes(bin_))


def write_glb(maps: dict, path: Path, shape: str = "sphere", name: str = "material", tile: float = 1.0) -> Path:
	path = Path(path)
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_bytes(glb_bytes(maps, shape, name, tile))
	return path
