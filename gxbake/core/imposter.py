"""Imposters: a model rendered from many directions into one atlas, drawn as a single quad.

Far-away trees, props and crowds cost one textured quad each instead of their
triangles. `bake()` renders a model with a small orthographic software
rasteriser (z-buffer, textured, supersampled coverage) and packs the views:

- ring: `yaws` views around the model at each of `pitches` elevations (the
  classic upright billboard; good for things seen from the ground)
- octa: a G×G hemi-octahedral grid of views over the upper hemisphere (good
  for things seen from above too)

Output, for model NAME:
- NAME.tpl: the colour atlas (and with `normals`, a second image: view-space
  normals for lit imposters)
- NAME.gcimp: what port/gc_imposter.c needs to pick a frame for a view
  direction, its UV rectangle and the quad's world size
- NAME.imposter.json: the same, readable; optionally a GoldSrc sprite of the
  ring frames and the atlas as PNG

Frames are dilated (colour bled into empty texels) so filtering and CMPR do
not pull dark fringes in, and each frame keeps a gutter so mip levels stay
apart. Axes are GoldSrc's: Z up, models face +X. A ring frame k is seen from
yaw 360·k/yaws (the camera at +X looks at the model's front).

Models: anything `models.import_model` reads (Assimp formats, Source, Source 2,
DMX, Quake, USD), GoldSrc studio .mdl, Wavefront .obj without Assimp, and the
procedural `tree[:seed]` and `rock[:seed]`.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import procgen as pg

MAGIC = b"GCIM"
VERSION = 1
LAYOUTS = ("ring", "octa")
F_NORMALS = 1
HEADER = 44
PROCEDURAL = ("tree", "rock")


@dataclass
class Mesh:
	tris: np.ndarray	# (n, 3, 3) GoldSrc model space
	uvs: np.ndarray	# (n, 3, 2) top-left origin, in 0..1 of the texture (wrapping)
	tex: np.ndarray	# (n,) texture index, -1 = flat colour
	colours: np.ndarray	# (n, 3) float 0..255 flat colour (used when tex < 0)
	textures: list[np.ndarray] = field(default_factory=list)	# RGBA8
	name: str = "model"
	warnings: list[str] = field(default_factory=list)

	def bounds(self) -> tuple[np.ndarray, np.ndarray]:
		p = self.tris.reshape(-1, 3)
		return p.min(0), p.max(0)


# -- loading ----------------------------------------------------------------------------------------------


def _from_imported(m) -> Mesh:
	tris, uvs, tex, cols = [], [], [], []
	textures = [mat.rgba for mat in m.materials]
	for sm in m.meshes:
		if not len(sm.tris):
			continue
		tris.append(sm.world[sm.tris])
		uvs.append(sm.uvs[sm.tris] if len(sm.uvs) else np.zeros((len(sm.tris), 3, 2)))
		tex.append(np.full(len(sm.tris), sm.material))
		cols.append(np.full((len(sm.tris), 3), 200.0))
	if not tris:
		raise ValueError(f"{m.name}: no triangles")
	return Mesh(np.concatenate(tris).astype(np.float64), np.concatenate(uvs).astype(np.float64),
		np.concatenate(tex), np.concatenate(cols), textures, m.name, list(m.warnings))


def _from_studio(raw: bytes, name: str) -> Mesh:
	from .models import studio_meshes, studio_posed_vertices
	from .studio import studio_textures

	skins = studio_textures(raw)
	v = studio_posed_vertices(raw)
	tris, uvs, tex = [], [], []
	for m in studio_meshes(raw):
		k = m["skin"]
		h, w = skins[k][2].shape[:2] if k < len(skins) else (1, 1)
		for tri in m["tris"]:
			tris.append(v[[c[0] for c in tri]])
			uvs.append([((c[2] + 0.5) / w, (c[3] + 0.5) / h) for c in tri])
			tex.append(k if k < len(skins) else -1)
	if not tris:
		raise ValueError(f"{name}: no triangles")
	n = len(tris)
	return Mesh(np.array(tris, np.float64), np.array(uvs, np.float64), np.array(tex), np.full((n, 3), 200.0),
		[s[2] for s in skins], name)


def _read_obj(path: Path, scale: float = 1.0) -> Mesh:
	"""A small Wavefront OBJ reader (v / vt / f, usemtl + mtllib map_Kd / Kd), Y-up → GoldSrc."""
	from .images import load_rgba

	verts, tcs = [], []
	tris, uvs, tex, cols = [], [], [], []
	mats: dict[str, tuple[int, tuple]] = {}
	textures: list[np.ndarray] = []
	warnings: list[str] = []
	cur = (-1, (200.0, 200.0, 200.0))

	def load_mtl(fn: Path):
		name = None
		for line in fn.read_text(errors="replace").splitlines():
			parts = line.split()
			if not parts:
				continue
			if parts[0] == "newmtl":
				name = " ".join(parts[1:])
				mats[name] = (-1, (200.0, 200.0, 200.0))
			elif name and parts[0] == "Kd" and len(parts) >= 4:
				mats[name] = (mats[name][0], tuple(float(x) * 255 for x in parts[1:4]))
			elif name and parts[0] == "map_Kd":
				tp = fn.parent / parts[-1]
				try:
					textures.append(load_rgba(tp))
					mats[name] = (len(textures) - 1, mats[name][1])
				except (OSError, ValueError) as exc:
					warnings.append(f"{name}: texture {tp.name} not loaded ({exc})")

	for line in path.read_text(errors="replace").splitlines():
		parts = line.split()
		if not parts:
			continue
		if parts[0] == "v":
			x, y, z = (float(t) for t in parts[1:4])
			verts.append((z * scale, x * scale, y * scale))	# Y-up, +Z forward → GoldSrc +X forward, Z up
		elif parts[0] == "vt":
			u = float(parts[1])
			v = float(parts[2]) if len(parts) > 2 else 0.0
			tcs.append((u, 1.0 - v))
		elif parts[0] == "mtllib":
			fn = path.parent / " ".join(parts[1:])
			if fn.exists():
				load_mtl(fn)
			else:
				warnings.append(f"material library {fn.name} not found")
		elif parts[0] == "usemtl":
			cur = mats.get(" ".join(parts[1:]), (-1, (200.0, 200.0, 200.0)))
		elif parts[0] == "f":
			idx = []
			for t in parts[1:]:
				a = t.split("/")
				vi = int(a[0])
				ti = int(a[1]) if len(a) > 1 and a[1] else 0
				idx.append((vi - 1 if vi > 0 else len(verts) + vi, (ti - 1 if ti > 0 else len(tcs) + ti) if ti else None))
			for k in range(1, len(idx) - 1):
				c = (idx[0], idx[k], idx[k + 1])
				tris.append([verts[i] for i, _t in c])
				uvs.append([tcs[t] if t is not None and t < len(tcs) else (0.0, 0.0) for _i, t in c])
				tex.append(cur[0])
				cols.append(cur[1])
	if not tris:
		raise ValueError(f"{path.name}: no faces")
	return Mesh(np.array(tris), np.array(uvs), np.array(tex), np.array(cols, np.float64), textures, path.stem, warnings)


def _cylinder(z0, z1, r0, r1, sides, colour, jitter=None):
	tris, cols = [], []
	for k in range(sides):
		a0, a1 = 2 * math.pi * k / sides, 2 * math.pi * (k + 1) / sides
		p = [(math.cos(a0) * r0, math.sin(a0) * r0, z0), (math.cos(a1) * r0, math.sin(a1) * r0, z0),
			(math.cos(a1) * r1, math.sin(a1) * r1, z1), (math.cos(a0) * r1, math.sin(a0) * r1, z1)]
		tris += [[p[0], p[1], p[2]], [p[0], p[2], p[3]]]
		cols += [colour, colour]
	return tris, cols


def _blob(centre, radius, colour, g, rings=5, sides=8, rough=0.18):
	"""Lumpy UV sphere (foliage clump, rock)."""
	cx, cy, cz = centre
	rad = radius * (1 + g.uniform(-rough, rough, (rings + 1, sides)))
	rad[0, :] = rad[0, 0]
	rad[-1, :] = rad[-1, 0]
	pts = [[(cx + math.sin(math.pi * i / rings) * math.cos(2 * math.pi * k / sides) * rad[i, k],
		cy + math.sin(math.pi * i / rings) * math.sin(2 * math.pi * k / sides) * rad[i, k],
		cz + math.cos(math.pi * i / rings) * rad[i, k]) for k in range(sides)] for i in range(rings + 1)]
	tris, cols = [], []
	for i in range(rings):
		for k in range(sides):
			a, b = pts[i][k], pts[i][(k + 1) % sides]
			c, d = pts[i + 1][(k + 1) % sides], pts[i + 1][k]
			shade = np.array(colour) * g.uniform(0.85, 1.1)
			tris += [[a, b, c], [a, c, d]]
			cols += [shade, shade]
	return tris, cols


def procedural(spec: str) -> Mesh:
	"""'tree', 'tree:7', 'rock:3': a small seeded mesh to bake (or to try imposters without a model)."""
	kind, _, arg = spec.partition(":")
	g = pg.rng(int(arg or 0))
	tris, cols = [], []
	if kind == "tree":
		h = g.uniform(110, 160)
		t, c = _cylinder(0, h * 0.45, 7, 4, 8, (95, 66, 40))
		tris += t
		cols += c
		leaf = np.array([60, 120, 45]) * g.uniform(0.8, 1.15, 3)
		for _ in range(int(g.integers(5, 9))):
			ang = g.uniform(0, 2 * math.pi)
			rr = g.uniform(0, 22)
			z = g.uniform(h * 0.5, h * 0.85)
			t, c = _blob((math.cos(ang) * rr, math.sin(ang) * rr, z), g.uniform(18, 30), leaf, g)
			tris += t
			cols += c
		t, c = _blob((0, 0, h * 0.85), 26, leaf * 1.1, g)
		tris += t
		cols += c
	elif kind == "rock":
		t, c = _blob((0, 0, 14), 24, np.array([120, 116, 110]) * g.uniform(0.85, 1.1), g, 6, 10, 0.3)
		tris += [[(x * 1.4, y, max(0.0, z)) for x, y, z in tri] for tri in t]
		cols += c
	else:
		raise ValueError(f"unknown procedural model {kind!r} (one of {', '.join(PROCEDURAL)})")
	n = len(tris)
	return Mesh(np.array(tris, np.float64), np.zeros((n, 3, 2)), np.full(n, -1), np.array(cols, np.float64), [],
		spec.replace(":", "_"))


def load(src: str, scale: float = 1.0) -> Mesh:
	kind = src.partition(":")[0]
	if kind in PROCEDURAL and not Path(src).exists():
		return procedural(src)
	p = Path(src)
	data = p.read_bytes()[:4]
	if data in (b"IDST", b"IDSQ"):
		return _from_studio(p.read_bytes(), p.stem)
	from . import models

	if p.suffix.lower() == ".obj" and not models.available():
		return _read_obj(p, scale)
	return _from_imported(models.import_model(p, models.ModelOptions(scale=scale)))


# -- views ------------------------------------------------------------------------------------------------


def ring_dir(yaw_deg: float, pitch_deg: float) -> np.ndarray:
	"""Unit vector from the model to the camera."""
	y, p = math.radians(yaw_deg), math.radians(pitch_deg)
	return np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])


def octa_decode(u: float, v: float) -> np.ndarray:
	"""Hemi-octahedral (u, v) in -1..1 → unit direction with z ≥ 0."""
	x, y = (u + v) * 0.5, (u - v) * 0.5
	z = 1 - abs(x) - abs(y)
	d = np.array([x, y, z])
	return d / np.linalg.norm(d)


def octa_encode(d) -> tuple[float, float]:
	x, y, z = float(d[0]), float(d[1]), max(0.0, float(d[2]))
	s = abs(x) + abs(y) + z
	if s <= 0:
		return 0.0, 0.0
	x, y = x / s, y / s
	return x + y, x - y


def view_dirs(layout: str, yaws: int = 8, pitches: list[float] | None = None, grid: int = 8) -> list[np.ndarray]:
	if layout == "ring":
		return [ring_dir(360.0 * k / yaws, p) for p in (pitches or [0.0]) for k in range(yaws)]
	if layout == "octa":
		return [octa_decode((i + 0.5) / grid * 2 - 1, (j + 0.5) / grid * 2 - 1) for j in range(grid) for i in range(grid)]
	raise ValueError(f"unknown imposter layout {layout!r} (one of {', '.join(LAYOUTS)})")


def camera_axes(d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""(right, up, forward) for a camera at direction d looking back at the model."""
	f = -d / np.linalg.norm(d)
	world_up = np.array([0.0, 0.0, 1.0]) if abs(f[2]) < 0.999 else np.array([1.0, 0.0, 0.0])
	right = np.cross(f, world_up)
	right /= np.linalg.norm(right)
	up = np.cross(right, f)
	return right, up, f


# -- rasteriser -------------------------------------------------------------------------------------------


def _sample(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
	h, w = tex.shape[:2]
	x = np.floor(np.mod(u, 1.0) * w).astype(int) % w
	y = np.floor(np.mod(v, 1.0) * h).astype(int) % h
	return tex[y, x]


def render(mesh: Mesh, d: np.ndarray, centre: np.ndarray, half_w: float, half_h: float, w: int, h: int,
		light: np.ndarray | None = None, shade: float = 0.4) -> tuple[np.ndarray, np.ndarray]:
	"""Orthographic view from direction d. Returns (RGBA float 0..255 with alpha 0/255, view normals -1..1)."""
	right, up, fwd = camera_axes(d)
	p = mesh.tris.reshape(-1, 3) - centre
	sx = (p @ right / half_w * 0.5 + 0.5) * w
	sy = (0.5 - p @ up / half_h * 0.5) * h
	sz = p @ fwd
	sx, sy, sz = sx.reshape(-1, 3), sy.reshape(-1, 3), sz.reshape(-1, 3)
	t = mesh.tris
	n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
	n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
	n = np.where((n @ fwd)[:, None] > 0, -n, n)	# face the camera: lighting works for either winding
	if light is None:
		light = np.array([0.35, 0.25, 0.9])
	light = light / np.linalg.norm(light)
	lam = np.clip(n @ light, 0, 1)
	k = (1 - shade) + shade * lam
	zbuf = np.full((h, w), np.inf)
	col = np.zeros((h, w, 4))
	nrm = np.zeros((h, w, 3))
	vn = np.stack((n @ right, n @ up, -(n @ fwd)), -1)
	for i in range(len(t)):
		x0, y0 = sx[i], sy[i]
		xa, xb = max(int(math.floor(x0.min())), 0), min(int(math.ceil(x0.max())), w - 1)
		ya, yb = max(int(math.floor(y0.min())), 0), min(int(math.ceil(y0.max())), h - 1)
		if xa > xb or ya > yb:
			continue
		den = (y0[1] - y0[2]) * (x0[0] - x0[2]) + (x0[2] - x0[1]) * (y0[0] - y0[2])
		if abs(den) < 1e-12:
			continue
		yy, xx = np.mgrid[ya:yb + 1, xa:xb + 1]
		px, py = xx + 0.5, yy + 0.5
		w0 = ((y0[1] - y0[2]) * (px - x0[2]) + (x0[2] - x0[1]) * (py - y0[2])) / den
		w1 = ((y0[2] - y0[0]) * (px - x0[2]) + (x0[0] - x0[2]) * (py - y0[2])) / den
		w2 = 1 - w0 - w1
		inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
		if not inside.any():
			continue
		z = w0 * sz[i, 0] + w1 * sz[i, 1] + w2 * sz[i, 2]
		zb = zbuf[ya:yb + 1, xa:xb + 1]
		m = inside & (z < zb)
		if not m.any():
			continue
		ti = int(mesh.tex[i])
		if ti >= 0 and ti < len(mesh.textures):
			uv = mesh.uvs[i]
			u = w0 * uv[0, 0] + w1 * uv[1, 0] + w2 * uv[2, 0]
			v = w0 * uv[0, 1] + w1 * uv[1, 1] + w2 * uv[2, 1]
			texel = _sample(mesh.textures[ti], u[m], v[m]).astype(np.float64)
			keep = texel[:, 3] >= 128
			if not keep.any():
				continue
			mm = np.zeros_like(m)
			mm[m] = keep
			m = mm
			rgb = texel[keep, :3]
		else:
			rgb = np.broadcast_to(mesh.colours[i], (int(m.sum()), 3))
		zb[m] = z[m]
		cb = col[ya:yb + 1, xa:xb + 1]
		cb[m, :3] = rgb * k[i]
		cb[m, 3] = 255
		nrm[ya:yb + 1, xa:xb + 1][m] = vn[i]
	return col, nrm


def dilate(rgba: np.ndarray, passes: int = 8) -> np.ndarray:
	"""Bleed colour from covered texels into empty ones (alpha stays as it is)."""
	out = rgba.astype(np.float64).copy()
	have = out[..., 3] > 0
	for _ in range(passes):
		if have.all():
			break
		acc = np.zeros(out.shape[:2] + (3,))
		cnt = np.zeros(out.shape[:2])
		for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
			sh = np.roll(np.roll(have, dy, 0), dx, 1)
			# no wrap across the frame edge
			if dy > 0:
				sh[:dy] = False
			elif dy < 0:
				sh[dy:] = False
			if dx > 0:
				sh[:, :dx] = False
			elif dx < 0:
				sh[:, dx:] = False
			acc += np.roll(np.roll(out[..., :3], dy, 0), dx, 1) * sh[..., None]
			cnt += sh
		grow = ~have & (cnt > 0)
		out[grow, :3] = acc[grow] / cnt[grow, None]
		have = have | grow
	return out


# -- baking -----------------------------------------------------------------------------------------------


@dataclass
class Imposter:
	name: str
	layout: str
	yaws: int
	pitches: list[float]
	grid: int
	frame_w: int	# atlas cell, gutter included (the picture is frame - 2 × gutter)
	frame_h: int
	cols: int
	rows: int
	world_w: float
	world_h: float
	centre: tuple[float, float, float]
	atlas: np.ndarray	# RGBA8
	normals: np.ndarray | None = None	# RGBA8 (xyz in rgb)
	gutter: int = 2
	warnings: list[str] = field(default_factory=list)

	@property
	def count(self) -> int:
		return self.yaws * max(1, len(self.pitches)) if self.layout == "ring" else self.grid * self.grid

	def frame_rect(self, i: int) -> tuple[int, int, int, int]:
		"""x, y, w, h of frame i's picture in the atlas (inside its gutter)."""
		c, r = i % self.cols, i // self.cols
		g = self.gutter
		return c * self.frame_w + g, r * self.frame_h + g, self.frame_w - 2 * g, self.frame_h - 2 * g

	def frames(self) -> list[np.ndarray]:
		out = []
		for i in range(self.count):
			x, y, w, h = self.frame_rect(i)
			out.append(self.atlas[y:y + h, x:x + w])
		return out


def _p2(n: int) -> int:
	return 1 << max(0, (int(n) - 1).bit_length())


def bake(mesh: Mesh, layout: str = "ring", yaws: int = 8, pitches: list[float] | None = None, grid: int = 8,
		frame: int = 64, ss: int = 3, alpha: str = "cutout", normals: bool = False, shade: float = 0.4,
		light: np.ndarray | None = None, gutter: int = 2) -> Imposter:
	"""Render every view and pack them. alpha: cutout (1-bit edges, CMPR-friendly) or soft."""
	if layout not in LAYOUTS:
		raise ValueError(f"unknown imposter layout {layout!r} (one of {', '.join(LAYOUTS)})")
	if alpha not in ("cutout", "soft"):
		raise ValueError("alpha is cutout or soft")
	pitches = list(pitches if pitches is not None else [0.0]) if layout == "ring" else []
	if layout == "ring" and not 1 <= yaws <= 64:
		raise ValueError("yaws must be 1-64")
	if layout == "octa" and not 2 <= grid <= 32:
		raise ValueError("grid must be 2-32")
	lo, hi = mesh.bounds()
	dirs = view_dirs(layout, yaws, pitches, grid)
	if layout == "ring":
		# an upright quad pivoting about the vertical axis through the footprint's centre
		axis = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2])
		pts = mesh.tris.reshape(-1, 3)
		rxy = float(np.max(np.hypot(pts[:, 0] - axis[0], pts[:, 1] - axis[1]))) if len(pts) else 1.0
		half_w = rxy * 1.02
		half_h = 0.0
		cz = (lo[2] + hi[2]) / 2
		for p in pitches:
			c, s = math.cos(math.radians(p)), math.sin(math.radians(p))
			half_h = max(half_h, ((hi[2] - lo[2]) / 2 * c + rxy * abs(s)) * 1.02)
		centre = np.array([axis[0], axis[1], cz])
		fh = frame
		fw = int(min(frame, max(frame // 4, _p2(frame * half_w / max(half_h, 1e-6)))))
		half_w = half_h * (fw - 2 * gutter) / (fh - 2 * gutter)	# keep texels square
		if half_w < rxy * 1.02:	# the footprint is wider than the frame allows: widen the world box instead
			half_w = rxy * 1.02
			half_h = half_w * (fh - 2 * gutter) / (fw - 2 * gutter)
	else:
		centre = (lo + hi) / 2
		rad = float(np.max(np.linalg.norm(mesh.tris.reshape(-1, 3) - centre, axis=1))) * 1.02
		half_w = half_h = rad
		fw = fh = frame
	if frame < 8 or frame & (frame - 1):
		raise ValueError("frame must be a power of two, 8 or more")
	if 4 * gutter >= min(fw, fh):
		raise ValueError("gutter too large for the frame")
	n = len(dirs)
	cols = _p2(math.ceil(math.sqrt(n * fh / fw))) if layout == "ring" else grid
	if layout == "ring":
		cols = min(cols, _p2(n))
	rows = math.ceil(n / cols)
	cw, ch = fw, fh
	iw, ih = fw - 2 * gutter, fh - 2 * gutter
	atlas = np.zeros((_p2(rows * ch), _p2(cols * cw), 4), np.uint8)
	natlas = np.zeros_like(atlas) if normals else None
	for i, d in enumerate(dirs):
		col, nrm = render(mesh, d, centre, half_w, half_h, iw * ss, ih * ss, light, shade)
		cov = pg.downsample(col[..., 3] / 255.0, ss)
		# average colour over covered samples only (no black mixed in at edges)
		wsum = pg.downsample(col[..., :3] * (col[..., 3:] / 255.0), ss)
		rgb = wsum / np.maximum(cov[..., None], 1e-6)
		a = (cov >= 0.5).astype(np.float64) if alpha == "cutout" else cov
		fr = np.concatenate((rgb, (a * 255)[..., None]), -1)
		pad = np.zeros((ch, cw, 4))
		pad[gutter:gutter + ih, gutter:gutter + iw] = fr
		pad = dilate(pad, gutter + 6)
		c, r = i % cols, i // cols
		atlas[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw] = np.clip(np.round(pad), 0, 255).astype(np.uint8)
		if normals:
			nn = pg.downsample(nrm * (col[..., 3:] / 255.0), ss)
			ln = np.linalg.norm(nn, axis=-1, keepdims=True)
			nn = np.where(ln > 1e-6, nn / np.maximum(ln, 1e-6), np.array([0.0, 0.0, 1.0]))
			npad = np.zeros((ch, cw, 4))
			npad[gutter:gutter + ih, gutter:gutter + iw, :3] = (nn * 0.5 + 0.5) * 255
			npad[gutter:gutter + ih, gutter:gutter + iw, 3] = a * 255
			npad = dilate(npad, gutter + 6)
			npad[..., 3] = 255
			natlas[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw] = np.clip(np.round(npad), 0, 255).astype(np.uint8)
	return Imposter(mesh.name, layout, yaws if layout == "ring" else 0, pitches, grid if layout == "octa" else 0,
		fw, fh, cols, rows, float(2 * half_w), float(2 * half_h), tuple(float(x) for x in centre), atlas, natlas, gutter,
		list(mesh.warnings))


# -- picking (mirrored by port/gc_imposter.c) ------------------------------------------------------------


@dataclass
class Pick:
	a: int	# nearest frame
	b: int	# the next one to blend toward (== a when there is none)
	t: float	# blend weight of b, 0..1


def pick(imp: Imposter, to_cam) -> Pick:
	"""Frames for a view: to_cam is the direction from the model to the camera, in model space."""
	dx, dy, dz = (float(x) for x in to_cam)
	if imp.layout == "ring":
		yaw = math.atan2(dy, dx)
		if yaw < 0:
			yaw += 2 * math.pi
		pitch = math.degrees(math.atan2(dz, math.hypot(dx, dy)))
		row = 0
		if imp.pitches:
			row = min(range(len(imp.pitches)), key=lambda k: (abs(imp.pitches[k] - pitch), k))
		f = yaw / (2 * math.pi) * imp.yaws
		k0 = int(math.floor(f)) % imp.yaws
		t = f - math.floor(f)
		k1 = (k0 + 1) % imp.yaws
		if t >= 0.5:
			return Pick(row * imp.yaws + k1, row * imp.yaws + k0, 1 - t)
		return Pick(row * imp.yaws + k0, row * imp.yaws + k1, t)
	u, v = octa_encode((dx, dy, dz))
	g = imp.grid
	fx = min(max((u + 1) * 0.5 * g - 0.5, 0.0), g - 1.0)
	fy = min(max((v + 1) * 0.5 * g - 0.5, 0.0), g - 1.0)
	i, j = int(math.floor(fx + 0.5)), int(math.floor(fy + 0.5))
	return Pick(j * g + i, j * g + i, 0.0)


def corners(imp: Imposter, origin, yaw: float, cam) -> np.ndarray:
	"""World corners (top-left, top-right, bottom-right, bottom-left) as gc_imp_corners gives them."""
	cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
	cx_, cy_, cz_ = imp.centre
	c = np.array([origin[0] + cx_ * cy - cy_ * sy, origin[1] + cx_ * sy + cy_ * cy, origin[2] + cz_])
	f = c - np.asarray(cam, np.float64)
	if imp.layout == "ring":
		f[2] = 0.0
	f /= max(np.linalg.norm(f), 1e-12)
	if imp.layout == "ring" or abs(f[2]) < 0.999:
		right = np.array([f[1], -f[0], 0.0])
	else:
		right = np.array([0.0, f[2], -f[1]])
	right /= max(np.linalg.norm(right), 1e-12)
	up = np.cross(right, f)
	hw, hh = imp.world_w / 2, imp.world_h / 2
	return np.array([c + right * sx * hw + up * sz * hh for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1))])


def frame_uv(imp: Imposter, i: int) -> tuple[float, float, float, float]:
	x, y, w, h = imp.frame_rect(i)
	ah, aw = imp.atlas.shape[:2]
	return x / aw, y / ah, (x + w) / aw, (y + h) / ah


# -- files --------------------------------------------------------------------------------------------------


def to_bytes(imp: Imposter) -> bytes:
	ah, aw = imp.atlas.shape[:2]
	flags = F_NORMALS if imp.normals is not None else 0
	n2 = imp.yaws if imp.layout == "ring" else imp.grid
	npitch = len(imp.pitches) if imp.layout == "ring" else 0
	out = MAGIC + struct.pack(">HBB8H", VERSION, LAYOUTS.index(imp.layout), flags, imp.cols, imp.rows, imp.frame_w,
		imp.frame_h, aw, ah, n2, npitch)
	out += struct.pack(">5f", imp.world_w, imp.world_h, *imp.centre)
	assert len(out) == HEADER
	out += struct.pack(f">{npitch}f", *imp.pitches) if npitch else b""
	out += struct.pack(">H2x", imp.gutter)
	return out


def from_bytes(data: bytes) -> dict:
	if data[:4] != MAGIC or len(data) < HEADER:
		raise ValueError("not a .gcimp")
	ver, lay, flags, cols, rows, fw, fh, aw, ah, n2, npitch = struct.unpack_from(">HBB8H", data, 4)
	if ver != VERSION or lay >= len(LAYOUTS):
		raise ValueError(".gcimp: unsupported version or layout")
	ww, wh, cx, cy, cz = struct.unpack_from(">5f", data, 24)
	pitches = list(struct.unpack_from(f">{npitch}f", data, HEADER)) if npitch else []
	(gutter,) = struct.unpack_from(">H", data, HEADER + 4 * npitch)
	return {"layout": LAYOUTS[lay], "normals": bool(flags & F_NORMALS), "cols": cols, "rows": rows, "frame": [fw, fh],
		"atlas": [aw, ah], "yaws" if lay == 0 else "grid": n2, "pitches": pitches, "world": [ww, wh],
		"centre": [cx, cy, cz], "gutter": gutter}


def describe(imp: Imposter) -> dict:
	ah, aw = imp.atlas.shape[:2]
	d = {"name": imp.name, "layout": imp.layout, "frames": imp.count, "frame": [imp.frame_w, imp.frame_h],
		"cols": imp.cols, "rows": imp.rows, "atlas": [aw, ah], "world": [round(imp.world_w, 3), round(imp.world_h, 3)],
		"centre": [round(c, 3) for c in imp.centre], "gutter": imp.gutter, "normals": imp.normals is not None}
	if imp.layout == "ring":
		d.update(yaws=imp.yaws, pitches=imp.pitches)
	else:
		d.update(grid=imp.grid)
	return d


def sprite(imp: Imposter) -> bytes:
	"""The first ring of frames as a GoldSrc upright sprite (the game picks the frame by angle)."""
	from .particles import sprite_bytes

	frames = imp.frames()[:imp.yaws] if imp.layout == "ring" else imp.frames()
	data, _fmt = sprite_bytes(frames, False, max(imp.frame_w, imp.frame_h))
	b = bytearray(data)
	struct.pack_into("<i", b, 8, 0)	# SPR_VP_PARALLEL_UPRIGHT
	return bytes(b)


def write_json(imp: Imposter, path: Path) -> None:
	path.write_text(json.dumps(describe(imp), indent=1), encoding="utf-8")


def preview(imp: Imposter, cells: int = 8, size: int = 96) -> np.ndarray:
	"""A strip of frames on a checker, for looking at."""
	frames = imp.frames()
	step = max(1, len(frames) // cells)
	pick_ = frames[::step][:cells]
	tiles = []
	for f in pick_:
		from PIL import Image

		h, w = f.shape[:2]
		k = size / max(h, w)
		im = Image.fromarray(f).resize((max(1, round(w * k)), max(1, round(h * k))), Image.Resampling.NEAREST)
		y, x = np.mgrid[0:size, 0:size]
		bg = np.where(((x // 8 + y // 8) % 2)[..., None] == 0, 70, 90).astype(np.uint8)
		bg = np.repeat(bg, 3, -1)
		base = Image.fromarray(np.concatenate((bg, np.full((size, size, 1), 255, np.uint8)), -1))
		base.alpha_composite(im, ((size - im.width) // 2, (size - im.height) // 2))
		tiles.append(np.asarray(base.convert("RGB")))
	return np.concatenate(tiles, 1)
