"""GX display lists packed as tight as the vertex formats allow.

A GX display list is a byte stream of draw commands: an opcode byte
(primitive | vertex format), a u16 vertex count, then each vertex's
attributes in the order GX fixes (position, normal, colour, texcoord). Each
attribute is either sent in the list itself (GX_DIRECT) or as an 8- or
16-bit index into an array that GX fetches from (GX_INDEX8 / GX_INDEX16),
and its components can be u8/s8/u16/s16/f32 with a fixed-point shift (frac).

The port's display lists today use one layout for everything: the static
studio path (r_gx_studiodl.c, GCsd) sends a 16-bit position index, a direct
RGB565 colour and direct s16 texcoords (frac 9), 8 bytes a vertex; props
(GCpr) send direct s16 xyz, an octahedral normal byte and s16 texcoords, 11
bytes. This module picks the layout per model instead:

* **Each attribute alone**: const, direct, index8 or index16, whichever costs the
  fewest bytes once the array (deduplicated after quantising, 32-byte
  aligned) is counted. An array of up to 255 entries takes 8-bit indices
  (0xFF is left out: some GX setups treat an all-ones index as "skip"). A
  colour or texcoord that is the same on every vertex is not sent at all.
* **The smallest component type and the most fractional bits** that keep
  the error inside a tolerance: positions in model units, normals in
  degrees, texcoords in texels of the bound skin, colours in 8-bit steps.
  The same bytes always get the largest frac that fits, so precision comes
  for free.
* **Recentred positions**: the box centre moves into the model matrix
  (GX_LoadPosMtxImm takes it at no cost), which halves the range and buys one
  more fractional bit, or lets small models drop to s8.
* **Per-command texcoord shift**: with repeat wrapping, moving a whole
  command's texcoords by whole texture repeats changes nothing on screen, so
  each strip is shifted to start near 0 and often fits u8 (the port's prop
  baker does the same).
* **8-bit index windows**: a mesh with more than 255 positions (or
  texcoords) is cut into runs of commands that each touch at most 255 of
  them, picked greedily for the fewest new entries; each run gets its own
  small array and 8-bit indices (the loader re-points GX_SetArray between
  runs). Shared vertices repeat across windows, so it is kept only when the
  total is smaller.
* **AO in the vertex colour** (`with_ao`): occlusion ray-cast at every
  vertex becomes a grey CLR0 that TEV multiplies in (GX_MODULATE). Quantised
  to 32 levels it is an 8-bit index into a tiny array: one byte a vertex,
  still less than the colour GCsd sends today and never reads.
* **Strips, fans and one list**: the stripifier (models._tri_commands) emits
  strips and fans; every lone triangle goes into a single GX_TRIANGLES
  command instead of a 3-vertex strip each, saving the 3-byte header.

`decode()` runs a display list the way GX would and returns the triangles,
so every packing is checked against the source.

GXDL file (big-endian, everything 32-byte aligned):

	"GXDL" u16 version (1, or 2 with windows) u8 vtxfmt u8 nattr  u16 nbatch
	       u16 flags (1: CLR0 is AO or light, draw with GX_MODULATE)
	f32 offset[3]     (add to the model matrix's translation)  u32 0  u32 0
	nattr × 16 B: u8 attr (9 POS, 10 NRM, 11 CLR0, 13 TEX0)
	              u8 mode (0 const, 1 direct, 2 index8, 3 index16; const = not in the
	              list, its one value in the array: a material colour (GX_SRC_REG)
	              or a texgen from a zero matrix whose translation is the coordinate)
	              u8 GX comp type  u8 frac  u8 GX comp count  u8 stride
	              u16 flags (0x8000: index into the engine's 256-entry octahedral normal table)
	              u32 array offset (0 = direct)  u32 array entries
	nbatch × 16 B: u16 material  u16 0  u32 dl offset  u32 dl bytes  u32 triangles
	version 2: nbatch × nattr × { u32 array offset, u32 entries } for attributes
	           flagged 0x4000 (windowed: index8 into this batch's own array)
	arrays, then the display lists (each padded with GX_NOP to 32 bytes)
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

GX_NOP, GX_QUADS, GX_TRIANGLES, GX_TRIANGLESTRIP, GX_TRIANGLEFAN = 0x00, 0x80, 0x90, 0x98, 0xA0
GX_VA_POS, GX_VA_NRM, GX_VA_CLR0, GX_VA_TEX0 = 9, 10, 11, 13
GX_NONE, GX_DIRECT, GX_INDEX8, GX_INDEX16 = 0, 1, 2, 3
GX_CONST = GX_NONE	# attribute not sent: one value for the whole model, set as GX state
MODE_NAMES = {GX_CONST: "const", GX_DIRECT: "direct", GX_INDEX8: "index8", GX_INDEX16: "index16"}
# GXCompType for POS/NRM/TEX
GX_U8, GX_S8, GX_U16, GX_S16, GX_F32 = 0, 1, 2, 3, 4
# GXCompType for colours
GX_RGB565, GX_RGB8, GX_RGBX8, GX_RGBA4, GX_RGBA6, GX_RGBA8 = 0, 1, 2, 3, 4, 5
NUM_TYPES = {GX_U8: ("u8", 1, 0, 255), GX_S8: ("s8", 1, -128, 127), GX_U16: ("u16", 2, 0, 65535),
	GX_S16: ("s16", 2, -32768, 32767), GX_F32: ("f32", 4, None, None)}
CLR_TYPES = {GX_RGB565: ("rgb565", 2), GX_RGB8: ("rgb8", 3), GX_RGBA4: ("rgba4", 2), GX_RGBA6: ("rgba6", 3),
	GX_RGBA8: ("rgba8", 4)}
ATTR_NAMES = {GX_VA_POS: "pos", GX_VA_NRM: "nrm", GX_VA_CLR0: "clr", GX_VA_TEX0: "tex"}
MAX_CMD = 0xFFFF
HEADER = struct.Struct(">4sHBBHH3fII")	# 32 bytes
FLAG_MODULATE = 1	# CLR0 holds AO or light: draw texture × colour (GX_MODULATE), not GX_REPLACE
ATTR = struct.Struct(">BBBBBBHII")
BATCH = struct.Struct(">HHIII")


def _a32(n: int) -> int:
	return -(-n // 32) * 32


# -- input --------------------------------------------------------------------------------------------

@dataclass
class DLModel:
	"""Corners (one row per triangle corner) and per-batch triangles.

	positions  C×3 float (model space)
	normals    C×3 float or None
	uvs        C×2 float in texture repeats (1.0 = one width) or None
	colours    C×4 uint8 or None
	batches    list of (material, T×3 corner indices), winding as GX should draw it
	tex_size   (w, h) texels of the bound texture, for the texcoord tolerance
	"""
	positions: "np.ndarray"
	batches: list[tuple[int, "np.ndarray"]]
	normals: "np.ndarray | None" = None
	uvs: "np.ndarray | None" = None
	colours: "np.ndarray | None" = None
	tex_size: tuple[int, int] = (256, 256)


@dataclass
class DLOptions:
	pos_tol: float = 0.125	# model units (the port's GCsd uses frac 0, up to 0.5)
	nrm_tol: float = 2.0	# degrees
	uv_tol: float = 1 / 16	# texels
	clr_tol: int = 4	# 8-bit steps per channel
	recentre: bool = True
	uv_shift: bool = True	# shift each command's texcoords by whole repeats (needs GX_REPEAT)
	allow_index: bool = True
	allow_f32: bool = True
	oct_normals: bool = True	# the port's 256-entry octahedral normal table, sent as an index
	windows: bool = True	# cut big meshes into windows of ≤255 entries so 16-bit indices become 8-bit


# -- one attribute's choice ---------------------------------------------------------------------------

@dataclass
class AttrFormat:
	attr: int
	mode: int
	comp: int	# GX comp type
	frac: int
	count: int	# components
	size: int	# bytes of one stored value
	array: "np.ndarray | None" = None	# quantised unique values when indexed
	index: "np.ndarray | None" = None	# per corner index into array
	values: "np.ndarray | None" = None	# per corner quantised values (direct)
	error: float = 0.0
	note: str = ""
	oct: bool = False

	def per_vertex(self) -> int:
		return {GX_CONST: 0, GX_DIRECT: self.size, GX_INDEX8: 1, GX_INDEX16: 2}[self.mode]

	def array_bytes(self) -> int:
		return 0 if self.mode == GX_DIRECT or self.oct else _a32(len(self.array) * self.size)

	def describe(self) -> str:
		if self.attr == GX_VA_CLR0:
			t = CLR_TYPES[self.comp][0]
		elif self.oct:
			t = "oct256"
		else:
			t = NUM_TYPES[self.comp][0] + (f".{self.frac}" if self.comp != GX_F32 else "")
		n = f"[{len(self.array)}]" if self.mode not in (GX_DIRECT, GX_CONST) and self.array is not None else ""
		return f"{ATTR_NAMES[self.attr]} {MODE_NAMES[self.mode]} {t}{n}"


def _num_options(vals: "np.ndarray", tol_abs: float, signed_ok: bool = True, allow_f32: bool = True):
	"""(comp, frac, quantised ints, max abs error) for each type that holds vals within tol_abs,
	each at the largest frac that fits its range."""
	out = []
	peak_hi = float(vals.max()) if vals.size else 0.0
	peak_lo = float(vals.min()) if vals.size else 0.0
	for comp in (GX_U8, GX_S8, GX_U16, GX_S16):
		_n, _sz, lo, hi = NUM_TYPES[comp]
		if lo == 0 and peak_lo < 0:
			continue
		if not signed_ok and lo < 0:
			continue
		best = None
		for frac in range(15, -1, -1):	# GX takes frac 0..31; past 15 gains nothing for 16-bit
			s = float(1 << frac)
			if peak_hi * s > hi + 0.5 or peak_lo * s < lo - 0.5:
				continue
			q = np.clip(np.round(vals * s), lo, hi)
			err = float(np.abs(q / s - vals).max()) if vals.size else 0.0
			if err <= tol_abs + 1e-12:
				best = (comp, frac, q.astype(np.int64), err)
			break	# the largest frac that fits the range is the most precise
		if best:
			out.append(best)
	if allow_f32:
		out.append((GX_F32, 0, vals.astype(np.float32), 0.0))
	return out


def _choose(attr: int, per_corner: "np.ndarray", options, opts: DLOptions, nverts: int, size_of,
		allow_index: bool = True) -> AttrFormat:
	"""Cheapest (mode, type) over the given type options; per_corner rows are emitted vertices."""
	best: AttrFormat | None = None
	for comp, frac, q, err, count in options:
		size = size_of(comp, count)
		modes = [GX_DIRECT]
		uniq = inv = None
		if allow_index and opts.allow_index:
			uniq, inv = np.unique(q.reshape(len(q), -1), axis=0, return_inverse=True)
			inv = inv.reshape(-1)
			if len(uniq) == 1 and attr in (GX_VA_CLR0, GX_VA_TEX0):
				modes.append(GX_CONST)
			if len(uniq) <= 255:
				modes.append(GX_INDEX8)
			if len(uniq) <= 65535:
				modes.append(GX_INDEX16)
		for mode in modes:
			f = AttrFormat(attr, mode, comp, frac, count, size, error=err)
			if mode == GX_DIRECT:
				f.values = q
			else:
				f.array, f.index = uniq, inv
			cost = f.per_vertex() * nverts + f.array_bytes()
			if best is None or cost < best.per_vertex() * nverts + best.array_bytes():
				best = f
	assert best is not None
	return best


# -- octahedral normal table (r_gx_world.c R_GXPropLoad / bake_props_goldsrc.oct_normal_table) ----------

def oct_table() -> "np.ndarray":
	q = np.arange(256)
	u = ((q & 15) + 0.5) * (2.0 / 16.0) - 1.0
	v = ((q >> 4) + 0.5) * (2.0 / 16.0) - 1.0
	x, y, z = u.copy(), v.copy(), 1.0 - np.abs(u) - np.abs(v)
	neg = z < 0
	x[neg] = (1.0 - np.abs(v[neg])) * np.where(u[neg] < 0, -1.0, 1.0)
	y[neg] = (1.0 - np.abs(u[neg])) * np.where(v[neg] < 0, -1.0, 1.0)
	t = np.stack([x, y, z], 1)
	return t / np.linalg.norm(t, axis=1, keepdims=True)


def _unit(n: "np.ndarray") -> "np.ndarray":
	return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)


def _angle(a: "np.ndarray", b: "np.ndarray") -> float:
	if not len(a):
		return 0.0
	c = np.clip((_unit(a) * _unit(b)).sum(-1), -1, 1)
	return float(np.degrees(np.arccos(c)).max())


# -- primitives ---------------------------------------------------------------------------------------

@dataclass
class Command:
	prim: int	# GX_TRIANGLES / STRIP / FAN
	corners: list[int]	# corner indices (into DLModel rows)


def build_commands(tris: "np.ndarray", key: "np.ndarray") -> list[Command]:
	"""Strips and fans over vertices that are identical (same key), plus one triangle list
	for whatever is left as lone triangles; or a single list when that is smaller."""
	from .models import _tri_commands

	if not len(tris):
		return []
	_u, vid = np.unique(key, axis=0, return_inverse=True)
	vid = vid.reshape(-1)
	rep: dict[int, int] = {}
	for c in range(len(vid)):
		rep.setdefault(int(vid[c]), c)
	vt = [tuple(int(vid[c]) for c in t) for t in tris]
	# the stripifier wants distinct vertices per triangle; degenerate ones go to the list
	good = [t for t in vt if len(set(t)) == 3]
	bad = [t for t in vt if len(set(t)) != 3]
	cmds: list[Command] = []
	lone: list[int] = []
	for fan, seq in _tri_commands(good):
		if len(seq) == 3:
			lone += [rep[v] for v in seq]
			continue
		cmds.append(Command(GX_TRIANGLEFAN if fan else GX_TRIANGLESTRIP, [rep[v] for v in seq]))
	for t in bad:
		lone += [rep[v] for v in t]
	if lone:
		cmds.append(Command(GX_TRIANGLES, lone))
	flat = [rep[v] for t in vt for v in t]
	strip_verts = sum(len(c.corners) for c in cmds)
	# per-vertex size is unknown here; compare at a typical 4 bytes, the header is 3
	if 3 * len(cmds) + 4 * strip_verts >= 3 + 4 * len(flat):
		cmds = [Command(GX_TRIANGLES, flat)]
	return _split(cmds)


def _split(cmds: list[Command]) -> list[Command]:
	out = []
	for c in cmds:
		v = c.corners
		if len(v) <= MAX_CMD:
			out.append(c)
		elif c.prim == GX_TRIANGLES:
			step = MAX_CMD - MAX_CMD % 3
			out += [Command(c.prim, v[k:k + step]) for k in range(0, len(v), step)]
		elif c.prim == GX_TRIANGLEFAN:
			k = 1
			while k + 1 < len(v):
				out.append(Command(c.prim, [v[0]] + v[k:k + MAX_CMD - 1]))
				k += MAX_CMD - 2
		else:
			step = MAX_CMD - (MAX_CMD % 2)	# even cut keeps the winding
			k = 0
			while k + 2 < len(v):
				out.append(Command(c.prim, v[k:k + step]))
				k += step - 2
	return out


def triangles(cmds: list[Command]) -> list[tuple[int, int, int]]:
	out = []
	for c in cmds:
		v = c.corners
		if c.prim == GX_TRIANGLES:
			out += [tuple(v[k:k + 3]) for k in range(0, len(v) - 2, 3)]
		elif c.prim == GX_TRIANGLEFAN:
			out += [(v[0], v[k + 1], v[k + 2]) for k in range(len(v) - 2)]
		else:
			out += [(v[k], v[k + 1], v[k + 2]) if k % 2 == 0 else (v[k + 1], v[k], v[k + 2]) for k in range(len(v) - 2)]
	return out


# -- packing ------------------------------------------------------------------------------------------

@dataclass
class Packed:
	attrs: list[AttrFormat]
	offset: tuple[float, float, float]
	batches: list[tuple[int, bytes, int]]	# (material, display list, triangles)
	commands: list[list[Command]]
	blob: bytes = b""
	notes: list[str] = field(default_factory=list)
	source: list[int] = field(default_factory=list)	# DLModel batch of each output batch
	windows: list[dict[int, "np.ndarray"]] = field(default_factory=list)	# per output batch: attr slot → its rows
	modulate: bool = False

	@property
	def dl_bytes(self) -> int:
		return sum(len(d) for _m, d, _t in self.batches)

	@property
	def windowed(self) -> set[int]:
		return {i for w in self.windows for i in w}

	@property
	def array_bytes(self) -> int:
		shared = sum(a.array_bytes() for i, a in enumerate(self.attrs) if i not in self.windowed)
		return shared + sum(_a32(len(rows) * self.attrs[i].size) for w in self.windows for i, rows in w.items())

	@property
	def total(self) -> int:
		return self.dl_bytes + self.array_bytes

	@property
	def vertex_bytes(self) -> int:
		return sum(a.per_vertex() for a in self.attrs)

	def describe(self) -> str:
		parts = []
		for i, a in enumerate(self.attrs):
			d = a.describe()
			if i in self.windowed:
				d = d.replace("index16", "index8").split("[")[0] + f" in {len(self.windows)} windows"
			parts.append(d)
		return ", ".join(parts)


def _num_size(comp: int, count: int) -> int:
	return NUM_TYPES[comp][1] * count


def pack(model: DLModel, opts: DLOptions | None = None, vtxfmt: int = 0, modulate: bool = False) -> Packed:
	opts = opts or DLOptions()
	P = np.asarray(model.positions, np.float64)
	C = len(P)
	notes: list[str] = []
	offset = np.zeros(3)
	if opts.recentre and C:
		offset = (P.min(0) + P.max(0)) / 2
		offset = np.round(offset * 64) / 64	# exact in f32 and in the matrix
		P = P - offset

	# commands first: identical corners are one vertex for the stripifier
	keys = [np.round(np.asarray(model.positions, np.float64) * 4096)]
	if model.normals is not None:
		keys.append(np.round(np.asarray(model.normals, np.float64) * 4096))
	if model.uvs is not None:
		keys.append(np.round(np.asarray(model.uvs, np.float64) * 65536))
	if model.colours is not None:
		keys.append(np.asarray(model.colours, np.float64))
	key = np.concatenate(keys, 1).astype(np.int64)
	cmd_sets = [build_commands(np.asarray(t, np.int64).reshape(-1, 3), key) for _m, t in model.batches]
	emitted = [c for cmds in cmd_sets for cmd in cmds for c in cmd.corners]
	nverts = len(emitted)
	em = np.asarray(emitted, np.int64)

	attrs: list[AttrFormat] = []
	# positions
	popt = [(c, f, q.reshape(-1, 3), e, 3) for c, f, q, e in _num_options(P[em].reshape(-1), opts.pos_tol,
		allow_f32=opts.allow_f32)]
	if not popt:
		raise ValueError("no position format meets the tolerance")
	attrs.append(_choose(GX_VA_POS, None, popt, opts, nverts, _num_size))
	# normals
	if model.normals is not None:
		N = _unit(np.asarray(model.normals, np.float64))[em]
		nopt = []
		for comp, frac in ((GX_S8, 6), (GX_S16, 14)):
			q = np.clip(np.round(N * (1 << frac)), *NUM_TYPES[comp][2:]).astype(np.int64)
			err = _angle(N, q / (1 << frac))
			if err <= opts.nrm_tol:
				nopt.append((comp, frac, q, err, 3))
		if opts.allow_f32:
			nopt.append((GX_F32, 0, N.astype(np.float32), 0.0, 3))
		f = _choose(GX_VA_NRM, None, nopt, opts, nverts, _num_size)
		if opts.oct_normals:
			t = oct_table()
			idx = np.argmax(_unit(N) @ t.T, axis=1)
			err = _angle(N, t[idx])
			if err <= opts.nrm_tol and nverts * 1 < f.per_vertex() * nverts + f.array_bytes():
				f = AttrFormat(GX_VA_NRM, GX_INDEX8, GX_S8, 6, 3, 3, array=np.round(t * 64).astype(np.int64),
					index=idx, error=err, oct=True, note="engine's octahedral table")
		attrs.append(f)
	# colours
	if model.colours is not None:
		Cl = np.asarray(model.colours, np.int64)[em]
		opaque = bool((Cl[:, 3] == 255).all())
		copt = []
		for comp, bits in ((GX_RGB565, (5, 6, 5, 0)), (GX_RGBA4, (4, 4, 4, 4)), (GX_RGB8, (8, 8, 8, 0)),
				(GX_RGBA6, (6, 6, 6, 6)), (GX_RGBA8, (8, 8, 8, 8))):
			if bits[3] == 0 and not opaque:
				continue
			q = np.stack([_quant8(Cl[:, i], b or 8) for i, b in enumerate(bits)], 1)
			if bits[3] == 0:
				q[:, 3] = 255
			err = float(np.abs(q - Cl).max())
			if err <= opts.clr_tol:
				copt.append((comp, 0, q, err, 4 if bits[3] else 3))
		attrs.append(_choose(GX_VA_CLR0, None, copt, opts, nverts, lambda c, n: CLR_TYPES[c][1]))
	# texcoords
	if model.uvs is not None:
		U = np.asarray(model.uvs, np.float64)
		tw, th = model.tex_size
		tol = opts.uv_tol / max(tw, th)
		tdirect = U[em]
		if opts.uv_shift:
			shift = np.zeros((len(em), 2))
			k = 0
			for cmds in cmd_sets:
				for cmd in cmds:
					n = len(cmd.corners)
					shift[k:k + n] = np.floor(U[cmd.corners].min(0))
					k += n
			shifted = tdirect - shift
		else:
			shifted = tdirect
		topt_direct = [(c, f, q.reshape(-1, 2), e, 2) for c, f, q, e in _num_options(shifted.reshape(-1), tol,
			allow_f32=opts.allow_f32)]
		fd = _choose(GX_VA_TEX0, None, topt_direct, opts, nverts, _num_size, allow_index=False)
		topt_idx = [(c, f, q.reshape(-1, 2), e, 2) for c, f, q, e in _num_options(tdirect.reshape(-1), tol,
			allow_f32=opts.allow_f32)]
		fi = _choose(GX_VA_TEX0, None, topt_idx, opts, nverts, _num_size)
		cost = lambda f: f.per_vertex() * nverts + f.array_bytes()
		ft = fd if cost(fd) <= cost(fi) else fi
		if ft is fd and opts.uv_shift:
			ft.note = "shifted per command by whole repeats (GX_REPEAT)"
		attrs.append(ft)

	order = {GX_VA_POS: 0, GX_VA_NRM: 1, GX_VA_CLR0: 2, GX_VA_TEX0: 3}
	attrs.sort(key=lambda a: order[a.attr])
	plain = _encode(model, attrs, cmd_sets, em, vtxfmt)
	best = plain
	if opts.windows and any(a.mode == GX_INDEX16 for a in attrs):
		tries = [w for w in (_windowed(model, attrs, cmd_sets, em, vtxfmt, g) for g in (False, True)) if w is not None]
		win = min(tries, key=lambda w: w.total) if tries else None
		if win is not None and win.total < plain.total:
			best = win
			notes.append(f"{len(win.windows)} index8 windows instead of 16-bit indices")
	best.offset = tuple(float(x) for x in offset)
	best.modulate = model.colours is not None and modulate
	best.notes = notes
	best.blob = _write(best, vtxfmt)
	return best


def _emit(cmds: list[Command], attrs: list[AttrFormat], ks: list[int], vtxfmt: int, local=None) -> bytes:
	"""One display list. ks: per emitted vertex, its row in the attributes' per-vertex data.
	local: attr slot → {global index: window index} for windowed attributes (sent as index8)."""
	dl = bytearray()
	it = iter(ks)
	for cmd in cmds:
		dl += struct.pack(">BH", cmd.prim | (vtxfmt & 7), len(cmd.corners))
		for _c in cmd.corners:
			k = next(it)
			for i, a in enumerate(attrs):
				if a.mode == GX_CONST:
					continue
				if local is not None and i in local:
					dl += struct.pack(">B", local[i][int(a.index[k])])
				else:
					dl += _vertex_bytes(a, k)
	dl += bytes(-len(dl) % 32)	# GX_NOP padding
	return bytes(dl)


def _encode(model, attrs, cmd_sets, em, vtxfmt) -> Packed:
	batches = []
	k = 0
	for (mat, tris), cmds in zip(model.batches, cmd_sets):
		n = sum(len(c.corners) for c in cmds)
		batches.append((mat, _emit(cmds, attrs, list(range(k, k + n)), vtxfmt), len(np.asarray(tris).reshape(-1, 3))))
		k += n
	return Packed(attrs, (0.0, 0.0, 0.0), batches, cmd_sets, source=list(range(len(cmd_sets))))


WINDOW = 255	# entries an 8-bit index can reach (0xFF left out)


def _windowed(model, attrs, cmd_sets, em, vtxfmt, greedy: bool = True) -> "Packed | None":
	"""Cut each batch into runs of commands whose 16-bit-indexed attributes each touch at most
	255 distinct entries; every run gets its own small arrays and 8-bit indices. Shared vertices
	are repeated in each window that uses them, so this only wins on meshes that are local."""
	slots = [i for i, a in enumerate(attrs) if a.mode == GX_INDEX16]
	batches, commands, source, windows = [], [], [], []
	k = 0
	for b, ((mat, _tris), cmds) in enumerate(zip(model.batches, cmd_sets)):
		# per command: its emitted rows; long commands are cut so any command fits one window
		pieces: list[tuple[Command, list[int]]] = []
		for cmd in cmds:
			ks = list(range(k, k + len(cmd.corners)))
			k += len(cmd.corners)
			pieces += _cut(cmd, ks, 240)
		cur: list[tuple[Command, list[int]]] = []
		used = {i: set() for i in slots}

		def flush():
			if not cur:
				return
			local, rows = {}, {}
			for i in slots:
				g = sorted(used[i])
				local[i] = {x: j for j, x in enumerate(g)}
				rows[i] = attrs[i].array[np.asarray(g, np.int64)]
			cs = [c for c, _ks in cur]
			ks = [x for _c, x in cur for x in x]
			ntri = len(triangles(cs))
			batches.append((mat, _emit(cs, attrs, ks, vtxfmt, local), ntri))
			commands.append(cs)
			source.append(b)
			windows.append(rows)

		# greedy: keep adding whichever command brings the fewest new entries into the window
		sets = [{i: {int(attrs[i].index[x]) for x in ks} for i in slots} for _c, ks in pieces]
		left = list(range(len(pieces)))
		while left:
			best_j, best_new = None, None
			for j in (left if greedy else left[:1]):
				new = sum(len(sets[j][i] - used[i]) for i in slots)
				fits = all(len(used[i]) + len(sets[j][i] - used[i]) <= WINDOW for i in slots)
				if fits and (best_new is None or new < best_new):
					best_j, best_new = j, new
					if new == 0:
						break
			if best_j is None:	# nothing fits: close the window
				if not cur:
					return None
				flush()
				cur, used = [], {i: set() for i in slots}
				continue
			left.remove(best_j)
			cur.append(pieces[best_j])
			used = {i: used[i] | sets[best_j][i] for i in slots}
		flush()
	return Packed(attrs, (0.0, 0.0, 0.0), batches, commands, source=source, windows=windows)


def _cut(cmd: Command, ks: list[int], most: int) -> list[tuple[Command, list[int]]]:
	"""A command as pieces of at most `most` vertices, drawing the same triangles."""
	v = cmd.corners
	if len(v) <= most:
		return [(cmd, ks)]
	out = []
	if cmd.prim == GX_TRIANGLES:
		step = most - most % 3
		for s0 in range(0, len(v), step):
			out.append((Command(cmd.prim, v[s0:s0 + step]), ks[s0:s0 + step]))
	elif cmd.prim == GX_TRIANGLEFAN:
		s0 = 1
		while s0 + 1 < len(v):
			out.append((Command(cmd.prim, [v[0]] + v[s0:s0 + most - 1]), [ks[0]] + ks[s0:s0 + most - 1]))
			s0 += most - 2
	else:
		step = most - most % 2	# an even cut keeps the winding
		s0 = 0
		while s0 + 2 < len(v):
			out.append((Command(cmd.prim, v[s0:s0 + step]), ks[s0:s0 + step]))
			s0 += step - 2
	return out


def _quant8(v: "np.ndarray", bits: int) -> "np.ndarray":
	if bits >= 8:
		return v
	q = (v * ((1 << bits) - 1) + 127) // 255
	return (q << (8 - bits)) | (q >> (2 * bits - 8)) if bits >= 4 else q * 255 // ((1 << bits) - 1)


_FMT = {GX_U8: ">B", GX_S8: ">b", GX_U16: ">H", GX_S16: ">h", GX_F32: ">f"}


def _value_bytes(a: AttrFormat, row) -> bytes:
	if a.attr == GX_VA_CLR0:
		r, g, b, al = (int(x) for x in row)
		if a.comp == GX_RGB565:
			return struct.pack(">H", (r >> 3) << 11 | (g >> 2) << 5 | b >> 3)
		if a.comp == GX_RGB8:
			return bytes((r, g, b))
		if a.comp == GX_RGBA4:
			return struct.pack(">H", (r >> 4) << 12 | (g >> 4) << 8 | (b >> 4) << 4 | al >> 4)
		if a.comp == GX_RGBA6:
			v = (r >> 2) << 18 | (g >> 2) << 12 | (b >> 2) << 6 | al >> 2
			return v.to_bytes(3, "big")
		return bytes((r, g, b, al))
	f = _FMT[a.comp]
	return b"".join(struct.pack(f, float(x) if a.comp == GX_F32 else int(x)) for x in row)


def _vertex_bytes(a: AttrFormat, k: int) -> bytes:
	if a.mode == GX_DIRECT:
		return _value_bytes(a, a.values[k])
	i = int(a.index[k])
	return struct.pack(">B" if a.mode == GX_INDEX8 else ">H", i)


def _write(p: Packed, vtxfmt: int) -> bytes:
	win = sorted(p.windowed)
	ver = 2 if win else 1
	head = HEADER.size + ATTR.size * len(p.attrs) + BATCH.size * len(p.batches)
	if ver == 2:
		head += 8 * len(p.attrs) * len(p.batches)	# per batch, per attribute: u32 array offset, u32 entries
	pos = _a32(head)
	arrays, arr_ofs = [], []

	def put(data: bytes) -> int:
		nonlocal pos
		at = pos
		arrays.append(data + bytes(-len(data) % 32))
		pos += _a32(len(data))
		return at

	for i, a in enumerate(p.attrs):
		if a.mode == GX_DIRECT or a.oct or i in p.windowed:
			arr_ofs.append(0)
			continue
		arr_ofs.append(put(b"".join(_value_bytes(a, row) for row in a.array)))
	wtab = []
	for w in p.windows:
		row = []
		for i, a in enumerate(p.attrs):
			if i in w:
				row.append((put(b"".join(_value_bytes(a, r) for r in w[i])), len(w[i])))
			else:
				row.append((0, 0))
		wtab.append(row)
	dl_ofs = []
	for _m, dl, _t in p.batches:
		dl_ofs.append(pos)
		pos += len(dl)
	flags = FLAG_MODULATE if p.modulate else 0
	out = bytearray(HEADER.pack(b"GXDL", ver, vtxfmt, len(p.attrs), len(p.batches), flags, *p.offset, 0, 0))
	for i, (a, ao) in enumerate(zip(p.attrs, arr_ofs)):
		mode = GX_INDEX8 if i in p.windowed else a.mode
		n = 0 if a.mode == GX_DIRECT else 256 if a.oct else 0 if i in p.windowed else len(a.array)
		cnt = {GX_VA_POS: 1, GX_VA_NRM: 0, GX_VA_TEX0: 1}.get(a.attr, 1 if a.count == 4 else 0)	# GX_POS_XYZ, GX_NRM_XYZ, GX_TEX_ST, GX_CLR_RGB(A)
		flags = (0x8000 if a.oct else 0) | (0x4000 if i in p.windowed else 0)
		out += ATTR.pack(a.attr, mode, a.comp, a.frac, cnt, a.size, flags, ao, n)
	for (m, dl, t), do in zip(p.batches, dl_ofs):
		out += BATCH.pack(m, 0, do, len(dl), t)
	if ver == 2:
		for row in wtab:
			for ofs, n in row:
				out += struct.pack(">II", ofs, n)
	out += bytes(-len(out) % 32)
	return bytes(out) + b"".join(arrays) + b"".join(dl for _m, dl, _t in p.batches)


# -- reading back ----------------------------------------------------------------------------------------

def decode(blob: bytes) -> tuple[tuple[float, float, float], list[tuple[int, list[dict]]]]:
	"""Run every display list in a GXDL blob as GX would: (offset, [(material, triangles)]),
	each triangle three dicts of dequantised attributes (positions still without the offset)."""
	magic, ver, _fmt, nattr, nbatch, _z, ox, oy, oz, _z2, _z3 = HEADER.unpack_from(blob, 0)
	if magic != b"GXDL" or ver not in (1, 2):
		raise ValueError("not a GXDL blob")
	attrs = []
	off = HEADER.size
	for _ in range(nattr):
		attrs.append(ATTR.unpack_from(blob, off))
		off += ATTR.size
	batches = []
	for _ in range(nbatch):
		batches.append(BATCH.unpack_from(blob, off))
		off += BATCH.size
	wins = []
	if ver == 2:
		for _ in range(nbatch):
			wins.append([struct.unpack_from(">II", blob, off + 8 * j) for j in range(nattr)])
			off += 8 * nattr
	octt = oct_table()

	def read_val(attr, comp, frac, cnt, size, at):
		if attr == GX_VA_CLR0:
			raw = blob[at:at + size]
			if comp == GX_RGB565:
				v = int.from_bytes(raw, "big")
				return np.array([_x(v >> 11 & 31, 5), _x(v >> 5 & 63, 6), _x(v & 31, 5), 255])
			if comp == GX_RGB8:
				return np.array([raw[0], raw[1], raw[2], 255])
			if comp == GX_RGBA4:
				v = int.from_bytes(raw, "big")
				return np.array([_x(v >> s & 15, 4) for s in (12, 8, 4, 0)])
			if comp == GX_RGBA6:
				v = int.from_bytes(raw, "big")
				return np.array([_x(v >> s & 63, 6) for s in (18, 12, 6, 0)])
			return np.array(list(raw[:4]))
		n = 2 if attr == GX_VA_TEX0 else 3
		f = _FMT[comp]
		w = struct.calcsize(f)
		vals = [struct.unpack_from(f, blob, at + i * w)[0] for i in range(n)]
		return np.array(vals, np.float64) / (1 if comp == GX_F32 else (1 << frac))

	out = []
	for bi, (mat, _z, dofs, dlen, _t) in enumerate(batches):
		p = dofs
		end = dofs + dlen
		tris = []
		while p < end:
			op = blob[p]
			if op == GX_NOP:
				p += 1
				continue
			prim = op & 0xF8
			(n,) = struct.unpack_from(">H", blob, p + 1)
			p += 3
			verts = []
			for _ in range(n):
				v = {}
				for j, (attr, mode, comp, frac, cnt, size, flags, aofs, _num) in enumerate(attrs):
					name = ATTR_NAMES[attr]
					if flags & 0x4000:	# windowed: this batch's own array
						aofs = wins[bi][j][0]
					if mode == GX_CONST:
						v[name] = read_val(attr, comp, frac, cnt, size, aofs)
					elif mode == GX_DIRECT:
						v[name] = read_val(attr, comp, frac, cnt, size, p)
						p += size
					else:
						i = blob[p] if mode == GX_INDEX8 else struct.unpack_from(">H", blob, p)[0]
						p += 1 if mode == GX_INDEX8 else 2
						v[name] = octt[i] if flags & 0x8000 else read_val(attr, comp, frac, cnt, size, aofs + i * size)
				verts.append(v)
			idx = triangles([Command(prim, list(range(n)))])
			tris += [[verts[a], verts[b], verts[c]] for a, b, c in idx]
		out.append((mat, tris))
	return (ox, oy, oz), out


def _x(v: int, bits: int) -> int:
	return (v << (8 - bits)) | (v >> (2 * bits - 8))


# -- baselines and studio models ------------------------------------------------------------------------

def gcsd_bytes(model: DLModel) -> int:
	"""What the port's GCsd layout (16-bit position index into s16 xyz, direct RGB565, direct s16
	texcoords) takes for the same triangles, on the same strips: the like-for-like baseline."""
	total = 0
	key = np.round(np.asarray(model.positions, np.float64)).astype(np.int64)	# frac 0
	npos = len(np.unique(key, axis=0))
	for _m, tris in model.batches:
		cmds = build_commands(np.asarray(tris, np.int64).reshape(-1, 3), _plain_key(model))
		total += _a32(sum(3 + 8 * len(c.corners) for c in cmds))
	return total + _a32(npos * 6)


def _plain_key(model: DLModel) -> "np.ndarray":
	keys = [np.round(np.asarray(model.positions, np.float64) * 4096)]
	for a, s in ((model.normals, 4096), (model.uvs, 65536)):
		if a is not None:
			keys.append(np.round(np.asarray(a, np.float64) * s))
	if model.colours is not None:
		keys.append(np.asarray(model.colours, np.float64))
	return np.concatenate(keys, 1).astype(np.int64)


def studio_dl_model(raw: bytes, with_colour: bool = False, with_normals: bool = False,
		skins_from: bytes | None = None) -> DLModel:
	"""Body 0 / model 0 of a studio MDL in its rest pose (sequence 0, frame 0), as the port's
	static studio bake sees it: one batch per mesh, texcoords from the skin's size."""
	from .models import studio_meshes, studio_posed_vertices

	meshes = studio_meshes(raw)
	if not meshes:
		raise ValueError("studio model has no meshes")
	from .models import studio_pose

	try:
		posed = studio_posed_vertices(raw)
		# studio normals are in their bone's space too
		nb = meshes[0]["normbone"]
		norms = meshes[0]["norms"].astype(np.float64)
		rot = np.array(studio_pose(raw, 0, 0))[nb, :3, :3] if len(nb) else np.zeros((0, 3, 3))
		norms = np.einsum("nij,nj->ni", rot, norms) if len(nb) == len(norms) else norms
	except (ValueError, struct.error, IndexError):
		posed = meshes[0]["verts"]
		norms = meshes[0]["norms"]
	traw = skins_from if skins_from is not None else raw
	ntex, tex_off = struct.unpack_from("<ii", traw, 180)
	sizes = []
	for i in range(max(0, ntex)):
		w, h = struct.unpack_from("<ii", traw, tex_off + i * 80 + 68)
		sizes.append((max(1, w), max(1, h)))
	pos, nrm, uv, batches = [], [], [], []
	big = (1, 1)
	for m in meshes:
		tw, th = sizes[m["skin"]] if m["skin"] < len(sizes) else (64, 64)
		big = (max(big[0], tw), max(big[1], th))
		rows = []
		for tri in m["tris"]:
			for vi, ni, s, t in tri:
				rows.append(len(pos))
				pos.append(posed[vi])
				nrm.append(norms[ni] if ni < len(norms) else (0, 0, 1))
				uv.append((s / tw, t / th))
		batches.append((m["skin"], np.asarray(rows, np.int64).reshape(-1, 3)))
	n = len(pos)
	return DLModel(np.asarray(pos, np.float64).reshape(n, 3), batches,
		normals=np.asarray(nrm, np.float64).reshape(n, 3) if with_normals else None,
		uvs=np.asarray(uv, np.float64).reshape(n, 2),
		colours=np.full((n, 4), 255, np.int64) if with_colour else None, tex_size=big)


def vertex_ao(model: DLModel, rays: int = 48, radius: float | None = None, strength: float = 1.0,
		levels: int = 32, seed: int = 3, normals: "np.ndarray | None" = None, reach: float = 0.2) -> "np.ndarray":
	"""Ambient occlusion at every corner (C, 0..1, 1 = open), by casting `rays` cosine-weighted rays
	from each distinct vertex against the model itself. Quantised to `levels` steps so the colours
	collapse into a small index8 array. radius defaults to `reach` (a fifth) of the model's box
	diagonal; nearer hits darken more. Whole scenes (terrain inside hills or a sky dome) want a
	smaller reach, about 0.03, or everything comes out enclosed."""
	from . import raytrace

	P = np.asarray(model.positions, np.float64)
	tris_c = np.concatenate([np.asarray(t, np.int64).reshape(-1, 3) for _m, t in model.batches]) \
		if model.batches else np.zeros((0, 3), np.int64)
	if not len(P) or not len(tris_c):
		return np.ones(len(P))
	tri_xyz = P[tris_c]
	# batches are wound as GX draws them, front faces clockwise, so the outward face normal is
	# (c - a) × (b - a)
	fn = np.cross(tri_xyz[:, 2] - tri_xyz[:, 0], tri_xyz[:, 1] - tri_xyz[:, 0])
	# a corner's normal: its position's area-weighted face normal, or the given shading normal
	# (turned round if it was authored for the other winding)
	key = np.round(P * 4096).astype(np.int64)
	_u, pid = np.unique(key, axis=0, return_inverse=True)
	pid = pid.reshape(-1)
	acc = np.zeros((pid.max() + 1, 3))
	for j in range(3):
		np.add.at(acc, pid[tris_c[:, j]], fn)
	N = _unit(acc[pid])
	given = normals if normals is not None else model.normals
	if given is not None:
		G = _unit(np.asarray(given, np.float64))
		N = -G if float(np.einsum("ij,ij->i", G, N).sum()) < 0 else G
	diag = float(np.linalg.norm(P.max(0) - P.min(0))) or 1.0
	radius = radius or diag * reach
	key = np.concatenate([np.round(P * 4096), np.round(N * 4096)], 1).astype(np.int64)
	uk, inv = np.unique(key, axis=0, return_inverse=True)
	inv = inv.reshape(-1)
	first = np.zeros(len(uk), np.int64)
	first[inv[::-1]] = np.arange(len(inv))[::-1]
	pts, nrm = P[first], N[first]
	mesh = raytrace.Mesh(tri_xyz)
	local = raytrace.cosine_hemisphere(rays, seed)
	occ = np.zeros(len(pts))
	for a in range(0, len(pts), 2048):
		b = min(len(pts), a + 2048)
		dirs = raytrace.hemisphere_rays(nrm[a:b], local, seed + a).reshape(-1, 3)
		o = np.repeat(pts[a:b] + nrm[a:b] * diag * 1e-4, rays, 0)
		hits = mesh.trace(o, dirs, radius)
		w = np.where(hits.hit, 1 - hits.t / radius, 0.0)
		occ[a:b] = w.reshape(-1, rays).mean(1)
	ao = np.clip(1 - strength * occ * 2, 0, 1)
	ao = np.round(ao * (levels - 1)) / (levels - 1)
	return ao[inv]


def with_ao(model: DLModel, **kw) -> DLModel:
	"""The model with its AO as a grey vertex colour (CLR0). Draw it with GX_MODULATE (texture ×
	colour) instead of GX_REPLACE; GXDL flags such packs (GXDL_FLAG_MODULATE)."""
	ao = vertex_ao(model, **kw)	# normals=… : the model's own, when it has them but does not send them
	g = np.clip(np.round(ao * 255), 0, 255).astype(np.int64)
	col = np.stack([g, g, g, np.full_like(g, 255)], 1)
	return DLModel(model.positions, model.batches, model.normals, model.uvs, col, model.tex_size)


def max_errors(model: DLModel, packed: Packed) -> dict[str, float]:
	"""Worst error per attribute after a full encode → decode round trip, matched triangle by triangle."""
	off, decoded = decode(packed.blob)
	err = {"pos": 0.0, "nrm": 0.0, "tex": 0.0, "clr": 0.0, "triangles": 0}
	src_of = packed.source or list(range(len(decoded)))
	for b, (_m, tris_src) in enumerate(model.batches):
		parts = [j for j, s in enumerate(src_of) if s == b]
		order = [t for j in parts for t in triangles(packed.commands[j])]
		tris_dec = [t for j in parts for t in decoded[j][1]]
		if len(order) != len(tris_src):
			raise AssertionError(f"{len(order)} triangles decoded, {len(tris_src)} given")
		src = {}
		for t in np.asarray(tris_src).reshape(-1, 3):
			src.setdefault(_canon(model, t), 0)
			src[_canon(model, t)] += 1
		for corners, dec in zip(order, tris_dec):
			k = _canon(model, corners)
			if src.get(k, 0) <= 0:
				raise AssertionError("decoded a triangle (or winding) that is not in the source")
			src[k] -= 1
			for c, v in zip(corners, dec):
				p = np.asarray(v["pos"]) + off
				err["pos"] = max(err["pos"], float(np.abs(p - model.positions[c]).max()))
				if "nrm" in v and model.normals is not None:
					err["nrm"] = max(err["nrm"], _angle(np.asarray([model.normals[c]]), np.asarray([v["nrm"]])))
				if "tex" in v and model.uvs is not None:
					d = np.asarray(v["tex"]) - model.uvs[c]
					d -= np.round(d)	# whole repeats are free under GX_REPEAT
					err["tex"] = max(err["tex"], float(np.abs(d * model.tex_size).max()))
				if "clr" in v and model.colours is not None:
					err["clr"] = max(err["clr"], float(np.abs(np.asarray(v["clr"]) - model.colours[c]).max()))
			err["triangles"] += 1
	return err


def _canon(model: DLModel, corners) -> tuple:
	"""A triangle as rounded positions, rotated to start at the smallest: same winding compares equal."""
	ps = [tuple(np.round(np.asarray(model.positions[c], np.float64) * 1024).astype(int)) for c in corners]
	i = min(range(3), key=lambda k: ps[k])
	return tuple(ps[i:] + ps[:i])
