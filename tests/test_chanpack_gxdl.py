"""Channel packing (chanpack) and packed GX display lists (gxdl)."""

import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from gxbake import cli
from gxbake.core import chanpack, gxdl, tpl
from gxbake.core.pbr import blur
from tests.test_slim import animated_model


# --- channel packing ------------------------------------------------------------------

def smooth(h, w, seed, sigma=4.0):
	rng = np.random.default_rng(seed)
	return np.clip(blur(rng.random((h, w)).astype(np.float32), sigma) * 2.5 - 0.75, 0, 1)


def colour(h=64, w=64):
	y, x = np.mgrid[0:h, 0:w] / h
	return np.dstack([128 + 80 * np.sin(x * 6), 100 + 60 * np.cos(y * 5), np.full((h, w), 60.0)]).clip(0, 255).astype(np.uint8)


def test_flat_channel_is_a_konstant():
	res = chanpack.pack([chanpack.Channel("metal", np.zeros((32, 32))), chanpack.Channel("ao", smooth(32, 32, 1))])
	metal = next(p for p in res.best.placements if p.channel == "metal")
	assert metal.component == "K" and metal.texture == -1 and (metal.lo, metal.hi) == (0, 0)
	assert all("metal" not in t.channels for t in res.best.textures)


def test_range_remap_buys_precision():
	ao = 0.6 + 0.4 * smooth(64, 64, 2)	# AO that never goes below 0.6
	with_remap = chanpack.Packer([chanpack.Channel("ao", ao, 0)])._encode_group(("ao",), "I4", ("I",))
	plain = chanpack.Packer([chanpack.Channel("ao", ao, 0, remap=False)])._encode_group(("ao",), "I4", ("I",))
	assert with_remap[1][0].db > plain[1][0].db + 5	# same 4 bits, spread over 0.6..1 instead of 0..1
	assert (with_remap[1][0].lo, with_remap[1][0].hi) != (0, 255)


def test_one_bit_cutout_rides_in_cmpr_alpha_for_free():
	mask = (smooth(64, 64, 3) > 0.5).astype(np.float32)
	res = chanpack.pack([chanpack.Channel("alpha", mask, cutout=True)], colour(), base_db=30)
	assert len(res.best.textures) == 1
	t = res.best.textures[0]
	assert t.fmt == "CMPR" and t.channels == ["colour", "alpha"]
	assert res.best.bytes == 64 * 64 // 2
	# a 1-bit mask that is not the cut-out keeps its own texture: CMPR would black out the colour under it
	res = chanpack.pack([chanpack.Channel("spec", mask)], colour(), base_db=30)
	assert all(not (t.fmt == "CMPR" and "spec" in t.channels and "colour" in t.channels) for t in res.best.textures)


def test_best_never_worse_than_separate_and_every_floor_holds():
	chans = [chanpack.Channel("ao", 0.5 + 0.5 * smooth(64, 64, 4), 38), chanpack.Channel("gloss", smooth(64, 64, 5, 8), 38),
		chanpack.Channel("height", smooth(64, 64, 6, 2), 34)]
	res = chanpack.pack(chans, colour(), base_db=30)
	assert res.best.bytes <= res.separate.bytes
	assert res.best.bytes < res.alpha_trick.bytes	# the PC trick costs more on GX
	floors = {c.name: c.min_db for c in chans}
	for p in res.best.placements:
		assert p.db >= floors[p.channel]
	# the manifest says where every channel is, and the TPL holds exactly the chosen textures
	man = res.manifest()
	assert set(man["channels"]) == set(floors)
	imgs = tpl.read_tpl(chanpack.to_tpl(res))
	assert [im.fmt for im in imgs] == [t.fmt for t in res.best.textures]


def test_decoded_channel_matches_what_tev_gives():
	"""Re-derive a channel from the written texture and the manifest's lerp, and check its dB."""
	ao = 0.55 + 0.45 * smooth(64, 64, 7)
	res = chanpack.pack([chanpack.Channel("ao", ao, 36), chanpack.Channel("gloss", smooth(64, 64, 8), 36)])
	for p in res.best.placements:
		dec = res.best.textures[p.texture].tex.decode()[..., {"I": 0, "R": 0, "G": 1, "B": 2, "A": 3}[p.component]]
		val = np.round(p.lo + (p.hi - p.lo) * dec.astype(np.float32) / 255)
		src = np.clip(np.round((ao if p.channel == "ao" else smooth(64, 64, 8)) * 255), 0, 255)
		mse = float(((val - src) ** 2).mean())
		assert 10 * np.log10(255 ** 2 / max(mse, 1e-9)) == pytest.approx(p.db, abs=0.01)


def test_chanpack_cli(tmp_path, capsys):
	from PIL import Image

	Image.fromarray(colour()).save(tmp_path / "c.png")
	Image.fromarray((smooth(64, 64, 9) * 255).astype(np.uint8)).convert("RGB").save(tmp_path / "rough.png")
	orm = np.zeros((64, 64, 3), np.uint8)
	orm[..., 0] = (180 + 75 * smooth(64, 64, 10)).astype(np.uint8)
	Image.fromarray(orm).save(tmp_path / "orm.png")
	out = tmp_path / "o" / "mat.tpl"
	assert cli.main(["chanpack", "--base", str(tmp_path / "c.png"), f"ao={tmp_path / 'orm.png'}:r",
		f"metal={tmp_path / 'orm.png'}:b", f"gloss={tmp_path / 'rough.png'}:invert@34", "--base-db", "30",
		"-o", str(out)]) == 0
	text = capsys.readouterr().out
	assert "metal: TEV konstant" in text and "best:" in text
	assert out.is_file() and out.with_suffix(".json").is_file()


# --- display lists ----------------------------------------------------------------------

def grid(n=12, size=100.0, uv_repeat=3.0, offset=(500.0, -200.0, 40.0)):
	y, x = np.mgrid[0:n + 1, 0:n + 1] / n
	z = 5 * np.sin(x * 7) * np.cos(y * 5)
	verts = np.stack([x * size, y * size, z], -1).reshape(-1, 3) + offset
	uv = np.stack([x * uv_repeat, y * uv_repeat], -1).reshape(-1, 2)
	tris = []
	for j in range(n):
		for i in range(n):
			a = j * (n + 1) + i
			tris += [(a, a + 1, a + n + 1), (a + 1, a + n + 2, a + n + 1)]
	tris = np.array(tris)
	# corners: one row per triangle corner, like a studio mesh
	corner = tris.reshape(-1)
	return gxdl.DLModel(verts[corner], [(0, np.arange(len(corner)).reshape(-1, 3))], uvs=uv[corner],
		colours=np.full((len(corner), 4), 255), tex_size=(64, 64))


def test_dl_roundtrip_is_exact_in_triangles_and_within_tolerance():
	m = grid()
	opts = gxdl.DLOptions(pos_tol=0.05, uv_tol=1 / 16)
	p = gxdl.pack(m, opts)
	err = gxdl.max_errors(m, p)	# raises if a triangle or its winding is lost
	assert err["triangles"] == 12 * 12 * 2
	assert err["pos"] <= 0.05 and err["tex"] <= 1 / 16
	pos = next(a for a in p.attrs if a.attr == gxdl.GX_VA_POS)
	assert pos.mode == gxdl.GX_INDEX8 and len(pos.array) == 13 * 13	# 169 shared positions: 8-bit indices
	assert next(a for a in p.attrs if a.attr == gxdl.GX_VA_CLR0).mode == gxdl.GX_CONST	# white everywhere
	assert any(c.prim == gxdl.GX_TRIANGLESTRIP for c in p.commands[0])
	assert p.total < gxdl.gcsd_bytes(m)


def test_recentring_buys_a_fractional_bit():
	m = grid(offset=(3000.0, 3000.0, 3000.0))
	near = gxdl.pack(m, gxdl.DLOptions(pos_tol=0.02))
	far = gxdl.pack(m, gxdl.DLOptions(pos_tol=0.02, recentre=False))
	pn = next(a for a in near.attrs if a.attr == gxdl.GX_VA_POS)
	pf = next(a for a in far.attrs if a.attr == gxdl.GX_VA_POS)
	# 3,000 units out, s16 has no room for 0.02 precision; about the centre it has
	assert pn.comp == gxdl.GX_S16 and pf.comp == gxdl.GX_F32
	assert near.total < far.total
	assert gxdl.max_errors(m, near)["pos"] == pytest.approx(pn.error, abs=1e-6)


def test_uv_shift_lets_texcoords_go_u8():
	m = grid(n=8, uv_repeat=2.0)
	m.uvs = m.uvs + 100.0	# far from 0: needs 16 bits unless each command is moved back by whole repeats
	m.tex_size = (4, 4)
	shifted = gxdl.pack(m, gxdl.DLOptions(allow_index=False))
	plain = gxdl.pack(m, gxdl.DLOptions(allow_index=False, uv_shift=False))
	ts = next(a for a in shifted.attrs if a.attr == gxdl.GX_VA_TEX0)
	tp = next(a for a in plain.attrs if a.attr == gxdl.GX_VA_TEX0)
	assert ts.size < tp.size
	assert gxdl.max_errors(m, shifted)["tex"] <= 1 / 16


def test_dl_tight_tolerance_falls_back_to_f32():
	m = grid()
	p = gxdl.pack(m, gxdl.DLOptions(pos_tol=1e-9))
	assert next(a for a in p.attrs if a.attr == gxdl.GX_VA_POS).comp == gxdl.GX_F32
	assert gxdl.max_errors(m, p)["pos"] < 1e-3


def test_dl_normals_and_octahedral_table():
	m = grid()
	n = np.tile([0.0, 0.0, 1.0], (len(m.positions), 1)) + np.random.default_rng(0).normal(0, 0.2, (len(m.positions), 3))
	m.normals = n
	tight = gxdl.pack(m, gxdl.DLOptions(nrm_tol=2.0))
	loose = gxdl.pack(m, gxdl.DLOptions(nrm_tol=12.0))
	assert gxdl.max_errors(m, tight)["nrm"] <= 2.0
	nl = next(a for a in loose.attrs if a.attr == gxdl.GX_VA_NRM)
	assert nl.oct and nl.per_vertex() == 1 and nl.array_bytes() == 0
	assert gxdl.max_errors(m, loose)["nrm"] <= 12.0


def test_dl_on_a_studio_model_and_cli(tmp_path, capsys):
	raw = animated_model()
	m = gxdl.studio_dl_model(raw)
	p = gxdl.pack(m)
	assert gxdl.max_errors(m, p)["triangles"] == 2
	src = tmp_path / "guy.mdl"
	src.write_bytes(raw)
	assert cli.main(["dl", str(src), "-o", str(tmp_path / "dl")]) == 0
	assert "B/vertex (GCsd 8)" in capsys.readouterr().out
	blob = (tmp_path / "dl/guy.gxdl").read_bytes()
	assert blob[:4] == b"GXDL" and len(blob) % 32 == 0
	_off, batches = gxdl.decode(blob)
	assert sum(len(t) for _m, t in batches) == 2


def test_squeeze_reports_and_emits_display_lists(tmp_path, capsys):
	root = tmp_path / "stage" / "gc_studio"
	root.mkdir(parents=True)
	(root / "guy.mdl").write_bytes(animated_model())
	assert cli.main(["squeeze", str(root.parent), "--only", "dl"]) == 0
	assert "GX display lists" in capsys.readouterr().out
	out = tmp_path / "out"
	assert cli.main(["squeeze", str(root.parent), "--only", "dl", "-o", str(out), "--emit"]) == 0
	assert (out / "gc_studio/guy.gxdl").read_bytes()[:4] == b"GXDL"


def test_oct_table_matches_the_port():
	"""Same 16×16 octahedral grid as bake_props_goldsrc.oct_normal_table / R_GXPropLoad."""
	t = gxdl.oct_table()
	assert t.shape == (256, 3)
	assert np.allclose(np.linalg.norm(t, axis=1), 1)
	import math

	for q in (0, 17, 100, 255):	# the port's scalar formula
		u, v = ((q & 15) + 0.5) / 8 - 1, ((q >> 4) + 0.5) / 8 - 1
		x, y, z = u, v, 1 - abs(u) - abs(v)
		if z < 0:
			x, y = (1 - abs(v)) * math.copysign(1, u), (1 - abs(u)) * math.copysign(1, v)
		ln = math.sqrt(x * x + y * y + z * z)
		assert np.allclose(t[q], (x / ln, y / ln, z / ln))


# --- port/gc_dl.c on the host ------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
FLAGS = ["-std=c89", "-pedantic", "-Wall", "-Wextra", "-Werror", "-O2"]


@pytest.fixture(scope="module")
def dl_harness(tmp_path_factory):
	if CC is None:
		pytest.skip("no C compiler")
	d = tmp_path_factory.mktemp("dlbin")
	plain, gx = d / "test_gc_dl", d / "test_gc_dl_gx"
	port, stub = ROOT / "port", ROOT / "tests" / "c_stub"
	subprocess.run([CC, *FLAGS, str(port / "gc_dl.c"), str(port / "test_gc_dl.c"), "-o", str(plain)], check=True)
	subprocess.run([CC, *FLAGS, "-DGC_DL_GX", f"-I{stub}", str(port / "gc_dl.c"), str(port / "test_gc_dl.c"),
		str(stub / "gx_stub.c"), "-o", str(gx)], check=True)
	return plain, gx


@pytest.mark.parametrize("variant", ["grid", "normals", "direct", "f32"])
def test_c_walks_every_display_list(dl_harness, tmp_path, variant):
	m = grid()
	opts = gxdl.DLOptions()
	if variant == "normals":
		m.normals = np.tile([0.0, 0.3, 1.0], (len(m.positions), 1))
		opts = gxdl.DLOptions(nrm_tol=12.0)	# lets the octahedral table in
	elif variant == "direct":
		opts = gxdl.DLOptions(allow_index=False)
	elif variant == "f32":
		opts = gxdl.DLOptions(pos_tol=1e-9)
	p = gxdl.pack(m, opts)
	(tmp_path / "m.gxdl").write_bytes(p.blob)
	res = subprocess.run([dl_harness[0], "walk", tmp_path / "m.gxdl"], check=True, capture_output=True, text=True)
	lines = res.stdout.split("\n")
	assert lines[0].split() == ["0", str(len(p.attrs)), "1", str(p.vertex_bytes), "0"]
	assert lines[1].split() == ["0", "288", "288"]


def test_c_rejects_a_corrupt_pack(dl_harness, tmp_path):
	blob = bytearray(gxdl.pack(grid()).blob)
	pos = next(i for i, a in enumerate(gxdl.pack(grid()).attrs) if a.attr == gxdl.GX_VA_POS)
	struct.pack_into(">I", blob, 32 + 16 * pos + 12, 3)	# position array claims 3 entries: indices run past it
	(tmp_path / "bad.gxdl").write_bytes(bytes(blob))
	res = subprocess.run([dl_harness[0], "walk", tmp_path / "bad.gxdl"], check=True, capture_output=True, text=True)
	assert res.stdout.split("\n")[1].split()[-1] == "-1"
	(tmp_path / "junk.gxdl").write_bytes(b"GXDL" + bytes(60))
	assert subprocess.run([dl_harness[0], "walk", tmp_path / "junk.gxdl"], capture_output=True, check=False).returncode == 1


def test_c_setup_issues_the_vertex_format(dl_harness, tmp_path):
	p = gxdl.pack(grid())
	(tmp_path / "m.gxdl").write_bytes(p.blob)
	out = subprocess.run([dl_harness[1], "setup", tmp_path / "m.gxdl"], check=True, capture_output=True, text=True).stdout
	pos = next(a for a in p.attrs if a.attr == gxdl.GX_VA_POS)
	assert f"SetVtxDesc 9 {pos.mode}" in out
	assert f"SetVtxAttrFmt 0 9 1 {pos.comp} {pos.frac}" in out
	assert "SetArray 9 3" in out or "SetArray 9 6" in out
	assert "SetChanMatColor" in out	# white on every vertex: a material colour, no CLR0 in the list
	assert f"CallDispList {p.batches[0][1].__len__()}" in out


def test_build_rules_chanpack_and_dl(tmp_path):
	from PIL import Image

	from gxbake.core import build

	mats = tmp_path / "materials"
	mats.mkdir()
	Image.fromarray(colour()).save(mats / "rock_albedo.png")
	Image.fromarray((180 + 75 * smooth(64, 64, 11)).astype(np.uint8)).save(mats / "rock_ao.png")
	Image.fromarray(np.zeros((64, 64), np.uint8)).save(mats / "rock_metal.png")
	(tmp_path / "gc_studio").mkdir()
	(tmp_path / "gc_studio/guy.mdl").write_bytes(animated_model())
	(tmp_path / "gxbake.toml").write_text('''
[build]
output = "out"
[[chanpack]]
inputs = ["materials/*_albedo.png"]
strip = "_albedo"
channels = { ao = "{name}_ao.png", metal = "{name}_metal.png", gloss = "{name}_missing.png" }
base_db = 30
[[dl]]
inputs = ["gc_studio/*.mdl"]
''')
	build.build(tmp_path / "gxbake.toml")
	man = (tmp_path / "out/rock.json").read_text()
	assert '"metal"' in man and '"ao"' in man and '"gloss"' not in man
	assert tpl.read_tpl((tmp_path / "out/rock.tpl").read_bytes())
	assert (tmp_path / "out/guy.gxdl").read_bytes()[:4] == b"GXDL"
	assert build.build(tmp_path / "gxbake.toml").groups["shared"].skipped	# incremental
	(mats / "rock_ao.png").touch()	# a channel map changed: the rule runs again
	import os
	os.utime(mats / "rock_ao.png", ns=(1, 1))
	assert not build.build(tmp_path / "gxbake.toml").groups["shared"].skipped


def test_big_mesh_goes_to_index8_windows():
	m = grid(n=40, uv_repeat=1.0)	# 1,681 positions: too many for one 8-bit array
	whole = gxdl.pack(m, gxdl.DLOptions(windows=False))
	win = gxdl.pack(m)
	assert next(a for a in whole.attrs if a.attr == gxdl.GX_VA_POS).mode == gxdl.GX_INDEX16
	assert win.windows and win.total < whole.total
	assert all(len(rows) <= 255 for w in win.windows for rows in w.values())
	assert win.blob[4:6] == b"\0\x02"	# version 2
	err = gxdl.max_errors(m, win)	# every triangle and winding still there
	assert err["triangles"] == 40 * 40 * 2 and err["pos"] <= 0.125
	assert "windows" in win.describe()


def test_c_walks_and_draws_windows(dl_harness, tmp_path):
	m = grid(n=40, uv_repeat=1.0)
	p = gxdl.pack(m)
	(tmp_path / "w.gxdl").write_bytes(p.blob)
	res = subprocess.run([dl_harness[0], "walk", tmp_path / "w.gxdl"], check=True, capture_output=True, text=True)
	rows = [line.split() for line in res.stdout.splitlines()[1:]]
	assert len(rows) == len(p.batches)
	assert all(r[1] == r[2] for r in rows) and sum(int(r[2]) for r in rows) == 3200
	out = subprocess.run([dl_harness[1], "setup", tmp_path / "w.gxdl"], check=True, capture_output=True, text=True).stdout
	assert out.count("SetArray 9 ") == len(p.batches)	# positions re-pointed per window
	assert out.count("CallDispList") == len(p.batches)


def box_in_corner():
	"""A floor with two walls: vertices in the corner are occluded, the far floor is open."""
	quads = [
		[(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)],	# floor, facing +z
		[(0, 0, 0), (0, 10, 0), (0, 10, 10), (0, 0, 10)],	# wall x=0, facing +x
		[(0, 0, 0), (0, 0, 10), (10, 0, 10), (10, 0, 0)],	# wall y=0, facing +y
	]
	pos, tris = [], []
	for q in quads:
		# subdivide each quad 4×4 so the floor has vertices away from the walls
		a, b, c, d = (np.array(v, float) for v in q)
		base = len(pos)
		for j in range(5):
			for i in range(5):
				u, v = i / 4, j / 4
				pos.append(a + (b - a) * u + (d - a) * v)
		for j in range(4):
			for i in range(4):
				k = base + j * 5 + i
				tris += [(k, k + 6, k + 1), (k, k + 5, k + 6)]	# clockwise, as GX draws
	tris = np.array(tris)
	corner = tris.reshape(-1)
	P = np.array(pos)[corner]
	return gxdl.DLModel(P, [(0, np.arange(len(corner)).reshape(-1, 3))], uvs=P[:, :2] / 10, tex_size=(16, 16))


def test_vertex_ao_darkens_corners_and_packs_into_index8():
	m = box_in_corner()
	ao = gxdl.vertex_ao(m, rays=64)
	P = m.positions
	near = (np.abs(P[:, 0]) < 1e-6) & (np.abs(P[:, 1]) < 1e-6) & (np.abs(P[:, 2]) < 1e-6)
	far = (np.abs(P[:, 0] - 10) < 1e-6) & (np.abs(P[:, 1] - 10) < 1e-6) & (np.abs(P[:, 2]) < 1e-6)
	assert ao[near].max() < ao[far].min()
	lit = gxdl.with_ao(m)
	p = gxdl.pack(lit, modulate=True)
	clr = next(a for a in p.attrs if a.attr == gxdl.GX_VA_CLR0)
	assert clr.mode == gxdl.GX_INDEX8 and clr.per_vertex() == 1
	assert struct.unpack_from(">H", p.blob, 10)[0] == gxdl.FLAG_MODULATE
	assert gxdl.max_errors(lit, p)["clr"] <= 4


def test_dl_cli_ao(tmp_path, capsys):
	src = tmp_path / "guy.mdl"
	src.write_bytes(animated_model())
	assert cli.main(["dl", str(src), "--ao", "0.8", "--ao-rays", "16", "-o", str(tmp_path / "o")]) == 0
	assert "GX_MODULATE" in capsys.readouterr().out
	assert struct.unpack_from(">H", (tmp_path / "o/guy.gxdl").read_bytes(), 10)[0] == 1
