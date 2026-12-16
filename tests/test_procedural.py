"""Procedural assets: the starter kit, lens flares and imposters, and their port-side C readers."""

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from gxbake import cli
from gxbake.core import build, flare, imposter, kit, procgen, procrules, sprite, tpl

ROOT = Path(__file__).resolve().parent.parent
PORT = ROOT / "port"
STUB = ROOT / "tests" / "c_stub"
CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
FLAGS = ["-std=c89", "-pedantic", "-Wall", "-Wextra", "-Werror", "-O2"]


def _seam(a: np.ndarray) -> float:
	"""How much bigger the jump across the wrap is than an ordinary step (≈1 for a seamless tile)."""
	a = a.astype(np.float64)
	inner = np.abs(np.diff(a, axis=1)).mean() + 1e-9
	wrap = np.abs(a[:, 0] - a[:, -1]).mean()
	return wrap / inner


# -- procgen ---------------------------------------------------------------------------------------------


def test_noise_is_deterministic_and_tiles():
	a, b = procgen.fbm_tile(64, 3), procgen.fbm_tile(64, 3)
	assert (a == b).all() and a.min() == 0 and a.max() == 1
	assert not (a == procgen.fbm_tile(64, 4)).all()
	for t in (a, procgen.worley_tile(64, 12, 1), procgen.domain_warp(64, 2)):
		assert _seam(t) < 2.5 and _seam(t.T) < 2.5


@pytest.mark.parametrize("style", sorted(procgen.CRYSTALS))
def test_crystal_snowflakes_are_six_fold(style):
	s = procgen.snowflake_crystal(96, 0, style)
	assert s.max() > 0.5 and (s > 0).mean() > 0.02
	# mirror symmetric top/bottom (the hex grid's arms lie along ±x)
	assert np.abs(s - s[::-1]).mean() < 0.05 * max(s.mean(), 1e-3) * 10


def test_branch_snowflake_symmetry_and_seeds():
	a = procgen.snowflake_branch(96, 1)
	m = a.mean()
	assert np.abs(a - np.rot90(a, 2)).mean() < 0.1 * m	# point symmetric
	assert np.abs(a - a[::-1]).mean() < 0.3 * m and np.abs(a - a[:, ::-1]).mean() < 0.3 * m	# mirrors, to a line's width
	assert not np.allclose(a, procgen.snowflake_branch(96, 2))


def test_reiter_grows_ice_from_the_seed():
	s = procgen.reiter(20, 1.0, 0.4, 0.001)
	assert s[20, 20] >= 1 and np.isnan(s[0, 0])	# the corner of the axial square is outside the hexagon
	ice = np.nan_to_num(s) >= 1
	assert ice.sum() > 20


def test_fractals():
	m = procgen.escape_time(64, "mandelbrot", (-0.5, 0), 1.0)
	assert m[32, 32] == 0 and m[2, 2] > 0	# inside the set at its centre, escaping in the corner
	for k in procgen.FRACTALS:
		assert procgen.escape_time(32, k).shape == (32, 32)
	with pytest.raises(ValueError):
		procgen.escape_time(8, "nope")
	c = procgen.sierpinski_carpet(81, 4)
	assert c[40, 40] == 0 and c[0, 0] == 1
	assert procgen.koch_snowflake(64).mean() > 0.3
	assert procgen.sierpinski_triangle(64).sum() > 0


def test_star_shapes():
	s = procgen.star_shape(64, 5)
	assert s[2, 32] > 0.5	# a point straight up
	assert s[32, 32] == 1 and s[62, 32] == 0	# solid middle, a notch between the bottom points
	sp = procgen.star_sprite(64, 4)
	assert sp[32, 32] == sp.max() and sp[32, 60] > sp[60, 60]	# spikes along the axes beat the diagonals


# -- kit ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(kit.ASSETS))
def test_every_kit_asset(name):
	a = kit.ASSETS[name]
	m = kit.make(name, seed=3)
	assert m.sheet.dtype == np.uint8 and m.sheet.ndim == 3 and m.sheet.shape[2] == 4
	h, w = m.sheet.shape[:2]
	assert h & (h - 1) == 0 and w & (w - 1) == 0 or name == "sierpinski"
	assert len(m.frames) == max(a.frames, 1) or "variants" in a.params
	assert (kit.make(name, seed=3).sheet == m.sheet).all()	# same seed, same bytes
	assert m.sheet[..., 3].max() > 0 and m.sheet.max() > 0
	if a.blend == "add":
		assert (m.sheet[..., 3] == 255).all()	# premultiplied, opaque: I4/I8 friendly
	if a.wrap == "repeat" and len(m.frames) == 1 and name not in ("dither", "checker", "uv_grid", "sierpinski"):
		lum = m.sheet[..., :3].astype(float).mean(-1) + m.sheet[..., 3]
		assert _seam(lum) < 2.5, name


def test_kit_specs_bundles_and_errors():
	assert kit.parse_spec("Snowflake:style=lace, variants=3") == ("snowflake", {"style": "lace", "variants": "3"})
	m = kit.make("snowflake:style=lace,variants=3")
	assert len(m.frames) == 3 and (m.cols, m.rows) == (2, 2)
	assert kit.expand_specs(["@debug", "glow"]) == ["checker", "uv_grid", "glow"]
	made = kit.make_all(["glow", "glow:core=0.3"])
	assert [x.key for x in made] == ["glow", "glow_2"]
	for bad in ("nope", "glow:bogus=1", "glow:size=2", "snowflake:style=x", "fractal:ramp=x"):
		with pytest.raises(ValueError):
			kit.make(bad)
	with pytest.raises(ValueError):
		kit.expand_specs(["@nothing"])
	assert kit.sheet_layout(16, 64, 64) == (4, 4) and kit.sheet_layout(8, 64, 64)[0] in (2, 4)
	info = kit.make("smoke").info()
	assert kit.frame_uv(info, 5, 256, 256) == (0.25, 0.25, 0.5, 0.5)
	assert kit.make("glow:colour=ff8000").sheet[32, 32, :3].tolist()[2] == 0


def test_kit_cli(tmp_path, capsys):
	out = tmp_path / "out"
	assert cli.main(["kit", "@basic", "fire", "snowflake:variants=2", "-o", str(out), "--spr", "--png", "--seed", "4",
		"--preview", str(tmp_path / "pv")]) == 0
	images = tpl.read_tpl((out / "kit.tpl").read_bytes())
	assert len(images) == 8
	hdr = (out / "kit.h").read_text()
	assert "#define KIT_FIRE 6" in hdr and "#define KIT_FIRE_FRAMES 16" in hdr and "#define KIT_COUNT 8" in hdr
	meta = json.loads((out / "kit.kit.json").read_text())["assets"]
	assert meta[6]["name"] == "fire" and meta[6]["cols"] == 4 and meta[6]["fps"] == 20
	assert sprite.spr_info((out / "smoke.spr").read_bytes())["frames"] == 16
	assert (out / "png" / "glow.png").is_file() and (tmp_path / "pv" / "fire.png").is_file()
	capsys.readouterr()
	assert cli.main(["kit", "--list"]) == 0
	listing = capsys.readouterr().out
	assert "snowflake" in listing and "@weather" in listing
	assert cli.main(["kit", "glow"]) == 1	# no -o


def test_kit_budget_scales_frames(tmp_path):
	g = procrules.generate("kit", ["smoke"], {}, tmp_path, budget=8 * 1024)
	assert g.fits
	meta = json.loads((tmp_path / "kit.kit.json").read_text())["assets"][0]
	assert meta["size"][0] < 256 and meta["frame"][0] == meta["size"][0] // 4


# -- flares ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(flare.PRESETS))
def test_flare_presets_roundtrip(name):
	f = flare.preset(name, 6, 2)
	data = flare.to_bytes(f)
	assert len(data) == flare.HEADER + flare.ELEMENT * len(f.elements)
	assert flare.to_bytes(flare.from_bytes(data)) == data
	for t in flare.textures(f):
		assert t.dtype == np.uint8 and t.shape[2] == 4
		assert t[0, 0, :3].max() <= 2	# nothing at the corners: no square edge when scaled up


def test_flare_layout_geometry():
	f = flare.from_dict({"shapes": ["glow", "ghost6"], "fade_edge": 0.25, "elements": [
		{"shape": "glow", "pos": 0, "scale": 1}, {"shape": "ghost6", "pos": 1, "scale": 0.5, "colour": "ff000080"},
		{"shape": 1, "pos": 2, "scale": 0.2, "rotate": True, "aspect": 3}]})
	qs = flare.layout(f, 100, 100, 640, 480)
	assert (qs[0].x, qs[0].y) == (100, 100) and (qs[1].x, qs[1].y) == (320, 240) and (qs[2].x, qs[2].y) == (540, 380)
	assert qs[0].hh == pytest.approx(0.5 * 480 * 0.5) and qs[2].hw == pytest.approx(qs[2].hh * 3)
	assert qs[1].rgba == pytest.approx((1, 0, 0, 128 / 255))
	assert qs[2].angle == pytest.approx(math.atan2(140, 220))
	assert flare.layout(f, 700, 100, 640, 480) == []	# off screen
	edge = flare.layout(f, 630, 240, 640, 480)[0].rgba[3]
	assert 0 < edge < 0.2
	assert flare.layout(f, 100, 100, 640, 480, visibility=0.5)[0].rgba[3] == pytest.approx(0.5)
	c = flare.corners(qs[0])
	assert c[0] == pytest.approx((100 - qs[0].hw, 100 - qs[0].hh))


def test_flare_definitions(tmp_path):
	(tmp_path / "f.json").write_text(json.dumps({"name": "mine", "shapes": [{"kind": "star", "rays": 6}],
		"elements": [{"shape": "star6", "pos": 0, "scale": 0.4}, {"shape": "iris7", "pos": 1.5, "scale": 0.1}]}))
	f = flare.load(str(tmp_path / "f.json"))
	assert [s.key for s in f.shapes] == ["star6", "iris7"] and f.elements[1].shape == 1
	(tmp_path / "g.toml").write_text('preset = "sun"\nname = "mysun"\naperture = 8\n')
	g = flare.load(str(tmp_path / "g.toml"))
	assert g.name == "mysun" and any(s.key == "ghost8" for s in g.shapes)
	assert flare.load("random:5").name == "random5"
	for bad in ({"shapes": ["nope"], "elements": [{}]}, {"shapes": ["glow"], "elements": []},
			{"shapes": ["glow"], "elements": [{"shape": 3}]}):
		with pytest.raises(ValueError):
			flare.from_dict(bad)
	with pytest.raises(ValueError):
		flare.load("nope")


def test_flare_cli(tmp_path, capsys):
	out = tmp_path / "out"
	assert cli.main(["flare", "sun", "random:2", "-o", str(out), "--spr", "--preview", str(tmp_path / "pv")]) == 0
	f = flare.from_bytes((out / "sun.gcflare").read_bytes())
	assert len(tpl.read_tpl((out / "sun.tpl").read_bytes())) == 6 and len(f.elements) == 10
	d = json.loads((out / "sun.flare.json").read_text())
	assert d["textures"][0]["format"] in ("I4", "I8", "CMPR") and d["textures"][5]["key"] == "spectral"
	assert (out / "sun_glow.spr").is_file() and (tmp_path / "pv" / "sun_flare.png").is_file()
	capsys.readouterr()
	assert cli.main(["flare", "--list"]) == 0 and "anamorphic" in capsys.readouterr().out
	assert cli.main(["flare", "--example"]) == 0
	assert flare.from_dict(json.loads(capsys.readouterr().out)).elements


# -- imposters ---------------------------------------------------------------------------------------------


def _quad_mesh() -> imposter.Mesh:
	"""A red square facing +X and a blue one behind it, 64 units wide."""
	red = [[(10, -32, 0), (10, 32, 0), (10, 32, 64)], [(10, -32, 0), (10, 32, 64), (10, -32, 64)]]
	blue = [[(-10, -32, 0), (-10, 32, 0), (-10, 32, 64)], [(-10, -32, 0), (-10, 32, 64), (-10, -32, 64)]]
	tris = np.array(red + blue, np.float64)
	cols = np.array([[255, 0, 0]] * 2 + [[0, 0, 255]] * 2, np.float64)
	return imposter.Mesh(tris, np.zeros((4, 3, 2)), np.full(4, -1), cols, [], "quads")


def test_render_sees_the_near_side():
	m = _quad_mesh()
	imp = imposter.bake(m, "ring", 4, [0], frame=32, shade=0.0)
	f = imp.frames()
	front, back = f[0], f[2]	# yaw 0: camera at +X; yaw 180: camera at -X
	assert front[14, 14, :3].tolist() == [255, 0, 0] and back[14, 14, :3].tolist() == [0, 0, 255]
	side = f[1]	# edge-on: almost nothing covered
	assert side[..., 3].mean() < front[..., 3].mean() / 4
	assert imp.world_h == pytest.approx(imp.world_w)	# square frames


def test_pick_and_octa_maps():
	imp = imposter.bake(_quad_mesh(), "ring", 8, [0, 45], frame=16)
	assert imposter.pick(imp, (1, 0, 0)) == imposter.Pick(0, 1, 0.0)
	p = imposter.pick(imp, (math.cos(math.radians(100)), math.sin(math.radians(100)), 0))
	assert (p.a, p.b) == (2, 3) and p.t == pytest.approx(10 / 45)
	assert imposter.pick(imp, (0, 1, 2)).a == 8 + 2	# high up: the 45° row
	for u, v in ((0.3, -0.2), (-0.9, 0.05), (0, 0)):
		assert imposter.octa_encode(imposter.octa_decode(u, v)) == pytest.approx((u, v), abs=1e-9)
	o = imposter.bake(_quad_mesh(), "octa", grid=4, frame=16)
	assert o.count == 16 and imposter.pick(o, (0, 0, 1)).a in (5, 6, 9, 10)
	assert imposter.frame_uv(o, 0) == (2 / 64, 2 / 64, 14 / 64, 14 / 64)


def test_imposter_files_roundtrip(tmp_path):
	imp = imposter.bake(imposter.procedural("tree:4"), "ring", 6, [0, 30], frame=32, normals=True)
	d = imposter.from_bytes(imposter.to_bytes(imp))
	assert d["layout"] == "ring" and d["yaws"] == 6 and d["pitches"] == [0, 30] and d["normals"]
	assert d["frame"] == [imp.frame_w, imp.frame_h] and d["atlas"] == [imp.atlas.shape[1], imp.atlas.shape[0]]
	info = sprite.spr_info(imposter.sprite(imp))
	assert info["frames"] == 6 and info["type"] == 0
	with pytest.raises(ValueError):
		imposter.bake(imposter.procedural("rock"), "nope")
	with pytest.raises(ValueError):
		imposter.procedural("house")


def test_obj_imposter_with_texture(tmp_path):
	from PIL import Image

	Image.fromarray(np.full((8, 8, 3), (20, 200, 40), np.uint8)).save(tmp_path / "g.png")
	(tmp_path / "m.mtl").write_text("newmtl leaf\nKd 1 1 1\nmap_Kd g.png\n")
	(tmp_path / "m.obj").write_text("mtllib m.mtl\nv -1 0 0\nv 1 0 0\nv 1 2 0\nv -1 2 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
		"usemtl leaf\nf 1/1 2/2 3/3 4/4\n")
	mesh = imposter._read_obj(tmp_path / "m.obj", 10.0)
	assert len(mesh.tris) == 2 and mesh.tex.tolist() == [0, 0]
	lo, hi = mesh.bounds()
	assert hi[2] - lo[2] == pytest.approx(20)	# OBJ's +Y is up
	imp = imposter.bake(mesh, "ring", 4, frame=16, shade=0)
	f = imp.frames()[1]	# the quad faces OBJ +Z = GoldSrc +X... seen at yaw 0; yaw 90 sees it edge-on
	g = imp.frames()[0]
	assert g[8, 8, :3].tolist() == [20, 200, 40] and f[..., 3].mean() < g[..., 3].mean()


def test_imposter_cli_and_budget(tmp_path):
	out = tmp_path / "o"
	assert cli.main(["imposter", "tree:1", "rock:2", "--pitches", "0,30", "-o", str(out), "--spr", "--png",
		"--preview", str(tmp_path / "pv")]) == 0
	d = json.loads((out / "tree_1.imposter.json").read_text())
	assert d["frames"] == 16 and d["textures"][0]["format"] in ("CMPR", "RGB5A3", "CI8", "CI4")
	assert (out / "rock_2.spr").is_file() and (out / "png" / "tree_1.png").is_file()
	assert cli.main(["imposter", "tree:3", "--layout", "octa", "-o", str(tmp_path / "b"), "--budget", "6K"]) in (0, 2)
	d = imposter.from_bytes((tmp_path / "b" / "tree_3.gcimp").read_bytes())
	tex = tpl.read_tpl((tmp_path / "b" / "tree_3.tpl").read_bytes())[0]
	assert d["atlas"] == [tex.width, tex.height] and d["frame"][0] * d["grid"] == tex.width


def test_manifest_rules(tmp_path):
	(tmp_path / "gxbake.toml").write_text('[build]\noutput = "out"\n\n[[kit]]\ninputs = ["glow", "@debug"]\nname = "fx"\n\n'
		'[[flare]]\ninputs = ["lamp"]\n\n[[imposter]]\ninputs = ["rock:1"]\nyaws = 4\nframe = 32\n')
	rep = build.build(tmp_path / "gxbake.toml")
	assert rep.fits
	out = tmp_path / "out"
	for f in ("fx.tpl", "fx.h", "lamp.gcflare", "lamp.tpl", "rock_1.gcimp", "rock_1.tpl"):
		assert (out / f).is_file(), f
	again = build.build(tmp_path / "gxbake.toml")
	assert all(g.skipped for g in again.groups.values())
	for kind in ("kit", "flare", "imposter"):
		assert kind in build.RULE_KINDS and kind in build.BUILDERS
	assert "[[imposter]]" in build.EXAMPLE_MANIFEST


def test_show_helper():
	for kind, spec in (("kit", "sparkle"), ("flare", "subtle"), ("imposter", "rock:1")):
		d = procrules.show(kind, spec, {"frame": 32})
		assert d["source"].shape[2] == 4 and d["result"].ndim == 3 and d["info"]
	with pytest.raises(ValueError):
		procrules.show("nope", "x", {})


# -- port C ---------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def c_bins(tmp_path_factory):
	if CC is None:
		pytest.skip("no C compiler")
	d = tmp_path_factory.mktemp("cproc")
	out = {}
	for name, define in (("gc_flare", "GC_FLARE_GX"), ("gc_imposter", "GC_IMP_GX")):
		plain, gx = d / name, d / f"{name}_gx"
		subprocess.run([CC, *FLAGS, str(PORT / f"{name}.c"), str(PORT / f"test_{name}.c"), "-o", str(plain), "-lm"], check=True)
		subprocess.run([CC, *FLAGS, f"-D{define}", f"-I{STUB}", str(PORT / f"{name}.c"), str(PORT / f"test_{name}.c"),
			str(STUB / "gx_stub.c"), "-o", str(gx), "-lm"], check=True)
		out[name] = (plain, gx)
	return out


def _run(exe, *args) -> list[list[float]]:
	res = subprocess.run([str(exe), *map(str, args)], check=True, capture_output=True, text=True)
	return [list(map(float, r.split())) for r in res.stdout.splitlines()]


@pytest.mark.parametrize("name", ["sun", "scifi", "anamorphic", "random:9"])
def test_c_flare_layout_matches_python(c_bins, tmp_path, name):
	f = flare.load(name)
	path = tmp_path / "f.gcflare"
	path.write_bytes(flare.to_bytes(f))
	g = flare.from_bytes(path.read_bytes())	# float32 values, as C reads them
	lights = [(100, 80), (320, 240), (600, 50), (5, 470), (700, 100), (330.5, 10.25)]
	rows = _run(c_bins["gc_flare"][0], "layout", path, 640, 480, 0.8, *[v for xy in lights for v in xy])
	i = 0
	for lx, ly in lights:
		py = flare.layout(g, lx, ly, 640, 480, 0.8)
		n = int(rows[i][0])
		i += 1
		assert n == len(py)
		for q in py:
			c = rows[i]
			i += 1
			assert c[0] == q.shape
			assert c[1:5] == pytest.approx([q.x, q.y, q.hw, q.hh], abs=2e-3)
			assert math.cos(c[5]) == pytest.approx(math.cos(q.angle), abs=1e-4)
			assert math.sin(c[5]) == pytest.approx(math.sin(q.angle), abs=1e-4)
			assert c[6:10] == pytest.approx(list(q.rgba), abs=1e-5)
	corners = _run(c_bins["gc_flare"][0], "corners", path, 640, 480, 200, 150)
	py = flare.layout(g, 200, 150, 640, 480)
	for c, q in zip(corners, py):
		assert c == pytest.approx([v for xy in flare.corners(q) for v in xy], abs=3e-3)


def test_c_flare_rejects_and_draws(c_bins, tmp_path):
	path = tmp_path / "f.gcflare"
	data = bytearray(flare.to_bytes(flare.preset("lamp")))
	path.write_bytes(bytes(data))
	assert _run(c_bins["gc_flare"][0], "info", path)[0][:2] == [3, 3]
	res = subprocess.run([str(c_bins["gc_flare"][1]), "draw", str(path), "640", "480", "100", "100"], check=True,
		capture_output=True, text=True).stdout.splitlines()
	assert res[0].startswith("SetBlendMode 1 1 1") and res.count("End") == 3 and "bind 0" in res and "bind 2" in res
	bad = bytearray(data)
	bad[flare.HEADER] = 9	# shape index past the TPL
	path.write_bytes(bytes(bad))
	assert subprocess.run([str(c_bins["gc_flare"][0]), "info", path]).returncode == 1
	path.write_bytes(bytes(data[:30]))
	assert subprocess.run([str(c_bins["gc_flare"][0]), "info", path]).returncode == 1


@pytest.mark.parametrize("layout", ["ring", "octa"])
def test_c_imposter_matches_python(c_bins, tmp_path, layout):
	imp = imposter.bake(imposter.procedural("rock:5"), layout, 8, [0, 25, 60], grid=6, frame=16)
	path = tmp_path / "r.gcimp"
	path.write_bytes(imposter.to_bytes(imp))
	exe = c_bins["gc_imposter"][0]
	info = _run(exe, "info", path)[0]
	assert info[:3] == [imposter.LAYOUTS.index(layout), imp.cols, imp.rows]
	rng = np.random.default_rng(1)
	dirs = rng.normal(size=(200, 3))
	dirs[:, 2] = np.abs(dirs[:, 2]) * (1 if layout == "octa" else 0.7)
	rows = _run(exe, "pick", path, *[f"{v:.6f}" for d in dirs for v in d])
	for d, c in zip(dirs, rows):
		p = imposter.pick(imp, [float(f"{v:.6f}") for v in d])
		assert (int(c[0]), int(c[1])) == (p.a, p.b) and c[2] == pytest.approx(p.t, abs=1e-4)
	uvs = _run(exe, "uv", path)
	assert len(uvs) == imp.count
	for i, u in enumerate(uvs):
		assert u == pytest.approx(list(imposter.frame_uv(imp, i)), abs=1e-6)
	cam = (300.0, -120.0, 90.0)
	c = _run(exe, "corners", path, 10, 20, 5, 30, *cam)
	assert np.allclose(c, imposter.corners(imp, (10, 20, 5), 30, cam), atol=2e-3)


def test_c_imposter_draw_and_reject(c_bins, tmp_path):
	imp = imposter.bake(_quad_mesh(), "ring", 4, frame=16)
	path = tmp_path / "q.gcimp"
	path.write_bytes(imposter.to_bytes(imp))
	out = subprocess.run([str(c_bins["gc_imposter"][1]), "draw", str(path), "1"], check=True, capture_output=True,
		text=True).stdout.splitlines()
	assert out[0] == "Begin 128 0 4" and out[-1] == "End" and sum(r.startswith("Position") for r in out) == 4
	path.write_bytes(imposter.to_bytes(imp)[:20])
	assert subprocess.run([str(c_bins["gc_imposter"][0]), "info", path]).returncode == 1


def test_layout_files_pass_the_byte_order_check():
	from gxbake.core import byteorder

	imp = imposter.bake(_quad_mesh(), "ring", 4, frame=16)
	for name, data in (("a.gcflare", flare.to_bytes(flare.preset("sun"))), ("a.gcimp", imposter.to_bytes(imp))):
		assert byteorder.check_bytes(name, data).ok, name
		swapped = data[:4] + data[5:3:-1] + data[6:]
		assert not byteorder.check_bytes(name, swapped).ok, name
