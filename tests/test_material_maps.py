"""Material maps: the NormalMap-Online port (normalmap), the photo → PBR generator (matgen), the optional
ONNX backend (modelgen), and their CLI, manifest and GUI front ends."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from gxbake.core import matgen, modelgen, normalmap as nm, pbr

PARITY = Path(__file__).parent / "nmo_parity"


def _img(name: str) -> np.ndarray:
	return nm.to_float(np.asarray(Image.open(PARITY / name).convert("RGBA")))


def _blur_amount(case: dict, w: int) -> float:
	b = case["blur"]
	return b[0] * w * 5 if b else 0.0	# the harness set v = s / W / 5


# -- NormalMap-Online parity ------------------------------------------------------------------------


@pytest.mark.parametrize("name", json.loads((PARITY / "cases.json").read_text())["cases"])
def test_exact_mode_matches_the_web_app(name):
	"""Rendered by the app's own shaders on a GPU (tests/nmo_parity/regenerate.sh)."""
	doc = json.loads((PARITY / "cases.json").read_text())
	W, H = doc["W"], doc["H"]
	c = doc["cases"][name]
	ref = np.load(PARITY / "reference.npz")[name].astype(np.float32)
	u, sh, s = c["uniforms"], c["shader"], _blur_amount(c, W)
	pics = [_img(f"{d}.png") for d in nm.DIRECTIONS]
	if sh == "NormalMapShader":
		o = nm.NormalOptions(strength=2.0 / u["dz"], level=0.0, blur_sharp=s, convention="nmo",
			filter="sobel" if u["type"] == 0 else "scharr", invert_r=u.get("invertR", 1) < 0,
			invert_g=u.get("invertG", 1) < 0, invert_height=u.get("invertH", 1) < 0,
			z_range="full" if u["heightOffset"] == 0 else "half")
		a = _img(c["textures"]["tHeightMap"])
		out = nm.normal_from_height(a[..., 0], o, a[..., 3], exact=True)
	elif sh == "NormalMapFromPicturesShader":
		out = nm.normal_from_pictures(*pics, nm.NormalOptions(strength=2.0 / u["dz"], level=0.0, convention="nmo"), exact=True)
	elif sh == "NormalToHeightShader":
		out = nm.height_from_pictures(*pics, exact=True)[::-1]	# the app renders it upside down
	else:
		a = _img(c["textures"]["tHeight"])
		hgt, al = a[..., 0], a[..., 3]
		if "Displacement" in sh:
			out = nm.displacement(hgt, nm.DisplacementOptions(u["contrast"], bool(u["invert"]), s), al, exact=True)
		elif "Ambient" in sh:
			out = nm.ambient_occlusion(hgt, nm.AOOptions(u["strength"], u["mean"], u["range"], bool(u["invert"]), s), al, True)
		else:
			out = nm.specular(hgt, nm.SpecularOptions(u["strength"], u["mean"], u["range"], nm.FALLOFFS[u["falloff"]],
				bool(u["invert"]), s), al, exact=True)
	d = np.abs(np.round(out * 255) - ref)
	assert out.shape == (H, W, 4)
	# nearest-texel taps that land exactly between texels round either way: allow a handful of texels
	assert d.max() <= 4 and (d > 1).mean() < 0.005, (name, d.max(), (d > 1).mean())


def test_generate_exact_matches_app_defaults():
	ref = np.load(PARITY / "reference.npz")
	ms = nm.generate(PARITY / "height.png", nm.MapOptions(exact=True, normal=nm.NormalOptions(convention="nmo")))
	for key, case in (("normal", "normal_default"), ("displacement", "disp_default"), ("ao", "ao_default"),
			("specular", "spec_default")):
		assert np.abs(ms.u8(key).astype(int) - ref[case]).max() <= 1, key


def test_float_mode_within_one_step_of_exact():
	h = PARITY / "height.png"
	a = nm.generate(h, nm.MapOptions(exact=True))
	b = nm.generate(h, nm.MapOptions())
	for k in nm.MAPS:
		assert np.abs(a.u8(k).astype(int) - b.u8(k)).max() <= 1, k


# -- orientation and maths --------------------------------------------------------------------------


def _ramp(n=32):
	return np.tile(np.linspace(0, 1, n, dtype=np.float32), (n, 1))


def test_conventions():
	x = _ramp()
	gl = nm.normal_from_height(x)	# height rising to the right: faces left → red below 0.5
	assert gl[8, 8, 0] < 0.3 and abs(gl[8, 8, 1] - 0.5) < 1e-6
	app = nm.normal_from_height(x, nm.NormalOptions(convention="nmo"))
	assert app[8, 8, 0] > 0.7	# the web app's red is mirrored
	down = nm.normal_from_height(x.T.copy())	# rising downwards: faces up → green above 0.5 (opengl)
	assert down[8, 8, 1] > 0.7
	dx = nm.normal_from_height(x.T.copy(), nm.NormalOptions(convention="directx"))
	assert dx[8, 8, 1] < 0.3
	assert nm.normal_from_height(x, nm.NormalOptions(invert_r=True))[8, 8, 0] > 0.7


def test_normals_integrate_back_to_the_height():
	y, x = np.mgrid[0:64, 0:64]
	h = np.exp(-((x - 32) ** 2 + (y - 32) ** 2) / 100).astype(np.float32)
	n = nm.normal_from_height(h, nm.NormalOptions(z_range="half", strength=5, level=4))
	back = pbr.height_from_normals(pbr.decode_normals(n[..., :3]))
	assert np.corrcoef(h.ravel(), back.ravel())[0, 1] > 0.95


def test_maps_tile_like_the_height():
	rng = np.random.default_rng(3)
	h = rng.random((24, 32)).astype(np.float32)
	o = nm.MapOptions(normal=nm.NormalOptions(blur_sharp=-6), ao=nm.AOOptions(blur_sharp=4))
	one = nm.generate(h, o)
	two = nm.generate(np.tile(h, (2, 2)), o)
	for k in nm.MAPS:
		assert np.allclose(two.maps[k][:24, :32], one.maps[k], atol=1e-5), k


def test_z_range_and_pack():
	h = _ramp()
	ms = nm.generate(h, nm.MapOptions(normal=nm.NormalOptions(z_range="half")))
	assert ms.maps["normal"][..., 2].min() >= 0.5
	p = nm.pack(ms, "normal-ao")
	assert np.array_equal(p[..., :3], ms.maps["normal"][..., :3]) and np.array_equal(p[..., 3], ms.maps["ao"][..., 0])
	ia = nm.pack(ms, "ia8-normal")
	assert np.array_equal(ia[..., 3], ms.maps["normal"][..., 1])
	with pytest.raises(ValueError):
		nm.pack(nm.generate(h, nm.MapOptions(maps=("normal",))), "orm")


def test_options_from_dict():
	o = nm.MapOptions.from_dict({"strength": 3, "ao_mean": 0.4, "specular": {"falloff": "square"}, "maps": "normal,ao"})
	assert o.normal.strength == 3 and o.ao.mean == 0.4 and o.specular.falloff == "square" and o.maps == ("normal", "ao")
	assert nm.MapOptions.from_dict(o.to_dict()) == o
	for bad in ({"strenght": 1}, {"normal": {"nope": 1}}, {"specular": {"falloff": "cubic"}}, {"maps": "normals"}):
		with pytest.raises(ValueError):
			nm.MapOptions.from_dict(bad)


def test_picture_sets():
	paths = [Path(p) for p in ("brick_above.jpg", "brick_left.jpg", "brick-r.jpg", "brick.below.jpg", "brick.png",
		"wall_top.png", "wall_left.png")]
	sets, rest = nm.group_pictures(paths)
	assert set(sets) == {"brick"} and sets["brick"]["right"].name == "brick-r.jpg"
	assert {p.name for p in rest} == {"brick.png", "wall_top.png", "wall_left.png"}


def test_sixteen_bit_heights_keep_precision(tmp_path):
	h = (np.linspace(0, 1, 256 * 64).reshape(64, 256) * 65535).astype(np.uint16)
	Image.fromarray(h).save(tmp_path / "h16.png")
	a = nm.load(tmp_path / "h16.png")
	assert len(np.unique(a[..., 0])) > 4000
	nm.save_image(nm.generate(a).maps["displacement"], tmp_path / "d.png", grey=True, bits=16)
	assert np.asarray(Image.open(tmp_path / "d.png")).dtype == np.uint16 or Image.open(tmp_path / "d.png").mode.startswith("I")


# -- photo → PBR generator --------------------------------------------------------------------------


def _photo(n=128, seed=1):
	rng = np.random.default_rng(seed)
	y, x = np.mgrid[0:n, 0:n]
	img = np.stack([0.5 + 0.2 * np.sin(x / 5) + 0.1 * rng.random((n, n)), 0.4 + 0.1 * np.cos(y / 4),
		0.3 + 0.05 * rng.random((n, n))], -1).astype(np.float32)
	return img


def test_generator_makes_every_map():
	m = matgen.generate(_photo(), matgen.GenOptions(maps=matgen.MAPS))
	assert list(m.maps) == list(matgen.MAPS)
	for k, a in m.maps.items():
		assert a.dtype == np.float32 and a.min() >= 0 and a.max() <= 1, k
		assert a.shape[:2] == (128, 128)
	n = m.maps["normal"] * 2 - 1
	assert np.allclose(np.linalg.norm(n, axis=-1), 1, atol=1e-3)


@pytest.mark.parametrize("det", matgen.DETECTORS)
def test_detectors_agree_on_direction(det):
	n = matgen.normals_from_height(_ramp(), 40, det)
	assert n[8, 8, 0] < -0.1 and abs(n[8, 8, 1]) < 1e-5


def test_delight_flattens_lighting():
	img = _photo(256) * (0.4 + 0.6 * np.mgrid[0:256, 0:256][1] / 256)[..., None]
	a = matgen.generate(img, matgen.GenOptions(maps=("albedo",), seamless="mirror",
		albedo=matgen.AlbedoOptions(delight=1, shadow_lift=0))).maps["albedo"]

	def spread(x):
		cols = x.mean((0, 2))
		return cols[-32:].mean() / cols[:32].mean()

	assert spread(img) > 1.8 and spread(a) < 1.2


def test_wrap_maps_tile_and_make_tileable():
	# wrap mode treats the texture as a torus: shifting the photo shifts every map, seams included
	o = matgen.GenOptions(maps=("albedo", "normal", "height", "roughness", "ao", "specular"))
	m = matgen.generate(_photo(), o)
	m2 = matgen.generate(np.roll(_photo(), (37, 51), (0, 1)), o)
	for k in o.maps:
		assert np.abs(np.roll(m.maps[k], (37, 51), (0, 1)) - m2.maps[k]).max() < 2e-3, k
	rng = np.random.default_rng(0)
	ramp = np.repeat(np.linspace(0, 1, 64, dtype=np.float32)[None, :, None], 64, 0) * np.ones(3) + 0.01 * rng.random((64, 64, 3))
	t = matgen.make_tileable(ramp.astype(np.float32), 0.25)
	seam = np.abs(t[:, 0] - t[:, -1]).mean()
	assert seam < 0.05 < np.abs(ramp[:, 0] - ramp[:, -1]).mean()


def test_metallic_threshold_and_options():
	img = np.zeros((16, 16, 3), np.float32)
	img[:8] = 0.95	# bright grey
	img[8:] = (0.9, 0.2, 0.1)	# bright red
	met = matgen.metallic_map(img, matgen.MetallicOptions())
	assert met[:8].min() > 0.9 and met[8:].max() < 0.1
	o = matgen.GenOptions.from_dict({"rough_contrast": 2, "normal": {"detector": "scharr"}, "seamless": "mirror"})
	assert o.roughness.contrast == 2 and o.normal.detector == "scharr"
	with pytest.raises(ValueError):
		matgen.GenOptions.from_dict({"seamless": "torus"})


def test_generated_set_bakes_for_gx():
	m = matgen.generate(_photo(64), matgen.GenOptions())
	baked = pbr.bake(matgen.to_pbr(m), pbr.BakeOptions(preset="indirect", max_edge=32))
	assert {"base", "normal"} <= set(baked.images)


# -- optional ONNX backend --------------------------------------------------------------------------


def _tiny_model(path: Path):
	onnx = pytest.importorskip("onnx")
	pytest.importorskip("onnxruntime")
	from onnx import TensorProto, helper, numpy_helper

	w = np.array([[[[1 / 3]], [[1 / 3]], [[1 / 3]]], [[[1]], [[0]], [[0]]]], np.float32)	# mean, red
	g = helper.make_graph([helper.make_node("Conv", ["x", "w"], ["y"])], "t",
		[helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, None, None])],
		[helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, None, None])], [numpy_helper.from_array(w, "w")])
	m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
	m.ir_version = 8
	onnx.save(m, str(path))


def test_onnx_backend_tiles_without_seams(tmp_path):
	_tiny_model(tmp_path / "t.onnx")
	b = modelgen.backend([f"height:0,roughness:1={tmp_path / 't.onnx'}"], tile=40, overlap=4)
	img = np.random.default_rng(0).random((100, 70, 3)).astype(np.float32)
	for mode in matgen.SEAMLESS:
		r = b.run(img, mode)
		assert np.abs(r["height"] - img.mean(-1)).max() < 1e-5 and np.abs(r["roughness"] - img[..., 0]).max() < 1e-6
	m = matgen.generate(img, matgen.GenOptions(), backend=b)
	assert "height from model t.onnx" in m.notes and "normal" in m.maps
	(tmp_path / "t.json").write_text(json.dumps({"maps": {"ao": [0]}, "input_range": [-1, 1], "output_range": [-1, 1]}))
	r = modelgen.backend([str(tmp_path / "t.onnx")]).run(img)
	assert set(r) == {"ao"} and np.abs(r["ao"] - img.mean(-1)).max() < 1e-5


def test_model_spec_parsing():
	assert modelgen.parse_spec("normal=a.onnx") == ({"normal": [0, 1, 2]}, Path("a.onnx"))
	assert modelgen.parse_spec("height,roughness=b.onnx")[0] == {"height": [0], "roughness": [1]}
	with pytest.raises(ValueError):
		modelgen.parse_spec("shine=c.onnx")


# -- CLI and manifests ------------------------------------------------------------------------------


def test_cli_maps_and_material(tmp_path):
	from gxbake.cli import main
	from gxbake.core import tpl

	out = tmp_path / "out"
	assert main(["maps", str(PARITY / "height.png"), "-o", str(out), "--gx", "--pack", "normal-ao", "--lit-preview",
		"--strength", "3", "--save-settings", str(tmp_path / "s.json")]) == 0
	for suffix in ("normal", "height", "ao", "specular", "normal-ao", "lit"):
		assert (out / f"height_{suffix}.png").is_file(), suffix
	ims = tpl.read_tpl((out / "height.tpl").read_bytes())
	assert [i.fmt for i in ims][0] == "IA8" and len(ims) == 5
	assert json.loads((tmp_path / "s.json").read_text())["normal"]["strength"] == 3

	pics = tmp_path / "pics"
	pics.mkdir()
	for d in nm.DIRECTIONS:
		Image.open(PARITY / f"{d}.png").save(pics / f"rock_{d}.png")
	assert main(["maps", str(pics), "-o", str(tmp_path / "p"), "--maps", "normal ao"]) == 0
	assert sorted(f.name for f in (tmp_path / "p").iterdir()) == ["rock_ao.png", "rock_normal.png"]

	assert main(["material", str(PARITY / "colour.png"), "-o", str(tmp_path / "m"), "--preset", "lit",
		"--seamless", "mirror", "--format", "tga"]) == 0
	names = {f.name for f in (tmp_path / "m").iterdir()}
	assert {"colour_albedo.tga", "colour_roughness.tga", "colour.tpl", "colour.gxm", "colour.gxmat.json"} <= names
	(tmp_path / "bad.json").write_text('{"normal": {"filter": "canny"}}')
	assert main(["maps", str(PARITY / "height.png"), "-o", str(tmp_path / "bad"), "--settings", str(tmp_path / "bad.json")]) == 1


def test_manifest_rules(tmp_path):
	from gxbake.core import build

	src = tmp_path / "src"
	src.mkdir()
	Image.open(PARITY / "height.png").save(src / "bump.png")
	Image.open(PARITY / "colour.png").save(src / "stone.png")
	(tmp_path / "gxbake.toml").write_text('''
[build]
output = "out"
[[maps]]
inputs = ["src/bump.png"]
gx = true
pack = ["orm"]
normal = { strength = 4, filter = "scharr" }
ao = { mean = 0.8 }
[[material]]
inputs = ["src/stone.png"]
preset = "emboss"
seamless = "replicate"
roughness = { low = 0.3 }
''')
	rep = build.build(tmp_path / "gxbake.toml")
	files = {p.name for p in (tmp_path / "out").rglob("*") if p.is_file()}
	assert {"bump_normal.png", "bump_orm.png", "bump.tpl", "stone_albedo.png", "stone.gxm"} <= files, files
	again = build.build(tmp_path / "gxbake.toml")
	assert all(g.skipped for g in again.groups.values())


def test_manifest_rejects_typos(tmp_path):
	from gxbake.core import build

	rule = build.Rule("maps", [str(PARITY / "height.png")], "", {"normal": {"strenght": 1}})
	with pytest.raises(ValueError):
		build.maps_units(rule, tmp_path, tmp_path, {})


# -- desktop app ------------------------------------------------------------------------------------


def test_material_maps_window(tmp_path):
	import os
	import time

	os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
	QtWidgets = pytest.importorskip("PySide6.QtWidgets")
	from gxbake.gui.material_maps import MaterialMapsWindow

	app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

	def pump(cond, timeout=20):
		end = time.time() + timeout
		while time.time() < end and not cond():
			app.processEvents()
			time.sleep(0.01)
		return cond()

	w = MaterialMapsWindow(str(tmp_path / "out"))
	w.add_paths([PARITY / "height.png"])
	assert pump(lambda: w.result is not None and "normal" in w.result)
	w.result = None
	w.nmo_widgets[("normal", "strength")].slider.setValue(400)
	assert pump(lambda: w.result is not None)
	w.gx.setChecked(True)
	w.export()
	assert pump(lambda: "Exported" in w.status.text())
	assert (tmp_path / "out" / "height.tpl").is_file()
	w.mode.setCurrentIndex(2)
	w.set_source("photo", PARITY / "colour.png")
	w.result = None
	assert pump(lambda: w.result is not None and "roughness" in w.result)
	s = w.settings()
	w.reset()
	w.apply_settings(s)
	assert w.settings() == s
	w.close()


# -- 3D preview and glTF ----------------------------------------------------------------------------


@pytest.mark.parametrize("axis", [0, 1])
def test_render_lights_the_side_facing_the_light(axis):
	"""One dome across the texture on a plane facing the camera, light only from screen right (or up):
	that half of the dome must be the brighter one, so the tangent frame and the OpenGL convention agree."""
	from gxbake.core import matpreview as mp

	n = 64
	y, x = np.mgrid[0:n, 0:n]
	h = np.sqrt(np.clip(1 - ((x - 31.5) ** 2 + (y - 31.5) ** 2) / 31 ** 2, 0, 1)).astype(np.float32)
	nrm = matgen.encode_normals(matgen.normals_from_height(h, 2, "central", "replicate"))
	env = np.zeros((64, 128, 3), np.float32)
	d = mp._equirect_dirs(128, 64)
	env[d[..., axis] > 0.8] = 3.0
	img = mp.render({"normal": nrm, "roughness": np.ones((n, n), np.float32)}, "plane", 128, mp.Environment(env),
		yaw=0, pitch=90, ss=1, background=False).astype(float).mean(-1)
	core = img[30:98, 30:98]	# inside the plane
	if axis == 0:
		lo, hi = core[:, :34].mean(), core[:, 34:].mean()	# left, right
	else:
		hi, lo = core[:34].mean(), core[34:].mean()	# top, bottom
	assert hi > lo + 8, (lo, hi)


@pytest.mark.parametrize("shape", ["sphere", "cube", "plane"])
def test_render_shapes(shape):
	from gxbake.core import matpreview as mp

	m = matgen.generate(_photo(64), matgen.GenOptions())
	img = mp.render(m.maps, shape, 64, ss=1)
	assert img.shape == (64, 64, 3) and img.dtype == np.uint8 and img.std() > 5
	ms = nm.generate(PARITY / "height.png")
	assert mp.render(mp.maps_from_mapset(ms), shape, 48, ss=2).shape == (48, 48, 3)


@pytest.mark.parametrize("shape", ["sphere", "cube", "plane"])
def test_glb_round_trips_through_the_gltf_reader(tmp_path, shape):
	from gxbake.core import matpreview as mp

	m = matgen.generate(_photo(32), matgen.GenOptions())
	path = mp.write_glb(m.maps, tmp_path / "m.glb", shape, "stone")
	data = path.read_bytes()
	assert data[:4] == b"glTF" and struct_len(data) == len(data)
	mats = pbr.load_gltf(path)
	assert len(mats) == 1 and {"albedo", "normal", "roughness", "metallic", "ao"} <= set(mats[0].maps)
	assert np.abs(mats[0].maps["roughness"] - m.maps["roughness"]).max() < 2 / 255
	doc = json.loads(data[20:20 + int.from_bytes(data[12:16], "little")])
	pos = doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
	assert pos["count"] > 3 and len(pos["min"]) == 3


def struct_len(data: bytes) -> int:
	return int.from_bytes(data[8:12], "little")


def test_cli_render_and_glb(tmp_path):
	from gxbake.cli import main

	assert main(["material", str(PARITY / "colour.png"), "-o", str(tmp_path), "--render", "sphere", "--render", "cube",
		"--glb", "plane", "--render-size", "64", "--gamma", "1.3"]) == 0
	names = {f.name for f in tmp_path.iterdir()}
	assert {"colour_sphere.png", "colour_cube.png", "colour.glb"} <= names
	assert main(["maps", str(PARITY / "height.png"), "-o", str(tmp_path / "m"), "--render", "plane", "--render-size", "64"]) == 0
	assert (tmp_path / "m" / "height_plane.png").is_file()
