"""Big-endian enforcement: a source scan for host-order and stray little-endian writes,
plus header checks on what the GameCube-native writers produce."""

from __future__ import annotations

import ast
import struct
from pathlib import Path

import numpy as np
import pytest

from gxbake.core import byteorder

SRC = Path(__file__).resolve().parents[1] / "gxbake"
STRUCT_FNS = {"pack", "pack_into", "unpack", "unpack_from", "iter_unpack", "calcsize", "Struct"}
WRITE_FNS = {"pack", "pack_into", "Struct"}
MULTIBYTE = {"int16", "uint16", "int32", "uint32", "int64", "uint64", "float16", "float32", "float64",
	"short", "ushort", "intc", "uintc", "half", "single", "double", "int_", "uint"}


def _literal_prefix(node: ast.AST) -> str | None:
	"""The leading text of a format argument: a str, an f-string or a `"..." % x`."""
	if isinstance(node, ast.Constant) and isinstance(node.value, str):
		return node.value
	if isinstance(node, ast.JoinedStr) and node.values and isinstance(node.values[0], ast.Constant):
		return str(node.values[0].value)
	if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
		return _literal_prefix(node.left)
	if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
		return _literal_prefix(node.left)
	return None


def _scan(path: Path, root: Path = SRC) -> list[str]:
	rel = path.relative_to(root).as_posix()
	le_ok = path.name in byteorder.LE_SPEC_WRITERS
	tree = ast.parse(path.read_text(encoding="utf-8"))
	out = []
	for node in ast.walk(tree):
		if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
			continue
		f = node.func
		where = f"{rel}:{node.lineno}"
		# struct.<fn>(fmt, ...)
		if isinstance(f.value, ast.Name) and f.value.id == "struct" and f.attr in STRUCT_FNS and node.args:
			fmt = _literal_prefix(node.args[0])
			if fmt is None:
				continue
			if fmt[:1] not in "<>!":
				out.append(f"{where}: struct.{f.attr}({fmt!r}) uses host byte order; say '>' (GameCube) or '<' (PC spec)")
			elif fmt[0] == "<" and f.attr in WRITE_FNS and not le_ok:
				out.append(f"{where}: little-endian struct.{f.attr}({fmt!r}) in a GameCube writer; use '>' "
					"(or list the module in byteorder.LE_SPEC_WRITERS with the spec that makes it little-endian)")
		# int.to_bytes(n, "little")
		if f.attr == "to_bytes" and not le_ok:
			for a in list(node.args[1:]) + [k.value for k in node.keywords if k.arg == "byteorder"]:
				if isinstance(a, ast.Constant) and a.value == "little":
					out.append(f"{where}: to_bytes(..., 'little') in a GameCube writer")
		# x.astype("<u2").tobytes(), np.asarray(x, "<f4").tobytes(), x.astype(np.int16).tobytes()
		if f.attr == "tobytes" and isinstance(f.value, ast.Call):
			inner = f.value
			args = list(inner.args[1:] if isinstance(inner.func, ast.Attribute) and inner.func.attr in ("asarray", "array", "frombuffer", "ascontiguousarray") else inner.args)
			args += [k.value for k in inner.keywords if k.arg == "dtype"]
			for a in args:
				s = _literal_prefix(a)
				if s is not None:
					order, code = (s[0], s[1:]) if s[:1] in "<>|=" else ("=", s)
					if code[:1] in ("u", "i", "f") and code[1:] not in ("1", ""):
						if order == "<" and not le_ok:
							out.append(f"{where}: little-endian numpy dtype {s!r} written in a GameCube writer")
						elif order == "=":
							out.append(f"{where}: .tobytes() of host-order dtype {s!r}; use byteorder.be_array() or a '>' dtype")
				elif isinstance(a, ast.Attribute) and a.attr in MULTIBYTE:
					out.append(f"{where}: .tobytes() of host-order dtype {a.attr!r}; use byteorder.be_array() or a '>' dtype")
	return out


def test_no_host_order_or_stray_little_endian_writes():
	problems = []
	for path in sorted(SRC.rglob("*.py")):
		problems += _scan(path)
	assert not problems, "byte-order rule broken:\n" + "\n".join(problems)


def test_scanner_catches_each_kind(tmp_path, monkeypatch):
	bad = tmp_path / "probe.py"
	monkeypatch.setattr(byteorder, "LE_SPEC_WRITERS", {})
	code = "\n".join([
		"import struct, numpy as np",
		"a = struct.pack('HI', 1, 2)",	# host order
		"b = struct.pack('<I', 1)",	# little-endian write
		"c = x.astype('<u2').tobytes()",
		"d = x.astype(np.int16).tobytes()",
		"e = x.astype('i4').tobytes()",
		"f = (1).to_bytes(2, 'little')",
		"g = struct.unpack_from('<I', b, 0)",	# reading a PC source: fine
		"h = x.astype('>u2').tobytes()",	# fine
		"i = x.astype(np.uint8).tobytes()",	# fine
	])
	bad.write_text(code)
	found = _scan(bad, tmp_path)
	assert [int(p.split(":")[1]) for p in found] == [2, 3, 4, 5, 6, 7]


def test_le_allowlist_names_real_modules():
	names = {p.name for p in (SRC / "core").glob("*.py")}
	assert set(byteorder.LE_SPEC_WRITERS) <= names


def test_be_helpers_refuse_other_orders():
	assert byteorder.pack(">HI", 1, 2) == b"\x00\x01\x00\x00\x00\x02"
	for bad in ("<HI", "HI", "=HI", "@HI", "!HI"):
		with pytest.raises(ValueError):
			byteorder.pack(bad, 1, 2)
	with pytest.raises(ValueError):
		byteorder.Be("<I")
	assert byteorder.be_array(np.array([0x1234], np.uint16), "u2") == b"\x12\x34"
	assert byteorder.be_array(np.array([1.0], np.float32), "<f4") == struct.pack(">f", 1.0)


# -- the writers' output -----------------------------------------------------------------------------

def _swap32(b: bytes, *offsets: int) -> bytes:
	out = bytearray(b)
	for o in offsets:
		out[o:o + 4] = out[o:o + 4][::-1]
	return bytes(out)


def _swap16(b: bytes, *offsets: int) -> bytes:
	out = bytearray(b)
	for o in offsets:
		out[o:o + 2] = out[o:o + 2][::-1]
	return bytes(out)


@pytest.fixture(scope="module")
def outputs() -> dict[str, bytes]:
	from gxbake.core import dspadpcm, gct, gxtex, squeeze, thp, tpl, vertpack, yaz0
	from tests import fixtures
	from tests.test_budget import entry
	from tests.test_slim import animated_model

	yy, xx = np.mgrid[:16, :16]
	rgba = np.stack([xx * 16, yy * 16, (xx + yy) * 8, np.full_like(xx, 255)], -1).astype(np.uint8)
	im = tpl.TplImage([gxtex.encode(rgba, "RGB5A3")])
	x = (np.sin(np.arange(4000) / 9) * 12000).astype(np.int16)
	skins = squeeze.studio_skins(fixtures.studio([("skin", 0, 32, 32), ("arm", 0, 64, 32)]))
	return {
		"a.tpl": tpl.write_tpl([im]),
		"a.bti": tpl.write_bti(im),
		"a.gct": gct.write_gct([entry("a", 32, 32), entry("b", 64, 64)]),
		"a.gsk": squeeze.write_skin_pack(skins),
		"a.gsv": vertpack.write_vertex_pack(animated_model()),
		"a.thp": thp.write_thp([thp.encode_jpeg(rgba[..., :3], 80)] * 3, 24.0, 16, 16, None),
		"a.dsp": dspadpcm.encode(x, 32000).to_dsp(),
		"a.yaz0": yaz0.compress(b"GameCube " * 200),
	}


def test_writer_outputs_are_big_endian(outputs):
	assert len(outputs) == 8
	for name, data in outputs.items():
		f = byteorder.check_bytes(name, data)
		assert f.ok and f.order == byteorder.BIG, str(f)


def test_byte_swapped_headers_are_caught(outputs):
	assert not byteorder.check_bytes("a.tpl", _swap32(outputs["a.tpl"], 0)).ok
	assert not byteorder.check_bytes("a.bti", _swap16(_swap32(outputs["a.bti"], 28), 2, 4)).ok
	assert not byteorder.check_bytes("a.gct", _swap32(outputs["a.gct"], 4)).ok
	assert not byteorder.check_bytes("a.gsk", _swap32(outputs["a.gsk"], 4, 8)).ok
	assert not byteorder.check_bytes("a.gsv", _swap32(outputs["a.gsv"], 4)).ok
	assert not byteorder.check_bytes("a.thp", _swap32(outputs["a.thp"], 4)).ok
	assert not byteorder.check_bytes("a.dsp", _swap32(outputs["a.dsp"], 0, 4, 8)).ok
	assert not byteorder.check_bytes("a.yaz0", _swap32(outputs["a.yaz0"], 4)).ok
	f = byteorder.check_bytes("a.dsp", _swap32(outputs["a.dsp"], 0, 4, 8))
	assert "little-endian" in f.message


def test_little_endian_by_spec_and_legacy_media(tmp_path):
	from gxbake.core import media

	assert byteorder.check_bytes("x.mdl", b"IDST" + bytes(300)).order == byteorder.LITTLE_SPEC
	pcm = np.arange(-4800, 4800, dtype="<i2").tobytes()
	big = media.gcpcm_bytes(pcm)
	f = byteorder.check_bytes("a.gcpcm", big)
	assert f.ok and f.order == byteorder.BIG and big[:4] == b"GCPB"
	assert not byteorder.check_bytes("a.gcpcm", _swap32(big, 4, 12)).ok
	old = media.gcpcm_bytes(pcm, legacy=True)
	f = byteorder.check_bytes("a.gcpcm", old)
	assert f.ok and f.order == byteorder.LITTLE_LEGACY and old[:4] == b"GCPA"
	assert big[16:] == old[16:]	# samples are big-endian in both
	assert media.read_gcpcm_header(big)["bytes"] == media.read_gcpcm_header(old)["bytes"] == len(pcm)


def _bgra_frames(n: int, w: int, h: int) -> list[bytes]:
	rng = np.random.default_rng(3)
	base = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
	out = []
	for k in range(n):
		f = base.copy()
		f[8:16, 8 * k % w:8 * k % w + 8] = 255 - k * 20	# one changed 8x8 tile per frame
		out.append(f.tobytes())
	return out


def _expected_rgb565(bgra: bytes, w: int, h: int) -> "np.ndarray":
	px = np.frombuffer(bgra, np.uint8).reshape(h, w, 4).astype(np.uint16)
	return ((px[..., 2] >> 3) << 11) | ((px[..., 1] >> 2) << 5) | (px[..., 0] >> 3)


def _decode_gcvid(data: bytes) -> list["np.ndarray"]:
	"""A reference player: what the port's avi_gc.c does with GCV3 (and GCV2)."""
	from gxbake.core import media

	info = media.read_gcvid_header(data)
	w, h, n = info["width"], info["height"], info["frames"]
	o = ">" if info["version"] == 3 else "<"
	offs = struct.unpack_from(f"{o}{n}I", data, 28)
	base = 28 + 4 * n
	tex = np.zeros(w * h, np.uint16)	# GX tile order when gx_tiled, else linear
	frames = []
	for off in offs:
		p = base + off
		if data[p] == 0:
			tex[:] = np.frombuffer(data, o + "u2", w * h, p + 1)
		else:
			cnt = struct.unpack_from(o + "H", data, p + 1)[0]
			q = p + 3
			for _ in range(cnt):
				k = struct.unpack_from(o + "H", data, q)[0]
				t = np.frombuffer(data, o + "u2", 64, q + 2)
				tx, ty = k % (w // 8), k // (w // 8)
				if info["gx_tiled"]:	# 2 x 64-byte copies: blocks (TL, TR), then (BL, BR) one block row down
					blk = (ty * 2 * (w // 4) + tx * 2) * 16
					tex[blk:blk + 32] = t[:32]
					tex[blk + (w // 4) * 16:blk + (w // 4) * 16 + 32] = t[32:]
				else:
					lin = tex.reshape(h, w)
					lin[ty * 8:ty * 8 + 8, tx * 8:tx * 8 + 8] = t.reshape(8, 8)
				q += 2 + 128
		img = tex.reshape(h // 4, w // 4, 4, 4).transpose(0, 2, 1, 3).reshape(h, w) if info["gx_tiled"] else tex.reshape(h, w)
		frames.append(img.copy())
	return frames


@pytest.mark.parametrize("legacy", [False, True])
def test_gcvid_v3_is_big_endian_gx_tiled_and_decodes(legacy):
	from gxbake.core import media

	w, h = 64, 48
	src = _bgra_frames(5, w, h)
	data = media.encode_gcvid(src, w, h, legacy=legacy)
	info = media.read_gcvid_header(data)
	assert data[:4] == (b"GCV2" if legacy else b"GCV3")
	assert info["gx_tiled"] is (not legacy) and info["frames"] == 5
	f = byteorder.check_bytes("a.gcvid", data)
	assert f.ok and f.order == (byteorder.LITTLE_LEGACY if legacy else byteorder.BIG)
	for got, bgra in zip(_decode_gcvid(data), src):
		assert np.array_equal(got, _expected_rgb565(bgra, w, h))
	first = media.gcvid_first_frame(data)
	assert first.shape == (h, w, 4)
	if not legacy:
		assert not byteorder.check_bytes("a.gcvid", _swap32(data, 4, 8, 20)).ok
		# the keyframe is the GX_TF_RGB565 texture itself: the first 4x4 block is rows 0-3, columns 0-3
		block = np.frombuffer(data, ">u2", 16, 28 + 4 * 5 + 1).reshape(4, 4)
		assert np.array_equal(block, _expected_rgb565(src[0], w, h)[:4, :4])


def test_check_tree_and_enforce(tmp_path, outputs):
	(tmp_path / "media").mkdir()
	(tmp_path / "media" / "ok.dsp").write_bytes(outputs["a.dsp"])
	(tmp_path / "media" / "bad.dsp").write_bytes(_swap32(outputs["a.dsp"], 0, 4, 8))
	(tmp_path / "readme.txt").write_text("x")
	found = {f.path: f for f in byteorder.check_tree(tmp_path)}
	assert set(found) == {"media/ok.dsp", "media/bad.dsp"}
	assert found["media/ok.dsp"].ok and not found["media/bad.dsp"].ok
	byteorder.enforce([tmp_path / "media" / "ok.dsp"], tmp_path)
	with pytest.raises(byteorder.ByteOrderError):
		byteorder.enforce([tmp_path / "media" / "bad.dsp"], tmp_path)


def test_cli_endian_and_validate(tmp_path, outputs, capsys):
	from gxbake import cli
	from gxbake.core import audit

	(tmp_path / "media").mkdir()
	(tmp_path / "media" / "a.gct").write_bytes(outputs["a.gct"])
	assert cli.main(["endian", str(tmp_path), "--all"]) == 0
	assert "media/a.gct: ok (big)" in capsys.readouterr().out
	(tmp_path / "media" / "b.tpl").write_bytes(_swap32(outputs["a.tpl"], 0))
	assert cli.main(["endian", str(tmp_path)]) == 1
	assert "media/b.tpl: ERROR" in capsys.readouterr().out
	assert any("b.tpl" in e and "little-endian" in e for e in audit.validate_staged_tree(tmp_path))


def test_convert_refuses_a_swapped_output(tmp_path, monkeypatch):
	from PIL import Image

	from gxbake.core import gct
	from gxbake.core.project import Project, Settings

	rgba = np.zeros((32, 32, 4), np.uint8)
	rgba[..., 0], rgba[..., 3] = 200, 255
	Image.fromarray(rgba).save(tmp_path / "logo.png")
	proj = Project(Settings(cache_dir=str(tmp_path / "cache")))
	proj.add_path(tmp_path / "logo.png")
	good = proj.convert(proj.assets, tmp_path / "ok", log=lambda s: None)
	assert {w.rel for w in good} == {"media/textures.gct"}
	assert byteorder.check_file(tmp_path / "ok" / "media" / "textures.gct").ok

	real = gct.write_gct
	monkeypatch.setattr(gct, "write_gct", lambda entries: _swap32(real(entries), 4))	# a writer gone wrong
	with pytest.raises(byteorder.ByteOrderError, match="little-endian"):
		proj.convert(proj.assets, tmp_path / "bad", log=lambda s: None)
	assert not (tmp_path / "bad" / "media" / "textures.gct").exists()
