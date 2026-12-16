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


def test_little_endian_by_spec_and_port_contract(tmp_path):
	from gxbake.core import media

	assert byteorder.check_bytes("x.mdl", b"IDST" + bytes(300)).order == byteorder.LITTLE_SPEC
	pcm = np.zeros(4800 * 2, "<i2").tobytes()
	media._write_gcpcm(pcm, tmp_path / "a.gcpcm", log=lambda s: None)
	f = byteorder.check_file(tmp_path / "a.gcpcm", "a.gcpcm")
	assert f.ok and f.order == byteorder.LITTLE_PORT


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
