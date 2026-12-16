"""VBF archives (vbf-fs layout), on archives packed here and on one built byte by byte."""

import hashlib
import os
import struct
import zlib

import pytest

from gxbake import cli
from gxbake.core import archives, vbf


def _quiet(*_):
	pass


def _hand_built(files: list[tuple[str, list[tuple[str, bytes]]]]) -> bytes:
	"""A VBF written straight from the layout, independent of vbf.pack. Each file is
	(path, [(kind, block bytes)...]) with kind 'z' (compress), 's' (store full) or 'p' (store short)."""
	names = b"".join(p.encode() + b"\0" for p, _ in files)
	sizes, stored, rows, start, noff = [], [], [], 0, 0
	nblocks = sum(len(b) for _, b in files)
	header_len = 16 + len(files) * 48 + 4 + len(names) + 2 * nblocks
	off = header_len
	for path, blocks in files:
		size = 0
		data_off = off
		for kind, raw in blocks:
			size += len(raw)
			if kind == "z":
				c = zlib.compress(raw, 9)
				sizes.append(len(c))
			else:
				c = raw
				sizes.append(0 if kind == "s" else len(raw))
			stored.append(c)
			off += len(c)
		rows.append((start, size, data_off, noff))
		start += len(blocks)
		noff += len(path) + 1
	header = b"SRYK" + struct.pack("<IQ", header_len, len(files))
	header += b"".join(hashlib.md5(p.encode()).digest() for p, _ in files)
	header += b"".join(struct.pack("<IIQQQ", s, 0, n, o, no) for s, n, o, no in rows)
	header += struct.pack("<I", len(names) + 4) + names
	header += struct.pack(f"<{nblocks}H", *sizes)
	assert len(header) == header_len
	return header + b"".join(stored) + hashlib.md5(header).digest()


def _tree(root, files: dict[str, bytes]):
	for rel, data in files.items():
		p = root / rel
		p.parent.mkdir(parents=True, exist_ok=True)
		p.write_bytes(data)


def test_reads_a_hand_built_archive(tmp_path):
	full = bytes(range(256)) * 256	# 64 KiB, compresses
	noise = os.urandom(vbf.BLOCK_SIZE)	# 64 KiB, does not compress: stored
	tail = b"tail!"
	arc_path = tmp_path / "hand.vbf"
	arc_path.write_bytes(_hand_built([
		("data/a.bin", [("z", full), ("s", noise), ("p", tail)]),
		("readme.txt", [("z", b"hello " * 100)]),
		("empty", []),
	]))
	arc = vbf.read(arc_path)
	assert arc.header_hash_ok and arc.block_total == 4
	assert [e.path for e in arc.entries] == ["data/a.bin", "readme.txt", "empty"]
	a = arc.find("data/a.bin")
	assert [b.kind for b in a.blocks] == [vbf.ZLIB, vbf.STORED, vbf.PARTIAL]
	assert vbf.read_entry(arc, a) == full + noise + tail
	assert vbf.read_entry(arc, arc.find("README.TXT")) == b"hello " * 100
	assert vbf.read_entry(arc, arc.find("empty")) == b""
	assert all(e.hash_ok for e in arc.entries)
	# ranges cross block edges
	whole = full + noise + tail
	assert vbf.read_entry(arc, a, skip=65530, length=20) == whole[65530:65550]
	assert vbf.read_entry(arc, a, skip=len(whole) - 3) == b"il!"
	assert vbf.read_entry(arc, a, skip=10**9) == b""
	# raw: the stored bytes
	raw = vbf.read_entry(arc, a, raw=True)
	assert len(raw) == a.stored_size and zlib.decompress(raw[:a.blocks[0].stored]) == full


def test_pack_round_trip(tmp_path):
	src = tmp_path / "src"
	files = {
		"a.txt": b"abc" * 1000,
		"sub/dir/b.bin": os.urandom(3 * vbf.BLOCK_SIZE + 17),
		"sub/exact.bin": b"\0" * (2 * vbf.BLOCK_SIZE),
		"sub/empty.dat": b"",
	}
	_tree(src, files)
	out = tmp_path / "out.vbf"
	vbf.pack(out, vbf.collect([src], base=src), log=_quiet)
	arc = vbf.read(out)
	assert sorted(e.path for e in arc.entries) == sorted(files)
	hashes = [e.hash for e in arc.entries]
	assert hashes == sorted(hashes)	# hash order by default
	for e in arc.entries:
		assert vbf.read_entry(arc, e) == files[e.path]
	assert arc.find("sub/exact.bin").stored_size < 1000	# zeros compress

	dest = tmp_path / "unpacked"
	assert vbf.unpack(out, dest, log=_quiet) == len(files)
	for rel, data in files.items():
		assert (dest / rel).read_bytes() == data

	# repack the unpacked tree: same contents, byte-identical archive
	again = tmp_path / "again.vbf"
	vbf.pack(again, vbf.collect([dest], base=dest), log=_quiet)
	assert again.read_bytes() == out.read_bytes()


def test_pack_keeps_given_paths_and_order(tmp_path, monkeypatch):
	monkeypatch.chdir(tmp_path)
	_tree(tmp_path, {"game/z.txt": b"z", "game/a.txt": b"a"})
	vbf.pack(tmp_path / "x.vbf", vbf.collect([tmp_path / "game" / "z.txt", tmp_path / "game" / "a.txt"], base=tmp_path),
		sort=False, log=_quiet)
	assert [e.path for e in vbf.read(tmp_path / "x.vbf").entries] == ["game/z.txt", "game/a.txt"]
	from pathlib import Path
	assert [n for _, n in vbf.collect([Path("game")])] == ["game/a.txt", "game/z.txt"]


def test_rejects_bad_archives(tmp_path):
	src = tmp_path / "f.txt"
	src.write_bytes(b"payload" * 50)
	good = tmp_path / "g.vbf"
	vbf.pack(good, [(src, "f.txt")], log=_quiet)
	data = bytearray(good.read_bytes())

	bad = tmp_path / "sig.vbf"
	bad.write_bytes(b"XXXX" + data[4:])
	with pytest.raises(vbf.VBFError, match="SRYK"):
		vbf.read(bad)

	data[-1] ^= 0xFF	# header checksum
	bad.write_bytes(data)
	with pytest.raises(vbf.VBFError, match="checksum"):
		vbf.read(bad)
	arc = vbf.read(bad, verify=False)
	assert not arc.header_hash_ok and vbf.read_entry(arc, arc.entries[0]) == b"payload" * 50

	with pytest.raises(vbf.VBFError, match="twice"):
		vbf.collect([src, src])


def test_extract_command_and_archive_listing(tmp_path):
	_tree(tmp_path / "src", {"maps/m.txt": b"map", "x.bin": b"\1\2\3"})
	arc = tmp_path / "data.vbf"
	vbf.pack(arc, vbf.collect([tmp_path / "src"], base=tmp_path / "src"), log=_quiet)
	assert sorted(m.name for m in archives.members(arc)) == ["maps/m.txt", "x.bin"]
	assert archives.read_member(arc, "MAPS/M.TXT") == b"map"
	assert archives.extract(arc, tmp_path / "ex", ["maps/*"], log=_quiet) == 1
	assert (tmp_path / "ex" / "maps" / "m.txt").read_bytes() == b"map"


def test_vbf_cli(tmp_path, capsys):
	src = tmp_path / "src"
	_tree(src, {"a/b.txt": b"0123456789", "c.txt": b"c"})
	arc = tmp_path / "t.vbf"
	assert cli.main(["vbf", "pack", str(arc), str(src), "--base", str(src)]) == 0
	capsys.readouterr()

	assert cli.main(["vbf", "dump", str(arc)]) == 0
	out = capsys.readouterr().out
	assert "Header checksum: ok" in out and "- a/b.txt (10b" in out

	assert cli.main(["vbf", "dump", str(arc), "-f", "tsv"]) == 0
	assert "c.txt\t1\t" in capsys.readouterr().out

	assert cli.main(["vbf", "tree", str(arc)]) == 0
	tree = capsys.readouterr().out.splitlines()
	assert tree[1:] == ["├── a/", "│   └── b.txt", "└── c.txt"]

	o = tmp_path / "b.txt"
	assert cli.main(["vbf", "extract", str(arc), "a/b.txt", "-o", str(o), "-s", "2", "-l", "3"]) == 0
	assert o.read_bytes() == b"234"
	assert cli.main(["vbf", "extract", str(arc), "nope"]) == 1

	assert cli.main(["vbf", "unpack", str(arc)]) == 0
	assert (tmp_path / "t" / "a" / "b.txt").read_bytes() == b"0123456789"
	assert cli.main(["extract", str(arc), "-o", str(tmp_path / "e")]) == 0
	assert (tmp_path / "e" / "c.txt").read_bytes() == b"c"
