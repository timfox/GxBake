"""VBF archives ("SRYK" signature): read, list, extract and pack.

The layout and rules follow vbf-fs by Le Tuan (michivi), BSD-3-Clause, see
THIRD_PARTY_NOTICES.md:

	header:
		"SRYK", u32 header length, u64 file count
		file count x 16-byte MD5 of each archive path
		file count x entry: u32 first block, u32 0, u64 size, u64 data offset, u64 name offset
		u32 name table length (itself included), then NUL-terminated paths
		one u16 per 64 KiB data block, every entry's blocks in entry order
	data blocks
	16-byte MD5 of the header

A block's u16 is its stored length: 0 is a full 64 KiB block stored as is, the
length of the entry's last, short block is that block stored as is, and any
other length is a zlib stream that inflates to the block. All integers are
little-endian. Paths use forward slashes.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Iterator

SIGNATURE = b"SRYK"
BLOCK_SIZE = 65536
HASH_SIZE = 16
ENTRY_SIZE = 32

# block kinds
STORED = "stored"	# a full block kept as is (u16 0)
PARTIAL = "partial"	# the entry's short last block kept as is
ZLIB = "zlib"	# a zlib-compressed block


def path_hash(path: str) -> bytes:
	return hashlib.md5(path.encode("utf-8")).digest()


def block_count(size: int) -> int:
	return (size + BLOCK_SIZE - 1) // BLOCK_SIZE


@dataclass
class Block:
	offset: int	# absolute, in the archive
	kind: str
	stored: int	# bytes in the archive
	size: int	# bytes once decoded


@dataclass
class Entry:
	path: str
	size: int
	offset: int
	start_block: int
	name_offset: int
	hash: bytes
	blocks: list[Block] = field(default_factory=list)

	@property
	def stored_size(self) -> int:
		return sum(b.stored for b in self.blocks)

	@property
	def hash_ok(self) -> bool:
		return self.hash == path_hash(self.path)


@dataclass
class Archive:
	path: Path
	header_length: int
	block_total: int
	entries: list[Entry]
	header_hash_ok: bool

	def find(self, name: str) -> Entry | None:
		"""An entry by exact path, else by case-insensitive path (backslashes taken as slashes)."""
		name = name.replace("\\", "/").strip("/")
		want = path_hash(name)
		for e in self.entries:
			if e.hash == want and e.path == name:
				return e
		low = name.lower()
		return next((e for e in self.entries if e.path.lower() == low), None)


class VBFError(ValueError):
	pass


def is_vbf(head: bytes) -> bool:
	return head[:4] == SIGNATURE


def _decode_name(raw: bytes) -> str:
	try:
		return raw.decode("utf-8")
	except UnicodeDecodeError:
		return raw.decode("latin-1")


def read(path: Path, verify: bool = True) -> Archive:
	"""Read the header. With verify, a header whose MD5 does not match the archive's last
	16 bytes is refused (vbf-fs refuses it too); without, it is read and flagged."""
	path = Path(path)
	with path.open("rb") as f:
		head = f.read(16)
		if len(head) < 16 or not is_vbf(head):
			raise VBFError(f"{path.name}: not a VBF archive (no SRYK signature)")
		header_len, count = struct.unpack_from("<IQ", head, 4)
		f.seek(0, os.SEEK_END)
		file_len = f.tell()
		if header_len < 16 + count * (HASH_SIZE + ENTRY_SIZE) + 4 or header_len + HASH_SIZE > file_len:
			raise VBFError(f"{path.name}: VBF header length {header_len} does not fit {count} files in {file_len} bytes")
		f.seek(file_len - HASH_SIZE)
		trailer = f.read(HASH_SIZE)
		f.seek(0)
		header = f.read(header_len)
	hash_ok = hashlib.md5(header).digest() == trailer
	if verify and not hash_ok:
		raise VBFError(f"{path.name}: VBF header checksum does not match (corrupted header, or not a VBF archive)")

	pos = 16
	hashes = [header[pos + i * HASH_SIZE:pos + (i + 1) * HASH_SIZE] for i in range(count)]
	pos += count * HASH_SIZE
	raw_entries = [struct.unpack_from("<IIQQQ", header, pos + i * ENTRY_SIZE) for i in range(count)]
	pos += count * ENTRY_SIZE
	(names_len,) = struct.unpack_from("<I", header, pos)
	if names_len < 4 or pos + names_len > header_len:
		raise VBFError(f"{path.name}: VBF name table runs past the header")
	names = header[pos + 4:pos + names_len]
	pos += names_len
	total_blocks = sum(block_count(e[2]) for e in raw_entries)
	if pos + 2 * total_blocks != header_len:
		raise VBFError(f"{path.name}: VBF header is {header_len} bytes, its tables need {pos + 2 * total_blocks}")
	sizes = struct.unpack_from(f"<{total_blocks}H", header, pos)

	entries = []
	for (start, _pad, size, offset, name_off), h in zip(raw_entries, hashes):
		end = names.find(b"\0", name_off)
		name = _decode_name(names[name_off:end if end >= 0 else len(names)])
		n = block_count(size)
		if start + n > total_blocks:
			raise VBFError(f"{path.name}: {name}: blocks {start}..{start + n} past the table's {total_blocks}")
		tail = size % BLOCK_SIZE
		blocks, off = [], offset
		for i, s in enumerate(sizes[start:start + n]):
			last = i == n - 1
			out = tail if last and tail else BLOCK_SIZE
			if s == 0:
				blk = Block(off, STORED, BLOCK_SIZE, BLOCK_SIZE)
			elif last and s == tail:
				blk = Block(off, PARTIAL, s, s)
			else:
				blk = Block(off, ZLIB, s, out)
			blocks.append(blk)
			off += blk.stored
		entries.append(Entry(name, size, offset, start, name_off, h, blocks))
	return Archive(path, header_len, total_blocks, entries, hash_ok)


def iter_entry(arc: Archive, entry: Entry, skip: int = 0, length: int | None = None,
		raw: bool = False, f: BinaryIO | None = None) -> Iterator[bytes]:
	"""The entry's bytes in pieces. skip/length select a range: of the decoded file, or with
	raw of the stored bytes (compressed blocks left compressed), as vbf-fs does."""
	total = entry.stored_size if raw else entry.size
	skip = min(max(skip, 0), total)
	length = total - skip if length is None else min(max(length, 0), total - skip)
	if length == 0:
		return
	own = f is None
	if own:
		f = arc.path.open("rb")
	try:
		if raw:
			f.seek(entry.offset + skip)
			left = length
			while left:
				chunk = f.read(min(left, 1 << 20))
				if not chunk:
					raise VBFError(f"{arc.path.name}: {entry.path}: data truncated")
				left -= len(chunk)
				yield chunk
			return
		first = skip // BLOCK_SIZE
		cut = skip - first * BLOCK_SIZE
		left = length
		for blk in entry.blocks[first:]:
			if not left:
				break
			f.seek(blk.offset)
			data = f.read(blk.stored)
			if len(data) != blk.stored:
				raise VBFError(f"{arc.path.name}: {entry.path}: data truncated")
			if blk.kind == ZLIB:
				try:
					data = zlib.decompress(data)
				except zlib.error as exc:
					raise VBFError(f"{arc.path.name}: {entry.path}: corrupted compressed block at {blk.offset}: {exc}") from None
				if len(data) != blk.size:
					raise VBFError(f"{arc.path.name}: {entry.path}: block at {blk.offset} inflates to {len(data)} bytes, not {blk.size}")
			if cut:
				data, cut = data[cut:], 0
			if len(data) > left:
				data = data[:left]
			left -= len(data)
			yield data
	finally:
		if own:
			f.close()


def read_entry(arc: Archive, entry: Entry, skip: int = 0, length: int | None = None, raw: bool = False) -> bytes:
	return b"".join(iter_entry(arc, entry, skip, length, raw))


def safe_relpath(name: str) -> Path | None:
	parts = [p for p in name.replace("\\", "/").split("/") if p not in ("", ".", "..")]
	if parts and len(parts[0]) == 2 and parts[0][1] == ":":	# a drive letter
		parts = parts[1:]
	return Path(*parts) if parts else None


def unpack(path: Path, out_dir: Path, patterns: list[str] | None = None, log=print) -> int:
	"""Write every entry (or those matching a glob) under out_dir. Returns the count."""
	arc = read(Path(path))
	out_dir = Path(out_dir)
	count = 0
	with arc.path.open("rb") as f:
		for e in arc.entries:
			if patterns and not any(fnmatch.fnmatch(e.path.lower(), p.lower()) for p in patterns):
				continue
			rel = safe_relpath(e.path)
			if rel is None:
				log(f"skipped an entry with an empty path ({e.size} bytes)")
				continue
			dest = out_dir / rel
			dest.parent.mkdir(parents=True, exist_ok=True)
			with dest.open("wb") as out:
				for chunk in iter_entry(arc, e, f=f):
					out.write(chunk)
			count += 1
	log(f"unpacked {count} files from {arc.path.name} to {out_dir}")
	return count


# -- packing ----------------------------------------------------------------------------------------

def vbf_path(name: str) -> str:
	"""An OS path as an archive path: forward slashes, no leading or trailing slash, no . parts."""
	parts = [p for p in name.replace("\\", "/").split("/") if p not in ("", ".")]
	if ".." in parts:
		raise VBFError(f"{name}: archive paths cannot contain '..'")
	return "/".join(parts)


def collect(inputs: list[Path], base: Path | None = None) -> list[tuple[Path, str]]:
	"""Files to pack, recursively, as (file, archive path). The archive path is the path as
	given (like vbf-fs), or relative to base when one is given."""
	out = []
	for p in inputs:
		p = Path(p)
		if not p.exists():
			raise VBFError(f"{p}: does not exist")
		files = sorted(q for q in p.rglob("*") if q.is_file()) if p.is_dir() else [p]
		for q in files:
			if base is not None:
				try:
					rel = q.resolve().relative_to(Path(base).resolve()).as_posix()
				except ValueError:
					raise VBFError(f"{q}: is not under {base}") from None
			else:
				rel = q.as_posix()
			name = vbf_path(rel)
			if not name:
				raise VBFError(f"{q}: empty archive path")
			out.append((q, name))
	seen: dict[str, Path] = {}
	for q, name in out:
		if name in seen:
			raise VBFError(f"{name}: given twice ({seen[name]} and {q})")
		seen[name] = q
	return out


def pack(dest: Path, files: list[tuple[Path, str]], level: int = 9, sort: bool = True, log=print) -> Archive:
	"""Write a VBF archive of (file, archive path) pairs. Each 64 KiB block is zlib-compressed at
	the given level and kept compressed only when that is smaller. Entries are written in path
	hash order unless sort is False (then in the given order, as vbf-fs does)."""
	items = [(Path(f), vbf_path(n), Path(f).stat().st_size) for f, n in files]
	if sort:
		items.sort(key=lambda t: path_hash(t[1]))
	names = [n.encode("utf-8") for _, n, _ in items]
	name_offsets, off = [], 0
	for n in names:
		name_offsets.append(off)
		off += len(n) + 1
	names_len = off + 4
	blocks_total = sum(block_count(s) for _, _, s in items)
	count = len(items)
	header_len = 16 + count * (HASH_SIZE + ENTRY_SIZE) + names_len + 2 * blocks_total
	if header_len > 0xFFFFFFFF:
		raise VBFError("too many files for one VBF header")

	dest = Path(dest)
	block_sizes: list[int] = []
	entry_rows = []
	with dest.open("w+b") as out:
		out.write(b"\0" * header_len)
		pos = header_len
		for (src, name, size), noff in zip(items, name_offsets):
			start = len(block_sizes)
			data_off = pos
			read_total = 0
			with src.open("rb") as f:
				while True:
					chunk = f.read(BLOCK_SIZE)
					if not chunk:
						break
					read_total += len(chunk)
					comp = zlib.compress(chunk, level)
					if len(comp) < len(chunk):
						block_sizes.append(len(comp))
						out.write(comp)
						pos += len(comp)
					else:
						block_sizes.append(len(chunk) if len(chunk) < BLOCK_SIZE else 0)
						out.write(chunk)
						pos += len(chunk)
			if read_total != size or len(block_sizes) - start != block_count(size):
				raise VBFError(f"{src}: changed size while being packed")
			entry_rows.append((start, size, data_off, noff))

		header = bytearray()
		header += SIGNATURE + struct.pack("<IQ", header_len, count)
		for _, name, _ in items:
			header += path_hash(name)
		for start, size, data_off, noff in entry_rows:
			header += struct.pack("<IIQQQ", start, 0, size, data_off, noff)
		header += struct.pack("<I", names_len)
		for n in names:
			header += n + b"\0"
		header += struct.pack(f"<{blocks_total}H", *block_sizes)
		assert len(header) == header_len
		out.seek(0)
		out.write(header)
		out.seek(0, os.SEEK_END)
		out.write(hashlib.md5(header).digest())
	arc = read(dest)
	stored = sum(e.stored_size for e in arc.entries)
	raw = sum(e.size for e in arc.entries)
	log(f"packed {count} files into {dest.name}: {raw} bytes stored in {stored} ({blocks_total} blocks)")
	return arc


# -- listing ----------------------------------------------------------------------------------------

def dump_lines(arc: Archive) -> list[str]:
	out = [
		f"Archive: {arc.path.name}",
		f"Header size: {arc.header_length}",
		f"Header checksum: {'ok' if arc.header_hash_ok else 'MISMATCH'}",
		f"Blocks: {arc.block_total}",
		f"Files: {len(arc.entries)}",
	]
	for e in arc.entries:
		kinds = {k: sum(1 for b in e.blocks if b.kind == k) for k in (ZLIB, STORED, PARTIAL)}
		desc = ", ".join(f"{v} {k}" for k, v in kinds.items() if v) or "empty"
		flag = "" if e.hash_ok else " [path hash mismatch]"
		out.append(f"- {e.path} ({e.size}b, {e.stored_size}b stored at {e.offset}; {desc}){flag}")
	return out


def tsv_lines(arc: Archive) -> list[str]:
	return [f"{e.path}\t{e.size}\t{e.stored_size}\t{e.offset}" for e in arc.entries]


def tree_lines(arc: Archive) -> list[str]:
	"""The paths as a folder tree, folders first, each level sorted by name."""
	root: dict = {}
	for e in arc.entries:
		node = root
		parts = [p for p in e.path.split("/") if p]
		for p in parts[:-1]:
			node = node.setdefault(p + "/", {})
		if parts:
			node[parts[-1]] = None

	lines = [arc.path.name]

	def walk(node: dict, prefix: str) -> None:
		keys = sorted(node, key=lambda k: (not k.endswith("/"), k.lower()))
		for i, k in enumerate(keys):
			last = i == len(keys) - 1
			lines.append(prefix + ("└── " if last else "├── ") + k)
			if node[k] is not None:
				walk(node[k], prefix + ("    " if last else "│   "))

	walk(root, "")
	return lines
