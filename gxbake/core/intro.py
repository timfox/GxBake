"""Startup intro bumpers: clips to .gcvid + .gcpcm and the engine's media/StartupVids.txt.

The port's player (engine/client/cl_video.c in xash3d-gc) reads
media/StartupVids.txt from the game folder, one path per line, and keeps only
lines ending in ``.avi``. For each it plays ``media/<name>.gcvid`` (and
``<name>.gcpcm`` audio) when no real AVI is there. Up to MAX_MOVIES (8) clips
play in order; when the last ends the menu opens. A playlist that exists but
names nothing disables the intro.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from . import media

PLAYLIST = "StartupVids.txt"
MAX_MOVIES = 8	# common/com_model.h
MAX_WIDTH, MAX_HEIGHT = 320, 240	# GC_AVI_UPLOAD_MAX_W/H in avi_gc.c
_NAME_OK = re.compile(r"^[a-z0-9_\-]+$")


@dataclass
class IntroClip:
	name: str
	source: Path | None = None
	video: Path | None = None
	audio: Path | None = None
	frames: int = 0
	bytes: int = 0

	def as_dict(self) -> dict:
		return {"name": self.name, "source": str(self.source) if self.source else None,
			"gcvid": str(self.video) if self.video else None, "gcpcm": str(self.audio) if self.audio else None,
			"frames": self.frames, "bytes": self.bytes}


@dataclass
class IntroResult:
	playlist: Path
	clips: list[IntroClip] = field(default_factory=list)

	def as_dict(self) -> dict:
		return {"playlist": str(self.playlist), "clips": [c.as_dict() for c in self.clips]}


def clip_name(source: Path | str) -> str:
	"""A playlist-safe name: lower case, spaces and dots to underscores (the parser splits on spaces)."""
	stem = Path(source).stem.lower()
	stem = re.sub(r"[^a-z0-9_\-]+", "_", stem).strip("_")
	return stem or "intro"


def check_name(name: str) -> str:
	if not _NAME_OK.match(name):
		raise ValueError(f"clip name {name!r}: use lower-case letters, digits, '_' and '-' only")
	return name


def read_playlist(gamedir: Path) -> list[str]:
	"""The clip names media/StartupVids.txt lists, in order, the way the engine reads it."""
	path = Path(gamedir) / "media" / PLAYLIST
	if not path.is_file():
		return []
	names = []
	for token in path.read_text(encoding="latin-1").split():
		if token.lower().endswith(".avi"):
			names.append(Path(token).stem)
	return names


def write_playlist(gamedir: Path, names: Iterable[str]) -> Path:
	"""Write media/StartupVids.txt. No names writes an empty file, which turns the intro off."""
	names = [check_name(n) for n in names]
	if len(names) > MAX_MOVIES:
		raise ValueError(f"{len(names)} clips: the engine plays at most {MAX_MOVIES}")
	if len(set(names)) != len(names):
		raise ValueError("a clip is listed twice")
	path = Path(gamedir) / "media" / PLAYLIST
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_text("".join(f"media/{n}.avi\n" for n in names), encoding="ascii", newline="\n")
	return path


def build(
	sources: list[Path],
	gamedir: Path,
	*,
	names: list[str] | None = None,
	width: int = media.GCVID_WIDTH,
	height: int = media.GCVID_HEIGHT,
	fps: int = media.GCVID_FPS_NUM,
	audio: bool = True,
	append: bool = False,
	ffmpeg: str | None = None,
	log: Callable[[str], None] = print,
	legacy: bool = False,
) -> IntroResult:
	"""Convert each clip into <gamedir>/media and list them, in order, in StartupVids.txt."""
	sources = [Path(s) for s in sources]
	if names is not None and len(names) != len(sources):
		raise ValueError("give one name per clip")
	names = [check_name(n) for n in names] if names else [clip_name(s) for s in sources]
	if width <= 0 or height <= 0 or width % media.GCVID_TILE_SIZE or height % media.GCVID_TILE_SIZE:
		raise ValueError(f"size {width}x{height}: both sides must be positive multiples of {media.GCVID_TILE_SIZE}")
	if width > MAX_WIDTH or height > MAX_HEIGHT:
		raise ValueError(f"size {width}x{height}: the port uploads at most {MAX_WIDTH}x{MAX_HEIGHT}")
	if fps <= 0:
		raise ValueError("fps must be positive")
	for s in sources:
		if not s.is_file():
			raise FileNotFoundError(f"clip not found: {s}")

	order = (read_playlist(gamedir) if append else [])
	order = [n for n in order if n not in names] + names
	if len(order) > MAX_MOVIES:
		raise ValueError(f"{len(order)} clips: the engine plays at most {MAX_MOVIES}")
	if len(set(names)) != len(names):
		raise ValueError("two clips have the same name; pass --name to tell them apart")

	out = Path(gamedir) / "media"
	out.mkdir(parents=True, exist_ok=True)
	clips = []
	for src, name in zip(sources, names):
		clip = IntroClip(name, src, out / f"{name}.gcvid")
		info = media.build_gcvid_companion(src, clip.video, width=width, height=height, fps_num=fps,
			fps_den=1, rgb565=True, ffmpeg=ffmpeg, log=log, legacy=legacy)
		clip.frames = int(info.get("frames", 0)) if isinstance(info, dict) else 0
		clip.bytes = clip.video.stat().st_size
		pcm = out / f"{name}.gcpcm"
		if audio and media.build_gcpcm_companion(src, pcm, ffmpeg=ffmpeg, log=log, legacy=legacy):
			clip.audio = pcm
			clip.bytes += pcm.stat().st_size
		elif pcm.exists():
			pcm.unlink()	# a stale track from an earlier bake would play over the new clip
		clips.append(clip)
	return IntroResult(write_playlist(gamedir, order), clips)
