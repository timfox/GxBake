"""Movies and audio: GCVID delta video and GCPCM 48 kHz big-endian PCM.

Both are big-endian (GCV3, GCPB). legacy=True writes the little-endian GCV2/GCPA that
avi_gc.c read before it learned the big-endian versions.

build_gcvid_companion and build_gcpcm_companion are ported from
scripts/build-gamecube-disc.py (used by convert-avi-to-gcvid.py). The only
changes: ffmpeg can be pointed at an explicit binary (bundled builds), the
RGB565 conversion is vectorised with numpy (same bytes, far faster), and
log lines go through a callback instead of print().
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Callable

import numpy as np

GCVID_MAGIC = b"GCV3"	# big-endian, RGB565 in GX tile order
GCVID_MAGIC_V2 = b"GCV2"	# little-endian, linear: what avi_gc.c read before GCV3
GCVID_WIDTH = 320
GCVID_HEIGHT = 240
GCVID_FPS_NUM = 15
GCVID_FPS_DEN = 1
GCVID_TILE_SIZE = 8
GCVID_FLAG_STATIC_HOLD = 1 << 31
GCVID_FLAG_BGRA32 = 1 << 30
GCVID_FLAG_GX_TILED = 1 << 29	# GCV3: RGB565 keyframes and delta tiles are in GX 4x4-block order
GCVID_KEYFRAME = 0
GCVID_DELTAFRAME = 1
GCVID_STILL_FRAME_INDEX = 80
GCPCM_MAGIC = b"GCPB"	# big-endian header
GCPCM_MAGIC_V1 = b"GCPA"	# little-endian header (samples were always big-endian)
GCPCM_RATE = 48000
GCPCM_CHANNELS = 2
GCPCM_WIDTH = 2

# Anything FFmpeg demuxes works (gxbake video takes any file); these are the ones picked up by extension.
VIDEO_EXTENSIONS = {
	".avi", ".mp4", ".m4v", ".mkv", ".mov", ".qt", ".webm", ".wmv", ".asf", ".flv", ".f4v", ".ogv", ".ogm",
	".mpg", ".mpeg", ".m1v", ".m2v", ".mpv", ".vob", ".ts", ".m2ts", ".mts", ".3gp", ".3g2", ".mxf", ".dv",
	".nut", ".y4m", ".ivf", ".rm", ".rmvb", ".divx", ".h264", ".264", ".h265", ".hevc", ".vc1",
	# game movie formats FFmpeg reads
	".bik", ".bk2", ".smk", ".roq", ".mve", ".vqa", ".str", ".xmv", ".fmv", ".cin", ".dpg", ".mobi",
}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".aif", ".aiff", ".voc", ".opus", ".m4a", ".wma",
	".vsnd_c"}	# Source 2 sounds become sound/<name>.wav (vsnd.py)


def find_ffmpeg() -> str | None:
	"""GXBAKE_FFMPEG, then an ffmpeg next to the executable, then PATH."""
	env = os.environ.get("GXBAKE_FFMPEG")
	if env and Path(env).is_file():
		return env
	import sys

	here = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
	for name in ("ffmpeg", "ffmpeg.exe"):
		cand = here / name
		if cand.is_file():
			return str(cand)
	return shutil.which("ffmpeg")


def build_gcvid_companion(
	source_movie: Path,
	output_movie: Path,
	*,
	width: int = GCVID_WIDTH,
	height: int = GCVID_HEIGHT,
	fps_num: int = GCVID_FPS_NUM,
	fps_den: int = GCVID_FPS_DEN,
	still_frame_index: int = GCVID_STILL_FRAME_INDEX,
	rgb565: bool = False,
	ffmpeg: str | None = None,
	log: Callable[[str], None] = print,
	legacy: bool = False,
) -> dict:
	ffmpeg = ffmpeg or find_ffmpeg()
	if ffmpeg is None:
		raise FileNotFoundError("ffmpeg is required to build .gcvid intro companions")

	raw_frames = subprocess.run(
		[
			ffmpeg,
			"-v", "error",
			"-i", str(source_movie),
			"-an",
			"-vf", f"fps={fps_num}/{fps_den},scale={width}:{height},format=bgra",
			"-pix_fmt", "bgra",
			"-f", "rawvideo",
			"-vsync", "cfr",
			"-",
		],
		capture_output=True,
		check=True,
	)
	frame_size = width * height * 4
	if len(raw_frames.stdout) % frame_size != 0:
		raise ValueError(f"ffmpeg raw frame size mismatch for {source_movie}")
	actual_frames = len(raw_frames.stdout) // frame_size
	if actual_frames <= 0:
		raise ValueError(f"ffmpeg produced no frames for {source_movie}")

	frames = [raw_frames.stdout[i * frame_size:(i + 1) * frame_size] for i in range(actual_frames)]
	data = encode_gcvid(frames, width, height, fps_num, fps_den, rgb565=rgb565, legacy=legacy)
	output_movie.parent.mkdir(parents=True, exist_ok=True)
	output_movie.write_bytes(data)
	log(
		f"Built delta GCVID {output_movie.name} "
		f"({width}x{height}, duration {actual_frames} frames, "
		f"{'rgb565' if rgb565 else 'bgra32'}, {'v2 little-endian' if legacy else 'v3 big-endian'})"
	)
	return {"frames": actual_frames, "bytes": len(data), "width": width, "height": height}


def _rgb565(frame: bytes, width: int, height: int) -> "np.ndarray":
	px = np.frombuffer(frame, np.uint8).reshape(height, width, 4).astype(np.uint16)
	b, g, r = px[..., 0], px[..., 1], px[..., 2]
	return ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)


def _gx_blocks(v: "np.ndarray") -> "np.ndarray":
	"""(h, w) texels in GX tile order: 4x4 blocks, left to right, then top to bottom."""
	h, w = v.shape
	return v.reshape(h // 4, 4, w // 4, 4).transpose(0, 2, 1, 3)


def encode_gcvid(frames: list[bytes], width: int, height: int, fps_num: int = GCVID_FPS_NUM,
		fps_den: int = GCVID_FPS_DEN, *, rgb565: bool = True, legacy: bool = False) -> bytes:
	"""BGRA frames to a GCVID stream.

	v3 (default) is big-endian throughout, and RGB565 frames are stored in GX tile order:
	a keyframe is the texture as GX_TF_RGB565 wants it (4x4 blocks), and a changed 8x8
	tile is its four blocks, top-left, top-right, bottom-left, bottom-right. The port
	copies them straight into the texture: no per-texel swap or swizzle.
	v2 (legacy=True) is the little-endian, linear layout the older avi_gc.c reads.
	"""
	tile = GCVID_TILE_SIZE if width % GCVID_TILE_SIZE == 0 and height % GCVID_TILE_SIZE == 0 else 0
	tiles_x, tiles_y = (width // tile, height // tile) if tile else (0, 0)
	tiled = not legacy and rgb565 and width % 4 == 0 and height % 4 == 0
	order = "<" if legacy else ">"
	u16 = struct.Struct(order + "H")

	def tiles(frame) -> list[bytes]:
		if rgb565:
			v = frame.reshape(tiles_y, tile, tiles_x, tile).transpose(0, 2, 1, 3)
			if tiled:	# each 8x8 tile as its 2x2 GX blocks
				v = v.reshape(tiles_y, tiles_x, 2, 4, 2, 4).transpose(0, 1, 2, 4, 3, 5)
			v = v.reshape(tiles_y * tiles_x, -1).astype(order + "u2")
		else:
			v = frame.reshape(tiles_y, tile, tiles_x, tile * 4).transpose(0, 2, 1, 3).reshape(tiles_y * tiles_x, -1)
		return [r.tobytes() for r in v]

	offsets: list[int] = []
	packets = bytearray()
	previous: list[bytes] | None = None
	for i, src in enumerate(frames):
		frame = _rgb565(src, width, height) if rgb565 else np.frombuffer(src, np.uint8).reshape(height, width * 4)
		offsets.append(len(packets))
		current = tiles(frame) if tile else None
		if i == 0 or not tile:
			packets.append(GCVID_KEYFRAME)
			if not rgb565:
				packets += frame.tobytes()
			else:
				packets += (_gx_blocks(frame) if tiled else frame).astype(order + "u2").tobytes()
		else:
			changed = [(k, t) for k, t in enumerate(current) if t != previous[k]]
			packets.append(GCVID_DELTAFRAME)
			packets += u16.pack(len(changed))
			for k, t in changed:
				packets += u16.pack(k) + t
		previous = current

	flags = tile | (0 if rgb565 else GCVID_FLAG_BGRA32) | (GCVID_FLAG_GX_TILED if tiled else 0)
	head = (GCVID_MAGIC_V2 if legacy else GCVID_MAGIC) + struct.pack(order + "6I", width, height, fps_num, fps_den,
		len(frames), flags)
	return head + struct.pack(order + f"{len(offsets)}I", *offsets) + bytes(packets)


def build_gcpcm_companion(
	source_movie: Path,
	output_audio: Path,
	*,
	ffmpeg: str | None = None,
	log: Callable[[str], None] = print,
	legacy: bool = False,
) -> bool:
	"""Convert movie audio to the GameCube mixer format: 48 kHz stereo s16le.

	PCM .wav files (the GoldSrc/Source/Quake sound format) convert without
	ffmpeg; everything else needs it.
	"""
	ffmpeg = ffmpeg or find_ffmpeg()
	if ffmpeg is None:
		pcm16 = wav_to_pcm48k(source_movie) if Path(source_movie).suffix.lower() == ".wav" else None
		if pcm16 is None:
			raise FileNotFoundError("ffmpeg is required to build .gcpcm intro companions")
		return _write_gcpcm(pcm16, output_audio, log, legacy)
	raw_audio = subprocess.run(
		[
			ffmpeg, "-v", "error", "-i", str(source_movie), "-map", "0:a:0",
			"-ar", str(GCPCM_RATE), "-ac", str(GCPCM_CHANNELS),
			"-f", "s16le", "-acodec", "pcm_s16le", "-",
		], capture_output=True,
	)
	if raw_audio.returncode != 0 and b"matches no streams" in raw_audio.stderr:
		log(f"Skipped native GCPCM {output_audio.name}: source has no audio stream")
		return False
	if raw_audio.returncode != 0:
		raise subprocess.CalledProcessError(raw_audio.returncode, raw_audio.args, raw_audio.stdout, raw_audio.stderr)
	if not raw_audio.stdout or len(raw_audio.stdout) % (GCPCM_CHANNELS * GCPCM_WIDTH):
		raise ValueError(f"ffmpeg produced invalid PCM audio for {source_movie}")
	return _write_gcpcm(raw_audio.stdout, output_audio, log, legacy)


def _write_gcpcm(pcm_s16le: bytes, output_audio: Path, log: Callable[[str], None], legacy: bool = False) -> bool:
	output_audio.parent.mkdir(parents=True, exist_ok=True)
	output_audio.write_bytes(gcpcm_bytes(pcm_s16le, legacy))
	log(f"Built native GCPCM {output_audio.name} ({len(pcm_s16le)} PCM bytes, 48 kHz stereo s16be/GameCube-native)")
	return True


def gcpcm_bytes(pcm_s16le: bytes, legacy: bool = False) -> bytes:
	"""48 kHz stereo s16 PCM as a .gcpcm: the samples go straight to ASND's
	VOICE_STEREO_16BIT_BE, so they are big-endian; so is the header (GCPB), unless
	legacy asks for the little-endian GCPA header older ports read."""
	pcm = np.frombuffer(pcm_s16le, "<i2").astype(">i2").tobytes()
	order, magic = ("<", GCPCM_MAGIC_V1) if legacy else (">", GCPCM_MAGIC)
	return magic + struct.pack(order + "IHHI", GCPCM_RATE, GCPCM_CHANNELS, GCPCM_WIDTH, len(pcm)) + pcm



def wav_to_pcm48k(path: Path) -> bytes | None:
	"""Decode a PCM WAV (8/16/24/32-bit, mono or stereo) to 48 kHz stereo s16le, or None.

	Resampling is linear, which is plenty for 11/22 kHz game sounds.
	"""
	import wave

	try:
		with wave.open(path if hasattr(path, "read") else str(path), "rb") as w:
			ch, width, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
			raw = w.readframes(n)
	except (wave.Error, EOFError, OSError):
		return None	# compressed (ADPCM) or broken: leave it to ffmpeg
	if ch < 1 or rate <= 0:
		return None
	if width == 1:
		x = (np.frombuffer(raw, np.uint8).astype(np.float64) - 128) / 128
	elif width == 2:
		x = np.frombuffer(raw, "<i2").astype(np.float64) / 32768
	elif width == 3:
		b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
		v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
		x = np.where(v >= 1 << 23, v - (1 << 24), v).astype(np.float64) / (1 << 23)
	elif width == 4:
		x = np.frombuffer(raw, "<i4").astype(np.float64) / 2 ** 31
	else:
		return None
	x = x[: len(x) // ch * ch].reshape(-1, ch)
	stereo = np.repeat(x[:, :1], 2, 1) if ch == 1 else x[:, :2]
	if not len(stereo):
		return None
	out_n = max(1, int(round(len(stereo) * GCPCM_RATE / rate)))
	t = np.arange(out_n) * (rate / GCPCM_RATE)
	src = np.arange(len(stereo))
	res = np.stack([np.interp(t, src, stereo[:, c]) for c in range(2)], 1)
	return (res.clip(-1, 32767 / 32768) * 32768).round().astype("<i2").tobytes()


def video_still(
	source: Path,
	*,
	width: int | None = None,
	height: int | None = None,
	seconds: float = 1.0,
	ffmpeg: str | None = None,
) -> "np.ndarray | None":
	"""One RGBA frame for preview (scaled when width/height are given)."""
	ffmpeg = ffmpeg or find_ffmpeg()
	if ffmpeg is None:
		return None
	probe = ["-vf", f"scale={width}:{height}"] if width and height else []
	result = subprocess.run(
		[ffmpeg, "-v", "error", "-ss", str(seconds), "-i", str(source), "-frames:v", "1", *probe,
			"-f", "image2pipe", "-vcodec", "png", "-"],
		capture_output=True,
	)
	if result.returncode != 0 or not result.stdout:
		if seconds > 0:
			return video_still(source, width=width, height=height, seconds=0, ffmpeg=ffmpeg)
		return None
	import io

	from PIL import Image

	with Image.open(io.BytesIO(result.stdout)) as img:
		return np.asarray(img.convert("RGBA")).copy()


def rgb565_quantise(rgba: "np.ndarray") -> "np.ndarray":
	"""What an RGB565 GCVID frame looks like after the GameCube expands it."""
	out = rgba.copy()
	r = (rgba[..., 0] >> 3).astype(np.uint16)
	g = (rgba[..., 1] >> 2).astype(np.uint16)
	b = (rgba[..., 2] >> 3).astype(np.uint16)
	out[..., 0] = (r << 3) | (r >> 2)
	out[..., 1] = (g << 2) | (g >> 4)
	out[..., 2] = (b << 3) | (b >> 2)
	return out


def read_gcvid_header(data: bytes) -> dict:
	if data[:4] not in (GCVID_MAGIC, GCVID_MAGIC_V2):
		raise ValueError("not a GCVID stream")
	order = ">" if data[:4] == GCVID_MAGIC else "<"
	w, h, fn, fd, frames, flags = struct.unpack_from(order + "6I", data, 4)
	return {"width": w, "height": h, "fps": fn / max(fd, 1), "frames": frames,
		"tile": flags & 0xFFFF, "format": "bgra32" if flags & GCVID_FLAG_BGRA32 else "rgb565",
		"version": 3 if order == ">" else 2, "byte_order": "big" if order == ">" else "little",
		"gx_tiled": bool(flags & GCVID_FLAG_GX_TILED)}


def gcvid_first_frame(data: bytes) -> "np.ndarray":
	"""Decode the keyframe (frame 0) of a GCVID stream to RGBA."""
	info = read_gcvid_header(data)
	w, h, frames = info["width"], info["height"], info["frames"]
	order = ">" if info["version"] == 3 else "<"
	start = 28 + frames * 4
	off = struct.unpack_from(order + "I", data, 28)[0]
	pos = start + off + 1
	if info["format"] == "rgb565":
		v = np.frombuffer(data, order + "u2", w * h, pos)
		if info["gx_tiled"]:
			v = v.reshape(h // 4, w // 4, 4, 4).transpose(0, 2, 1, 3)
		v = v.reshape(h, w).astype(np.int32)
		r, g, b = (v >> 11) & 31, (v >> 5) & 63, v & 31
		rgba = np.stack(((r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2), np.full_like(r, 255)), -1)
		return rgba.astype(np.uint8)
	px = np.frombuffer(data, np.uint8, w * h * 4, pos).reshape(h, w, 4)
	return np.stack((px[..., 2], px[..., 1], px[..., 0], np.full(px.shape[:2], 255, np.uint8)), -1)


def read_gcpcm_header(data: bytes) -> dict:
	if data[:4] not in (GCPCM_MAGIC, GCPCM_MAGIC_V1):
		raise ValueError("not a GCPCM stream")
	big = data[:4] == GCPCM_MAGIC
	rate, ch, width, size = struct.unpack_from(">IHHI" if big else "<IHHI", data, 4)
	return {"rate": rate, "channels": ch, "width": width, "bytes": size,
		"seconds": size / max(1, rate * ch * width), "byte_order": "big" if big else "little (header)"}
