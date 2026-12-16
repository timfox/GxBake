"""Optional learned material maps: run your own ONNX models, locally, on the CPU.

Image-to-image networks (ESRGAN-style "map generators", depth or delighting
models) are a good source for normal, height, roughness and similar maps.
GxBake does not ship or download any weights and needs no account or API key:
point it at `.onnx` files you have (export a PyTorch model with
`torch.onnx.export`) and say which map each output channel is.

	gxbake material photo.jpg -o out --model normal=nrm.onnx --model height:0,roughness:1=franken.onnx

A model may also carry a sidecar `<model>.json` (or `<model>.onnx.json`):

	{"maps": {"height": [0], "roughness": [1]},   # or ["normal"] for a 3-channel output
	 "input_range": [0, 1],                        # [-1, 1] for tanh-style models
	 "output_range": [0, 1],
	 "bgr": false,                                 # channel order the model expects
	 "tile": 512, "overlap": 16}                   # tile size for memory, seam overlap

Big pictures are run in tiles; the picture is padded with the material's edge
mode first (wrap for tiling textures, mirror or replicate for photos), so
tiles and texture edges meet without seams. Needs `pip install onnxruntime`
(the `gxbake[ai]` extra).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .matgen import MAPS, _pad


def available() -> bool:
	try:
		import onnxruntime	# noqa: F401
	except ImportError:
		return False
	return True


def parse_spec(spec: str) -> tuple[dict[str, list[int]] | None, Path]:
	""""normal=a.onnx" | "height:0,roughness:1=b.onnx" | "b.onnx" → (map → channels, path)."""
	if "=" not in spec:
		return None, Path(spec)
	left, _, path = spec.partition("=")
	maps: dict[str, list[int]] = {}
	auto = 0
	for part in left.split(","):
		name, _, ch = part.strip().partition(":")
		name = name.strip().lower()
		if name not in MAPS:
			raise ValueError(f"unknown map {name!r} in --model (choose from {', '.join(MAPS)})")
		n = 3 if name in ("normal", "albedo") else 1
		chans = [int(c) for c in ch.split("+")] if ch else list(range(auto, auto + n))
		maps[name] = chans
		auto = max(chans) + 1
	return maps, Path(path)


@dataclass
class OnnxModel:
	path: Path
	maps: dict[str, list[int]] | None = None
	input_range: tuple[float, float] = (0.0, 1.0)
	output_range: tuple[float, float] = (0.0, 1.0)
	bgr: bool = False
	tile: int = 512
	overlap: int = 16
	threads: int = 0
	_session: object = field(default=None, repr=False)

	@classmethod
	def load(cls, spec: str, tile: int | None = None, overlap: int | None = None, threads: int = 0) -> "OnnxModel":
		maps, path = parse_spec(spec)
		m = cls(path, maps, threads=threads)
		for side in (path.with_suffix(".json"), Path(str(path) + ".json")):
			if side.is_file():
				d = json.loads(side.read_text(encoding="utf-8"))
				if m.maps is None and "maps" in d:
					mm = d["maps"]
					m.maps = {k: list(range(i * 3, i * 3 + 3)) if k in ("normal", "albedo") else [i] for i, k in enumerate(mm)} \
						if isinstance(mm, list) else {k: list(v) for k, v in mm.items()}
				m.input_range = tuple(d.get("input_range", m.input_range))
				m.output_range = tuple(d.get("output_range", m.output_range))
				m.bgr = bool(d.get("bgr", m.bgr))
				m.tile = int(d.get("tile", m.tile))
				m.overlap = int(d.get("overlap", m.overlap))
				break
		if tile:
			m.tile = tile
		if overlap is not None:
			m.overlap = overlap
		return m

	@property
	def name(self) -> str:
		return self.path.name

	def session(self):
		if self._session is None:
			try:
				import onnxruntime as ort
			except ImportError as exc:
				raise RuntimeError("learned maps need onnxruntime: pip install onnxruntime (or gxbake[ai])") from exc
			if not self.path.is_file():
				raise FileNotFoundError(self.path)
			so = ort.SessionOptions()
			if self.threads:
				so.intra_op_num_threads = self.threads
			self._session = ort.InferenceSession(str(self.path), so, providers=["CPUExecutionProvider"])
		return self._session

	def _run(self, x: "np.ndarray") -> "np.ndarray":
		"""H×W×3 [0,1] → H'×W'×C [0,1] for one tile."""
		s = self.session()
		lo, hi = self.input_range
		t = x[..., ::-1] if self.bgr else x
		t = (t * (hi - lo) + lo).transpose(2, 0, 1)[None].astype(np.float32)
		inp = s.get_inputs()[0]
		y = s.run(None, {inp.name: t})[0]
		if y.ndim == 4:
			y = y[0]
		if y.ndim == 2:
			y = y[None]
		y = y.transpose(1, 2, 0)
		olo, ohi = self.output_range
		return np.clip((y - olo) / max(ohi - olo, 1e-6), 0, 1).astype(np.float32)

	def infer(self, rgb: "np.ndarray", mode: str = "wrap") -> "np.ndarray":
		"""Whole picture in tiles of `tile` with `overlap` px of context each side; output at the
		model's scale (cropped back to 1× if the model upscales)."""
		h, w = rgb.shape[:2]
		ov = max(0, self.overlap)
		pad_mode = "wrap" if mode == "wrap" else mode
		if pad_mode == "wrap":
			p = np.pad(rgb, ((ov, ov), (ov, ov), (0, 0)), mode="wrap") if ov else rgb
		else:
			p = _pad(rgb, ov, pad_mode) if ov else rgb
		step = max(8, self.tile - 2 * ov)
		out = None
		scale = None
		for y0 in range(0, h, step):
			for x0 in range(0, w, step):
				th, tw = min(step, h - y0), min(step, w - x0)
				tile = p[y0:y0 + th + 2 * ov, x0:x0 + tw + 2 * ov]
				r = self._run(tile)
				if scale is None:
					scale = r.shape[0] / tile.shape[0]
					out = np.zeros((h, w, r.shape[2]), np.float32)
				if scale != 1:
					from PIL import Image

					r = np.dstack([np.asarray(Image.fromarray(np.ascontiguousarray(r[..., c])).resize(
						(tile.shape[1], tile.shape[0]), Image.Resampling.BOX)) for c in range(r.shape[2])])
				out[y0:y0 + th, x0:x0 + tw] = r[ov:ov + th, ov:ov + tw]
		return out

	def maps_from(self, out: "np.ndarray") -> dict[str, "np.ndarray"]:
		mm = self.maps
		if mm is None:	# guess from the channel count
			c = out.shape[2]
			mm = {"normal": [0, 1, 2]} if c >= 3 else {"height": [0]}
		res = {}
		for k, ch in mm.items():
			if max(ch) >= out.shape[2]:
				raise ValueError(f"{self.name}: map {k} wants channel {max(ch)} but the model gives {out.shape[2]}")
			res[k] = out[..., ch] if len(ch) > 1 else out[..., ch[0]]
		return res


@dataclass
class ModelBackend:
	models: list[OnnxModel]

	@property
	def name(self) -> str:
		return ", ".join(m.name for m in self.models)

	def run(self, srgb: "np.ndarray", mode: str = "wrap") -> dict[str, "np.ndarray"]:
		res: dict[str, np.ndarray] = {}
		for m in self.models:
			res.update(m.maps_from(m.infer(srgb, mode)))
		return res


def backend(specs: list[str], tile: int | None = None, overlap: int | None = None, threads: int = 0) -> ModelBackend | None:
	if not specs:
		return None
	return ModelBackend([OnnxModel.load(s, tile, overlap, threads) for s in specs])
