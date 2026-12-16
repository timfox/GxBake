"""Material Maps window: normal/displacement/AO/specular from a height picture or four lit photos
(core/normalmap, NormalMap-Online's maths), or a full PBR set from one photo (core/matgen), with live
previews and export to image files, packed textures and GX TPLs."""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

import numpy as np
from PySide6.QtCore import QThreadPool, Qt, QTimer, Signal
from PySide6.QtWidgets import (
	QCheckBox,
	QComboBox,
	QDoubleSpinBox,
	QFileDialog,
	QFormLayout,
	QGridLayout,
	QHBoxLayout,
	QLabel,
	QLineEdit,
	QPlainTextEdit,
	QPushButton,
	QScrollArea,
	QSlider,
	QSpinBox,
	QSplitter,
	QTabWidget,
	QVBoxLayout,
	QWidget,
)

from ..core import images
from ..core import matgen, matpreview
from ..core import normalmap as nm
from .widgets import ImagePane, Task

MODES = ("height", "pictures", "photo")
MODE_LABELS = {"height": "Height picture → normal, displacement, AO, specular",
	"pictures": "Four photos lit from above, left, right, below → normal (+ maps)",
	"photo": "Colour photo → full PBR set (albedo, normal, height, roughness, metallic, AO, specular)"}
PREVIEW_EDGE = 512	# previews run on a reduced copy; export uses the full picture
_IMAGE_FILTER = "Images (" + " ".join(f"*{e}" for e in sorted(images.IMAGE_EXTENSIONS)) + ");;All files (*)"

# (section, field, label, lo, hi, step) for sliders; enums and bools come from the dataclasses
NMO_SLIDERS = {
	"normal": [("strength", "Strength", 0.01, 5, 0.01), ("level", "Level", 4, 10, 0.1), ("blur_sharp", "Blur/Sharp", -32, 32, 1)],
	"displacement": [("contrast", "Contrast", -1, 1, 0.01), ("blur_sharp", "Blur/Sharp", -32, 32, 1)],
	"ao": [("strength", "Strength", 0, 1, 0.01), ("mean", "Mean", 0, 1, 0.01), ("range", "Range", 0, 1, 0.01),
		("blur_sharp", "Blur/Sharp", -32, 32, 1)],
	"specular": [("strength", "Strength", 0, 1, 0.01), ("mean", "Mean", 0, 1, 0.01), ("range", "Range", 0, 1, 0.01),
		("blur_sharp", "Blur/Sharp", -32, 32, 1)],
}
NMO_CHOICES = {("normal", "filter"): nm.FILTERS, ("normal", "z_range"): nm.Z_RANGES,
	("normal", "convention"): nm.CONVENTIONS, ("specular", "falloff"): nm.FALLOFFS}
GEN_SLIDERS = {
	"albedo": [("delight", "Delight", 0, 1, 0.01), ("radius", "Shading radius", 0.01, 0.5, 0.01),
		("shadow_lift", "Shadow lift", 0, 1, 0.01), ("saturation", "Saturation", 0, 2, 0.01)],
	"height": [("fine", "Fine detail", 0, 1, 0.01), ("medium", "Medium detail", 0, 1, 0.01),
		("coarse", "Coarse detail", 0, 1, 0.01), ("contrast", "Contrast", 0.1, 3, 0.01), ("blur", "Pre-blur px", 0, 8, 0.1)],
	"normal": [("strength", "Strength", 0, 20, 0.1), ("from_detail", "Fine detail mix", 0, 1, 0.01)],
	"roughness": [("base", "Base", 0, 1, 0.01), ("from_brightness", "From darkness", -1, 1, 0.01),
		("from_variance", "From variance", -1, 1, 0.01), ("contrast", "Contrast", 0.1, 3, 0.01),
		("gamma", "Gamma", 0.2, 3, 0.01), ("low", "Low", 0, 1, 0.01), ("high", "High", 0, 1, 0.01)],
	"metallic": [("threshold", "Threshold", 0, 1, 0.01), ("softness", "Softness", 0.001, 0.5, 0.001),
		("max_saturation", "Max saturation", 0.01, 1, 0.01)],
	"ao": [("strength", "Strength", 0, 2, 0.01), ("radius", "Radius", 0.1, 4, 0.01)],
}
GEN_CHOICES = {("normal", "detector"): matgen.DETECTORS, ("normal", "convention"): matgen.CONVENTIONS}


class ParamSlider(QWidget):
	"""A slider and a spin box that move together; emits changed(float)."""

	changed = Signal(float)

	def __init__(self, lo: float, hi: float, step: float, value: float, parent=None):
		super().__init__(parent)
		self.lo, self.step = lo, step
		self.slider = QSlider(Qt.Orientation.Horizontal)
		self.slider.setRange(0, round((hi - lo) / step))
		self.spin = QDoubleSpinBox()
		self.spin.setRange(lo, hi)
		self.spin.setSingleStep(step)
		self.spin.setDecimals(max(0, -int(np.floor(np.log10(step))) if step < 1 else 0))
		self.spin.setFixedWidth(80)
		lay = QHBoxLayout(self)
		lay.setContentsMargins(0, 0, 0, 0)
		lay.addWidget(self.slider, 1)
		lay.addWidget(self.spin)
		self.set_value(value)
		self.slider.valueChanged.connect(lambda i: self._from_slider(i))
		self.spin.valueChanged.connect(lambda v: self._from_spin(v))

	def value(self) -> float:
		return float(self.spin.value())

	def set_value(self, v: float) -> None:
		self.spin.blockSignals(True)
		self.slider.blockSignals(True)
		self.spin.setValue(v)
		self.slider.setValue(round((v - self.lo) / self.step))
		self.spin.blockSignals(False)
		self.slider.blockSignals(False)

	def _from_slider(self, i: int) -> None:
		v = self.lo + i * self.step
		self.spin.blockSignals(True)
		self.spin.setValue(v)
		self.spin.blockSignals(False)
		self.changed.emit(v)

	def _from_spin(self, v: float) -> None:
		self.slider.blockSignals(True)
		self.slider.setValue(round((v - self.lo) / self.step))
		self.slider.blockSignals(False)
		self.changed.emit(v)


def _settings_tabs(opts, sliders: dict, choices: dict, on_change) -> tuple[QTabWidget, dict]:
	"""Build one tab per options section; returns the tabs and {(section, field): widget}."""
	tabs = QTabWidget()
	widgets: dict = {}
	for f in fields(opts):
		sub = getattr(opts, f.name)
		if not hasattr(sub, "__dataclass_fields__"):
			continue
		page = QWidget()
		form = QFormLayout(page)
		spec = {k: (lab, lo, hi, st) for k, lab, lo, hi, st in sliders.get(f.name, [])}
		for sf in fields(sub):
			v = getattr(sub, sf.name)
			key = (f.name, sf.name)
			if key in choices:
				w = QComboBox()
				w.addItems(list(choices[key]))
				w.setCurrentText(str(v))
				w.currentTextChanged.connect(on_change)
			elif isinstance(v, bool):
				w = QCheckBox()
				w.setChecked(v)
				w.toggled.connect(on_change)
			elif sf.name in spec:
				lab, lo, hi, st = spec[sf.name]
				w = ParamSlider(lo, hi, st, float(v))
				w.changed.connect(on_change)
			else:
				continue
			form.addRow(spec.get(sf.name, (sf.name.replace("_", " ").capitalize(),))[0], w)
			widgets[key] = w
		tabs.addTab(page, f.name.capitalize())
	return tabs, widgets


def _read(widgets: dict) -> dict:
	out: dict = {}
	for (sec, name), w in widgets.items():
		if isinstance(w, QComboBox):
			v = w.currentText()
		elif isinstance(w, QCheckBox):
			v = w.isChecked()
		else:
			v = w.value()
		out.setdefault(sec, {})[name] = v
	return out


def _write(widgets: dict, d: dict) -> None:
	for (sec, name), w in widgets.items():
		if sec not in d or name not in d[sec]:
			continue
		v = d[sec][name]
		w.blockSignals(True)
		if isinstance(w, QComboBox):
			w.setCurrentText(str(v))
		elif isinstance(w, QCheckBox):
			w.setChecked(bool(v))
		else:
			w.set_value(float(v))
		w.blockSignals(False)


def _reduce(a: "np.ndarray", edge: int) -> "np.ndarray":
	h, w = a.shape[:2]
	if max(h, w) <= edge:
		return a
	from PIL import Image

	k = edge / max(h, w)
	nw, nh = max(1, round(w * k)), max(1, round(h * k))
	return np.dstack([np.asarray(Image.fromarray(np.ascontiguousarray(a[..., c])).resize((nw, nh), Image.Resampling.BOX))
		for c in range(a.shape[2])]).astype(np.float32)


class MaterialMapsWindow(QWidget):
	def __init__(self, output_dir: str = "", log=None, parent=None):
		super().__init__(parent, Qt.WindowType.Window)
		self.setWindowTitle("GxBake — Material Maps")
		self.resize(1300, 820)
		self.setAcceptDrops(True)
		self.pool = QThreadPool.globalInstance()
		self.gen = 0
		self.log_fn = log
		self.sources: dict[str, Path] = {}
		self.cache: dict = {}	# reduced source arrays for previews
		self.result = None
		self._timer = QTimer(self, singleShot=True, interval=120)
		self._timer.timeout.connect(self.refresh)

		left = QWidget()
		lv = QVBoxLayout(left)
		self.mode = QComboBox()
		for m in MODES:
			self.mode.addItem(MODE_LABELS[m], m)
		self.mode.currentIndexChanged.connect(self._mode_changed)
		lv.addWidget(self.mode)

		self.src_box = QWidget()
		self.src_form = QFormLayout(self.src_box)
		self.src_edits: dict[str, QLineEdit] = {}
		for key in ("height", *nm.DIRECTIONS, "photo"):
			e = QLineEdit()
			e.setReadOnly(True)
			b = QPushButton("…")
			b.setFixedWidth(30)
			b.clicked.connect(lambda _=False, k=key: self.pick_source(k))
			row = QWidget()
			rl = QHBoxLayout(row)
			rl.setContentsMargins(0, 0, 0, 0)
			rl.addWidget(e, 1)
			rl.addWidget(b)
			self.src_form.addRow(key.capitalize(), row)
			self.src_edits[key] = e
		lv.addWidget(self.src_box)

		self.nmo_opts = nm.MapOptions()
		self.nmo_tabs, self.nmo_widgets = _settings_tabs(self.nmo_opts, NMO_SLIDERS, NMO_CHOICES, self.schedule)
		self.gen_opts = matgen.GenOptions()
		self.gen_tabs, self.gen_widgets = _settings_tabs(self.gen_opts, GEN_SLIDERS, GEN_CHOICES, self.schedule)
		gen_top = QWidget()
		gf = QFormLayout(gen_top)
		self.seamless = QComboBox()
		self.seamless.addItems(list(matgen.SEAMLESS))
		self.seamless.currentTextChanged.connect(self.schedule)
		self.tileable = ParamSlider(0, 0.5, 0.01, 0.0)
		self.tileable.changed.connect(self.schedule)
		self.models = QLineEdit()
		self.models.setPlaceholderText("optional: normal=nrm.onnx; height:0,roughness:1=net.onnx")
		self.models.editingFinished.connect(self.schedule)
		gf.addRow("Edges", self.seamless)
		gf.addRow("Make tileable", self.tileable)
		gf.addRow("ONNX models", self.models)
		self.gen_box = QWidget()
		gbl = QVBoxLayout(self.gen_box)
		gbl.setContentsMargins(0, 0, 0, 0)
		gbl.addWidget(gen_top)
		gbl.addWidget(self.gen_tabs, 1)
		lv.addWidget(self.nmo_tabs, 1)
		lv.addWidget(self.gen_box, 1)

		exp = QWidget()
		ef = QFormLayout(exp)
		self.out_edit = QLineEdit(output_dir or str(Path.home() / "gxbake-out"))
		ob = QPushButton("…")
		ob.setFixedWidth(30)
		ob.clicked.connect(self.pick_output)
		orow = QWidget()
		ol = QHBoxLayout(orow)
		ol.setContentsMargins(0, 0, 0, 0)
		ol.addWidget(self.out_edit, 1)
		ol.addWidget(ob)
		ef.addRow("Output", orow)
		self.fmt = QComboBox()
		self.fmt.addItems([*nm.IMAGE_FORMATS, "none"])
		self.bits16 = QCheckBox("16-bit grey maps (PNG/TIFF)")
		self.gx = QCheckBox("GX textures (TPL)")
		self.preset = QComboBox()
		self.preset.addItems(["(images only)", "prelit", "lit", "emboss", "indirect"])
		self.max_edge = QSpinBox()
		self.max_edge.setRange(8, 1024)
		self.max_edge.setValue(256)
		ef.addRow("Image format", self.fmt)
		ef.addRow("", self.bits16)
		ef.addRow("", self.gx)
		ef.addRow("Bake for GX preset", self.preset)
		ef.addRow("GX max edge", self.max_edge)
		self.pack_boxes = {}
		for k, (desc, _) in nm.PACKS.items():
			cb = QCheckBox(k)
			cb.setToolTip(desc)
			self.pack_boxes[k] = cb
			ef.addRow("Pack" if len(self.pack_boxes) == 1 else "", cb)
		lv.addWidget(exp)
		btns = QHBoxLayout()
		self.b_load = QPushButton("Load Settings…")
		self.b_save = QPushButton("Save Settings…")
		self.b_reset = QPushButton("Reset")
		self.b_export = QPushButton("Export")
		self.b_export.setDefault(True)
		for b, fn in ((self.b_load, self.load_settings), (self.b_save, self.save_settings),
				(self.b_reset, self.reset), (self.b_export, self.export)):
			b.clicked.connect(fn)
			btns.addWidget(b)
		lv.addLayout(btns)

		right = QWidget()
		self.grid = QGridLayout(right)
		self.panes: dict[str, ImagePane] = {}
		for i, k in enumerate(("3d", "lit", *matgen.MAPS[:2], "displacement", *matgen.MAPS[2:])):
			p = ImagePane(k)
			self.panes[k] = p
			self.grid.addWidget(p, i // 3, i % 3)
		view = QWidget()
		vl = QHBoxLayout(view)
		vl.setContentsMargins(0, 0, 0, 0)
		self.shape = QComboBox()
		self.shape.addItems(["(no 3D view)", *matpreview.SHAPES])
		self.shape.setCurrentText("sphere")
		self.yaw = ParamSlider(-180, 180, 1, 0)
		self.tile3d = ParamSlider(0.5, 8, 0.5, 1)
		self.env_edit = QLineEdit()
		self.env_edit.setPlaceholderText("built-in sky (or pick an HDRI/panorama)")
		self.env_edit.setReadOnly(True)
		eb = QPushButton("HDRI…")
		eb.clicked.connect(self.pick_env)
		for wdg in (QLabel("3D"), self.shape, QLabel("Turn"), self.yaw, QLabel("Repeat"), self.tile3d, self.env_edit, eb):
			vl.addWidget(wdg, 1 if wdg in (self.yaw, self.env_edit) else 0)
		self.shape.currentTextChanged.connect(self.schedule)
		self.yaw.changed.connect(self.schedule)
		self.tile3d.changed.connect(self.schedule)
		self.env = None
		self.env_path = ""
		self.status = QLabel("Pick or drop a picture.")
		self.logbox = QPlainTextEdit()
		self.logbox.setReadOnly(True)
		self.logbox.setMaximumHeight(110)
		rwrap = QWidget()
		rv = QVBoxLayout(rwrap)
		rv.addWidget(right, 1)
		rv.addWidget(view)
		rv.addWidget(self.status)
		rv.addWidget(self.logbox)

		scroll = QScrollArea()
		scroll.setWidget(left)
		scroll.setWidgetResizable(True)
		scroll.setMinimumWidth(420)
		split = QSplitter(Qt.Orientation.Horizontal)
		split.addWidget(scroll)
		split.addWidget(rwrap)
		split.setStretchFactor(1, 1)
		lay = QVBoxLayout(self)
		lay.addWidget(split)
		self._mode_changed()

	# -- state ----------------------------------------------------------------

	def current_mode(self) -> str:
		return self.mode.currentData()

	def _mode_changed(self, *_):
		m = self.current_mode()
		for key, e in self.src_edits.items():
			show = (key == "height" and m == "height") or (key in nm.DIRECTIONS and m == "pictures") or (key == "photo" and m == "photo")
			self.src_form.setRowVisible(e.parentWidget(), show)
		self.nmo_tabs.setVisible(m != "photo")
		self.gen_box.setVisible(m == "photo")
		self.schedule()

	def nmo_options(self) -> nm.MapOptions:
		return nm.MapOptions.from_dict(_read(self.nmo_widgets))

	def gen_options(self) -> matgen.GenOptions:
		d = _read(self.gen_widgets)
		d.update(seamless=self.seamless.currentText(), make_tileable=self.tileable.value())
		return matgen.GenOptions.from_dict(d)

	def model_specs(self) -> list[str]:
		return [s.strip() for s in self.models.text().replace(";", "\n").splitlines() if s.strip()]

	def set_source(self, key: str, path: Path) -> None:
		self.sources[key] = Path(path)
		self.src_edits[key].setText(str(path))
		self.cache.pop(key, None)
		self.schedule()

	def add_paths(self, paths) -> None:
		"""Dropped files: four direction-named photos switch to pictures mode, else the current mode's slot."""
		paths = [Path(p) for p in paths]
		sets, rest = nm.group_pictures(paths)
		if sets:
			self.mode.setCurrentIndex(MODES.index("pictures"))
			for d, p in next(iter(sets.values())).items():
				self.set_source(d, p)
			return
		if rest:
			m = self.current_mode()
			d = nm.picture_direction(rest[0])
			key = "height" if m == "height" else "photo" if m == "photo" else d[1] if d else "above"
			self.set_source(key, rest[0])

	def _src(self, key: str) -> "np.ndarray":
		if key not in self.cache:
			self.cache[key] = _reduce(nm.load(self.sources[key]), PREVIEW_EDGE)
		return self.cache[key]

	# -- preview --------------------------------------------------------------

	def schedule(self, *_):
		self._timer.start()

	def ready(self) -> bool:
		m = self.current_mode()
		need = ("height",) if m == "height" else nm.DIRECTIONS if m == "pictures" else ("photo",)
		return all(k in self.sources for k in need)

	def snapshot(self) -> dict:
		"""Everything a preview needs, read from the widgets on the GUI thread."""
		return {"mode": self.current_mode(), "nmo": self.nmo_options(), "gen": self.gen_options(),
			"models": self.model_specs(), "shape": self.shape.currentText(), "yaw": self.yaw.value(),
			"tile": self.tile3d.value(), "env": self.env_edit.text()}

	def compute(self, snap: dict | None = None):
		"""Run the current mode on the (reduced) sources: {name: H×W×3/4 uint8} for display."""
		snap = snap or self.snapshot()
		m = snap["mode"]
		if m in ("height", "pictures"):
			o = snap["nmo"]
			if m == "height":
				ms = nm.generate(self._src("height"), o)
			else:
				ms = nm.generate(None, o, pictures={d: self._src(d) for d in nm.DIRECTIONS})
			shown = {k: ms.u8(k) for k in ms.maps}
			shown["height"] = np.round(ms.height * 255).astype(np.uint8)
			shown["lit"] = nm.preview(ms, z_range=o.normal.z_range)
			self._render3d(matpreview.maps_from_mapset(ms, o.normal.z_range), shown,
				"directx" if o.normal.convention == "directx" else "opengl", snap)
			return shown
		from ..core import modelgen

		mat = matgen.generate(self._src("photo"), snap["gen"], "preview", modelgen.backend(snap["models"]))
		shown = {k: mat.rgba8(k) for k in mat.maps}
		shown["lit"] = matgen.preview(mat)
		self._render3d(mat.maps, shown, snap["gen"].normal.convention, snap)
		return shown

	def _render3d(self, maps: dict, shown: dict, convention: str, snap: dict) -> None:
		sh = snap["shape"]
		if sh not in matpreview.SHAPES:
			return
		if self.env is None or self.env_path != snap["env"]:
			self.env = matpreview.load_environment(snap["env"]) if snap["env"] else matpreview.Environment()
			self.env_path = snap["env"]
		yaw = matpreview.DEFAULT_VIEW[sh][0] + snap["yaw"]
		shown["3d"] = matpreview.render(maps, sh, 320, self.env, yaw=yaw, tile=snap["tile"], convention=convention, ss=1)

	def pick_env(self):
		f, _ = QFileDialog.getOpenFileName(self, "Panorama or HDRI", "", _IMAGE_FILTER)
		if f:
			self.env_edit.setText(f)
			self.schedule()

	def refresh(self):
		if not self.ready():
			return
		self.gen += 1
		gen = self.gen
		self.status.setText("Working…")
		snap = self.snapshot()
		task = Task(lambda _s, gen=gen, snap=snap: (gen, self.compute(snap)))
		task.signals.result.connect(self._show)
		task.signals.error.connect(self._fail)
		self.pool.start(task)

	def _show(self, payload):
		gen, shown = payload
		if gen != self.gen:
			return
		self.result = shown
		for k, pane in self.panes.items():
			a = shown.get(k)
			pane.set_array(a, k if a is None else f"{k}  {a.shape[1]}×{a.shape[0]}")
			pane.setVisible(a is not None)
		vis = [p for k, p in self.panes.items() if shown.get(k) is not None]
		for p in self.panes.values():
			self.grid.removeWidget(p)
		for i, p in enumerate(vis):	# packed, no holes where a mode has no such map
			self.grid.addWidget(p, i // 3, i % 3)
		self.status.setText("Preview at up to %d px; export uses the full picture." % PREVIEW_EDGE)

	def _fail(self, tb: str):
		self.status.setText(tb.strip().splitlines()[-1])
		self.log(tb)

	def log(self, msg: str):
		self.logbox.appendPlainText(msg)
		if self.log_fn:
			self.log_fn(msg)

	# -- files ----------------------------------------------------------------

	def pick_source(self, key: str):
		f, _ = QFileDialog.getOpenFileName(self, f"Pick the {key} picture", "", _IMAGE_FILTER)
		if f:
			self.set_source(key, Path(f))

	def pick_output(self):
		d = QFileDialog.getExistingDirectory(self, "Output folder", self.out_edit.text())
		if d:
			self.out_edit.setText(d)

	def settings(self) -> dict:
		return {"mode": self.current_mode(), "maps": self.nmo_options().to_dict(), "material": self.gen_options().to_dict(),
			"models": self.model_specs()}

	def apply_settings(self, d: dict) -> None:
		if d.get("mode") in MODES:
			self.mode.setCurrentIndex(MODES.index(d["mode"]))
		if "maps" in d:
			_write(self.nmo_widgets, d["maps"])
		if "material" in d:
			_write(self.gen_widgets, d["material"])
			self.seamless.setCurrentText(d["material"].get("seamless", "wrap"))
			self.tileable.set_value(float(d["material"].get("make_tileable", 0)))
		if "models" in d:
			self.models.setText("; ".join(d["models"]))
		self.schedule()

	def save_settings(self):
		f, _ = QFileDialog.getSaveFileName(self, "Save settings", "maps.json", "JSON (*.json)")
		if f:
			Path(f).write_text(json.dumps(self.settings(), indent=1), encoding="utf-8")

	def load_settings(self):
		f, _ = QFileDialog.getOpenFileName(self, "Load settings", "", "JSON (*.json)")
		if f:
			self.apply_settings(json.loads(Path(f).read_text(encoding="utf-8")))

	def reset(self):
		_write(self.nmo_widgets, nm.MapOptions().to_dict())
		_write(self.gen_widgets, matgen.GenOptions().to_dict())
		self.seamless.setCurrentText("wrap")
		self.tileable.set_value(0.0)
		self.schedule()

	def export_rule(self):
		"""(kind, inputs, options) for build.BUILDERS: the export is exactly what a manifest would run."""
		m = self.current_mode()
		packs = [k for k, cb in self.pack_boxes.items() if cb.isChecked()]
		common = {"format": self.fmt.currentText(), "bits": 16 if self.bits16.isChecked() else 8,
			"gx": self.gx.isChecked(), "max_edge": self.max_edge.value(), "lit_preview": True}
		if self.shape.currentText() in matpreview.SHAPES:	# the 3D view too, and the material on that shape as .glb
			common.update(render=[self.shape.currentText()], glb=self.shape.currentText(), render_tile=self.tile3d.value())
			if self.env_edit.text():
				common["render_env"] = self.env_edit.text()
		if m == "photo":
			opts = {**self.gen_options().to_dict(), **common, "model": self.model_specs()}
			if self.preset.currentIndex() > 0:
				opts["preset"] = self.preset.currentText()
			return "material", [str(self.sources["photo"])], opts
		opts = {**self.nmo_options().to_dict(), **common, "pack": packs}
		if m == "pictures":
			opts["set"] = {d: str(self.sources[d]) for d in nm.DIRECTIONS}
			return "maps", [str(self.sources["above"])], opts
		return "maps", [str(self.sources["height"])], opts

	def export(self):
		if not self.ready():
			self.status.setText("Pick the source pictures first.")
			return
		from ..core import build

		kind, inputs, opts = self.export_rule()
		out = Path(self.out_edit.text())

		def work(_signals):
			rule = build.Rule(kind, inputs, "", opts)
			units = build.BUILDERS[kind](rule, Path.cwd(), out, {}, None)
			g = build.run_units(units)
			return [str(w.path) for r in g.units for w in r.written]

		task = Task(lambda s: (out, work(s)))
		task.signals.result.connect(self._exported)
		task.signals.error.connect(self._fail)
		self.pool.start(task)

	def _exported(self, payload):
		out, files = payload
		self.log(f"wrote {len(files)} files to {out}")
		for f in files:
			self.log("  " + f)
		self.status.setText(f"Exported {len(files)} files.")

	# -- drag and drop --------------------------------------------------------

	def dragEnterEvent(self, e):	# noqa: N802
		if e.mimeData().hasUrls():
			e.acceptProposedAction()

	def dropEvent(self, e):	# noqa: N802
		self.add_paths([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])
