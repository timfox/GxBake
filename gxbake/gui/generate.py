"""The Generate tab: procedural kit assets, lens flares and imposters, previewed and written in place."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from PySide6.QtWidgets import (
	QCheckBox,
	QComboBox,
	QFileDialog,
	QFormLayout,
	QHBoxLayout,
	QLabel,
	QLineEdit,
	QPushButton,
	QSpinBox,
	QStackedWidget,
	QVBoxLayout,
	QWidget,
)

from ..core import flare, imposter, kit, procsky
from .widgets import Task

KIND_LABELS = {"kit": "Starter asset", "flare": "Lens flare", "imposter": "Imposter", "sky": "Sky"}


class GeneratePanel(QWidget):
	"""Pick what to generate, preview it in the main panes, write it under <output>/procedural/.

	host must provide: show_procedural(pv), log(str), output_dir() -> Path, pool (QThreadPool), written_done(result).
	"""

	def __init__(self, host, parent=None):
		super().__init__(parent)
		self.host = host
		self.gen = 0
		lay = QVBoxLayout(self)
		top = QFormLayout()
		self.kind = QComboBox()
		for k, v in KIND_LABELS.items():
			self.kind.addItem(v, k)
		top.addRow("Make:", self.kind)
		lay.addLayout(top)

		self.stack = QStackedWidget()
		lay.addWidget(self.stack)

		# kit
		w = QWidget()
		f = QFormLayout(w)
		self.k_asset = QComboBox()
		for a in kit.ASSETS.values():
			self.k_asset.addItem(f"{a.name}  ({a.group})", a.name)
		for b in kit.BUNDLES:
			self.k_asset.addItem(f"@{b}  (bundle)", f"@{b}")
		f.addRow("Asset:", self.k_asset)
		self.k_params = QLineEdit()
		self.k_params.setPlaceholderText("e.g. style=lace,variants=4")
		f.addRow("Parameters:", self.k_params)
		self.k_help = QLabel()
		self.k_help.setWordWrap(True)
		self.k_help.setStyleSheet("color: #999;")
		f.addRow(self.k_help)
		self.k_spr = QCheckBox("Also GoldSrc sprites")
		f.addRow(self.k_spr)
		self.stack.addWidget(w)

		# flare
		w = QWidget()
		f = QFormLayout(w)
		self.f_preset = QComboBox()
		self.f_preset.addItems(list(flare.PRESETS))
		self.f_preset.setEditable(True)	# a path to a .json/.toml works too
		f.addRow("Preset or file:", self.f_preset)
		self.f_aperture = QSpinBox()
		self.f_aperture.setRange(3, 12)
		self.f_aperture.setValue(6)
		f.addRow("Aperture blades:", self.f_aperture)
		self.f_spr = QCheckBox("Also GoldSrc sprites")
		f.addRow(self.f_spr)
		self.stack.addWidget(w)

		# imposter
		w = QWidget()
		f = QFormLayout(w)
		row = QHBoxLayout()
		self.i_model = QLineEdit("tree:1")
		self.i_model.setToolTip("A model file, or tree:SEED / rock:SEED")
		row.addWidget(self.i_model, 1)
		b = QPushButton("Browse…")
		b.clicked.connect(self._browse_model)
		row.addWidget(b)
		f.addRow("Model:", row)
		self.i_layout = QComboBox()
		self.i_layout.addItems(list(imposter.LAYOUTS))
		f.addRow("Layout:", self.i_layout)
		self.i_yaws = QSpinBox()
		self.i_yaws.setRange(1, 64)
		self.i_yaws.setValue(8)
		f.addRow("Ring views:", self.i_yaws)
		self.i_pitches = QLineEdit("0")
		f.addRow("Ring pitches:", self.i_pitches)
		self.i_grid = QSpinBox()
		self.i_grid.setRange(2, 32)
		self.i_grid.setValue(8)
		f.addRow("Octa grid:", self.i_grid)
		self.i_frame = QComboBox()
		self.i_frame.addItems(["16", "32", "64", "128", "256"])
		self.i_frame.setCurrentText("64")
		f.addRow("Frame texels:", self.i_frame)
		self.i_normals = QCheckBox("Also a normal atlas")
		f.addRow(self.i_normals)
		self.stack.addWidget(w)

		# sky
		w = QWidget()
		f = QFormLayout(w)
		self.s_preset = QComboBox()
		self.s_preset.addItems(list(procsky.PRESETS))
		f.addRow("Time of day:", self.s_preset)
		self.s_params = QLineEdit()
		self.s_params.setPlaceholderText("e.g. sun=6,clouds=0.6,moon=0.5")
		self.s_params.setToolTip("sun azimuth clouds cloud_scale cloud_height haze stars moon moon_el moon_az "
			"zenith horizon ground (RRGGBB)")
		f.addRow("Parameters:", self.s_params)
		self.s_name = QLineEdit()
		self.s_name.setPlaceholderText("sky name (worldspawn skyname); default: the preset")
		f.addRow("Name:", self.s_name)
		self.stack.addWidget(w)

		common = QFormLayout()
		self.seed = QSpinBox()
		self.seed.setRange(0, 1_000_000)
		common.addRow("Seed:", self.seed)
		self.budget = QLineEdit()
		self.budget.setPlaceholderText("e.g. 64K (empty: no limit)")
		common.addRow("Budget:", self.budget)
		lay.addLayout(common)
		btns = QHBoxLayout()
		self.b_preview = QPushButton("Preview")
		self.b_preview.clicked.connect(self.preview)
		self.b_random = QPushButton("New seed")
		self.b_random.clicked.connect(self._reseed)
		self.b_make = QPushButton("Generate")
		self.b_make.clicked.connect(self.make)
		for b in (self.b_preview, self.b_random, self.b_make):
			btns.addWidget(b)
		lay.addLayout(btns)
		self.status = QLabel("")
		self.status.setWordWrap(True)
		lay.addWidget(self.status)
		lay.addStretch(1)

		self.kind.currentIndexChanged.connect(self._kind_changed)
		self.k_asset.currentIndexChanged.connect(self._asset_help)
		self._asset_help()

	# -- state -------------------------------------------------------------------------

	def current_kind(self) -> str:
		return self.kind.currentData()

	def _kind_changed(self):
		self.stack.setCurrentIndex(self.kind.currentIndex())

	def _asset_help(self):
		name = self.k_asset.currentData() or ""
		if name.startswith("@"):
			self.k_help.setText("Bundle: " + ", ".join(kit.BUNDLES[name[1:]]))
			return
		a = kit.ASSETS.get(name)
		if a:
			self.k_help.setText(a.help + ("\nParameters: " + ", ".join(a.params) if a.params else ""))

	def _browse_model(self):
		fn, _ = QFileDialog.getOpenFileName(self, "Model to bake", "", "Models (*.mdl *.obj *.fbx *.gltf *.glb *.dae);;All files (*)")
		if fn:
			self.i_model.setText(fn)

	def _reseed(self):
		self.seed.setValue((self.seed.value() * 1103515245 + 12345) % 1_000_000)
		self.preview()

	def spec(self) -> tuple[str, list[str], dict]:
		kind = self.current_kind()
		opts: dict = {"seed": self.seed.value()}
		if kind == "kit":
			name = self.k_asset.currentData()
			p = self.k_params.text().strip()
			spec = f"{name}:{p}" if p and not name.startswith("@") else name
			if self.k_spr.isChecked():
				opts["spr"] = True
			return kind, [spec], opts
		if kind == "flare":
			opts["aperture"] = self.f_aperture.value()
			if self.f_spr.isChecked():
				opts["spr"] = True
			return kind, [self.f_preset.currentText().strip()], opts
		if kind == "sky":
			p = self.s_params.text().strip()
			p = ",".join(x for x in (p, f"seed={self.seed.value()}" if self.seed.value() else "") if x)
			if self.s_name.text().strip():
				opts["name"] = self.s_name.text().strip()
			opts.pop("seed")
			return kind, [f"@{self.s_preset.currentText()}" + (f":{p}" if p else "")], opts
		opts.update(layout=self.i_layout.currentText(), yaws=self.i_yaws.value(), pitches=self.i_pitches.text(),
			grid=self.i_grid.value(), frame=int(self.i_frame.currentText()), mipmaps=False)
		if self.i_normals.isChecked():
			opts["normals"] = True
		return kind, [self.i_model.text().strip()], opts

	# -- actions ---------------------------------------------------------------------------

	def preview(self):
		from ..core import procrules

		kind, specs, opts = self.spec()
		spec = specs[0]
		if kind == "kit" and spec.startswith("@"):
			spec = kit.BUNDLES[spec[1:]][0]
		self.gen += 1
		gen = self.gen
		self.status.setText("rendering…")

		def work(_signals):
			return gen, procrules.show(kind, spec, opts)

		t = Task(work)
		t.signals.result.connect(self._previewed)
		t.signals.error.connect(self._failed)
		self.host.pool.start(t)

	def _previewed(self, payload):
		gen, d = payload
		if gen != self.gen:
			return
		self.status.setText("")
		self.host.show_procedural(SimpleNamespace(title=d["title"], source=d["source"], result=d["result"], info=d["info"]))

	def _failed(self, tb):
		line = tb.strip().splitlines()[-1]
		self.status.setText(line)
		self.host.log(line)

	def make(self):
		from ..core import budget as bud
		from ..core import procrules

		kind, specs, opts = self.spec()
		# skies go where the port reads them (media/sky_*.cmp under the staged output)
		out = Path(self.host.output_dir()) if kind == "sky" else Path(self.host.output_dir()) / "procedural" / kind
		limit = bud.parse_size(self.budget.text()) if self.budget.text().strip() else 0
		self.status.setText("generating…")

		def work(_signals):
			return procrules.generate(kind, specs, opts, out, limit)

		t = Task(work)
		t.signals.result.connect(self._made)
		t.signals.error.connect(self._failed)
		self.host.pool.start(t)

	def _made(self, g):
		files = [w for r in g.units for w in r.written]
		self.status.setText(f"wrote {len(files)} files ({g.total} texture bytes)" + ("" if g.fits else " — over budget"))
		for w in files:
			self.host.log(f"generated {w.path} ({w.bytes} bytes)")
		self.host.written_done(g)
