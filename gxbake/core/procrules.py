"""Build rules for procedural assets: [[kit]], [[flare]] and [[imposter]] (also behind the CLI).

Each rule turns its inputs into `build.Unit`s whose textures go through
`autotex` like every other texture, so they share budgets and the fingerprint
cache. Inputs are not always files: a kit rule's inputs are asset specs
(`glow`, `snowflake:style=lace`, `@weather`), a flare rule's are preset names
or definition files, an imposter rule's are model files or procedural meshes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import autotex
from .build import Rule, Unit, Written, _job_opts, _preview, _save, expand, safe_name, write_images


def _opts(rule: Rule, defaults: dict, role: str, rgba: np.ndarray, wrap: str, mipmaps: bool | None = None) -> dict:
	"""Job options: the rule's (formats, min_db, …) with this texture's role, wrap and size."""
	g = {**defaults, **rule.options}
	o = _job_opts(rule, {**defaults, "role": g.get("role", role)})
	if "max_edge" not in rule.options:	# keep generated sizes unless the rule caps them (a budget can still shrink)
		o["max_edge"] = max(int(o["max_edge"]), *rgba.shape[:2])
	o["wrap"] = wrap
	o["min_edge"] = min(int(o["min_edge"]), *rgba.shape[:2])
	if mipmaps is not None and "mipmaps" not in rule.options:
		o["mipmaps"] = mipmaps
	return o


def _container(rule: Rule, defaults: dict) -> str:
	c = rule.get("container", defaults.get("container", "tpl"))
	if c not in ("tpl", "bti"):
		raise ValueError(f"procedural rules write tpl or bti, not {c!r}")
	return c


def _png(path: Path, rgba: np.ndarray) -> Written:
	from PIL import Image

	path.parent.mkdir(parents=True, exist_ok=True)
	Image.fromarray(rgba).save(path)
	return Written(path, path.stat().st_size, "png")


# -- [[kit]] -----------------------------------------------------------------------------------------------


def kit_units(rule: Rule, root: Path, out: Path, defaults: dict, preview: Path | None = None) -> list[Unit]:
	from . import kit

	overrides = {k: v for k, v in rule.options.items() if k in ("colour", "color")}
	made = kit.make_all(list(rule.inputs), int(rule.get("seed", 0)), int(rule.get("size", 0)), overrides)
	name = safe_name(str(rule.get("name", "kit")))
	container = _container(rule, defaults)
	jobs = []
	for m in made:
		o = _opts(rule, defaults, m.asset.role, m.sheet, m.asset.wrap, False if len(m.frames) > 1 else None)
		jobs.append(autotex.TexJob(m.key, m.sheet, **o, meta={"map": m.key, **m.info()}))
	stem = out / name

	def write_kit(placed, made=made, stem=stem):
		infos = []
		for m, p in zip(made, placed):
			inf = m.info()
			k = p.image.width / m.sheet.shape[1]	# a budget may have halved the sheet
			inf["frame"] = [max(1, round(inf["frame"][0] * k)), max(1, round(inf["frame"][1] * k))]
			inf.update(index=len(infos), format=p.image.fmt, size=[p.image.width, p.image.height], bytes=p.option.bytes)
			infos.append(inf)
		res = write_images(placed, stem, container)
		if container == "tpl":
			res.append(_save(stem.with_suffix(".h"), kit.c_header(made, stem.name).encode(), "header"))
		res.append(_save(stem.with_suffix(".kit.json"), json.dumps({"assets": infos}, indent=1).encode(), "json"))
		if rule.get("spr"):
			from .particles import sprite_bytes

			for m in made:
				data, _f = sprite_bytes(m.frames, m.asset.blend == "add", max(m.frames[0].shape[:2]))
				res.append(_save(stem.parent / f"{m.key}.spr", data, "spr"))
		if rule.get("png"):
			res += [_png(stem.parent / "png" / f"{m.key}.png", m.sheet) for m in made]
		return res + _preview(placed, preview)

	return [Unit("kit", name, jobs, write_kit, [], info={"assets": [m.info() for m in made]})]


# -- [[flare]] ---------------------------------------------------------------------------------------------


def flare_units(rule: Rule, root: Path, out: Path, defaults: dict, preview: Path | None = None) -> list[Unit]:
	from . import flare

	container = _container(rule, defaults)
	units = []
	for spec in rule.inputs:
		p = Path(spec)
		src = p if p.is_absolute() else root / p
		f = flare.load(str(src) if p.suffix.lower() in (".json", ".toml") else spec,
			int(rule.get("aperture", 6)), int(rule.get("seed", 0)))
		if rule.get("fade_edge") is not None:
			f.fade_edge = float(rule.get("fade_edge"))
		if rule.get("base_size") is not None:
			f.base_size = float(rule.get("base_size"))
		texs = flare.textures(f)
		jobs = []
		for s, t in zip(f.shapes, texs):
			o = _opts(rule, defaults, "color" if s.kind == "spectral" else "mask", t, "clamp")
			jobs.append(autotex.TexJob(f"{f.name}/{s.key}", t, **o, meta={"map": s.key}))
		stem = out / safe_name(f.name)

		def write_flare(placed, f=f, texs=texs, stem=stem):
			res = write_images(placed, stem, container)
			res.append(_save(stem.with_suffix(".gcflare"), flare.to_bytes(f), "gcflare"))
			d = flare.to_dict(f)
			d["textures"] = [{"key": s.key, "format": p.image.fmt, "size": [p.image.width, p.image.height]}
				for s, p in zip(f.shapes, placed)]
			res.append(_save(stem.with_suffix(".flare.json"), json.dumps(d, indent=1).encode(), "json"))
			if rule.get("spr"):
				from .particles import sprite_bytes

				for s, t in zip(f.shapes, texs):
					res.append(_save(stem.parent / f"{stem.name}_{s.key}.spr", sprite_bytes([t], True, max(t.shape[:2]))[0], "spr"))
			if rule.get("png"):
				res += [_png(stem.parent / "png" / f"{stem.name}_{s.key}.png", t) for s, t in zip(f.shapes, texs)]
			if preview is not None:
				dec = [p.image.decode() for p in placed]	# what the GameCube samples
				shot = flare.composite(f, dec, 640 * 0.22, 480 * 0.28, 640, 480)
				res.append(_png(preview / f"{stem.name}_flare.png", shot))
			return res

		units.append(Unit("flare", f.name, jobs, write_flare, [src] if src.exists() else [], info=flare.describe(f)))
	return units


# -- [[imposter]] --------------------------------------------------------------------------------------------

MODEL_EXTS = {".mdl", ".obj", ".fbx", ".gltf", ".glb", ".dae", ".3ds", ".ply", ".stl", ".x", ".blend", ".smd",
	".vmdl_c", ".vmesh_c", ".dmx", ".usd", ".usda", ".usdz", ".md2", ".md3", ".lwo", ".ase", ".ms3d", ".b3d", ".off"}


def _pitches(v) -> list[float]:
	if v is None:
		return [0.0]
	if isinstance(v, (int, float)):
		return [float(v)]
	if isinstance(v, str):
		return [float(x) for x in v.split(",") if x.strip()]
	return [float(x) for x in v]


def imposter_units(rule: Rule, root: Path, out: Path, defaults: dict, preview: Path | None = None) -> list[Unit]:
	from . import imposter

	container = _container(rule, defaults)
	sources: list[tuple[str, Path | None]] = []
	for raw in rule.inputs:
		if raw.partition(":")[0] in imposter.PROCEDURAL and not (root / raw).exists():
			sources.append((raw, None))
		else:
			sources += [(str(f), f) for f, _b in expand([raw], root, MODEL_EXTS)]
	if not sources:
		raise ValueError("no models found for the imposter rule")
	layout = str(rule.get("layout", "ring"))
	frame = int(rule.get("frame", 64 if layout == "ring" else 32))
	units = []
	for spec, f in sources:
		mesh = imposter.load(spec, float(rule.get("scale", 1.0)))
		imp = imposter.bake(mesh, layout, int(rule.get("yaws", 8)), _pitches(rule.get("pitches")), int(rule.get("grid", 8)),
			frame, int(rule.get("supersample", 3)), str(rule.get("alpha", "cutout")), bool(rule.get("normals", False)),
			float(rule.get("shade", 0.4)), None, int(rule.get("gutter", 2)))
		role = "color"
		jobs = [autotex.TexJob(f"{imp.name}/color", imp.atlas, **_opts(rule, defaults, role, imp.atlas, "clamp", False),
			meta={"map": "color"})]
		if imp.normals is not None:
			jobs.append(autotex.TexJob(f"{imp.name}/normal", imp.normals,
				**_opts(rule, defaults, "normal", imp.normals, "clamp", False), meta={"map": "normal"}))
		stem = out / safe_name(imp.name)

		def write_imp(placed, imp=imp, stem=stem):
			k = placed[0].image.width / imp.atlas.shape[1]
			if k != 1:	# a budget shrank the atlas: the layout scales with it
				imp.frame_w, imp.frame_h = max(1, round(imp.frame_w * k)), max(1, round(imp.frame_h * k))
				imp.gutter = int(imp.gutter * k)
				from PIL import Image

				imp.atlas = np.asarray(Image.fromarray(imp.atlas).resize((placed[0].image.width, placed[0].image.height)))
			res = write_images(placed, stem, container)
			res.append(_save(stem.with_suffix(".gcimp"), imposter.to_bytes(imp), "gcimp"))
			d = imposter.describe(imp)
			d["textures"] = [{"map": p.job.meta.get("map"), "format": p.image.fmt, "size": [p.image.width, p.image.height]}
				for p in placed]
			res.append(_save(stem.with_suffix(".imposter.json"), json.dumps(d, indent=1).encode(), "json"))
			if rule.get("spr"):
				res.append(_save(stem.with_suffix(".spr"), imposter.sprite(imp), "spr"))
			if rule.get("png"):
				res.append(_png(stem.parent / "png" / f"{stem.name}.png", imp.atlas))
			if preview is not None:
				res.append(_png(preview / f"{stem.name}_imposter.png", placed[0].image.decode()))
			return res

		units.append(Unit("imposter", imp.name, jobs, write_imp, [f] if f else [], notes=list(imp.warnings),
			info=imposter.describe(imp)))
	return units



# -- one-call helpers (GUI, scripts) ----------------------------------------------------------------------

KINDS = ("kit", "flare", "imposter", "sky")


def units_for(kind: str, inputs: list[str], options: dict, out: Path, preview: Path | None = None) -> list[Unit]:
	from .build import BUILDERS

	if kind not in KINDS:
		raise ValueError(f"unknown procedural kind {kind!r} (one of {', '.join(KINDS)})")
	return BUILDERS[kind](Rule(kind, list(inputs), "", dict(options)), Path.cwd(), out, {}, preview)


def generate(kind: str, inputs: list[str], options: dict, out: Path, budget: int = 0, preview: Path | None = None):
	"""Make and write: returns build.GroupResult."""
	from .build import run_units

	return run_units(units_for(kind, inputs, options, out, preview), budget)


def show(kind: str, spec: str, options: dict) -> dict:
	"""What a GUI shows for one spec: title, the generated picture, what the GameCube will sample, facts."""
	options = dict(options)
	if kind == "kit":
		from . import kit

		m = kit.make(spec, int(options.get("seed", 0)), int(options.get("size", 0)),
			{k: v for k, v in options.items() if k in ("colour", "color")})
		source = m.sheet
		info = m.info()
		role, wrap = m.asset.role, m.asset.wrap
		title = f"kit: {m.key} — {m.asset.help}"
	elif kind == "flare":
		from . import flare

		f = flare.load(spec, int(options.get("aperture", 6)), int(options.get("seed", 0)))
		texs = flare.textures(f)
		source = flare.composite(f, texs, 640 * 0.22, 480 * 0.28, 640, 480)
		source = np.concatenate((source, np.full(source.shape[:2] + (1,), 255, np.uint8)), -1)
		info = flare.describe(f)
		role, wrap = "mask", "clamp"
		title = f"flare: {f.name} ({len(f.elements)} elements)"
		placed = [autotex.choose(autotex.TexJob(s.key, t, autotex.ROLES["color" if s.kind == "spectral" else "mask"],
			max_edge=max(t.shape[:2]), wrap="clamp")) for s, t in zip(f.shapes, texs)]
		result = flare.composite(f, [p.image.decode() for p in placed], 640 * 0.22, 480 * 0.28, 640, 480)
		info["textures"] = ", ".join(f"{p.job.name} {p.image.fmt} {p.image.width}×{p.image.height}" for p in placed)
		info["layout bytes"] = info.pop("bytes")
		info["texture bytes"] = sum(p.option.bytes for p in placed)
		info["shapes"] = ", ".join(info["shapes"])
		return {"title": title, "source": source, "result": result, "info": info}
	elif kind == "sky":
		from . import skybox

		sky = skybox.build([Path(spec)], skybox.SkyOptions(), options.get("name"))
		src = skybox.cross_preview(sky.sides)
		res = skybox.cross_preview(sky.decoded())
		return {"title": f"sky: {sky.name} (procedural)", "source": src, "result": res,
			"info": {"name": sky.name, "sides": "6 × 128² CMPR", "bytes": sum(map(len, sky.cmpr.values())),
				"files": f"media/sky_{sky.name}{{rt,bk,lf,ft,up,dn}}.cmp", "worldspawn": f'"skyname" "{sky.name}"'}}
	elif kind == "imposter":
		from . import imposter

		mesh = imposter.load(spec, float(options.get("scale", 1.0)))
		layout = str(options.get("layout", "ring"))
		imp = imposter.bake(mesh, layout, int(options.get("yaws", 8)), _pitches(options.get("pitches")),
			int(options.get("grid", 8)), int(options.get("frame", 64 if layout == "ring" else 32)),
			int(options.get("supersample", 3)), str(options.get("alpha", "cutout")), False, float(options.get("shade", 0.4)))
		source, info, role, wrap = imp.atlas, imposter.describe(imp), "color", "clamp"
		title = f"imposter: {imp.name} ({imp.count} frames, {mesh.tris.shape[0]} triangles)"
	else:
		raise ValueError(f"unknown procedural kind {kind!r}")
	p = autotex.choose(autotex.TexJob(spec, source, autotex.ROLES[role], max_edge=max(source.shape[:2]), wrap=wrap,
		mipmaps=False))
	info = {**{k: v for k, v in info.items() if not isinstance(v, (list, dict)) or k in ("frame", "atlas", "world")},
		"format": p.image.fmt, "texture bytes": p.option.bytes, "PSNR": "lossless" if p.option.db == float("inf") else f"{p.option.db:.1f} dB"}
	return {"title": title, "source": source, "result": p.image.decode(), "info": info}
