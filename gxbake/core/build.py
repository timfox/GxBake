"""Batch and manifest-driven builds: many sources in, GameCube files out, under budgets.

Every converter here turns its inputs into *units*. A unit is a set of
autotex jobs (textures whose format and size are still open) plus a writer
that saves them once they are placed. All the units that share a budget are
placed together by `autotex.fit`, so a texture pool's bytes go where they
buy the most picture, across texture folders, PBR materials, HDR lightmaps
and sphere maps alike. Skies are fixed (128² CMPR, the port's only size) and
are only counted.

	gxbake build                      # reads ./gxbake.toml (or .json)
	gxbake build assets.toml --force  # ignore the incremental cache
	gxbake build --init               # write a commented example manifest

Manifest (TOML or JSON), paths relative to the manifest:

	[build]
	output = "build/gc"     # every rule's `output` is under this
	budget = "448K"         # shared by every rule without its own budget (0 = none)
	min_db = 38             # default quality floor
	jobs = 4                # worker processes for encoding

	[[textures]]            # any images → auto-picked GX formats
	inputs = ["art/ui/**/*.png"]
	role = "ui"             # auto | color | world | ui | mask | normal | lightmap
	container = "tpl"       # tpl (one per image) | bti | gct (one CMPR pack) | combined tpl via `combine`
	combine = "ui.tpl"      # optional: every image in one TPL plus a .h of indices

	[[pbr]]                 # material sets or glTF/GLB → baked maps + .gxmat
	inputs = ["materials"]
	preset = "lit"          # prelit | lit | emboss | indirect
	env = "sky/studio.hdr"  # sphere map for the indirect preset

	[[maps]]                # height pictures / 4 lit photos → normal, displacement, AO, specular
	inputs = ["bumps/*.png"]
	gx = true               # also IA8/I4/I8 TPLs under the budget; pack = ["normal-ao"] for one RGBA
	normal = { strength = 2.5, level = 7 }
	[[material]]            # colour photos → generated PBR set (matgen), optionally baked for GX
	inputs = ["photos/*.jpg"]
	preset = "lit"
	[[hdr]]                 # EXR/HDR/PFM → tone-mapped textures or overbright lightmaps
	inputs = ["lightmaps/*.exr"]
	mode = "lightmap"       # texture | lightmap
	overbright = "auto"     # 1 | 2 | 4 | auto (smallest TEV scale that does not clip)

	[[sphere]]              # panoramas/cubemaps → GX sphere maps for reflections
	inputs = ["env/*.hdr"]
	size = 128
	roughness = 0.2

	[[sky]]                 # → media/sky_<name><side>.cmp
	inputs = ["sky/canyon.hdr"]
	tonemap = "aces"

	[[camera]]              # glTF/DAE/FBX/JSON/CSV/BSP camera paths → .gcam keyframe tracks
	inputs = ["cutscenes/*.glb"]
	output = "media"
	combine = "cam_c1a0.gcam"   # every clip in one file (default: one .gcam per source)
	pos_tol = 0.25          # GoldSrc units; rot_tol (degrees), fov_tol (degrees)
	max_bytes = "4K"        # loosen the tolerances until the file fits
	[[intro]]               # startup bumpers → media/<name>.gcvid + .gcpcm, in order in media/StartupVids.txt
	inputs = ["movies/studio.mp4", "movies/engine.mov"]   # play order; a glob is sorted by name
	output = ""             # the game folder (default: [build] output)
	fps = 15
	size = "320x240"        # at most what the port uploads
	audio = true
	legacy = false          # true: little-endian GCV2/GCPA for ports older than the GCV3/GCPB player
	[[gi]]                  # GoldSrc BSPs → radiosity lightmaps (docs/gi.md)
	inputs = ["maps/*.bsp"]
	bounces = 3             # light bounces between surfaces
	rad = "lights.rad"      # texture lights
	ao = 0.5                # ambient occlusion on indirect and sky light
	budget = "800K"         # per map; each map is its own group
	[[chanpack]]            # colour map + AO/gloss/height/masks → the fewest GX texture bytes (.tpl + .json)
	inputs = ["materials/*_albedo.png"]   # one material per colour map
	channels = { ao = "{name}_ao.png", gloss = "{name}_rough.png:invert", height = "{name}_height.png@36" }
	strip = "_albedo"       # cut from the colour map's stem to get {name}
	db = 40                 # floor for every channel without its own @DB
	base_db = 38
	[[dl]]                  # static studio models → .gxdl display lists, smallest vertex format per attribute
	inputs = ["gc_studio/*.mdl"]
	pos_tol = 0.125         # model units (the port's GCsd: 0.5); uv_tol (texels), nrm_tol (degrees)
	normals = false
	ao = 0.8                # ambient occlusion baked into the vertex colour (draw with GX_MODULATE)

Lightmap atlases are per map (the port loads one map's at a time), so every
BSP of a [[gi]] rule is placed against its own budget, default 800 KiB.
"""

from __future__ import annotations

import fnmatch
import glob
import hashlib
import json
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import autotex, byteorder, gct, tpl
from .budget import parse_size

STATE_FILE = ".gxbake-build.json"
CONTAINERS = ("tpl", "bti", "gct")
RULE_KINDS = ("textures", "pbr", "maps", "material", "hdr", "sphere", "sky", "camera", "gi", "intro", "chanpack", "dl",
	"kit", "flare", "imposter")
GI_BUDGET = "800K"	# the port's lightmap atlas window (vid_gamecube.c GC_PackCapLightmapAtlas)


@dataclass
class Written:
	path: Path
	bytes: int
	kind: str


@dataclass
class Unit:
	kind: str
	name: str
	jobs: list[autotex.TexJob]
	write: Callable[[list[autotex.Placed]], list[Written]]
	inputs: list[Path] = field(default_factory=list)
	fixed_bytes: int = 0	# memory the unit takes that no budget step can change (skies)
	notes: list[str] = field(default_factory=list)
	info: dict = field(default_factory=dict)


@dataclass
class UnitResult:
	unit: Unit
	placed: list[autotex.Placed]
	written: list[Written]


@dataclass
class GroupResult:
	budget: int
	total: int
	fits: bool
	units: list[UnitResult]
	skipped: bool = False


# -- shared helpers ----------------------------------------------------------------------------------


def safe_name(text: str, n: int = 64) -> str:
	return (re.sub(r"[^a-z0-9_]+", "_", text.lower()).strip("_") or "tex")[:n]


def expand(inputs: list[str], root: Path, exts: set[str] | None = None, recursive: bool = True) -> list[tuple[Path, Path]]:
	"""(file, base) pairs for paths, folders and globs; `base` keeps sub-folders in the output."""
	from .imageformats import EXTENSIONS

	exts = exts if exts is not None else set(EXTENSIONS)
	out: list[tuple[Path, Path]] = []
	seen: set[Path] = set()
	for raw in inputs:
		p = Path(raw)
		p = p if p.is_absolute() else root / p
		if any(c in raw for c in "*?["):
			hits = [Path(h) for h in sorted(glob.glob(str(p), recursive=True))]
			base = Path(str(p).split("*")[0].split("?")[0].split("[")[0])
			base = base if base.is_dir() else base.parent
			pairs = [(h, base) for h in hits if h.is_file()]
		elif p.is_dir():
			it = p.rglob("*") if recursive else p.iterdir()
			pairs = [(f, p) for f in sorted(it) if f.is_file()]
		else:
			pairs = [(p, p.parent)]
		for f, b in pairs:
			if f.suffix.lower() in exts and f.resolve() not in seen:
				seen.add(f.resolve())
				out.append((f, b))
	return out


def _rel_stem(f: Path, base: Path) -> Path:
	try:
		rel = f.relative_to(base)
	except ValueError:
		rel = Path(f.name)
	return rel.parent / safe_name(rel.stem)


def _preview(placed: list[autotex.Placed], folder: Path | None) -> list[Written]:
	if folder is None:
		return []
	from PIL import Image

	folder.mkdir(parents=True, exist_ok=True)
	out = []
	for p in placed:
		f = folder / f"{safe_name(p.job.name)}.png"
		Image.fromarray(p.image.decode()).save(f)
		out.append(Written(f, f.stat().st_size, "preview"))
	return out


def _save(path: Path, data: bytes, kind: str) -> Written:
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_bytes(data)
	return Written(path, len(data), kind)


def gct_entry(p: autotex.Placed) -> gct.GctEntry:
	"""A placed CMPR texture as a GCWT pack entry (the port's world-texture format)."""
	im = p.image
	if im.fmt != "CMPR":
		raise ValueError(f"{p.job.name}: .gct holds CMPR only, got {im.fmt}")
	body = im.data
	alpha = bool((p.job.rgba[..., 3] < 128).any())
	tag = int(hashlib.md5(body).hexdigest()[:4], 16)
	return gct.GctEntry(safe_name(p.job.name, 15), im.width, im.height, len(im.levels),
		gct.GC_WT_FLAG_ALPHA if alpha else 0, tag, body)


def write_images(placed: list[autotex.Placed], out_stem: Path, container: str) -> list[Written]:
	"""One TPL holding every image (in order), or one BTI per image."""
	if container == "tpl":
		return [_save(out_stem.with_suffix(".tpl"), tpl.write_tpl([p.image for p in placed]), "tpl")]
	if container == "bti":
		if len(placed) == 1:
			return [_save(out_stem.with_suffix(".bti"), tpl.write_bti(placed[0].image), "bti")]
		return [_save(out_stem.parent / f"{out_stem.name}_{p.job.meta.get('map', i)}.bti", tpl.write_bti(p.image), "bti")
			for i, p in enumerate(placed)]
	raise ValueError(f"unknown container {container!r}")


def c_header(names: list[str], guard: str) -> str:
	g = safe_name(guard).upper()
	lines = [f"/* generated by gxbake: TPL image indices */", f"#ifndef {g}_H", f"#define {g}_H", ""]
	lines += [f"#define {g}_{safe_name(n).upper()} {i}" for i, n in enumerate(names)]
	lines += [f"#define {g}_COUNT {len(names)}", "", f"#endif", ""]
	return "\n".join(lines)


# -- rules → units -----------------------------------------------------------------------------------


@dataclass
class Rule:
	kind: str
	inputs: list[str]
	output: str = ""
	options: dict = field(default_factory=dict)

	def get(self, key: str, default=None):
		return self.options.get(key, default)


def _job_opts(rule: Rule, defaults: dict) -> dict:
	g = {**defaults, **rule.options}
	fm = g.get("formats")
	if isinstance(fm, str):
		fm = [x.strip().upper() for x in fm.split(",") if x.strip()]
	role = g.get("role", "auto")
	if role not in autotex.ROLES:
		raise ValueError(f"unknown role {role!r} (one of {', '.join(autotex.ROLES)})")
	return {"formats": tuple(fm) if fm else autotex.ROLES[role], "min_db": float(g.get("min_db", 38.0)),
		"max_edge": int(g.get("max_edge", 256)), "min_edge": int(g.get("min_edge", 8)),
		"mipmaps": bool(g.get("mipmaps", True)), "pow2": bool(g.get("pow2", True)),
		"wrap": g.get("wrap", "repeat"), "weight": float(g.get("weight", 1.0))}


def texture_units(rule: Rule, root: Path, out: Path, defaults: dict, preview: Path | None = None) -> list[Unit]:
	from .images import load_rgba

	o = _job_opts(rule, defaults)
	container = rule.get("container", defaults.get("container", "tpl"))
	if container not in CONTAINERS:
		raise ValueError(f"unknown container {container!r} (one of {', '.join(CONTAINERS)})")
	if container == "gct":
		o["formats"] = ("CMPR",)
	files = expand(rule.inputs, root, recursive=bool(rule.get("recursive", True)))
	exclude = rule.get("exclude", [])
	files = [(f, b) for f, b in files if not any(fnmatch.fnmatch(f.name, x) or fnmatch.fnmatch(str(f), x) for x in exclude)]
	jobs = []
	for f, b in files:
		warn: list[str] = []
		jobs.append(autotex.TexJob(str(_rel_stem(f, b)).replace("\\", "/"), load_rgba(f, warn), **o,
			meta={"source": str(f), "warnings": warn}))
	combine = rule.get("combine")
	if container == "gct" or combine:
		name = combine or "textures.gct"
		path = out / name

		def write_all(placed, path=path, container=container):
			if container == "gct":
				data = gct.write_gct([gct_entry(p) for p in placed])
				res = [_save(path.with_suffix(".gct"), data, "gct")]
			else:
				res = [_save(path.with_suffix(".tpl"), tpl.write_tpl([p.image for p in placed]), "tpl")]
				res.append(_save(path.with_suffix(".h"), c_header([p.job.name for p in placed], path.stem).encode(), "header"))
			return res + _preview(placed, preview)

		return [Unit("textures", path.name, jobs, write_all, [f for f, _ in files])] if jobs else []
	units = []
	for job, (f, b) in zip(jobs, files):
		stem = out / job.name

		def write_one(placed, stem=stem):
			return write_images(placed, stem, container) + _preview(placed, preview)

		units.append(Unit("textures", job.name, [job], write_one, [f]))
	return units


def _env_sphere(rule_env, root: Path, size: int, roughness: float, opts: dict) -> "np.ndarray | None":
	if not rule_env:
		return None
	from . import hdr

	p = Path(rule_env)
	src = hdr.sky_source(p if p.is_absolute() else root / p, opts.get("tonemap", "aces"), float(opts.get("exposure", 0.0)))
	return hdr.sphere_map(src, size, float(opts.get("yaw", 270.0)), float(opts.get("pitch", 0.0)), roughness)


def _pbr_unit(mat, g: dict, root: Path, out: Path, preview: Path | None) -> Unit:
	"""One pbr.Material baked for a preset: its jobs plus a writer for TPL/BTI, .gxmat.json and .gxm."""
	from . import pbr

	preset = g.get("preset", "lit")
	container = g.get("container", "tpl")
	light = g.get("light")
	if isinstance(light, str):
		light = tuple(float(x) for x in light.split(","))
	env_rough = g.get("env_roughness", "auto")
	env = None
	if preset == "indirect" and g.get("env"):
		r = float(np.median(mat.maps["roughness"])) if env_rough == "auto" and "roughness" in mat.maps else \
			0.0 if env_rough == "auto" else float(env_rough)
		env = _env_sphere(g["env"], root, int(g.get("env_size", 128)), r, g)
	bo = pbr.BakeOptions(preset=preset, max_edge=int(g.get("max_edge", 256)), min_db=float(g.get("min_db", 36.0)),
		mipmaps=bool(g.get("mipmaps", True)), detail=float(g.get("detail", 1.0)),
		ao_strength=float(g.get("ao_strength", 1.0)), spec_strength=float(g.get("spec_strength", 0.6)),
		ambient=float(g.get("ambient", 0.55)), env=env, env_name=str(g.get("env", "")),
		ao_from_height=bool(g.get("ao_from_height", True)))
	if light:
		bo.light = tuple(light)
	baked = pbr.bake(mat, bo)
	stem = out / safe_name(mat.name)

	def write_mat(placed, baked=baked, stem=stem, container=container):
		res = write_images(placed, stem, container)
		desc = {"material": baked.material.name, "preset": baked.preset,
			"container": res[0].path.name if container == "tpl" else [r.path.name for r in res],
			"maps": [{"index": i, **autotex.summary(p), "map": p.job.meta.get("map")} for i, p in enumerate(placed)],
			"tev": baked.tev, "sources": baked.material.sources, "notes": baked.notes}
		res.append(_save(stem.with_suffix(".gxmat.json"), json.dumps(desc, indent=1).encode(), "gxmat"))
		if container == "tpl":
			res.append(_save(stem.with_suffix(".gxm"), pbr.gxm_bytes(baked.preset,
				[p.job.meta.get("map") for p in placed], baked.tev["alpha"], baked.material.alpha_cutoff), "gxm"))
		return res + _preview(placed, preview)

	return Unit("pbr", mat.name, baked.jobs, write_mat, [], notes=baked.notes,
		info={"preset": preset, "tev_stages": baked.tev["tev_stages"]})


def pbr_units(rule: Rule, root: Path, out: Path, defaults: dict, preview: Path | None = None) -> list[Unit]:
	from . import pbr

	g = {**defaults, **rule.options}
	paths: list[Path] = []
	for raw in rule.inputs:
		p = Path(raw)
		p = p if p.is_absolute() else root / p
		paths += [Path(h) for h in sorted(glob.glob(str(p), recursive=True))] if any(c in raw for c in "*?[") else [p]
	mats = []
	for p in paths:
		if p.suffix.lower() in (".gltf", ".glb"):
			mats += pbr.load_gltf(p, int(g.get("work_edge", 1024)))
	loose = [p for p in paths if p.suffix.lower() not in (".gltf", ".glb")]
	if loose:
		mats += [pbr.load_set(n, c, int(g.get("work_edge", 1024))) for n, c in pbr.find_sets(loose).items()]
	container = g.get("container", "tpl")
	if container == "gct":
		raise ValueError("pbr rules write TPL or BTI; use gct_base = \"name.gct\" to also pack the base maps for the port")
	units = [_pbr_unit(mat, g, root, out, preview) for mat in mats]
	gb = g.get("gct_base")
	if gb and units:
		bases = [u for u in units]
		path = out / gb

		def write_gct(placed, path=path):
			return [_save(path.with_suffix(".gct"), gct.write_gct([gct_entry(p) for p in placed]), "gct")]

		jobs = []
		for u in bases:
			j = u.jobs[0]
			jobs.append(autotex.TexJob(safe_name(u.name, 15), j.rgba, ("CMPR",), j.min_db, j.max_edge, j.min_edge,
				j.mipmaps, True, "repeat", j.weight, meta={"material": u.name, "map": "base"}))
		units.append(Unit("pbr", path.name, jobs, write_gct))
	return units


# keys of a [[maps]] rule that are about writing, not about the maps themselves
MAPS_WRITE_KEYS = {"format", "bits", "quality", "gx", "container", "pack", "pictures", "recursive", "exclude",
	"min_db", "max_edge", "min_edge", "mipmaps", "budget", "preview", "role", "formats", "pow2", "wrap", "weight",
	"set", "lit_preview", "name", "render", "render_size", "render_env", "render_tile", "glb", "exposure"}


def _views(g: dict, root: Path):
	"""render = ["sphere", …] and glb = "sphere": what to write next to the maps, and the environment."""
	from . import matpreview

	shapes = g.get("render") or []
	shapes = [shapes] if isinstance(shapes, str) else list(shapes)
	shapes = [x for s in shapes for x in str(s).replace(",", " ").split()]
	for sh in shapes + ([g["glb"]] if g.get("glb") else []):
		if sh not in matpreview.SHAPES:
			raise ValueError(f"unknown shape {sh!r} (one of {', '.join(matpreview.SHAPES)})")
	env = None
	if shapes and g.get("render_env"):
		e = Path(g["render_env"])
		env = matpreview.load_environment(e if e.is_absolute() else root / e)
	elif shapes:
		env = matpreview.Environment()
	return shapes, env


def _write_views(maps: dict, stem: Path, g: dict, shapes: list[str], env, convention: str = "opengl") -> list[Written]:
	from PIL import Image

	from . import matpreview

	res = []
	for sh in shapes:
		f = stem.parent / f"{stem.name}_{sh}.png"
		f.parent.mkdir(parents=True, exist_ok=True)
		Image.fromarray(matpreview.render(maps, sh, int(g.get("render_size", 384)), env, tile=float(g.get("render_tile", 1)),
			convention=convention, exposure=float(g.get("exposure", 0.0)))).save(f)
		res.append(Written(f, f.stat().st_size, "render"))
	if g.get("glb"):
		f = matpreview.write_glb(maps, stem.with_suffix(".glb"), g["glb"], stem.name, float(g.get("render_tile", 1)))
		res.append(Written(f, f.stat().st_size, "glb"))
	return res


def maps_units(rule: Rule, root: Path, out: Path, defaults: dict, preview: Path | None = None) -> list[Unit]:
	"""Height pictures (or four-direction photo sets) → normal/displacement/AO/specular maps
	(NormalMap-Online's maths, core/normalmap.py) as image files and, with gx = true, GX textures."""
	from . import normalmap as nm

	g = {**{k: v for k, v in defaults.items() if k in MAPS_WRITE_KEYS}, **rule.options}
	mo = nm.MapOptions.from_dict({k: v for k, v in rule.options.items() if k not in MAPS_WRITE_KEYS})
	fmt = str(g.get("format", "png")).lower().lstrip(".")
	if fmt not in (*nm.IMAGE_FORMATS, "none"):
		raise ValueError(f"maps format must be one of {', '.join(nm.IMAGE_FORMATS)} or none")
	gx = bool(g.get("gx", fmt == "none"))
	container = g.get("container", "tpl")
	if container not in ("tpl", "bti"):
		raise ValueError("maps rules write TPL or BTI")
	packs = g.get("pack", [])
	packs = tuple(packs.replace(",", " ").split() if isinstance(packs, str) else packs)
	for pk in packs:
		if pk not in nm.PACKS:
			raise ValueError(f"unknown pack {pk!r} (choose from {', '.join(nm.PACKS)})")
	files = [(f, b) for f, b in expand(rule.inputs, root, recursive=bool(g.get("recursive", True))) if not nm.is_generated(f)]
	exclude = g.get("exclude", [])
	files = [(f, b) for f, b in files if not any(fnmatch.fnmatch(f.name, x) or fnmatch.fnmatch(str(f), x) for x in exclude)]
	base_of = dict(files)
	mode = g.get("pictures", "auto")	# auto: complete _above/_left/_right/_below sets are photo sets
	explicit = g.get("set")	# {above = …, left = …, right = …, below = …}: one photo set by hand
	if explicit:
		ps = {k: (Path(v) if Path(v).is_absolute() else root / v) for k, v in explicit.items()}
		sets, singles = {str(g.get("name") or nm.picture_direction(ps["above"]) and nm.picture_direction(ps["above"])[0]
			or ps["above"].stem): ps}, []
	elif mode in (True, "auto"):
		sets, singles = nm.group_pictures([f for f, _ in files])
		if mode is True and singles:
			raise ValueError("pictures = true but these files have no _above/_left/_right/_below set: "
				+ ", ".join(p.name for p in singles[:5]))
	else:
		sets, singles = {}, [f for f, _ in files]
	sources = [(name, None, ps) for name, ps in sets.items()] + [(f.stem, f, None) for f in singles]
	shapes, env = _views(g, root)
	units = []
	for name, f, ps in sources:
		first = f if f is not None else ps["above"]
		rel = _rel_stem(first.with_name(safe_name(name) + first.suffix), base_of.get(first, first.parent))
		ms = nm.generate(f, mo, pictures=ps)
		stem = (out / rel)
		jobs = nm.tex_jobs(ms, stem.name, int(g.get("max_edge", 256)), float(g.get("min_db", 38.0)), packs) if gx else []
		for j in jobs:
			j.mipmaps = bool(g.get("mipmaps", True))

		def write(placed, ms=ms, stem=stem):
			res = []
			if fmt != "none":
				for p in nm.write(ms, stem.parent, stem.name, fmt, int(g.get("bits", 8)), packs, int(g.get("quality", 95))):
					res.append(Written(p, p.stat().st_size, "image"))
			if placed:
				res += write_images(placed, stem, container) + _preview(placed, preview)
			if g.get("lit_preview"):
				from PIL import Image

				f = stem.parent / f"{stem.name}_lit.png"
				f.parent.mkdir(parents=True, exist_ok=True)
				Image.fromarray(nm.preview(ms, z_range=mo.normal.z_range)).save(f)
				res.append(Written(f, f.stat().st_size, "preview"))
			if shapes or g.get("glb"):
				from . import matpreview

				conv = "directx" if mo.normal.convention == "directx" else "opengl"
				res += _write_views(matpreview.maps_from_mapset(ms, mo.normal.z_range), stem, g, shapes, env, conv)
			return res

		units.append(Unit("maps", name, jobs, write, [f] if f is not None else list(ps.values()),
			info={"source": ms.source, "maps": list(ms.maps), "size": list(ms.height.shape[::-1])}))
	return units


MATERIAL_WRITE_KEYS = MAPS_WRITE_KEYS | {"preset", "model", "models", "tile", "overlap", "threads", "env", "env_size",
	"env_roughness", "light", "detail", "ao_strength", "spec_strength", "ambient", "tonemap", "exposure", "yaw", "pitch",
	"ao_from_height"}


def material_units(rule: Rule, root: Path, out: Path, defaults: dict, preview: Path | None = None) -> list[Unit]:
	"""Colour photos → a full generated PBR set (core/matgen.py: albedo, normal, height, roughness, metallic,
	AO, specular), written as images and, with preset = "lit"/…, baked for GX through the pbr presets."""
	from . import matgen, modelgen
	from . import normalmap as nm

	g = {**{k: v for k, v in defaults.items() if k in MATERIAL_WRITE_KEYS}, **rule.options}
	go = matgen.GenOptions.from_dict({k: v for k, v in rule.options.items() if k not in MATERIAL_WRITE_KEYS})
	fmt = str(g.get("format", "png")).lower().lstrip(".")
	if fmt not in (*matgen.IMAGE_FORMATS, "none"):
		raise ValueError(f"material format must be one of {', '.join(matgen.IMAGE_FORMATS)} or none")
	preset = g.get("preset")
	if preset is not None:
		from .pbr import PRESETS

		if preset not in PRESETS:
			raise ValueError(f"unknown preset {preset!r} (one of {', '.join(PRESETS)})")
	models = g.get("models", g.get("model", []))
	models = [models] if isinstance(models, str) else list(models)
	models = [m if "=" not in m or Path(m.split("=", 1)[1]).is_absolute() else m.split("=", 1)[0] + "=" + str(root / m.split("=", 1)[1])
		for m in models]
	be = modelgen.backend(models, g.get("tile"), g.get("overlap"), int(g.get("threads", 0)))
	files = [(f, b) for f, b in expand(rule.inputs, root, recursive=bool(g.get("recursive", True)))
		if not nm.is_generated(f) and not any(f.stem.lower().endswith("_" + s) for s in matgen.SUFFIX.values())]
	shapes, env = _views(g, root)
	exclude = g.get("exclude", [])
	files = [(f, b) for f, b in files if not any(fnmatch.fnmatch(f.name, x) or fnmatch.fnmatch(str(f), x) for x in exclude)]
	units = []
	for f, b in files:
		rel = _rel_stem(f, b)
		mat = matgen.generate(f, go, safe_name(f.stem), be)
		stem = out / rel

		def write_images_only(mat=mat, stem=stem):
			res = []
			if fmt != "none":
				for p in matgen.write(mat, stem.parent, stem.name, fmt, int(g.get("bits", 8)), int(g.get("quality", 95))):
					res.append(Written(p, p.stat().st_size, "image"))
			if g.get("lit_preview"):
				from PIL import Image

				pth = stem.parent / f"{stem.name}_lit.png"
				pth.parent.mkdir(parents=True, exist_ok=True)
				Image.fromarray(matgen.preview(mat)).save(pth)
				res.append(Written(pth, pth.stat().st_size, "preview"))
			return res + _write_views(mat.maps, stem, g, shapes, env, go.normal.convention)

		if preset:
			u = _pbr_unit(matgen.to_pbr(mat, go.normal.convention), {**g, "preset": preset}, root, stem.parent, preview)
			inner = u.write

			def write_both(placed, inner=inner, wio=write_images_only):
				return wio() + inner(placed)

			u.write = write_both
			u.kind = "material"
			u.inputs = [f]
			u.notes = mat.notes + u.notes
		else:
			u = Unit("material", mat.name, [], lambda placed, w=write_images_only: w(), [f], notes=mat.notes)
		u.info = {**u.info, "maps": list(mat.maps)}
		units.append(u)
	return units


def hdr_units(rule: Rule, root: Path, out: Path, defaults: dict, preview: Path | None = None) -> list[Unit]:
	from . import hdr

	g = {**defaults, **rule.options}
	mode = g.get("mode", "texture")
	if mode not in ("texture", "lightmap"):
		raise ValueError("hdr mode is texture or lightmap (sky and sphere maps have their own rules)")
	o = _job_opts(rule, {**defaults, "role": g.get("role", "lightmap" if mode == "lightmap" else "auto")})
	files = expand(rule.inputs, root)
	container = g.get("container", "tpl")
	units = []
	for f, b in files:
		x = hdr.read(f)
		meta: dict = {"source": f.name, "mode": mode}
		if mode == "lightmap":
			ob = g.get("overbright", "auto")
			scale = hdr.pick_overbright(x, float(g.get("exposure", 0.0))) if ob == "auto" else int(ob)
			rgba, stats = hdr.overbright(x, scale, float(g.get("exposure", 0.0)), float(g.get("gamma", 1.0)))
			meta.update(stats)
		else:
			rgba = hdr.to_rgba8(x, g.get("tonemap", "aces"), float(g.get("exposure", 0.0)),
				bool(g.get("auto_exposure", True)), float(g.get("white", 4.0)))
			meta["tonemap"] = g.get("tonemap", "aces")
		name = str(_rel_stem(f, b)).replace("\\", "/")
		job = autotex.TexJob(name, rgba, **o, meta=meta)
		stem = out / name

		def write_one(placed, stem=stem, meta=meta, container=container):
			res = write_images(placed, stem, container)
			if meta.get("mode") == "lightmap":
				from .pbr import gxm_bytes

				res.append(_save(stem.with_suffix(".lightmap.json"),
					json.dumps({**meta, **autotex.summary(placed[0])}, indent=1).encode(), "json"))
				if container == "tpl":
					res.append(_save(stem.with_suffix(".gxm"), gxm_bytes("lightmap", ["lightmap"],
						tev_scale=int(meta["scale"])), "gxm"))
			return res + _preview(placed, preview)

		units.append(Unit("hdr", name, [job], write_one, [f], info=meta))
	return units


def sphere_units(rule: Rule, root: Path, out: Path, defaults: dict, preview: Path | None = None) -> list[Unit]:
	from . import hdr

	g = {**defaults, **rule.options}
	size = int(g.get("size", 128))
	o = _job_opts(rule, {**defaults, "role": g.get("role", "color"), "mipmaps": g.get("mipmaps", False)})
	o["max_edge"] = size
	o["wrap"] = "clamp"
	container = g.get("container", "tpl")
	units = []
	for f, b in expand(rule.inputs, root):
		src = hdr.sky_source(f, g.get("tonemap", "aces"), float(g.get("exposure", 0.0)), g.get("layout", "auto"))
		rgba = hdr.sphere_map(src, size, float(g.get("yaw", 270.0)), float(g.get("pitch", 0.0)),
			float(g.get("roughness", 0.0)))
		name = str(_rel_stem(f, b)).replace("\\", "/")
		stem = out / name

		def write_one(placed, stem=stem, container=container):
			return write_images(placed, stem, container) + _preview(placed, preview)

		units.append(Unit("sphere", name, [autotex.TexJob(name, rgba, **o, meta={"source": str(f)})], write_one, [f]))
	return units


def sky_units(rule: Rule, root: Path, out: Path, defaults: dict, preview: Path | None = None) -> list[Unit]:
	from . import skybox

	g = {**defaults, **rule.options}
	units = []
	groups: list[list[Path]] = []
	for raw in rule.inputs:
		if raw.startswith("@"):	# procedural sky spec, not a file
			groups.append([Path(raw)])
			continue
		p = Path(raw)
		p = p if p.is_absolute() else root / p
		if any(c in raw for c in "*?["):
			groups += [[Path(h)] for h in sorted(glob.glob(str(p), recursive=True))]
		else:
			groups.append([p])
	if g.get("faces"):
		groups = [[root / x if not Path(x).is_absolute() else Path(x) for x in rule.inputs]]
	for paths in groups:
		opts = skybox.SkyOptions(layout=g.get("layout", "auto"), yaw=float(g.get("yaw", skybox.DEFAULT_YAW)),
			fov=float(g.get("fov", 180.0)), exposure=float(g.get("exposure", 0.0)), tonemap=g.get("tonemap", "aces"))
		name = g.get("name") if len(groups) == 1 else None

		def write_sky(placed, paths=paths, opts=opts, name=name):
			sky = skybox.build(paths, opts, name)
			return [_save(out / rel, data, "sky") for rel, data in sky.files().items()]

		units.append(Unit("sky", str(paths[0].stem), [], write_sky, [p for p in paths if not str(p).startswith("@")],
			fixed_bytes=6 * skybox.SKY_BYTES,
			notes=["skies live in the port's 48 KiB sky block, outside the texture pool"]))
	return units


def camera_units(rule: Rule, root: Path, out: Path, defaults: dict, preview: Path | None = None) -> list[Unit]:
	from . import camera

	g = {**rule.options}
	opts = camera.options_from(g)
	files = [f for f, _b in expand(rule.inputs, root, camera.EXTENSIONS)]
	units = []
	for o in camera.convert(files, opts, out, g.get("combine")):

		def write_cam(placed, o=o):
			res = [_save(o.path, o.data, "gcam")]
			if preview is not None:
				for clip in camera.read_gcam(o.data):
					f = camera.preview_png(clip, preview / f"{o.path.stem}_{clip.name}.png")
					res.append(Written(f, f.stat().st_size, "preview"))
			return res

		notes = [f"{camera.clip_name(e.path.name)}: {n}" for e in o.clips for n in e.path.notes]
		units.append(Unit("camera", o.path.name, [], write_cam, o.inputs, fixed_bytes=len(o.data), notes=notes,
			info={"clips": [camera.describe(e) for e in o.clips]}))
	return units


def gi_units(rule: Rule, root: Path, out: Path, defaults: dict, preview: Path | None = None, log=None) -> list[Unit]:
	"""Radiosity lightmaps: each BSP is baked here, its atlas pages become jobs, and the writer
	saves the relit BSP, the TPL pages, the .gclm face table and the .gxm."""
	from . import radiosity

	g = {**{k: v for k, v in defaults.items() if k == "min_db"}, **rule.options}
	g.setdefault("min_db", 40.0)
	settings = radiosity.atlas_settings(g)
	units = []
	for f, _b in expand(rule.inputs, root, {".bsp"}):
		opts = radiosity.options_from(g, root, log)
		name = safe_name(f.stem)
		b, at, jobs = radiosity.prepare(f, opts, name=name, **settings)

		def write_gi(placed, b=b, at=at, name=name):
			files, report = radiosity.write_outputs(b, at, placed, out, name, write_bsp=settings["write_bsp"],
				gamma_bsp=opts.gamma, atlas_gamma=settings["atlas_gamma"], preview=preview is not None)
			return [Written(p, n, k) for p, n, k in files]

		notes = list(b.stats["notes"])
		if at is not None:
			notes.append(f"{len(at.sizes)} page(s) {', '.join(f'{w}x{h}' for w, h in at.sizes)}, light stored ÷{at.scale} "
				f"(TEV ×{at.scale}), {at.stats['stored_luxels']} of {at.stats['luxels']} luxels kept")
		units.append(Unit("gi", name, jobs, write_gi, [f], notes=notes, info=b.stats))
	return units


def intro_units(rule: Rule, root: Path, out: Path, defaults: dict, preview: Path | None = None) -> list[Unit]:
	"""One unit for the whole playlist: the clips are converted and listed in the order given."""
	from . import intro, media

	g = {**rule.options}
	files = [f for f, _b in expand(rule.inputs, root, media.VIDEO_EXTENSIONS)]
	if not files:
		raise ValueError(f"an [[intro]] rule matched no video files: {', '.join(rule.inputs)}")
	w, h = (int(v) for v in str(g.get("size", f"{media.GCVID_WIDTH}x{media.GCVID_HEIGHT}")).lower().split("x"))
	names = g.get("names")

	def write_intro(placed, files=files):
		res = intro.build(files, out, names=names, width=w, height=h, fps=int(g.get("fps", media.GCVID_FPS_NUM)),
			audio=bool(g.get("audio", True)), legacy=bool(g.get("legacy", False)), log=lambda m: None)
		written = [Written(res.playlist, res.playlist.stat().st_size, "playlist")]
		for c in res.clips:
			written += [Written(p, p.stat().st_size, k) for p, k in ((c.video, "gcvid"), (c.audio, "gcpcm")) if p]
		return written

	return [Unit("intro", intro.PLAYLIST, [], write_intro, files,
		notes=[f"{i}. {f.name}" for i, f in enumerate(files, 1)],
		info={"clips": [str(f) for f in files]})]


def kit_units(rule: Rule, root: Path, out: Path, defaults: dict, preview: Path | None = None) -> list[Unit]:
	from .procrules import kit_units as make

	return make(rule, root, out, defaults, preview)


def flare_units(rule: Rule, root: Path, out: Path, defaults: dict, preview: Path | None = None) -> list[Unit]:
	from .procrules import flare_units as make

	return make(rule, root, out, defaults, preview)


def imposter_units(rule: Rule, root: Path, out: Path, defaults: dict, preview: Path | None = None) -> list[Unit]:
	from .procrules import imposter_units as make

	return make(rule, root, out, defaults, preview)


def chanpack_units(rule: Rule, root: Path, out: Path, defaults: dict, preview: Path | None = None) -> list[Unit]:
	"""One unit per colour map (or per rule when it has only channels): packed now, written as
	<name>.tpl + <name>.json. The bytes are fixed: chanpack already picked the smallest layout."""
	from . import chanpack
	from .images import load_rgba

	g = {**rule.options}
	chans = g.get("channels") or {}
	if not chans:
		raise ValueError("a [[chanpack]] rule needs channels = { ao = \"{name}_ao.png\", ... }")
	strip = g.get("strip", "")
	db, base_db, remap = float(g.get("db", 40.0)), float(g.get("base_db", 38.0)), bool(g.get("remap", True))
	units = []
	for f, _b in expand(rule.inputs, root):
		name = f.stem[:-len(strip)] if strip and f.stem.endswith(strip) else f.stem
		base = load_rgba(f)
		maps, used = [], [f]
		for cname, tmpl in chans.items():
			spec = str(tmpl).replace("{name}", name)
			path = Path(spec.split("@")[0].split(":")[0])
			path = path if path.is_absolute() else f.parent / path
			if not path.is_file():
				continue	# a material without that map just has one channel fewer
			maps.append(chanpack.load_channel(cname, str(path) + spec[len(spec.split("@")[0].split(":")[0]):], db, remap))
			used.append(path)
		chanpack.fit_to(maps, base.shape[1], base.shape[0])
		res = chanpack.pack(maps, base, base_db, safe_name(name, 24))
		blob, man = chanpack.to_tpl(res), chanpack.manifest_json(res)
		tname = safe_name(name)

		def write_cp(placed, blob=blob, man=man, tname=tname):
			return [_save(out / f"{tname}.tpl", blob, "tpl"), _save(out / f"{tname}.json", man.encode(), "json")]

		units.append(Unit("chanpack", tname, [], write_cp, used, fixed_bytes=res.best.bytes,
			notes=[f"{res.best.describe()}: {res.best.bytes} B (separate maps {res.separate.bytes} B)"],
			info=res.manifest()))
	return units


def dl_units(rule: Rule, root: Path, out: Path, defaults: dict, preview: Path | None = None) -> list[Unit]:
	"""Static studio models → <name>.gxdl."""
	from . import gxdl, squeeze

	g = {**rule.options}
	opts = gxdl.DLOptions(pos_tol=float(g.get("pos_tol", 0.125)), uv_tol=float(g.get("uv_tol", 1 / 16)),
		nrm_tol=float(g.get("nrm_tol", 2.0)), recentre=bool(g.get("recentre", True)),
		uv_shift=bool(g.get("uv_shift", True)), allow_index=bool(g.get("index", True)))
	units = []
	for f, _b in expand(rule.inputs, root, {".mdl"}):
		data = f.read_bytes()
		if data[:4] != b"IDST" or struct.unpack_from("<i", data, 204)[0] <= 0:
			continue	# texture-only companions (<name>t.mdl) have no geometry
		try:
			model = gxdl.studio_dl_model(data, with_colour=bool(g.get("colour", False)),
				with_normals=bool(g.get("normals", False)), skins_from=squeeze._dl_texture_source(f, data))
		except (ValueError, struct.error, IndexError):
			continue
		ao = float(g.get("ao", 0) or 0)
		if ao > 0:
			model = gxdl.with_ao(model, strength=ao, rays=int(g.get("ao_rays", 48)),
				reach=float(g.get("ao_reach", 0.2)))
		packed = gxdl.pack(model, opts, modulate=ao > 0)
		err = gxdl.max_errors(model, packed)
		name = f.stem

		def write_dl(placed, blob=packed.blob, name=name):
			return [_save(out / f"{name}.gxdl", blob, "gxdl")]

		units.append(Unit("dl", name, [], write_dl, [f], fixed_bytes=packed.total,
			notes=[f"{packed.vertex_bytes} B/vertex ({packed.describe()}); GCsd {gxdl.gcsd_bytes(model)} B; "
				f"worst position error {err['pos']:.3g}"]))
	return units


BUILDERS = {"textures": texture_units, "pbr": pbr_units, "maps": maps_units, "material": material_units, "hdr": hdr_units, "sphere": sphere_units, "sky": sky_units,
	"camera": camera_units, "gi": gi_units, "intro": intro_units, "chanpack": chanpack_units, "dl": dl_units,
	"kit": kit_units, "flare": flare_units, "imposter": imposter_units}


# -- placing and writing ------------------------------------------------------------------------------


def run_units(units: list[Unit], budget: int = 0, workers: int = 1) -> GroupResult:
	jobs = [j for u in units for j in u.jobs]
	rep = autotex.fit(jobs, budget, workers=workers) if jobs else autotex.FitReport([], budget, 0, True, 0)
	it = iter(rep.placed)
	results = []
	for u in units:
		placed = [next(it) for _ in u.jobs]
		written = u.write(placed)
		byteorder.enforce([w.path for w in written])	# GameCube files are big-endian
		results.append(UnitResult(u, placed, written))
	return GroupResult(budget, rep.total, rep.fits, results)


# -- manifests ----------------------------------------------------------------------------------------


def load_manifest(path: Path) -> dict:
	path = Path(path)
	text = path.read_text(encoding="utf-8")
	if path.suffix.lower() == ".json":
		return json.loads(text)
	try:
		import tomllib
	except ImportError:	# Python 3.10
		try:
			import tomli as tomllib	# type: ignore
		except ImportError as e:
			raise RuntimeError("TOML manifests need Python 3.11+ or `pip install tomli`; or write the manifest as JSON") from e
	return tomllib.loads(text)


def find_manifest(start: Path) -> Path | None:
	start = Path(start)
	if start.is_file():
		return start
	for name in ("gxbake.toml", "gxbake.json"):
		if (start / name).is_file():
			return start / name
	return None


def parse_rules(doc: dict) -> tuple[dict, list[Rule]]:
	settings = dict(doc.get("build", {}))
	unknown = set(doc) - {"build", *RULE_KINDS}
	if unknown:
		raise ValueError(f"unknown manifest section(s): {', '.join(sorted(unknown))} "
			f"(expected [build] and [[{']], [['.join(RULE_KINDS)}]])")
	rules = []
	for kind in RULE_KINDS:
		for entry in doc.get(kind, []):
			entry = dict(entry)
			inputs = entry.pop("inputs", entry.pop("input", []))
			if isinstance(inputs, str):
				inputs = [inputs]
			if not inputs:
				raise ValueError(f"a [[{kind}]] rule has no inputs")
			rules.append(Rule(kind, list(inputs), entry.pop("output", ""), entry))
	return settings, rules


def _fingerprint(rule: Rule, root: Path, settings: dict) -> str:
	from .. import __version__

	h = hashlib.sha256(json.dumps([__version__, rule.kind, rule.inputs, rule.output, rule.options,
		{k: v for k, v in settings.items() if k not in ("jobs",)}], sort_keys=True, default=str).encode())
	files: list[Path] = []
	extra = []
	for key in ("env", "rad", "wads", "model", "models", "set", "render_env"):
		v = rule.options.get(key)
		if isinstance(v, dict):
			v = list(v.values())
		if v:
			vs = [v] if isinstance(v, str) else list(v)
			extra += [x.split("=", 1)[-1] if key in ("model", "models") else x for x in vs]
	if rule.kind == "chanpack":	# the channel maps sit next to the colour maps
		for tmpl in (rule.options.get("channels") or {}).values():
			for raw in rule.inputs:
				extra.append(str(Path(raw).parent / str(tmpl).split("@")[0].split(":")[0].replace("{name}", "*")))
	for raw in rule.inputs + extra:
		p = Path(raw)
		p = p if p.is_absolute() else root / p
		if any(c in raw for c in "*?["):
			files += [Path(x) for x in glob.glob(str(p), recursive=True)]
		elif p.is_dir():
			files += [f for f in p.rglob("*") if f.is_file()]
		else:
			files.append(p)
	for f in sorted(set(files)):
		try:
			st = f.stat()
			h.update(f"{f}:{st.st_size}:{st.st_mtime_ns}".encode())
		except OSError:
			h.update(f"{f}:missing".encode())
	return h.hexdigest()


@dataclass
class BuildReport:
	manifest: Path
	output: Path
	groups: dict[str, GroupResult]
	fits: bool

	def to_json(self) -> dict:
		out = {"manifest": str(self.manifest), "output": str(self.output), "fits": self.fits, "groups": {}}
		for name, g in self.groups.items():
			out["groups"][name] = {"budget": g.budget, "total": g.total, "fits": g.fits, "skipped": g.skipped,
				"units": [{"kind": r.unit.kind, "name": r.unit.name, "textures": [autotex.summary(p) for p in r.placed],
					"files": [str(w.path) for w in r.written], "notes": r.unit.notes, "fixed_bytes": r.unit.fixed_bytes}
					for r in g.units]}
		return out


def build(manifest: Path, force: bool = False, dry_run: bool = False, workers: int | None = None,
		log: Callable[[str], None] = lambda s: None) -> BuildReport:
	"""Run a manifest. Rules sharing a budget are placed together; a group whose inputs and
	settings have not changed since the last build is skipped (unless `force`)."""
	manifest = Path(manifest).resolve()
	root = manifest.parent
	settings, rules = parse_rules(load_manifest(manifest))
	out = Path(settings.get("output", "build/gc"))
	out = out if out.is_absolute() else root / out
	preview = settings.get("preview")
	preview = (out / preview) if preview else None
	workers = workers or int(settings.get("jobs", 1))
	defaults = {k: v for k, v in settings.items() if k in ("min_db", "max_edge", "min_edge", "mipmaps", "container", "role")}
	shared = parse_size(str(settings.get("budget", 0)))
	state_path = out / STATE_FILE
	try:
		state = json.loads(state_path.read_text())
	except (OSError, ValueError):
		state = {}
	groups: dict[str, list[Rule]] = {}
	for i, r in enumerate(rules):
		if r.kind == "gi":	# every map has the lightmap window to itself
			for f, _b in expand(r.inputs, root, {".bsp"}):
				one = Rule("gi", [str(f)], r.output, {**r.options, "budget": r.get("budget", GI_BUDGET)})
				groups.setdefault(f"gi#{i}:{f.stem}", []).append(one)
			continue
		key = f"{r.kind}#{i}" if r.get("budget") is not None or r.kind == "intro" else "shared"
		groups.setdefault(key, []).append(r)
	results: dict[str, GroupResult] = {}
	new_state = dict(state)
	for key, rs in groups.items():
		budget = shared if key == "shared" else parse_size(str(rs[0].get("budget", 0)))
		fp = hashlib.sha256("".join(_fingerprint(r, root, settings) for r in rs).encode()).hexdigest()
		prev = state.get(key, {})
		if not force and prev.get("fingerprint") == fp and all(Path(f).exists() for f in prev.get("files", [])):
			log(f"{key}: up to date ({len(prev.get('files', []))} files)")
			results[key] = GroupResult(budget, prev.get("total", 0), prev.get("fits", True), [], skipped=True)
			continue
		units: list[Unit] = []
		for r in rs:
			dest = out / r.output if r.output else out
			if r.kind == "gi" and dry_run:	# baking is the slow part: only name what would be baked
				units += [Unit("gi", Path(x).stem, [], lambda placed: [], [Path(x)]) for x in r.inputs]
				continue
			if r.kind == "gi":
				units += gi_units(r, root, dest, defaults, preview, log)
				continue
			units += BUILDERS[r.kind](r, root, dest, defaults, preview)
		log(f"{key}: {len(units)} unit(s), {sum(len(u.jobs) for u in units)} texture(s)"
			+ (f", budget {budget} bytes" if budget else ""))
		if dry_run:
			results[key] = GroupResult(budget, 0, True, [UnitResult(u, [], []) for u in units])
			continue
		g = run_units(units, budget, workers)
		results[key] = g
		files = [str(w.path) for r in g.units for w in r.written]
		new_state[key] = {"fingerprint": fp, "files": files, "total": g.total, "fits": g.fits}
		log(f"{key}: {g.total} bytes" + (f" of {budget}" if budget else "") + ("" if g.fits else "  OVER BUDGET"))
	if not dry_run:
		out.mkdir(parents=True, exist_ok=True)
		state_path.write_text(json.dumps(new_state, indent=1))
	return BuildReport(manifest, out, results, all(g.fits for g in results.values()))


EXAMPLE_MANIFEST = '''# gxbake build manifest: `gxbake build` in this folder runs it.
# Paths are relative to this file. Every rule writes under [build] output.

[build]
output = "build/gc"
budget = "448K"      # textures from every rule without its own budget share this (0 = no limit)
min_db = 38          # quality floor before the budget starts trading it away
max_edge = 256
jobs = 4
# preview = "preview"  # decoded PNGs of what the GameCube will show

[[textures]]
inputs = ["textures/**/*.png"]
role = "auto"        # auto | color | world | ui | mask | normal | lightmap
container = "tpl"    # tpl | bti | gct

# [[textures]]
# inputs = ["ui"]
# role = "ui"
# mipmaps = false
# combine = "ui.tpl"   # one TPL + ui.h with an index per image
# budget = "128K"      # its own budget instead of the shared one

# [[pbr]]
# inputs = ["materials", "props/crate.glb"]
# preset = "lit"       # prelit | lit | emboss | indirect
# env = "sky/studio.hdr"
# gct_base = "materials.gct"   # also pack every base map for the port's world-texture loader

# [[maps]]             # height pictures (or _above/_left/_right/_below photo sets) → normal, AO, specular, displacement
# inputs = ["bumps/*.png"]
# maps = ["normal", "ao", "specular", "displacement"]
# format = "png"       # png | tga | tif | jpg | bmp | webp | none; named <stem>_normal/_ao/_specular/_height
# gx = true            # also TPL: normal as IA8 (X in I, Y in A), the rest I4/I8, under the budget
# pack = ["normal-ao"] # normal-ao | normal-spec | orm | ia8-normal: several maps in one texture
# normal = { strength = 2.5, level = 7, filter = "sobel", convention = "opengl" }
# ao = { strength = 0.5, mean = 1, range = 1 }

# [[material]]         # colour photos → generated albedo, normal, height, roughness, metallic, AO, specular
# inputs = ["photos/*.jpg"]
# seamless = "wrap"    # wrap (tiling) | mirror | replicate (photo edges)
# make_tileable = 0.1  # cross-fade borders so a photo tiles
# preset = "lit"       # also bake for GX through the pbr presets (prelit | lit | emboss | indirect)
# model = ["normal=models/normal.onnx"]   # optional local ONNX models (pip install onnxruntime)
# roughness = { contrast = 1.2, low = 0.3, high = 0.95 }

# [[hdr]]
# inputs = ["lightmaps/*.exr"]
# mode = "lightmap"    # lightmap (overbright, TEV scale 2/4) | texture (tone-mapped)
# overbright = "auto"

# [[sphere]]
# inputs = ["env/*.hdr"]
# size = 128
# roughness = 0.15

# [[sky]]
# inputs = ["sky/canyon.hdr"]
# tonemap = "aces"     # aces | reinhard | hable | agx | clip

# [[gi]]               # radiosity lightmaps: relit .bsp + GX atlas pages (.tpl/.gclm/.gxm)
# inputs = ["maps/*.bsp"]
# bounces = 3
# rad = "lights.rad"   # texture lights: TEXNAME r g b intensity
# wads = ["wads"]      # texture colours for bounce light
# ao = 0.5
# budget = "800K"      # per map (the port's lightmap window)
# texlights = { "~light1" = "255 255 220 800" }

# [[chanpack]]         # colour map + AO/gloss/height/masks in the fewest GX texture bytes (.tpl + .json)
# inputs = ["materials/*_albedo.png"]
# strip = "_albedo"    # {name} = the colour map's stem without this
# channels = { ao = "{name}_ao.png", gloss = "{name}_rough.png:invert", height = "{name}_height.png@36" }
# db = 40

# [[dl]]               # static studio models as .gxdl display lists (smallest vertex format per attribute)
# inputs = ["gc_studio/*.mdl"]
# pos_tol = 0.125      # model units; the port's GCsd allows 0.5
# ao = 0.8             # bake ambient occlusion into the vertex colour (GX_MODULATE)

# [[kit]]              # procedural starter assets: one kit.tpl + kit.h + kit.kit.json (gxbake kit --list)
# inputs = ["@basic", "snowflake:style=lace,variants=4", "fire"]
# seed = 1
# spr = true           # also GoldSrc sprites

# [[flare]]            # lens flares: NAME.tpl + NAME.gcflare (port/gc_flare.c draws them)
# inputs = ["sun", "anamorphic", "flares/custom.json"]
# aperture = 6         # ghost polygon sides

# [[imposter]]         # far-LOD billboards: NAME.tpl atlas + NAME.gcimp (port/gc_imposter.c)
# inputs = ["props/tree*.obj", "tree:3"]
# layout = "ring"      # ring (upright, yaws x pitches) | octa (hemi-octahedral grid)
# yaws = 8
# pitches = [0, 30]
# frame = 64
'''
