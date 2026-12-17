"""Command-line front end: the same pipeline as the GUI, for scripts and CI.

	gxbake convert <files or folders...> -o OUT [options]
	gxbake inspect <file>
	gxbake validate <staged gamedir>
	gxbake endian <files or folders...> [--all] [--json]
	gxbake budget <staged gamedir> [--map NAME] [--json]
	gxbake fit <pack.gct> [-o OUT] [--pool 448K]
	gxbake disc <staged gamedir> [--json]
	gxbake slim <model.mdl> [-o OUT] [--step 2 | --fit-deg 1] [--stub 'death*'] [--anim-tol 2]
	gxbake squeeze <staged gamedir> [-o OUT] [--emit] [--preset lossless|balanced|max] [--json]
	gxbake lightmaps <map.bsp> [--page 128] [--packer skyline] [--min-db 40] [--plan OUT.json]
	gxbake adpcm <wav|gcpcm...> -o OUT
	gxbake yaz0 <files...> [-d] [-o OUT]
	gxbake sfx <wavs or folders...> -o OUT [--menu] [--truncate]
	gxbake extract <archive.pak|_dir.vpk|.pk3|.vbf> -o OUT [--match GLOB]
	gxbake vbf dump|tree|extract|unpack|pack <archive.vbf> ...
	gxbake lumps <map.bsp|wd_<map>.gcd|<map>.gcmeta|folder...> [-o OUT] [--textures] [--json]
	gxbake sky <panorama|cross|strip|six faces> -o OUT [--name NAME] [--yaw 270]
	gxbake video <videos...> -o OUT [--max 512x448] [--quality 80] [--max-kbps N] [--max-size SIZE]
	gxbake auto <images or folders...> -o OUT [--role auto|ui|world|mask] [--budget 448K] [--combine ui.tpl]
	gxbake pbr <material folders|maps|.gltf|.glb...> -o OUT [--preset prelit|lit|emboss|indirect] [--env PANO]
	gxbake maps <height pictures|_above/_left/_right/_below photo sets...> -o OUT [--strength 2.5] [--gx] [--pack normal-ao]
	gxbake material <photos...> -o OUT [--preset lit] [--seamless wrap|mirror|replicate] [--model normal=net.onnx]
	gxbake hdr <exr|hdr|pfm...> -o OUT [--mode texture|lightmap|sphere] [--tonemap aces|reinhard|hable|agx|clip]
	gxbake build [gxbake.toml] [--init] [--force] [--dry-run] [--watch] [-j N] [--json]
	gxbake tpl <files.tpl|.bti|.gxm...> [--extract DIR]
	gxbake rs <main_file_cache.dat2|.dat> [--find NAME] [--json]
	gxbake ff7 <.hrc|.p|.a|.tex|<base>aa> [--anims] [--json]
	gxbake ffxi <DAT|.spw|.bgw|FINAL FANTASY XI folder> [--id N] [--textures DIR] [--wav OUT] [--obj DIR [--prefabs]] [--json]
	gxbake gui [files...]
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

from . import __version__
import json

from .core import audit, budget, disc, sfx, skybox
from .core.hdr import TONEMAPS
from .core.project import CONVERTIBLE, Project, Settings


def _convert(args) -> int:
	s = Settings(cache_dir=args.cache or "", wad_dirs=args.wad_dir or [], source_dirs=args.game_dir or [])
	s.map_hulls = not args.no_map_hulls
	s.map_props = not args.no_map_props
	s.map_texture_max = args.map_texture_max
	s.map_disp_power = args.map_disp_power
	s.map_vis_merge = args.map_vis_merge
	s.map_shadows = not args.no_map_shadows
	s.image.max_edge = args.max_edge
	s.image.mipmaps = not args.no_mipmaps
	s.image.alpha = args.alpha
	s.image.cmpr_refine = args.cmpr_refine
	s.pack_images = not args.no_pack
	s.pack_name = args.pack_name
	s.raw_cmp = args.raw_cmp
	s.mdl_max_edge = args.mdl_max_edge
	s.mdl_anim_step = args.mdl_anim_step
	s.spr_scale = args.spr_scale
	s.model_scale = args.model_scale
	s.model_up_axis = args.model_up
	s.model_skin_max_edge = args.model_skin_max_edge
	s.model_write_full = not args.no_model_full
	s.model_static = args.model_static
	s.model_anim_fps = args.model_fps
	s.model_clip_files = not args.no_model_clips
	s.wt_fit = args.fit_world
	s.wt_pool = budget.parse_size(args.wt_pool)
	s.model_blend_bones = not args.no_blend_bones
	s.rose_scale = args.rose_scale
	s.rose_yaw = args.rose_yaw
	s.rose_entries = args.rose_entry or []
	s.panda_scale = args.panda_scale
	s.panda_yaw = args.panda_yaw
	s.rs_scale = args.rs_scale
	s.rs_yaw = args.rs_yaw
	s.rs_entries = args.rs_entry or []
	s.ffxi_scale = args.ffxi_scale
	s.ffxi_yaw = args.ffxi_yaw
	s.ffxi_skeleton = args.ffxi_skeleton or ""
	s.ffxi_music = not args.ffxi_music_wav
	s.ff7_scale = args.ff7_scale
	s.ff7_yaw = args.ff7_yaw
	s.ff7_battle_scale = args.ff7_battle_scale
	s.video_width, s.video_height, s.video_fps = args.video_width, args.video_height, args.video_fps
	s.video_format = args.video_format
	s.legacy_media = args.legacy_gcvid
	s.sky_yaw, s.sky_fov, s.sky_exposure = args.sky_yaw, args.sky_fov, args.sky_exposure
	s.detect_panoramas = not args.no_sky_detect
	proj = Project(s)
	for p in args.paths:
		proj.add_path(Path(p))
	todo = [a for a in proj.assets if a.kind in CONVERTIBLE]
	if not todo:
		print("nothing to convert", file=sys.stderr)
		return 1
	written = proj.convert(todo, Path(args.output))
	total = sum(w.size for w in written)
	print(f"wrote {len(written)} files, {audit.human_bytes(total)} "
		f"({total / audit.MAIN_RAM:.1%} of GameCube main RAM) to {args.output}")
	return 1 if any(a.status == "Failed" for a in todo) else 0


def _formats(args) -> int:
	from .core import imageformats

	rows = imageformats.report()
	if args.json:
		print(json.dumps(rows, indent=1))
		return 0
	group = None
	for r in rows:
		if r["group"] != group:
			group = r["group"]
			print(f"\n{group}")
		status = "ok" if r["available"] else (f"pip install {r['install']}" if r["install"] else "unavailable")
		note = f"  ({r['note']})" if r["note"] else ""
		print(f"  {r['name']:<44} {' '.join(r['extensions']):<40} {status}{note}")
	missing = sorted({r["install"] for r in rows if r["install"]})
	if missing:
		print(f"\nmissing optional packages: {', '.join(missing)} (pip install gxbake[images])")
	return 0


def _decode(args) -> int:
	from PIL import Image

	from .core.images import load_rgba

	out = Path(args.output)
	out.mkdir(parents=True, exist_ok=True)
	failed = 0
	for p in _image_files(args.images):
		warnings: list[str] = []
		try:
			rgba = load_rgba(p, warnings)
		except Exception as e:	# noqa: BLE001 - report every file and carry on
			print(f"{p}: {e}", file=sys.stderr)
			failed += 1
			continue
		dest = out / (p.name + ".png")
		Image.fromarray(rgba, "RGBA").save(dest)
		print(f"{p} -> {dest} ({rgba.shape[1]}x{rgba.shape[0]})")
		for w in warnings:
			print(f"  warning: {w}")
	return 1 if failed else 0


def _inspect(args) -> int:
	proj = Project()
	proj.add_path(Path(args.path))
	for a in proj.assets:
		print(f"== {a.name}")
		for k, v in proj.info(a).items():
			print(f"  {k}: {v}")
		kids = proj.children(a)
		if kids:
			print(f"  contents ({len(kids)}): {', '.join(kids[:40])}{' …' if len(kids) > 40 else ''}")
		for w in a.warnings:
			print(f"  warning: {w}")
	return 0


def _rs(args) -> int:
	from .core import runescape

	try:
		cache = runescape.Cache(Path(args.path))
		info = runescape.describe(cache)
		found = runescape.npcs(cache, args.find or "")
	except (OSError, ValueError) as exc:
		print(f"error: {exc}", file=sys.stderr)
		return 1
	rows = [{"entry": f"npc:{n.id}", "name": n.name, "models": n.models, "stand": n.stand, "walk": n.walk}
		for n in found if n.models and (args.all or (n.name and n.name.lower() != "null"))]
	if args.json:
		print(json.dumps({**info, "npcs": rows}, indent=2))
		return 0
	print(f"{info['path']}: {info['layout']} cache, {info['models']} models")
	print("  indices: " + ", ".join(f"{i} ({n})" for i, n in info["indices"].items()))
	if cache.legacy:
		print("  legacy caches: convert models with --rs-entry model:<id>")
	for r in rows[:args.limit] if args.limit else rows:
		anims = ", ".join(f"{k} {r[k]}" for k in ("stand", "walk") if r[k] >= 0)
		print(f"  {r['entry']:<11} {r['name'] or '-':<28} models {','.join(map(str, r['models']))}"
			+ (f"  ({anims})" if anims else ""))
	if args.limit and len(rows) > args.limit:
		print(f"  … {len(rows) - args.limit} more (--limit 0 lists all)")
	return 0


def _ffxi(args) -> int:
	from .core import ffxi

	path = Path(args.path)
	try:
		if path.is_dir() or args.id is not None:
			root = path if path.is_dir() else path.parent
			rom = ffxi.Rom(root)
			if args.id is None:
				info = {"root": str(root), "roms": [n for n, _v, _f in rom.tables], "files": rom.count()}
				if args.json:
					print(json.dumps(info, indent=2))
				else:
					print(f"{root}: ROM tables {', '.join(map(str, info['roms']))}, {info['files']} files")
					print("  look one up with --id N")
				return 0
			found = rom.path(args.id)
			if found is None:
				print(f"error: file id {args.id} is not in the tables", file=sys.stderr)
				return 1
			print(f"id {args.id} → {found}")
			path = found
		if path.suffix.lower() in ffxi.AUDIO_EXTENSIONS:
			data = path.read_bytes()
			h = ffxi.read_sound_header(data)
			fmt = {0: "ADPCM", 1: "PCM", 3: "ATRAC3"}.get(h.format, str(h.format))
			if args.json:
				print(json.dumps(h.__dict__, indent=2))
			else:
				loop = f", loops from block {h.loop_start}" if h.loop_start >= 0 else ""
				print(f"{path.name}: {h.kind}, {fmt}, {h.channels} ch, {h.rate} Hz, id {h.id}{loop}")
			if args.wav:
				wav, _ = ffxi.sound_to_wav(data)
				Path(args.wav).parent.mkdir(parents=True, exist_ok=True)
				Path(args.wav).write_bytes(wav)
				print(f"wrote {args.wav}")
			return 0
		info = ffxi.describe(path)
	except (OSError, ValueError) as exc:
		print(f"error: {exc}", file=sys.stderr)
		return 1
	if args.json:
		print(json.dumps(info, indent=2))
	else:
		print(f"{path}: " + ", ".join(f"{n} {k}" for k, n in info["chunks"].items()))
		for t in info["textures"]:
			print(f"  texture {t['name']!r}: {t['format']}, {t['size']}")
		if info["bones"]:
			print(f"  skeleton: {info['bones']} bones")
		for m in info["meshes"]:
			print(f"  mesh {m['name']!r}: {m['vertices']} vertices, {m['triangles']} triangles"
				+ (", mirrored" if m["mirrored"] else ""))
		for m in info["motions"]:
			print(f"  motion {m['name']}: {m['chunks']} chunk(s), {m['frames']} frames at {m['fps']:g} fps")
		z = info.get("zone")
		if z:
			print(f"  zone: {z['prefabs']} prefabs ({z['prefab triangles']} triangles), {z['placed']} of {z['placements']}"
				f" placements drawn ({z['placed triangles']} triangles)")
			if z["unmatched names"]:
				print(f"  placements naming no prefab here: {', '.join(z['unmatched names'])}")
		for p in info["problems"]:
			print(f"  warning: {p}")
	if args.textures:
		for p in ffxi.extract_textures(path, Path(args.textures)):
			print(f"wrote {p}")
	if args.obj:
		try:
			files = ffxi.zone_to_obj(path, Path(args.obj), args.scale, args.yaw, prefabs=args.prefabs)
		except (OSError, ValueError) as exc:
			print(f"error: {exc}", file=sys.stderr)
			return 1
		objs = [p for p in files if p.suffix == ".obj"]
		print(f"wrote {len(objs)} OBJ file(s) and {len(files) - 2 * len(objs)} texture(s) to {args.obj}")
	return 0


def _ff7(args) -> int:
	from .core import ff7

	path = Path(args.path)
	try:
		info = ff7.describe(path)
	except (OSError, ValueError, struct.error) as exc:
		print(f"error: {exc}", file=sys.stderr)
		return 1
	matches = []
	if args.anims and info["type"] == "skeleton":
		matches = [p.name for p in ff7.animations_for(path.parent, len(info["bones"]))]
		info["animations"] = matches
	if args.json:
		print(json.dumps(info, indent=2))
		return 0
	print(f"{path}: {info['type']}")
	if info["type"] in ("skeleton", "battle skeleton"):
		for b in info["bones"]:
			res = f"  parts {', '.join(b['resources'])}" if b["resources"] else ""
			print(f"  {b['name']:<12} ← {b['parent']:<12} length {b['length']:g}{res}")
		for k, v in info.items():
			if k not in ("path", "type", "bones", "animations"):
				print(f"  {k}: {v}")
		if args.anims:
			print(f"  {len(matches)} animations with {len(info['bones'])} bones: {', '.join(matches[:30])}"
				+ (" …" if len(matches) > 30 else ""))
	else:
		for k, v in info.items():
			if k not in ("path", "type"):
				print(f"  {k}: {v}")
	return 0


def _lumps(args) -> int:
	from .core import lumps

	files = lumps.find_inputs(args.paths)
	if not files:
		print("no maps or baked map files found", file=sys.stderr)
		return 1
	names = Path(args.names) if args.names else None
	rows, failed, used = [], 0, set()
	for f in files:
		try:
			info = lumps.describe(f, names)
			if args.output:
				sub = f.stem if len(files) == 1 else f"{f.stem}{f.suffix.replace('.', '_')}"
				if sub in used:	# the same map baked by two ports: hl1/wd_x.gcd, dod/wd_x.gcd
					sub = f"{f.parent.name}_{sub}"
				used.add(sub)
				dest = Path(args.output) / sub
				written = lumps.extract(f, dest, decode_textures=args.textures, names=names, raw=not args.no_raw)
				info["extracted_to"] = str(dest)
				info["written"] = len(written)
		except (OSError, ValueError, struct.error) as exc:
			print(f"error: {f}: {exc}", file=sys.stderr)
			failed += 1
			continue
		failed += bool(info.get("issues"))
		rows.append(info)
		if not args.json:
			print(lumps.format_report(info, args.limit))
			if args.output:
				print(f"  wrote {info['written']} files to {info['extracted_to']}")
	if args.json:
		print(json.dumps(rows if len(rows) != 1 else rows[0], indent=2))
	return 1 if failed else 0


def _validate(args) -> int:
	errors = audit.validate_staged_tree(Path(args.path))
	for e in errors:
		print(e)
	print(f"{len(errors)} issue(s)")
	return 1 if errors else 0


def _endian(args) -> int:
	from .core import byteorder

	found = [f for p in args.paths for f in byteorder.check_tree(Path(p))]
	if args.json:
		print(json.dumps([vars(f) for f in found], indent=2))
	else:
		for f in found:
			if args.all or not f.ok:
				print(f)
		bad = sum(not f.ok for f in found)
		big = sum(f.ok and f.order == byteorder.BIG for f in found)
		print(f"{len(found)} file(s): {big} big-endian, {len(found) - big - bad} little-endian by spec or legacy request, "
			f"{bad} byte-swapped")
	return 1 if any(not f.ok for f in found) else 0


def _budgets(args) -> budget.Budgets:
	b = budget.Budgets()
	if getattr(args, "pool", None):
		b.wt_pool = budget.parse_size(args.pool)
	if getattr(args, "split", None):
		b.wt_split = args.split
	return b.override(args.budget or [])


def _budget(args) -> int:
	rep = budget.gamedir_budget(Path(args.path), _budgets(args), args.map, args.include)
	if args.json:
		print(json.dumps(rep.to_json(), indent=2))
	else:
		print(budget.format_report(rep, args.verbose))
	worst = rep.status
	return 1 if worst == budget.OVER or (args.strict and worst == budget.WARN) else 0


def _fit(args) -> int:
	src = Path(args.path)
	b = _budgets(args)
	data, res = budget.fit_pack_bytes(src.read_bytes(), b, args.max_edge)
	hb = audit.human_bytes

	def line(f: budget.PackFit) -> str:
		split = f"split {f.split}" if f.split else "does not fit"
		return f"{hb(f.data_bytes)} in ARAM, {hb(f.table_bytes + f.resident)} resident in MEM1, {split}"

	print(f"before: {line(res.before)}")
	print(f"after:  {line(res.after)}")
	for name, (ow, oh, nw, nh) in sorted(res.trimmed.items(), key=lambda t: -t[1][0] * t[1][1]):
		print(f"  {name:<16} {ow}x{oh} -> {nw}x{nh}")
	if not res.ok:
		print(f"still over budget: {res.reason}", file=sys.stderr)
	if args.output:
		Path(args.output).write_bytes(data)
		print(f"wrote {args.output} ({hb(len(data))})")
	elif res.trimmed:
		print("dry run; pass -o to write the fitted pack")
	return 0 if res.ok else 1


def _sfx(args) -> int:
	cap = budget.parse_size(args.cap) if args.cap else (sfx.MENU_MAX_FILE if args.menu else sfx.GAMEPLAY_MAX_FILE)
	jobs: list[tuple[Path, Path]] = []
	for p in map(Path, args.paths):
		if p.is_dir():
			jobs += [(f, f.relative_to(p)) for f in sorted(p.rglob("*")) if f.suffix.lower() == ".wav"]
		else:
			jobs.append((p, Path(p.name)))
	if not jobs:
		print("no .wav files", file=sys.stderr)
		return 1
	if not args.output and not args.in_place:
		print("dry run; pass -o OUT or --in-place to write", file=sys.stderr)
	hb = audit.human_bytes
	refused = before = after = 0
	for src, rel in jobs:
		try:
			data, rep = sfx.fit_wav_bytes(src.read_bytes(), cap, min_rate=args.min_rate,
				keep_stereo=args.keep_stereo, allow_8bit=not args.no_8bit, truncate=args.truncate)
		except ValueError as exc:
			print(f"  skip  {rel}: {exc}")
			refused += 1
			continue
		before += rep.before
		after += rep.after
		state = "ok" if rep.ok else "OVER"
		refused += not rep.ok
		if rep.steps or not rep.ok or args.verbose:
			print(f"  {state:>4}  {rel}: {hb(rep.before)} -> {hb(rep.after)}"
				+ (f" ({', '.join(rep.steps)})" if rep.steps else ""))
		dest = src if args.in_place else (Path(args.output) / rel if args.output else None)
		if dest is not None:
			dest.parent.mkdir(parents=True, exist_ok=True)
			dest.write_bytes(data)
	print(f"{len(jobs)} sounds, {hb(before)} -> {hb(after)} of PCM; cap {hb(cap)} per file"
		+ (f"; {refused} still over (try --truncate)" if refused else ""))
	return 1 if refused else 0


def _disc(args) -> int:
	rep = disc.disc_report(Path(args.path), args.include)
	if args.json:
		print(json.dumps(rep.to_json(), indent=2))
	else:
		print(disc.format_disc(rep, args.limit))
	return 1 if rep.on_disc > rep.capacity else 0


def _lightmaps(args) -> int:
	from .core import rectpack

	data = Path(args.path).read_bytes()
	try:
		plan = rectpack.lightmap_plan(data, page=args.page, min_db=args.min_db, flat_tol=args.flat_tol,
			method=args.packer, pad=args.pad, resize=not args.no_resize)
	except (ValueError, struct.error) as exc:
		print(f"{args.path}: {exc}", file=sys.stderr)
		return 1
	bound = rectpack.lower_bound([(w + args.pad, h + args.pad) for w, h in plan.sizes_after], args.page, args.page)
	print(f"{plan.faces} lit faces, {plan.luxels} luxels → {plan.luxels_after} "
		f"({100 * (1 - plan.luxels_after / max(1, plan.luxels)):.0f} % fewer)")
	print(f"  {plan.flat} flat (1×1, within ±{args.flat_tol}), {plan.half} at half resolution"
		+ (f" (worst {plan.worst_db:.1f} dB)" if plan.half else ""))
	print(f"  {args.page}² pages: {plan.pages_before} (Quake order, full size) → {plan.pages_after} ({args.packer}); "
		f"lower bound {bound}; RGB565 {plan.pages_after * args.page * args.page * 2 // 1024} KiB")
	if args.plan:
		import json

		Path(args.plan).write_text(json.dumps(plan.to_json(), indent=1))
		print(f"wrote {args.plan}")
	return 0


def _gi(args) -> int:
	from .core import radiosity

	g = {"bounces": args.bounces, "patch": args.patch, "rays": args.rays, "gather": args.gather, "ao": args.ao,
		"ao_radius": args.ao_radius, "light_scale": args.light_scale, "sun_scale": args.sun_scale,
		"sky_scale": args.sky_scale, "texlight_scale": args.texlight_scale, "reflect": args.reflect,
		"gamma": args.gamma, "exposure": args.exposure, "calibrate": args.calibrate,
		"entity_shadows": args.entity_shadows, "use_vis": not args.no_vis, "rad": args.rad, "wads": args.wad,
		"ambient": args.ambient, "texlights": dict(t.split("=", 1) for t in args.texlight or []),
		"page": args.page, "format": args.format, "formats": args.formats, "min_db": args.min_db,
		"overbright": args.overbright, "atlas_gamma": args.atlas_gamma, "tone": args.tone, "shrink": not args.no_shrink,
		"bsp": not args.no_bsp, "atlas": not args.no_atlas}
	log = (lambda s: None) if args.json else (lambda s: print(s, file=sys.stderr))
	hb = audit.human_bytes
	code = 0
	for path in args.maps:
		try:
			opts = radiosity.options_from({k: v for k, v in g.items() if v is not None}, Path.cwd(), log)
			res = radiosity.run(Path(path), Path(args.output), opts, budget=budget.parse_size(args.budget) if args.budget else 0,
				preview=args.preview, **radiosity.atlas_settings({k: v for k, v in g.items() if v is not None}))
		except (OSError, ValueError, struct.error) as exc:
			print(f"{path}: {exc}", file=sys.stderr)
			code = 1
			continue
		rep = res.report
		if args.json:
			print(json.dumps(rep, indent=1, default=float))
			continue
		print(f"{path}: {rep['faces']} faces, {rep['luxels']} luxels, {rep['patches']} patches, "
			f"{sum(rep['lights'].values())} lights, {rep['emissive_samples']} emissive samples, {rep['seconds']} s")
		if "calibration" in rep:
			print(f"  calibrated ×{rep['calibration']} to the map's existing lighting")
		at = rep.get("atlas")
		if at:
			print(f"  atlas: {len(at['pages'])} page(s), {hb(at['bytes'])}, light ÷{at['scale']} (TEV ×{at['scale']}, "
				f"{100 * at['clipped']:.2f} % clipped), {at['stored_luxels']} of {at['luxels']} luxels "
				f"({at['flat_faces']} flat faces, {at['shrunk_faces']} shrunk), {100 * at['occupancy']:.0f} % full")
			for t in at["textures"]:
				db = "lossless" if t["psnr"] is None else f"{t['psnr']:.1f} dB"
				print(f"    {t['name']:24} {t['format']:6} {t['width']:4}x{t['height']:<4} {hb(t['bytes']):>9}  {db}")
		for n in rep["notes"]:
			print(f"  note: {n}", file=sys.stderr)
		for f, n, kind in res.files:
			if kind != "preview":
				print(f"  wrote {f} ({hb(n)})")
	return code


def _slim(args) -> int:
	from .core import studio_slim

	hb = audit.human_bytes
	src = Path(args.path)
	raw = src.read_bytes()
	try:
		before = studio_slim.studio_breakdown(raw)
		res = studio_slim.slim_studio(raw, args.step, args.stub, args.keep, tolerance=args.anim_tol,
			fit_deg=args.fit_deg, fit_units=args.fit_units, max_step=args.max_step)
	except ValueError as exc:
		print(f"{src}: {exc}", file=sys.stderr)
		return 1
	after = studio_slim.studio_breakdown(res.data)
	skins = before["skins"] + before["skin tables"]
	print(f"{src.name}: {hb(len(raw))}, lean mesh (what gc_studio/ loads) {hb(len(raw) - skins)}")
	for k, v in sorted(before.items(), key=lambda t: -t[1]):
		if k == "total" or not v:
			continue
		delta = f"  -> {hb(after[k])}" if after.get(k) != v else ""
		print(f"  {k:<16} {hb(v):>10}{delta}")
	for name, old, new in res.changed:
		print(f"  {name:<16} {old} -> {new} frames")
	if res.skipped:
		print(f"  {len(res.skipped)} sequences live in external seqgroup files and were left alone")
	if args.output:
		Path(args.output).write_bytes(res.data)
		print(f"wrote {args.output} ({hb(len(res.data))}, saved {hb(len(raw) - len(res.data))})")
	elif res.changed or res.after < len(raw):
		print(f"dry run ({hb(len(raw))} -> {hb(res.after)}); pass -o to write")
	return 0


def _add_budget_args(p) -> None:
	p.add_argument("--pool", help="world texture MEM1 pool (default 448K, GC_WT_POOL_BYTES)")
	p.add_argument("--split", type=int, choices=(64, 32, 16, 8),
		help="split dimension the pool must manage (default 64; lower accepts softer textures)")
	p.add_argument("--budget", action="append", metavar="NAME=SIZE",
		help="override any budget, e.g. studio_arena=1.5M (repeatable)")
def _extract(args) -> int:
	from .core import archives

	total = 0
	for p in args.archives:
		total += archives.extract(Path(p), Path(args.output), args.match)
	return 0 if total else 1


def _vbf_read(args):
	from .core import vbf

	try:
		return vbf.read(Path(args.archive), verify=not args.no_verify)
	except (OSError, vbf.VBFError) as exc:
		print(f"error: {exc}", file=sys.stderr)
		return None


def _vbf_dump(args) -> int:
	from .core import vbf

	arc = _vbf_read(args)
	if arc is None:
		return 1
	if args.format == "json":
		print(json.dumps({
			"header_length": arc.header_length, "header_checksum_ok": arc.header_hash_ok,
			"blocks": arc.block_total,
			"files": [{"path": e.path, "size": e.size, "stored": e.stored_size, "offset": e.offset,
				"first_block": e.start_block, "blocks": [b.kind for b in e.blocks],
				"path_hash": e.hash.hex(), "path_hash_ok": e.hash_ok} for e in arc.entries],
		}, indent=2))
	else:
		lines = vbf.tsv_lines(arc) if args.format == "tsv" else vbf.dump_lines(arc)
		print("\n".join(lines))
	return 0


def _vbf_tree(args) -> int:
	from .core import vbf

	arc = _vbf_read(args)
	if arc is None:
		return 1
	sys.stdout.reconfigure(encoding="utf-8", errors="replace")
	print("\n".join(vbf.tree_lines(arc)))
	return 0


def _vbf_extract(args) -> int:
	from .core import vbf

	arc = _vbf_read(args)
	if arc is None:
		return 1
	entry = arc.find(args.entry)
	if entry is None:
		print(f"error: '{args.entry}' is not in {arc.path.name}", file=sys.stderr)
		return 1
	try:
		chunks = vbf.iter_entry(arc, entry, args.skip or 0, args.length, args.raw)
		if args.output:
			with open(args.output, "wb") as out:
				for c in chunks:
					out.write(c)
		else:
			for c in chunks:
				sys.stdout.buffer.write(c)
			sys.stdout.buffer.flush()
	except vbf.VBFError as exc:
		print(f"error: {exc}", file=sys.stderr)
		return 1
	return 0


def _vbf_unpack(args) -> int:
	from .core import vbf

	out = Path(args.output) if args.output else Path(args.archive).with_suffix("")
	if out.exists() and not out.is_dir():
		print(f"error: {out} is not a folder", file=sys.stderr)
		return 1
	try:
		n = vbf.unpack(Path(args.archive), out, args.match)
	except (OSError, vbf.VBFError) as exc:
		print(f"error: {exc}", file=sys.stderr)
		return 1
	return 0 if n or not args.match else 1


def _vbf_pack(args) -> int:
	from .core import vbf

	try:
		files = vbf.collect([Path(p) for p in args.files], Path(args.base) if args.base else None)
		vbf.pack(Path(args.archive), files, level=args.level, sort=not args.keep_order)
	except (OSError, vbf.VBFError) as exc:
		print(f"error: {exc}", file=sys.stderr)
		return 1
	return 0


def _add_vbf_parser(sub) -> None:
	vp = sub.add_parser("vbf", help="list, extract, unpack and pack VBF (SRYK) archives",
		description="VBF archives: a header with MD5 path hashes, an entry table, a name table and "
		"per-64 KiB block sizes, then zlib-compressed (or stored) blocks, then the header's MD5. "
		"Ported from vbf-fs by Le Tuan (BSD-3-Clause).")
	vs = vp.add_subparsers(dest="vbf_cmd", metavar="action", required=True)

	def archive_arg(a):
		a.add_argument("archive", help=".vbf file")
		a.add_argument("--no-verify", action="store_true",
			help="read the archive even when its header checksum does not match")

	a = vs.add_parser("dump", help="header and per-file details")
	archive_arg(a)
	a.add_argument("-f", "--format", choices=("text", "tsv", "json"), default="text",
		help="text, tsv (path, size, stored size, offset) or json")
	a.set_defaults(fn=_vbf_dump)

	a = vs.add_parser("tree", help="the archive's paths as a folder tree")
	archive_arg(a)
	a.set_defaults(fn=_vbf_tree)

	a = vs.add_parser("extract", help="write one file out of the archive")
	archive_arg(a)
	a.add_argument("entry", help="path inside the archive (case-insensitive fallback)")
	a.add_argument("-o", "--output", help="file to write (default: standard output)")
	a.add_argument("-r", "--raw", action="store_true", help="the stored bytes, compressed blocks left compressed")
	a.add_argument("-s", "--skip", type=int, metavar="BYTES", help="skip this many bytes first")
	a.add_argument("-l", "--length", type=int, metavar="BYTES", help="write at most this many bytes")
	a.set_defaults(fn=_vbf_extract)

	a = vs.add_parser("unpack", help="write every file into a folder")
	a.add_argument("archive", help=".vbf file")
	a.add_argument("-o", "--output", help="folder (default: the archive's name without .vbf)")
	a.add_argument("--match", action="append", metavar="GLOB", help="only paths matching this glob (repeatable)")
	a.set_defaults(fn=_vbf_unpack)

	a = vs.add_parser("pack", help="pack files and folders into a new archive")
	a.add_argument("archive", help=".vbf file to write")
	a.add_argument("files", nargs="+", help="files or folders (folders are packed recursively)")
	a.add_argument("--base", metavar="DIR",
		help="store paths relative to this folder (default: the paths as given, like vbf-fs)")
	a.add_argument("--level", type=int, default=9, choices=range(0, 10), metavar="0-9", help="zlib level (default 9)")
	a.add_argument("--keep-order", action="store_true",
		help="write files in the order given instead of sorted by path hash")
	a.set_defaults(fn=_vbf_pack)


def _sky(args) -> int:
	opts = skybox.SkyOptions(layout=args.layout, yaw=args.yaw, fov=args.fov, exposure=args.exposure, size=args.size,
		tonemap=args.tonemap)
	paths = [Path(p) for p in args.inputs]
	try:
		sky = skybox.build(paths, opts, args.name)
	except (OSError, ValueError) as exc:
		print(f"error: {exc}", file=sys.stderr)
		return 1
	out = Path(args.output)
	for rel, data in sky.files().items():
		dest = out / rel
		dest.parent.mkdir(parents=True, exist_ok=True)
		dest.write_bytes(data)
	from PIL import Image

	if args.env:
		src = skybox.open_source(paths, opts, sky.name)
		for side in skybox.SIDES:
			dest = out / "gfx/env" / f"{sky.name}{side}.tga"
			dest.parent.mkdir(parents=True, exist_ok=True)
			Image.fromarray(skybox.render_side(src, side, args.env, opts.supersample)).save(dest)
	if args.preview:
		Image.fromarray(skybox.cross_preview(sky.decoded(), args.yaw)).save(args.preview)
	total = sum(map(len, sky.cmpr.values()))
	print(f"sky {sky.name}: {sky.layout} → media/sky_{sky.name}{{{','.join(skybox.SIDES)}}}.cmp, "
		f"6 × {sky.sides['rt'].shape[0]}² CMPR, {audit.human_bytes(total)}")
	if args.env:
		print(f"  also gfx/env/{sky.name}<side>.tga at {args.env}²")
	if args.preview:
		print(f"  preview (decoded, front in the middle): {args.preview}")
	for n in sky.notes:
		print(f"  note: {n}", file=sys.stderr)
	print(f'  maps use it with worldspawn "skyname" "{sky.name}"')
	return 0


def _squeeze_opts(args):
	from .core import squeeze

	keys = set(squeeze.TECHNIQUES)
	for spec, keep in ((args.only, True), (args.skip, False)):
		for item in spec or []:
			for k in filter(None, (x.strip().lower() for x in item.split(","))):
				if k not in squeeze.TECHNIQUES:
					raise SystemExit(f"unknown technique '{k}'; known: {', '.join(squeeze.TECHNIQUES)}")
	if args.only:
		keys = {k.strip().lower() for item in args.only for k in item.split(",") if k.strip()}
	for item in args.skip or []:
		keys -= {k.strip().lower() for k in item.split(",")}
	vals = dict(squeeze.PRESETS[args.preset])
	for k in ("min_db", "skin_db", "anim_tol", "anim_fit"):
		if getattr(args, k) is not None:
			vals[k] = getattr(args, k)
	if getattr(args, "dl_pos_tol", None) is not None:
		vals["dl_pos_tol"] = args.dl_pos_tol
	return squeeze.SqueezeOptions(**vals, yaz0=not args.no_yaz0, techniques=keys)


def _squeeze(args) -> int:
	from .core import squeeze

	root = Path(args.path)
	opt = _squeeze_opts(args)
	rep = squeeze.squeeze(root, opt, args.match)
	if args.json:
		print(json.dumps(rep.to_json(), indent=2))
	else:
		print(squeeze.format_report(rep, args.verbose))
	if args.output:
		written = squeeze.apply(root, Path(args.output), opt, args.emit, args.match)
		print(f"wrote {len(written)} files to {args.output}")
	return 0


def _dl(args) -> int:
	from .core import gxdl, squeeze

	opts = gxdl.DLOptions(pos_tol=args.pos_tol, uv_tol=args.uv_tol, nrm_tol=args.nrm_tol,
		recentre=not args.no_recentre, uv_shift=not args.no_uv_shift, allow_index=not args.direct)
	rows, rc = [], 0
	for p in map(Path, args.paths):
		data = p.read_bytes()
		try:
			model = gxdl.studio_dl_model(data, with_colour=args.colour, with_normals=args.normals,
				skins_from=squeeze._dl_texture_source(p, data))
			if args.ao:
				model = gxdl.with_ao(model, strength=args.ao, rays=args.ao_rays, reach=args.ao_reach)
			packed = gxdl.pack(model, opts, modulate=bool(args.ao))
			err = gxdl.max_errors(model, packed)
		except (ValueError, struct.error, IndexError) as exc:
			print(f"{p.name}: {exc}", file=sys.stderr)
			rc = 1
			continue
		before = gxdl.gcsd_bytes(model)
		row = {"file": p.name, "triangles": err["triangles"], "gcsd_bytes": before, "bytes": packed.total,
			"display_list_bytes": packed.dl_bytes, "array_bytes": packed.array_bytes,
			"vertex_bytes": packed.vertex_bytes, "layout": packed.describe(), "offset": packed.offset,
			"max_error": {k: v for k, v in err.items() if k != "triangles"}}
		rows.append(row)
		if args.output:
			out = Path(args.output)
			out.mkdir(parents=True, exist_ok=True)
			(out / (p.stem + ".gxdl")).write_bytes(packed.blob)
		if not args.json:
			saved = 1 - packed.total / before if before else 0
			print(f"{p.name}: {err['triangles']} triangles, GCsd {before:,} B → {packed.total:,} B ({saved:.0%} smaller)")
			print(f"  {packed.vertex_bytes} B/vertex (GCsd 8): {packed.describe()}")
			if args.ao:
				print("  AO baked into CLR0: draw with GX_MODULATE")
			print(f"  worst error: positions {err['pos']:.3g} units, texcoords {err['tex']:.3g} texel"
				+ (f", normals {err['nrm']:.2f}°" if args.normals else ""))
	if args.json:
		print(json.dumps(rows, indent=2))
	return rc


def _chanpack_channel(spec: str, default_db: float, remap: bool):
	from .core import chanpack

	if "=" not in spec:
		raise SystemExit(f"'{spec}': use NAME=IMAGE[:r|g|b|a][:invert][@DB]")
	name, rest = spec.split("=", 1)
	try:
		return chanpack.load_channel(name, rest, default_db, remap)
	except ValueError as exc:
		raise SystemExit(str(exc)) from exc


def _chanpack_sets(args) -> int:
	from .core import chanpack, pbr

	sets = pbr.find_sets([Path(p) for p in args.material])
	if not sets:
		print("chanpack: no material sets found (files are grouped by name: rock_albedo.png, rock_ao.png …)",
			file=sys.stderr)
		return 1
	rows, rc = {}, 0
	for name, chans in sets.items():
		base, maps = chanpack.from_set(chans, args.db, not args.no_remap)
		if not maps:
			continue
		try:
			res = chanpack.pack(maps, base, args.base_db, name[:24])
		except ValueError as exc:
			print(f"{name}: {exc}", file=sys.stderr)
			rc = 1
			continue
		rows[name] = res.manifest()
		if not args.json:
			print(f"{name}: {res.best.describe()}  {res.best.bytes:,} B (separate maps {res.separate.bytes:,} B)")
		if args.output:
			out = Path(args.output)
			out.mkdir(parents=True, exist_ok=True)
			(out / f"{name}.tpl").write_bytes(chanpack.to_tpl(res))
			(out / f"{name}.json").write_text(chanpack.manifest_json(res))
	if args.json:
		print(json.dumps(rows, indent=2))
	return rc


def _chanpack(args) -> int:
	from .core import chanpack
	from .core.images import load_rgba

	if args.material:
		return _chanpack_sets(args)
	if not args.channels:
		raise SystemExit("chanpack: give NAME=IMAGE channels, or --material")
	chans = [_chanpack_channel(s, args.db, not args.no_remap) for s in args.channels]
	base = load_rgba(Path(args.base)) if args.base else None
	name = args.name or Path(args.base or args.channels[0].split("=", 1)[1].split(":")[0]).stem
	if base is not None:
		chanpack.fit_to(chans, base.shape[1], base.shape[0])
	try:
		res = chanpack.pack(chans, base, args.base_db, name[:24])
	except ValueError as exc:
		print(f"chanpack: {exc}", file=sys.stderr)
		return 1
	if args.json:
		print(chanpack.manifest_json(res))
	else:
		b = res.best
		print(f"best: {b.describe()}  {b.bytes:,} B")
		print(f"  separate maps (usual): {res.separate.describe()}  {res.separate.bytes:,} B")
		if res.alpha_trick:
			print(f"  AO in the colour map's alpha (PC trick): {res.alpha_trick.describe()}  {res.alpha_trick.bytes:,} B")
		for p in b.placements:
			where = "TEV konstant" if p.component == "K" else f"texture {p.texture} {p.component}"
			rng = "" if (p.lo, p.hi) == (0, 255) or p.component == "K" else f", range {p.lo}..{p.hi} stretched"
			db = "exact" if p.db == float("inf") else f"{p.db:.1f} dB"
			print(f"  {p.channel}: {where}{rng} ({db})")
	if args.output:
		out = Path(args.output)
		out.parent.mkdir(parents=True, exist_ok=True)
		out.write_bytes(chanpack.to_tpl(res))
		out.with_suffix(".json").write_text(chanpack.manifest_json(res))
		if not args.json:
			print(f"wrote {out} and {out.with_suffix('.json').name}")
	return 0


def _adpcm(args) -> int:
	from .core import dspadpcm, squeeze

	out = Path(args.output)
	out.mkdir(parents=True, exist_ok=True)
	rc = 0
	for p in map(Path, args.paths):
		data = p.read_bytes()
		if data[:4] in (b"GCPA", b"GCPB"):
			rate, pcm = squeeze.read_gcpcm(data)
			loop = (None, None)
		else:
			try:
				snd = sfx.read_wav(data)
			except ValueError as exc:
				print(f"{p.name}: {exc}", file=sys.stderr)
				rc = 1
				continue
			rate, pcm = snd.rate, squeeze._pcm16(snd)
			loop = (snd.loop_start, None if snd.loop_end is None else snd.loop_end - 1)
		ch = pcm.shape[1]
		for c in range(ch):
			st = dspadpcm.encode(pcm[:, c], rate, *loop)
			name = p.stem + (f".{'LR'[c]}" if ch == 2 else f".{c}" if ch > 2 else "") + ".dsp"
			(out / name).write_bytes(st.to_dsp())
			db = dspadpcm.snr_db(pcm[:, c], st.decode())
			print(f"{name}: {audit.human_bytes(pcm.shape[0] * 2)} PCM -> {audit.human_bytes(len(st.data) + 96)}, "
				f"{rate} Hz, SNR {db:.1f} dB{', loops' if loop[0] is not None else ''}")
	return rc


def _wh(text: str) -> tuple[int, int]:
	try:
		w, h = (int(v) for v in text.lower().replace("×", "x").split("x"))
	except ValueError:
		raise argparse.ArgumentTypeError(f"expected WIDTHxHEIGHT, got {text!r}") from None
	return w, h


def _video(args) -> int:
	from .core import thp

	opts = thp.ThpOptions(quality=args.quality, min_quality=args.min_quality, max_kbps=args.max_kbps,
		max_bytes=budget.parse_size(args.max_size) if args.max_size else 0, audio=not args.no_audio,
		audio_rate=args.audio_rate, audio_track=args.audio_track, start=args.start, duration=args.duration,
		fps=args.fps or 0.0, max_fps=args.max_fps, letterbox=not args.stretch)
	opts.box_width, opts.box_height = args.max
	if args.size:
		opts.width, opts.height = args.size
	inputs = [Path(p) for p in args.inputs]
	out = Path(args.output)
	single = out.suffix.lower() == ".thp"
	if single and len(inputs) != 1:
		print("error: -o NAME.thp takes one input; give a folder for several", file=sys.stderr)
		return 1
	rows, failed = [], 0
	for src in inputs:
		dest = out if single else out / f"{src.stem.lower()}.thp"
		try:
			res = thp.convert(src, dest, opts, log=(lambda m: None) if args.json else print)
		except (OSError, ValueError) as exc:
			print(f"error: {src.name}: {exc}", file=sys.stderr)
			failed += 1
			continue
		rows.append(res.as_dict())
	if args.json:
		print(json.dumps(rows, indent=1))
	return 1 if failed else 0


def _intro(args) -> int:
	from .core import intro

	gamedir = Path(args.output)
	if args.off:
		path = intro.write_playlist(gamedir, [])
		print(f"{path}: empty, the intro is off and the menu opens at boot")
		return 0
	if args.list:
		names = intro.read_playlist(gamedir)
		for i, n in enumerate(names, 1):
			media_dir = gamedir / "media"
			have = [ext for ext in ("avi", "gcvid", "gcpcm") if (media_dir / f"{n}.{ext}").is_file()]
			print(f"{i}. media/{n}.avi  [{', '.join(have) or 'MISSING'}]")
		if not names:
			print("no startup clips listed" + ("" if (gamedir / "media" / intro.PLAYLIST).is_file() else " (no playlist: the engine falls back to sierra/valve)"))
		return 0
	if not args.inputs:
		print("error: give clips to bake, or --list / --off", file=sys.stderr)
		return 1
	width, height = args.size
	quiet = (lambda m: None) if args.json else print
	try:
		res = intro.build([Path(p) for p in args.inputs], gamedir, names=args.name, width=width, height=height,
			fps=args.fps, audio=not args.no_audio, append=args.append, log=quiet, legacy=args.legacy_gcvid)
	except (OSError, ValueError) as exc:
		print(f"error: {exc}", file=sys.stderr)
		return 1
	if args.json:
		print(json.dumps(res.as_dict(), indent=1))
		return 0
	for c in res.clips:
		print(f"{c.name}: {c.frames} frames, {audit.human_bytes(c.bytes)}{'' if c.audio else ', no audio'}")
	print(f"{res.playlist}: {len(intro.read_playlist(gamedir))} clip(s) in order")
	return 0


def _yaz0(args) -> int:
	from .core import yaz0

	for p in map(Path, args.paths):
		data = p.read_bytes()
		if args.decompress:
			blob = yaz0.decompress(data)
			dest = Path(args.output) / p.name.removesuffix(".yaz0") if args.output else p.with_name(p.name.removesuffix(".yaz0"))
		else:
			blob = yaz0.compress(data)
			dest = (Path(args.output) / p.name if args.output else p).with_name(p.name + ".yaz0")
		dest.parent.mkdir(parents=True, exist_ok=True)
		dest.write_bytes(blob)
		print(f"{dest}: {audit.human_bytes(len(data))} -> {audit.human_bytes(len(blob))}")
	return 0


def _image_opts(args):
	from .core.images import ImageOptions

	return ImageOptions(max_edge=args.max_edge, mipmaps=not args.no_mipmaps, alpha=args.alpha,
		cmpr_refine=args.cmpr_refine)


def _pack_report(rep) -> None:
	for label, names in (("added", rep.added), ("replaced", rep.replaced), ("removed", rep.removed)):
		if names:
			print(f"{label} {len(names)}: {', '.join(names[:12])}{' …' if len(names) > 12 else ''}")
	for w in rep.warnings:
		print(f"warning: {w}", file=sys.stderr)


def _pack_list(args) -> int:
	from .core import packtool

	entries = packtool.load(Path(args.pack))
	rs = [r for r in packtool.rows(entries) if packtool.matches(r.name, args.name)]
	if args.json:
		print(json.dumps([r.__dict__ for r in rs], indent=2))
		return 0
	hb = audit.human_bytes
	print(f"{'name':<16} {'size':>9} {'mips':>4} alpha {'tag':>6} {'bytes':>10}")
	for r in sorted(rs, key=lambda r: -r.bytes) if args.sort == "size" else rs:
		print(f"{r.name:<16} {f'{r.width}x{r.height}':>9} {r.levels:>4} {'yes' if r.alpha else '  -':>5} {r.tag:>6x} {hb(r.bytes):>10}")
	print(f"{len(rs)} textures, {hb(sum(r.bytes for r in rs))} of CMPR")
	return 0


def _pack_extract(args) -> int:
	from .core import packtool

	written = packtool.extract(packtool.load(Path(args.pack)), Path(args.output), args.name, args.all_levels)
	print(f"wrote {len(written)} PNGs to {args.output}")
	return 0 if written else 1


def _image_files(paths: list[str]) -> list[Path]:
	from .core.images import IMAGE_EXTENSIONS

	out = []
	for p in map(Path, paths):
		if p.is_dir():
			out += sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_EXTENSIONS)
		else:
			out.append(p)
	return out


def _pack_build(args) -> int:
	from .core import packtool

	rep = packtool.EditReport()
	files = _image_files(args.images)
	if not files:
		print("no images", file=sys.stderr)
		return 1
	entries = packtool.upsert([], packtool.encode_files(files, _image_opts(args), rep), rep)
	size = packtool.save(Path(args.output), entries)
	_pack_report(rep)
	print(f"wrote {args.output}: {len(entries)} textures, {audit.human_bytes(size)}")
	return 0


def _pack_add(args) -> int:
	from .core import packtool

	rep = packtool.EditReport()
	entries = packtool.upsert(packtool.load(Path(args.pack)),
		packtool.encode_files(_image_files(args.images), _image_opts(args), rep), rep)
	out = Path(args.output or args.pack)
	size = packtool.save(out, entries)
	_pack_report(rep)
	print(f"wrote {out}: {len(entries)} textures, {audit.human_bytes(size)}")
	return 0


def _pack_remove(args) -> int:
	from .core import packtool

	rep = packtool.EditReport()
	entries = packtool.remove(packtool.load(Path(args.pack)), args.names, rep)
	if not rep.removed:
		print("nothing matched", file=sys.stderr)
		return 1
	out = Path(args.output or args.pack)
	size = packtool.save(out, entries)
	_pack_report(rep)
	print(f"wrote {out}: {len(entries)} textures, {audit.human_bytes(size)}")
	return 0


def _pack_merge(args) -> int:
	from .core import packtool

	rep = packtool.EditReport()
	entries = packtool.merge([packtool.load(Path(p)) for p in args.packs], rep)
	size = packtool.save(Path(args.output), entries)
	if rep.replaced:
		print(f"replaced by a later pack: {', '.join(rep.replaced[:12])}")
	for w in rep.warnings:
		print(f"warning: {w}", file=sys.stderr)
	print(f"wrote {args.output}: {len(entries)} textures, {audit.human_bytes(size)}")
	return 0


def _add_image_opts(p) -> None:
	p.add_argument("--max-edge", type=int, default=256, help="largest texture side (power of two)")
	p.add_argument("--no-mipmaps", action="store_true", help="write level 0 only")
	p.add_argument("--alpha", choices=("auto", "on", "off"), default="auto",
		help="CMPR 1-bit alpha: auto uses it when the image has transparency")
	p.add_argument("--cmpr-refine", action="store_true",
		help="least-squares CMPR endpoints: same size, closer colours (+0.3 dB median, up to +2.4 dB)")


def _add_pack_parser(sub) -> None:
	pk = sub.add_parser("pack", help="list, extract, build and edit .gct texture packs",
		description="Manage GCWT texture packs (.gct) directly. Entry names are the image file names, "
		"lowercased and cut to 15 characters; the engine reads at most 512 entries per pack.")
	ps = pk.add_subparsers(dest="pack_cmd", metavar="action", required=True)

	a = ps.add_parser("list", help="the textures in a pack with their sizes")
	a.add_argument("pack", help=".gct file")
	a.add_argument("--name", action="append", metavar="GLOB", help="only matching names (repeatable)")
	a.add_argument("--sort", choices=("pack", "size"), default="pack", help="pack order or largest first")
	a.add_argument("--json", action="store_true", help="print the list as JSON")
	a.set_defaults(fn=_pack_list)

	a = ps.add_parser("extract", help="decode textures to PNG, as the GameCube samples them")
	a.add_argument("pack", help=".gct file")
	a.add_argument("-o", "--output", required=True, help="folder for the PNGs")
	a.add_argument("--name", action="append", metavar="GLOB", help="only matching names (repeatable)")
	a.add_argument("--all-levels", action="store_true", help="also write every mip level as <name>_mip<N>.png")
	a.set_defaults(fn=_pack_extract)

	a = ps.add_parser("build", help="encode images into a new pack")
	a.add_argument("images", nargs="+", help="image files or folders")
	a.add_argument("-o", "--output", required=True, help=".gct to write")
	_add_image_opts(a)
	a.set_defaults(fn=_pack_build)

	a = ps.add_parser("add", help="add images to a pack, replacing entries with the same name")
	a.add_argument("pack", help=".gct file")
	a.add_argument("images", nargs="+", help="image files or folders")
	a.add_argument("-o", "--output", help="write here instead of updating the pack in place")
	_add_image_opts(a)
	a.set_defaults(fn=_pack_add)

	a = ps.add_parser("remove", help="drop entries by name")
	a.add_argument("pack", help=".gct file")
	a.add_argument("names", nargs="+", metavar="GLOB", help="names or globs to remove")
	a.add_argument("-o", "--output", help="write here instead of updating the pack in place")
	a.set_defaults(fn=_pack_remove)

	a = ps.add_parser("merge", help="combine packs; a later pack wins on a name clash")
	a.add_argument("packs", nargs="+", help=".gct files, in priority order (last wins)")
	a.add_argument("-o", "--output", required=True, help=".gct to write")
	a.set_defaults(fn=_pack_merge)


# -- automatic GX formats, PBR, HDR and manifest builds --------------------------------------------------


def _print_group(g, as_json: bool = False) -> None:
	from .core import autotex

	if as_json:
		print(json.dumps({"budget": g.budget, "total": g.total, "fits": g.fits, "units": [
			{"kind": r.unit.kind, "name": r.unit.name, "textures": [autotex.summary(p) for p in r.placed],
				"files": [str(w.path) for w in r.written], "notes": r.unit.notes} for r in g.units]}, indent=1))
		return
	for r in g.units:
		for c in r.unit.info.get("clips", []) if r.unit.kind == "camera" else []:
			print(f"  {r.unit.name + ':' + c['name']:40} {c['duration']:7.2f} s  keys "
				+ "/".join(str(c["keys"][k]) for k in ("pos", "rot", "fov"))
				+ f"  err {c['max_error']['pos']:.3f}u {c['max_error']['rot']:.3f}° {c['max_error']['fov']:.3f}°"
				+ f"  {c['encoding']}")
		if r.unit.kind == "camera":
			print(f"  {r.unit.name:40} {audit.human_bytes(r.unit.fixed_bytes):>9}")
		for p in r.placed:
			o = p.option
			db = "lossless" if o.db == float("inf") else f"{o.db:5.1f} dB"
			flag = "  (below min-db to fit the budget)" if p.under else ""
			print(f"  {p.job.name:40} {o.fmt:6} {o.width:4}x{o.height:<4} {len(p.image.levels)} lv "
				f"{audit.human_bytes(p.image.size):>9}  {db}{flag}")
		for n in r.unit.notes:
			print(f"  note ({r.unit.name}): {n}", file=sys.stderr)
	files = [w for r in g.units for w in r.written]
	print(f"wrote {len(files)} files; textures {audit.human_bytes(g.total)}"
		+ (f" of {audit.human_bytes(g.budget)} budget" if g.budget else "")
		+ ("" if g.fits else "  — OVER BUDGET even at the smallest options"))


def _rule_opts(args, **extra) -> dict:
	o = {"min_db": args.min_db, "max_edge": args.max_edge, "mipmaps": not args.no_mipmaps}
	if getattr(args, "formats", None):
		o["formats"] = args.formats
	if getattr(args, "container", None):
		o["container"] = args.container
	o.update({k: v for k, v in extra.items() if v is not None})
	return o


def _run_rules(args, kind: str, options: dict) -> int:
	from .core import build

	rule = build.Rule(kind, list(args.inputs), "", options)
	out = Path(args.output)
	preview = Path(args.preview) if getattr(args, "preview", None) else None
	try:
		units = build.BUILDERS[kind](rule, Path.cwd(), out, {}, preview)
		if not units:
			print("nothing to convert", file=sys.stderr)
			return 1
		g = build.run_units(units, budget.parse_size(args.budget) if args.budget else 0, args.jobs)
	except (OSError, ValueError, RuntimeError) as exc:
		print(f"error: {exc}", file=sys.stderr)
		return 1
	_print_group(g, args.json)
	return 0 if g.fits else 2


def _auto(args) -> int:
	return _run_rules(args, "textures", _rule_opts(args, role=args.role, combine=args.combine,
		recursive=not args.no_recursive, pow2=not args.npot, wrap=args.wrap))


def _maps(args) -> int:
	from .core import normalmap as nm

	opts: dict = {}
	if args.settings:
		opts.update(json.loads(Path(args.settings).read_text(encoding="utf-8")))
	n = {k: v for k, v in {"strength": args.strength, "level": args.level, "blur_sharp": args.blur_sharp,
		"filter": args.filter, "z_range": args.z_range, "convention": args.convention}.items() if v is not None}
	for flag in ("invert_r", "invert_g", "invert_height"):
		if getattr(args, flag):
			n[flag] = True
	d = {k: v for k, v in {"contrast": args.disp_contrast, "blur_sharp": args.disp_blur_sharp}.items() if v is not None}
	if args.disp_invert:
		d["invert"] = True
	a = {k: v for k, v in {"strength": args.ao_strength, "mean": args.ao_mean, "range": args.ao_range,
		"blur_sharp": args.ao_blur_sharp}.items() if v is not None}
	if args.ao_invert:
		a["invert"] = True
	sp = {k: v for k, v in {"strength": args.spec_strength, "mean": args.spec_mean, "range": args.spec_range,
		"falloff": args.spec_falloff, "blur_sharp": args.spec_blur_sharp}.items() if v is not None}
	if args.spec_invert:
		sp["invert"] = True
	for key, sub in (("normal", n), ("displacement", d), ("ao", a), ("specular", sp)):
		if sub:
			opts[key] = {**opts.get(key, {}), **sub}
	if args.maps:
		opts["maps"] = args.maps
	if args.channel:
		opts["channel"] = args.channel
	if args.exact:
		opts["exact"] = True
	try:
		mo = nm.MapOptions.from_dict(opts)
	except (ValueError, TypeError) as exc:
		print(f"error: {exc}", file=sys.stderr)
		return 1
	if args.save_settings:
		Path(args.save_settings).write_text(json.dumps(mo.to_dict(), indent=1), encoding="utf-8")
	rule = {k: v for k, v in mo.to_dict().items()}
	rule.update(format=args.format, bits=args.bits, quality=args.quality, gx=args.gx, pack=args.pack or [],
		lit_preview=args.lit_preview, pictures=args.pictures_mode, **_view_opts(args))
	if args.pictures:
		rule["set"] = dict(zip(nm.DIRECTIONS, args.pictures))
		if args.name:
			rule["name"] = args.name
		if not args.inputs:
			args.inputs = list(args.pictures)
	if not args.inputs:
		print("error: give height pictures, folders, or --pictures ABOVE LEFT RIGHT BELOW", file=sys.stderr)
		return 1
	return _run_rules(args, "maps", _rule_opts(args, **rule))


def _view_opts(args) -> dict:
	o = {}
	if args.render:
		o.update(render=args.render, render_size=args.render_size, render_tile=args.render_tile, exposure=args.exposure)
		if args.env:
			o["render_env"] = str(Path(args.env).resolve())
	if args.glb:
		o["glb"] = args.glb
	return o


def _add_view_args(p) -> None:
	from .core import matpreview

	g = p.add_argument_group("3D preview and glTF")
	g.add_argument("--render", action="append", choices=matpreview.SHAPES,
		help="also write <name>_<shape>.png: the material on a sphere, cube or plane under image-based light (repeatable)")
	g.add_argument("--env", metavar="HDRI", help="--render: equirect panorama or HDRI to light it (default: a built-in sky)")
	g.add_argument("--render-size", type=int, default=384, help="--render: picture size")
	g.add_argument("--render-tile", type=float, default=1.0, help="--render/--glb: texture repeats across the shape")
	g.add_argument("--exposure", type=float, default=0.0, help="--render: stops")
	g.add_argument("--glb", choices=matpreview.SHAPES, help="also write <name>.glb: the material on this shape, maps embedded")


def _material(args) -> int:
	from .core import matgen, modelgen

	opts: dict = {}
	if args.settings:
		opts.update(json.loads(Path(args.settings).read_text(encoding="utf-8")))
	flat = {"seamless": args.seamless, "make_tileable": args.make_tileable, "maps": args.maps, "gamma": args.gamma,
		"albedo_delight": args.delight, "albedo_shadow_lift": args.shadow_lift,
		"height_invert": True if args.height_invert else None, "height_contrast": args.height_contrast,
		"height_blur": args.height_blur, "normal_strength": args.normal_strength, "normal_detector": args.detector,
		"normal_convention": args.convention, "normal_from_detail": args.normal_detail,
		"roughness_contrast": args.rough_contrast, "roughness_gamma": args.rough_gamma,
		"roughness_low": args.rough_low, "roughness_high": args.rough_high,
		"roughness_invert": True if args.gloss else None, "metallic_threshold": args.metal_threshold,
		"ao_strength": args.ao_strength, "ao_radius": args.ao_radius, "max_edge": args.work_edge}
	opts.update({k: v for k, v in flat.items() if v is not None})
	try:
		go = matgen.GenOptions.from_dict(opts)
	except (ValueError, TypeError) as exc:
		print(f"error: {exc}", file=sys.stderr)
		return 1
	if args.save_settings:
		Path(args.save_settings).write_text(json.dumps(go.to_dict(), indent=1), encoding="utf-8")
	if args.model and not modelgen.available():
		print("error: --model needs onnxruntime (pip install onnxruntime, or gxbake[ai])", file=sys.stderr)
		return 1
	rule = go.to_dict()
	rule.update(format=args.format, bits=args.bits, quality=args.quality, lit_preview=args.lit_preview,
		model=args.model or [], tile=args.tile, overlap=args.overlap, **_view_opts(args))
	if args.preset:
		rule["preset"] = args.preset
	return _run_rules(args, "material", _rule_opts(args, **rule))


def _pbr(args) -> int:
	from .core import build, pbr

	if args.list:
		sets = pbr.find_sets([Path(p) for p in args.inputs if not p.lower().endswith((".gltf", ".glb"))])
		for name, chans in sets.items():
			print(f"{name}: " + ", ".join(f"{c}={p.name}" for c, p in sorted(chans.items())))
		for p in args.inputs:
			if p.lower().endswith((".gltf", ".glb")):
				for m in pbr.load_gltf(Path(p)):
					print(f"{m.name} (glTF): " + ", ".join(f"{c}={s}" for c, s in sorted(m.sources.items())))
		return 0
	return _run_rules(args, "pbr", _rule_opts(args, preset=args.preset, env=args.env, env_size=args.env_size,
		env_roughness=args.env_roughness, light=args.light, detail=args.detail, ao_strength=args.ao_strength,
		spec_strength=args.spec_strength, gct_base=args.gct_base, tonemap=args.tonemap))


def _hdr(args) -> int:
	if args.mode == "sphere":
		return _run_rules(args, "sphere", _rule_opts(args, size=args.size, yaw=args.yaw, pitch=args.pitch,
			roughness=args.roughness, tonemap=args.tonemap, exposure=args.exposure, layout=args.layout))
	return _run_rules(args, "hdr", _rule_opts(args, mode=args.mode, tonemap=args.tonemap, exposure=args.exposure,
		white=args.white, overbright=args.overbright, gamma=args.gamma, role=args.role,
		auto_exposure=not args.no_auto_exposure))


def _need_output(args) -> int:
	if not args.output:
		print("error: -o/--output is required", file=sys.stderr)
		return 1
	return 0


def _kit(args) -> int:
	from .core import kit

	if args.list:
		rows = kit.listing()
		if args.json:
			print(json.dumps({"assets": rows, "bundles": kit.BUNDLES}, indent=1))
			return 0
		group = None
		for r in rows:
			if r["group"] != group:
				group = r["group"]
				print(f"[{group}]")
			print(f"  {r['name']:13} {r['blend']:8} {r['wrap']:6} {r['size']:4}px  {r['help']}")
			for k, v in r["params"].items():
				print(f"      {k}: {v}")
		print("bundles: " + ", ".join(f"@{k}" for k in kit.BUNDLES))
		return 0
	if _need_output(args):
		return 1
	if not args.assets:
		print("name some assets (or @basic, all); gxbake kit --list shows them", file=sys.stderr)
		return 1
	args.inputs = args.assets
	opts = _rule_opts(args, name=args.name, seed=args.seed, size=args.size, colour=args.colour,
		spr=args.spr or None, png=args.png or None)
	if args.max_edge is None:
		opts.pop("max_edge")
	if not args.no_mipmaps:	# flipbook sheets default to no mips, single images to mips
		opts.pop("mipmaps")
	return _run_rules(args, "kit", opts)


def _flare(args) -> int:
	from .core import flare

	if args.list:
		for name in flare.PRESETS:
			f = flare.preset(name, args.aperture, args.seed)
			print(f"  {name:11} {len(f.elements):2} elements  shapes: {', '.join(s.key for s in f.shapes)}")
		print("  random:SEED  a different seeded flare for every SEED")
		print("  FILE.json / FILE.toml: your own (gxbake flare --example prints one)")
		return 0
	if args.example:
		print(json.dumps(flare.to_dict(flare.preset("subtle")), indent=1))
		return 0
	if _need_output(args):
		return 1
	if not args.flares:
		print("name a preset (sun, lamp, anamorphic, scifi, subtle, random:SEED) or a definition file", file=sys.stderr)
		return 1
	args.inputs = args.flares
	opts = _rule_opts(args, aperture=args.aperture, seed=args.seed, fade_edge=args.fade_edge, base_size=args.base_size,
		spr=args.spr or None, png=args.png or None)
	if args.max_edge is None:
		opts.pop("max_edge")
	if not args.no_mipmaps:
		opts.pop("mipmaps")
	return _run_rules(args, "flare", opts)


def _imposter(args) -> int:
	if _need_output(args):
		return 1
	args.inputs = args.models
	opts = _rule_opts(args, layout=args.layout, yaws=args.yaws, pitches=args.pitches, grid=args.grid, frame=args.frame,
		alpha=args.alpha, normals=args.normals or None, shade=args.shade, scale=args.scale, supersample=args.supersample,
		gutter=args.gutter, spr=args.spr or None, png=args.png or None)
	if args.max_edge is None:
		opts.pop("max_edge")
	opts["mipmaps"] = bool(args.want_mips and not args.no_mipmaps)
	return _run_rules(args, "imposter", opts)


def _build(args) -> int:
	from .core import build

	if args.init:
		dest = Path(args.manifest or "gxbake.toml")
		if dest.exists() and not args.force:
			print(f"{dest} exists (use --force to overwrite)", file=sys.stderr)
			return 1
		dest.write_text(build.EXAMPLE_MANIFEST, encoding="utf-8")
		print(f"wrote {dest}")
		return 0
	man = build.find_manifest(Path(args.manifest or "."))
	if man is None:
		print("no gxbake.toml or gxbake.json here (gxbake build --init writes an example)", file=sys.stderr)
		return 1
	log = (lambda s: None) if args.json else (lambda s: print(s, file=sys.stderr))
	if args.watch:
		return _watch(man, args, log)
	try:
		rep = build.build(man, force=args.force, dry_run=args.dry_run, workers=args.jobs, log=log)
	except (OSError, ValueError, RuntimeError) as exc:
		print(f"error: {exc}", file=sys.stderr)
		return 1
	if args.json:
		print(json.dumps(rep.to_json(), indent=1))
	else:
		for name, g in rep.groups.items():
			if not g.skipped and not args.dry_run:
				print(f"[{name}]")
				_print_group(g)
	return 0 if rep.fits else 2


def _watch(man: Path, args, log) -> int:
	"""Rebuild whenever an input or the manifest changes (polling: no extra dependency)."""
	import time

	from .core import build

	print(f"watching {man} (Ctrl+C to stop)", file=sys.stderr)
	force = args.force
	last = None
	try:
		while True:
			try:
				stamp = man.stat().st_mtime_ns
				if stamp != last:
					force = force or last is not None	# a manifest edit can change any rule
					last = stamp
				rep = build.build(man, force=force, workers=args.jobs, log=lambda s: None)
				force = False
				for name, g in rep.groups.items():
					if not g.skipped:
						print(f"[{name}] {time.strftime('%H:%M:%S')}", file=sys.stderr)
						_print_group(g)
			except (OSError, ValueError, RuntimeError) as exc:
				print(f"error: {exc}", file=sys.stderr)
			if args.once:
				return 0
			time.sleep(args.interval)
	except KeyboardInterrupt:
		return 0


def _tpl(args) -> int:
	"""List (and extract) what GxBake wrote: .tpl, .bti and .gxm."""
	from PIL import Image

	from .core import consoletex, pbr, tpl

	out = Path(args.extract) if args.extract else None
	for name in args.files:
		p = Path(name)
		data = p.read_bytes()
		if data[:4] == b"GXM1":
			preset = {v: k for k, v in pbr.GXM_PRESETS.items()}.get(data[4], "?")
			alpha = {v: k for k, v in pbr.GXM_ALPHA.items()}.get(data[5], "?")
			roles = {v: k for k, v in pbr.GXM_ROLES.items()}
			maps = [f"{roles.get(data[12 + 4 * i], '?')}=#{data[13 + 4 * i]}" for i in range(data[8])]
			print(f"{p.name}: material, preset {preset}, alpha {alpha} (ref {data[6]}), TEV scale x{data[7]}, "
				+ ", ".join(maps))
			continue
		if p.suffix.lower() == ".bti":
			img = consoletex.read_bti(data)
			print(f"{p.name}: BTI {img.shape[1]}x{img.shape[0]}")
			if out:
				out.mkdir(parents=True, exist_ok=True)
				Image.fromarray(img).save(out / f"{p.stem}.png")
			continue
		try:
			images = tpl.read_tpl(data)
		except (ValueError, KeyError, struct.error) as exc:
			print(f"{p.name}: not a TPL, BTI or GXM ({exc})", file=sys.stderr)
			return 1
		print(f"{p.name}: TPL, {len(images)} image(s), {audit.human_bytes(len(data))}")
		wraps = {0: "clamp", 1: "repeat", 2: "mirror"}
		for i, im in enumerate(images):
			pal = f", TLUT {len(im.tlut) // 2}" if im.tlut else ""
			print(f"  #{i}: {im.fmt:6} {im.width}x{im.height}, {len(im.levels)} level(s), "
				f"{wraps.get(im.wrap_s, im.wrap_s)}, {audit.human_bytes(im.size)}{pal}")
			if out:
				out.mkdir(parents=True, exist_ok=True)
				Image.fromarray(im.decode()).save(out / f"{p.stem}_{i}.png")
	return 0


def _camera(args) -> int:
	from .core import build, camera

	if args.inspect:
		out = []
		for name in args.inputs:
			p = Path(name)
			try:
				clips = camera.read_gcam(p.read_bytes())
			except (OSError, ValueError) as exc:
				print(f"{p}: {exc}", file=sys.stderr)
				return 1
			for c in clips:
				row = {"file": str(p), "name": c.name, "duration": round(c.duration, 3), "near": c.near, "far": c.far,
					"aspect": c.aspect, "loop": c.loop, "encoding": "fixed" if c.fixed else "f32", "bytes": c.bytes,
					"tracks": {("pos", "rot", "fov")[k]: {"keys": len(t.times), "interp": t.interp}
						for k, t in sorted(c.tracks.items())}}
				out.append(row)
				if args.preview:
					camera.preview_png(c, Path(args.preview) / f"{p.stem}_{c.name}.png")
				if args.samples:
					at = [i / args.samples_rate for i in range(int(c.duration * args.samples_rate) + 1)]
					s = c.sample(at)
					dest = Path(args.samples) / f"{p.stem}_{c.name}.csv"
					dest.parent.mkdir(parents=True, exist_ok=True)
					with dest.open("w", encoding="utf-8") as fh:
						fh.write("t,x,y,z,pitch,yaw,roll,fov_y\n")
						for k, t in enumerate(at):
							pitch, yaw, roll = camera.matrix_to_angles(camera.quat_to_matrix(s["rot"][k]))
							x, y, z = s["pos"][k]
							fh.write(f"{t:.4f},{x:.3f},{y:.3f},{z:.3f},{pitch:.3f},{yaw:.3f},{roll:.3f},{s['fov'][k]:.3f}\n")
		if args.json:
			print(json.dumps(out, indent=1))
		else:
			for r in out:
				tr = ", ".join(f"{k} {v['keys']} {v['interp']}" for k, v in r["tracks"].items())
				print(f"{Path(r['file']).name}:{r['name']}: {r['duration']:.2f} s, near {r['near']:g} far {r['far']:g}"
					+ (f", aspect {r['aspect']:.3f}" if r["aspect"] else "") + (", loops" if r["loop"] else "")
					+ f", {r['encoding']}, {r['bytes']} B; {tr}")
		return 0
	try:
		opts = camera.options_from({k: getattr(args, k) for k in ("rate", "interp", "encoding", "pos_tol", "rot_tol",
			"fov_tol", "axes", "scale", "yaw", "offset", "fov", "fov_x", "near", "far", "aspect", "node", "max_bytes")}
			| {"clips": args.clip, "loop": True if args.loop else None})
		files = [f for f, _b in build.expand(args.inputs, Path.cwd(), camera.EXTENSIONS)]
		if not files:
			print("no camera sources found (" + ", ".join(sorted(camera.EXTENSIONS)) + ")", file=sys.stderr)
			return 1
		if args.list:
			for f in files:
				for c in camera.load(f, opts):
					print(f"{f.name}:{camera.clip_name(c.name)}: {c.duration:.2f} s, {len(c.times)} keys/samples, "
						f"fov_y {c.fov.min():.1f}-{c.fov.max():.1f}°, near {c.near:g} far {c.far:g}")
					for n in c.notes:
						print(f"  note: {n}", file=sys.stderr)
			return 0
		if not args.output:
			print("-o/--output is required to convert", file=sys.stderr)
			return 1
		outs = camera.convert(files, opts, Path(args.output), args.combine)
	except (OSError, ValueError, RuntimeError) as exc:
		print(f"error: {exc}", file=sys.stderr)
		return 1
	report = []
	for o in outs:
		o.path.parent.mkdir(parents=True, exist_ok=True)
		o.path.write_bytes(o.data)
		report.append({"file": str(o.path), "bytes": len(o.data), "clips": [camera.describe(e) for e in o.clips]})
		if args.preview:
			for c in camera.read_gcam(o.data):
				camera.preview_png(c, Path(args.preview) / f"{o.path.stem}_{c.name}.png")
	if args.json:
		print(json.dumps(report, indent=1))
		return 0
	for r in report:
		print(f"{r['file']}: {audit.human_bytes(r['bytes'])}")
		for c in r["clips"]:
			e = c["max_error"]
			print(f"  {c['name']:24} {c['duration']:7.2f} s  {c['samples']:6} samples -> keys "
				+ "/".join(f"{c['keys'][k]}{c['interp'][k][0]}" for k in ("pos", "rot", "fov"))
				+ f"  max err {e['pos']:.3f} u, {e['rot']:.3f}°, fov {e['fov']:.3f}°")
			for n in c["notes"]:
				print(f"  note ({c['name']}): {n}", file=sys.stderr)
	return 0


def _add_camera_parser(sub) -> None:
	from .core import camera

	c = sub.add_parser("camera", help="camera paths (glTF/DAE/FBX/JSON/CSV, HL1 trigger_camera) to .gcam keyframe tracks for GX")
	c.add_argument("inputs", nargs="+", help="camera sources, folders or globs; with --inspect, .gcam files")
	c.add_argument("-o", "--output", help="folder to write into")
	c.add_argument("--combine", metavar="NAME.gcam", help="every clip in one file (default: one .gcam per source; "
		"a .bsp gives cam_<map>.gcam, which `budget` counts from media/)")
	c.add_argument("--list", action="store_true", help="only show the clips found in the sources")
	c.add_argument("--inspect", action="store_true", help="read .gcam files and show their clips and tracks")
	c.add_argument("--clip", action="append", metavar="PATTERN", help="only clips whose name matches (repeatable)")
	c.add_argument("--rate", type=float, default=60.0, help="sample rate in Hz, also the tick of fixed-point times")
	c.add_argument("--interp", choices=camera.INTERPS, default="auto",
		help="curve the port evaluates; auto picks per track whichever needs fewer keys")
	c.add_argument("--encoding", choices=camera.ENCODINGS, default="fixed",
		help="fixed: s16 values with a per-track binary point and u16 ticks (about half the size); f32: floats")
	c.add_argument("--pos-tol", type=float, default=0.25, help="largest position error allowed, in GoldSrc units")
	c.add_argument("--rot-tol", type=float, default=0.15, help="largest rotation error allowed, in degrees")
	c.add_argument("--fov-tol", type=float, default=0.05, help="largest FOV error allowed, in degrees")
	c.add_argument("--max-bytes", metavar="SIZE", help="loosen the tolerances (x1.5 steps) until each file fits")
	c.add_argument("--axes", choices=camera.AXES, default="auto",
		help="source axes: engine (Z-up, camera looks +X), gltf (Y-up, looks -Z), blender (Z-up, looks -Z), "
		"fbx (Y-up, looks +X); auto by file type")
	c.add_argument("--scale", type=float, help="GoldSrc units per source unit (default 39.37 for metre formats, else 1)")
	c.add_argument("--yaw", type=float, default=0.0, help="turn the whole path about Z by this many degrees")
	c.add_argument("--offset", metavar="X,Y,Z", help="move the whole path (engine units, after scale and yaw)")
	c.add_argument("--fov", type=float, help="vertical FOV in degrees for every key (overrides the source)")
	c.add_argument("--fov-x", type=float, help="horizontal FOV at the aspect (4:3 if not given), like HL's default_fov")
	c.add_argument("--near", type=float, help="near plane (default the source's, else 4)")
	c.add_argument("--far", type=float, help="far plane (default the source's, else 4096)")
	c.add_argument("--aspect", type=float, help="store a fixed aspect ratio (default 0: the port uses the screen's)")
	c.add_argument("--loop", action="store_true", help="mark clips as looping (gc_cam_sample wraps time)")
	c.add_argument("--node", help="Assimp sources: the camera node's name (default: the animated node named *cam*)")
	c.add_argument("--preview", metavar="DIR", help="write a top/side/FOV plot of each clip as the port will sample it")
	c.add_argument("--samples", metavar="DIR", help="--inspect: write each clip sampled as CSV (t,x,y,z,pitch,yaw,roll,fov_y)")
	c.add_argument("--samples-rate", type=float, default=30.0, help=argparse.SUPPRESS)
	c.add_argument("--json", action="store_true", help="print the results as JSON")
	c.set_defaults(fn=_camera)


def _add_auto_opts(p, max_edge: int = 256, min_db: float = 38.0, out_required: bool = True) -> None:
	from .core import autotex

	p.add_argument("-o", "--output", required=out_required, help="folder to write into")
	p.add_argument("--min-db", type=float, default=min_db,
		help="quality floor: the smallest format whose PSNR against the source stays above this wins")
	p.add_argument("--max-edge", type=int, default=max_edge, help="largest texture side")
	p.add_argument("--formats", help=f"comma list of GX formats to allow ({', '.join(autotex.ALL_FORMATS)})")
	p.add_argument("--no-mipmaps", action="store_true", help="level 0 only")
	p.add_argument("--budget", metavar="SIZE",
		help="total bytes for every texture written (e.g. 448K): formats and sizes step down where it costs least")
	p.add_argument("--container", choices=("tpl", "bti", "gct"), help="file format (default tpl)")
	p.add_argument("--preview", metavar="DIR", help="also write each texture decoded as the GameCube samples it")
	p.add_argument("-j", "--jobs", type=int, default=1, help="encode in this many processes")
	p.add_argument("--json", action="store_true", help="print the results as JSON")


def _add_auto_parsers(sub) -> None:
	from .core import autotex, pbr

	a = sub.add_parser("auto", help="images to GX textures with the format and size picked automatically (TPL/BTI/GCT)")
	a.add_argument("inputs", nargs="+", help="images, folders (recursive) or globs")
	_add_auto_opts(a)
	a.add_argument("--role", choices=tuple(autotex.ROLES), default="auto",
		help="which formats suit the content: ui keeps edges crisp (no CMPR), world is CMPR only, mask is I4/I8")
	a.add_argument("--combine", metavar="NAME.tpl", help="every image in one TPL, plus NAME.h with an index per image")
	a.add_argument("--no-recursive", action="store_true", help="do not descend into sub-folders")
	a.add_argument("--npot", action="store_true", help="keep non-power-of-two sizes (forces clamp; mips need powers of two)")
	a.add_argument("--wrap", choices=("repeat", "clamp"), default="repeat", help="TPL wrap mode")
	a.set_defaults(fn=_auto)

	p = sub.add_parser("pbr", help="bake PBR material sets (albedo/normal/roughness/metal/AO/height/emissive, glTF) for TEV")
	p.add_argument("inputs", nargs="+", help="folders or files of material maps, or .gltf/.glb files")
	_add_auto_opts(p, min_db=36.0)
	p.add_argument("--preset", choices=pbr.PRESETS, default="lit",
		help="prelit: one baked texture; lit: base (+spec, +glow) for engine lighting; emboss: + height for GX "
		"emboss bump; indirect: + IA8 normal and a sphere map for reflections")
	p.add_argument("--env", help="indirect preset: panorama, cubemap or HDR to render the reflection sphere map from")
	p.add_argument("--env-size", type=int, default=128, help="sphere map size")
	p.add_argument("--env-roughness", default="auto", help="blur of the sphere map: 0-1, or auto (the material's median)")
	p.add_argument("--tonemap", choices=TONEMAPS, default="aces", help="for an HDR --env")
	p.add_argument("--light", help="tangent-space key light x,y,z for prelit (default upper left: -0.45,0.55,0.7)")
	p.add_argument("--detail", type=float, help="how strongly normal-map detail is painted into the base (default 1)")
	p.add_argument("--ao-strength", type=float, help="AO multiplier (default 1)")
	p.add_argument("--spec-strength", type=float, help="prelit highlight strength (default 0.6)")
	p.add_argument("--gct-base", metavar="NAME.gct", help="also pack every base map as CMPR in one .gct for the port")
	p.add_argument("--list", action="store_true", help="only show the material sets found and which file feeds each map")
	p.set_defaults(fn=_pbr)

	from .core import matgen
	from .core import normalmap as nm

	m = sub.add_parser("maps", help="normal, displacement, AO and specular maps from a height picture or four lit photos "
		"(NormalMap-Online's maths, native)")
	m.add_argument("inputs", nargs="*", help="height pictures, folders or globs; files named *_above/_left/_right/_below "
		"form photo sets")
	_add_auto_opts(m)
	m.add_argument("--maps", help=f"which maps (default all): {', '.join(nm.MAPS)}")
	m.add_argument("--pictures", nargs=4, metavar=("ABOVE", "LEFT", "RIGHT", "BELOW"),
		help="normal from four photos lit from above, left, right and below")
	m.add_argument("--name", help="--pictures: output name (default from the file names)")
	m.add_argument("--pictures-mode", choices=("auto", "off"), default="auto",
		help="auto: complete _above/_left/_right/_below sets in the inputs are photo sets")
	g = m.add_argument_group("normal")
	g.add_argument("--strength", type=float, help="0.01-5 (default 2.5)")
	g.add_argument("--level", type=float, help="4-10, higher is flatter (default 7)")
	g.add_argument("--blur-sharp", type=float, help="-32 (blur) to 32 (sharpen), default 0")
	g.add_argument("--filter", choices=nm.FILTERS, help="gradient filter (default sobel)")
	g.add_argument("--invert-r", action="store_true", help="flip red (X)")
	g.add_argument("--invert-g", action="store_true", help="flip green (Y)")
	g.add_argument("--invert-height", action="store_true", help="white goes in instead of standing out")
	g.add_argument("--z-range", choices=nm.Z_RANGES, help="full: blue = Z (default, the app's -1..+1 box); half: blue = Z/2+0.5")
	g.add_argument("--convention", choices=nm.CONVENTIONS,
		help="opengl (default, green up: what gxbake pbr reads) | directx | nmo (the web app's own, red mirrored)")
	g = m.add_argument_group("displacement, ambient occlusion, specular")
	g.add_argument("--disp-contrast", type=float, help="-1 to 1 (default -0.5)")
	g.add_argument("--disp-invert", action="store_true")
	g.add_argument("--disp-blur-sharp", type=float)
	g.add_argument("--ao-strength", type=float, help="0-1 (default 0.5)")
	g.add_argument("--ao-mean", type=float, help="0-1: the fully open height (default 1)")
	g.add_argument("--ao-range", type=float, help="0-1 (default 1)")
	g.add_argument("--ao-invert", action="store_true")
	g.add_argument("--ao-blur-sharp", type=float)
	g.add_argument("--spec-strength", type=float, help="0-1 (default 1)")
	g.add_argument("--spec-mean", type=float, help="0-1: the shiniest height (default 1)")
	g.add_argument("--spec-range", type=float, help="0-1 (default 1)")
	g.add_argument("--spec-falloff", choices=nm.FALLOFFS, help="default linear")
	g.add_argument("--spec-invert", action="store_true")
	g.add_argument("--spec-blur-sharp", type=float)
	g = m.add_argument_group("output")
	g.add_argument("--channel", choices=nm.CHANNELS, help="how a colour picture becomes height (default luma)")
	g.add_argument("--exact", action="store_true", help="bit-match the NormalMap-Online web app (8-bit between passes)")
	g.add_argument("--format", choices=(*nm.IMAGE_FORMATS, "none"), default="png",
		help="image files <name>_normal/_height/_ao/_specular (none: GX only)")
	g.add_argument("--bits", type=int, choices=(8, 16), default=8, help="16-bit PNG/TIFF for grey maps")
	g.add_argument("--quality", type=int, default=95, help="JPEG quality")
	g.add_argument("--gx", action="store_true", help="also write GX textures: normal IA8 (X in I, Y in A), the rest I4/I8")
	g.add_argument("--pack", action="append", choices=tuple(nm.PACKS),
		help="also write maps packed into one texture: " + "; ".join(f"{k}: {v[0]}" for k, v in nm.PACKS.items()))
	g.add_argument("--lit-preview", action="store_true", help="also write <name>_lit.png, the maps under one light")
	g.add_argument("--settings", metavar="JSON", help="load settings saved with --save-settings (flags override them)")
	g.add_argument("--save-settings", metavar="JSON", help="write the settings used, to reuse or put in a manifest")
	_add_view_args(m)
	m.set_defaults(fn=_maps)

	mt = sub.add_parser("material", help="a full PBR set (albedo, normal, height, roughness, metallic, AO, specular) "
		"generated from one photo, optionally baked for GX")
	mt.add_argument("inputs", nargs="+", help="colour photos or textures, folders or globs")
	_add_auto_opts(mt)
	mt.add_argument("--maps", help=f"which maps (default {' '.join(matgen.DEFAULT_MAPS)}; 'all' adds bump)")
	mt.add_argument("--preset", choices=("prelit", "lit", "emboss", "indirect"),
		help="also bake for GX through the pbr presets (TPL + .gxm + .gxmat.json)")
	mt.add_argument("--seamless", choices=matgen.SEAMLESS, help="edge mode of every filter: wrap (default, tiling texture), "
		"mirror or replicate (photo edges)")
	mt.add_argument("--make-tileable", type=float, help="0-0.5: cross-fade this much border with a half-offset copy")
	mt.add_argument("--delight", type=float, help="0-1: how much baked lighting to remove from the albedo (default 0.6)")
	mt.add_argument("--shadow-lift", type=float, help="0-1: brighten leftover shadows in the albedo (default 0.3)")
	mt.add_argument("--height-invert", action="store_true", help="dark stands out instead of sinking in")
	mt.add_argument("--height-contrast", type=float)
	mt.add_argument("--height-blur", type=float, help="pre-smooth in pixels against photo noise")
	mt.add_argument("--normal-strength", type=float, help="default 4")
	mt.add_argument("--detector", choices=matgen.DETECTORS, help="edge detector for the normals (default sobel)")
	mt.add_argument("--convention", choices=matgen.CONVENTIONS, help="normal green up (opengl, default) or down")
	mt.add_argument("--normal-detail", type=float, help="0-1: mix in the fine detail's normals")
	mt.add_argument("--rough-contrast", type=float)
	mt.add_argument("--rough-gamma", type=float)
	mt.add_argument("--rough-low", type=float, help="remap roughness into [low, high]")
	mt.add_argument("--rough-high", type=float)
	mt.add_argument("--gloss", action="store_true", help="write gloss (1 - roughness) in the roughness file")
	mt.add_argument("--metal-threshold", type=float, help="0-1: lower to call more bright grey texels metal (default 0.85)")
	mt.add_argument("--ao-strength", type=float)
	mt.add_argument("--ao-radius", type=float)
	mt.add_argument("--work-edge", type=int, help="reduce bigger photos to this side first (default 2048)")
	mt.add_argument("--model", action="append", metavar="[MAP[:CH],...=]MODEL.onnx",
		help="take maps from a local ONNX model (repeatable), e.g. normal=nrm.onnx or height:0,roughness:1=net.onnx")
	mt.add_argument("--tile", type=int, help="--model: tile size (default 512)")
	mt.add_argument("--overlap", type=int, help="--model: context pixels around each tile (default 16)")
	mt.add_argument("--format", choices=(*matgen.IMAGE_FORMATS, "none"), default="png", help="image files (none: GX only)")
	mt.add_argument("--bits", type=int, choices=(8, 16), default=8)
	mt.add_argument("--quality", type=int, default=95)
	mt.add_argument("--lit-preview", action="store_true", help="also write <name>_lit.png")
	mt.add_argument("--settings", metavar="JSON")
	mt.add_argument("--save-settings", metavar="JSON")
	mt.add_argument("--gamma", type=float, help="source gamma tweak before analysis (>1 lifts shadows)")
	_add_view_args(mt)
	mt.set_defaults(fn=_material)

	h = sub.add_parser("hdr", help="EXR/HDR/PFM to tone-mapped textures, overbright lightmaps or GX sphere maps")
	h.add_argument("inputs", nargs="+", help="HDR images (also any 8-bit image), folders or globs")
	_add_auto_opts(h)
	h.add_argument("--mode", choices=("texture", "lightmap", "sphere"), default="texture",
		help="texture: tone-map; lightmap: store light/scale for a TEV stage scaled ×2/×4; "
		"sphere: render a sphere map for GX_TG_NRM reflections")
	h.add_argument("--tonemap", choices=TONEMAPS, default="aces", help="texture and sphere modes: curve")
	h.add_argument("--exposure", type=float, default=0.0, help="stops over the automatic exposure (lightmap: over 1.0)")
	h.add_argument("--no-auto-exposure", action="store_true", help="texture mode: use the values as they are, scaled only by --exposure")
	h.add_argument("--white", type=float, default=4.0, help="reinhard/hable: the input level that maps to white")
	h.add_argument("--overbright", choices=("auto", "1", "2", "4"), default="auto",
		help="lightmap TEV scale; auto takes the smallest that clips at most 0.1%% of texels")
	h.add_argument("--gamma", type=float, default=1.0, help="lightmap: store light^(1/gamma) (1 = linear, what TEV multiplies)")
	h.add_argument("--role", choices=tuple(autotex.ROLES), help="format set (default lightmap for lightmaps, else auto)")
	h.add_argument("--size", type=int, default=128, help="sphere mode: map size")
	h.add_argument("--yaw", type=float, default=270.0, help="sphere mode: engine yaw the camera faces (270 = -Y, the sky's ft)")
	h.add_argument("--pitch", type=float, default=0.0, help="sphere mode: camera pitch in degrees")
	h.add_argument("--roughness", type=float, default=0.0, help="sphere mode: blur, 0 (mirror) to 1 (very rough)")
	h.add_argument("--layout", choices=skybox.LAYOUTS, default="auto", help="sphere mode: how to read the source")
	h.set_defaults(fn=_hdr)

	k = sub.add_parser("kit", help="procedural starter assets (glows, smoke, fire, snowflakes, stars, decals, noise, "
		"ramps, fractals…) as GX textures + C header")
	k.add_argument("assets", nargs="*", help="asset specs: glow, snowflake:style=lace,variants=4, @weather, all")
	_add_auto_opts(k, out_required=False)
	k.set_defaults(max_edge=None)
	k.add_argument("--list", action="store_true", help="show every asset, its parameters and the bundles")
	k.add_argument("--name", default="kit", help="output stem: NAME.tpl, NAME.h, NAME.kit.json")
	k.add_argument("--seed", type=int, default=0, help="seed for every asset (an asset's own seed=N wins)")
	k.add_argument("--size", type=int, default=0, help="frame size for every asset (default: each asset's own)")
	k.add_argument("--colour", "--color", dest="colour", help="tint baked into every tintable asset (RRGGBB)")
	k.add_argument("--spr", action="store_true", help="also write a GoldSrc sprite per asset")
	k.add_argument("--png", action="store_true", help="also write each sheet as PNG (for other engines)")
	k.set_defaults(fn=_kit)

	fl = sub.add_parser("flare", help="procedural lens flares: element textures + .gcflare layout (port/gc_flare.c)")
	fl.add_argument("flares", nargs="*", help="presets (sun, lamp, anamorphic, scifi, subtle, random:SEED) or .json/.toml")
	_add_auto_opts(fl, out_required=False)
	fl.set_defaults(max_edge=None)
	fl.add_argument("--list", action="store_true", help="show the presets")
	fl.add_argument("--example", action="store_true", help="print a definition file to start your own from")
	fl.add_argument("--aperture", type=int, default=6, help="ghost polygon sides (aperture blades)")
	fl.add_argument("--seed", type=int, default=0, help="seed for star bursts and random flares")
	fl.add_argument("--fade-edge", type=float, help="fraction of the way to the screen edge over which the flare fades")
	fl.add_argument("--base-size", type=float, help="fraction of the screen height a scale-1 element covers")
	fl.add_argument("--spr", action="store_true", help="also write each shape as an additive GoldSrc sprite")
	fl.add_argument("--png", action="store_true", help="also write each shape as PNG")
	fl.set_defaults(fn=_flare)

	im = sub.add_parser("imposter", help="bake models to imposter atlases (ring or octahedral) + .gcimp (port/gc_imposter.c)")
	im.add_argument("models", nargs="+", help="model files, folders or globs, or procedural tree[:SEED] / rock[:SEED]")
	_add_auto_opts(im, min_db=34.0)
	im.set_defaults(max_edge=None)
	im.add_argument("--layout", choices=("ring", "octa"), default="ring",
		help="ring: upright views around Z; octa: hemi-octahedral grid over the upper hemisphere")
	im.add_argument("--yaws", type=int, default=8, help="ring: views around")
	im.add_argument("--pitches", default="0", help="ring: comma list of elevations in degrees (e.g. 0,30)")
	im.add_argument("--grid", type=int, default=8, help="octa: views per side")
	im.add_argument("--frame", type=int, help="frame size in texels, a power of two (default 64 ring, 32 octa)")
	im.add_argument("--alpha", choices=("cutout", "soft"), default="cutout", help="cutout: 1-bit edges (CMPR-friendly)")
	im.add_argument("--normals", action="store_true", help="also bake a view-space normal atlas")
	im.add_argument("--shade", type=float, default=0.4, help="baked top-light shading, 0 (flat albedo) to 1")
	im.add_argument("--scale", type=float, default=1.0, help="model units to GoldSrc units (OBJ and Assimp models)")
	im.add_argument("--supersample", type=int, default=3, help="samples per texel side")
	im.add_argument("--gutter", type=int, default=2, help="texels kept empty around each frame")
	im.add_argument("--mipmaps", dest="want_mips", action="store_true",
		help="build mip levels (off by default: frames share one atlas)")
	im.add_argument("--spr", action="store_true", help="also write the first ring as an upright GoldSrc sprite")
	im.add_argument("--png", action="store_true", help="also write the atlas as PNG")
	im.set_defaults(fn=_imposter)

	b = sub.add_parser("build", help="run a gxbake.toml/.json manifest: batch conversions under budgets, incremental")
	b.add_argument("manifest", nargs="?", help="manifest file or folder holding gxbake.toml (default: here)")
	b.add_argument("--init", action="store_true", help="write a commented example gxbake.toml")
	b.add_argument("--force", action="store_true", help="rebuild everything (and let --init overwrite)")
	b.add_argument("--dry-run", action="store_true", help="show what would be built")
	b.add_argument("-j", "--jobs", type=int, help="worker processes (default: [build] jobs, or 1)")
	b.add_argument("--json", action="store_true", help="print the build report as JSON")
	b.add_argument("--watch", action="store_true", help="keep running: rebuild what changed whenever an input or the manifest changes")
	b.add_argument("--interval", type=float, default=1.0, help="--watch: seconds between checks")
	b.add_argument("--once", action="store_true", help=argparse.SUPPRESS)
	b.set_defaults(fn=_build)

	t = sub.add_parser("tpl", help="list what is in .tpl, .bti and .gxm files (and decode them to PNG)")
	t.add_argument("files", nargs="+", help=".tpl, .bti or .gxm files")
	t.add_argument("--extract", metavar="DIR", help="write every image's top level as PNG, as the GameCube samples it")
	t.set_defaults(fn=_tpl)


def build_parser() -> argparse.ArgumentParser:
	"""Every subcommand and option. docs/cli.md is generated from this (python -m gxbake.clidoc)."""
	from .core import squeeze

	parser = argparse.ArgumentParser(prog="gxbake", description="Convert and optimise assets for the GameCube GX renderer.")
	parser.add_argument("--version", action="version", version=f"GxBake {__version__}")
	sub = parser.add_subparsers(dest="cmd", metavar="command")

	c = sub.add_parser("convert", help="convert files or folders")
	c.add_argument("paths", nargs="+", help="files or folders (a gamedir, WADs, BSPs, models, images, audio, video)")
	c.add_argument("-o", "--output", required=True, help="staged output folder")
	c.add_argument("--max-edge", type=int, default=256, help="largest texture side for loose images (power of two)")
	c.add_argument("--no-mipmaps", action="store_true", help="write level 0 only")
	c.add_argument("--alpha", choices=("auto", "on", "off"), default="auto", help="CMPR 1-bit alpha: auto uses it when the image has transparency")
	c.add_argument("--cmpr-refine", action="store_true",
		help="least-squares CMPR endpoints for every texture: same size, closer colours, bytes differ from the disc builder")
	c.add_argument("--no-pack", action="store_true", help="one .gct per loose image")
	c.add_argument("--pack-name", default="textures", help="loose images go to media/<name>.gct")
	c.add_argument("--raw-cmp", action="store_true", help="also write media/<name>.cmp (level 0) per loose image")
	c.add_argument("--mdl-max-edge", type=int, default=64, help="largest skin side in gc_studio/<name>t.mdl")
	c.add_argument("--mdl-anim-step", type=int, default=1,
		help="keep every Nth animation frame in gc_studio/<name>.mdl (seqgroup 0 only)")
	c.add_argument("--spr-scale", type=int, default=2, help="sprite downscale factor")
	c.add_argument("--model-scale", type=float, default=1.0, help="3D model import: source units → GoldSrc units (USD: multiplies the stage's metersPerUnit scale)")
	c.add_argument("--model-up", choices=("y", "z"), default="y", help="3D model import: source up axis (USD files use their own upAxis)")
	c.add_argument("--model-skin-max-edge", type=int, default=256, help="3D model import: largest skin side in models/<name>.mdl")
	c.add_argument("--no-model-full", action="store_true", help="skip models/<name>.mdl for imported 3D models")
	c.add_argument("--model-static", action="store_true", help="3D model import: ignore skeletons and animations")
	c.add_argument("--model-fps", type=int, default=15, help="3D model import: animation sample rate")
	c.add_argument("--no-model-clips", action="store_true", help="don't merge <name>@<clip>.<ext> animation files")
	c.add_argument("--no-blend-bones", action="store_true",
		help="Source models: snap blended vertices to one bone instead of adding helper bones")
	c.add_argument("--rose-scale", type=float, default=39.37, help="ROSE Online models: GoldSrc units per metre")
	c.add_argument("--rose-yaw", type=float, default=90.0, help="ROSE Online models: degrees to turn about Z (90 faces them +X)")
	c.add_argument("--rose-entry", type=int, action="append",
		help="ROSE .zsc/.chr: convert only this object/character index (repeatable; default all)")
	c.add_argument("--panda-scale", type=float, default=12.0,
		help="Panda3D/Toontown models: GoldSrc units per Panda unit (12: a Toontown foot)")
	c.add_argument("--panda-yaw", type=float, default=-90.0,
		help="Panda3D models: degrees to turn about Z (-90 turns Panda's +Y forward to GoldSrc's +X)")
	c.add_argument("--rs-scale", type=float, default=0.35,
		help="RuneScape caches: GoldSrc units per model unit (128 units = one tile)")
	c.add_argument("--rs-yaw", type=float, default=0.0, help="RuneScape caches: extra degrees to turn about Z")
	c.add_argument("--rs-entry", action="append", metavar="KIND:ID",
		help="RuneScape caches: convert npc:<id> or model:<id> (repeatable; default every named NPC)")
	c.add_argument("--ffxi-scale", type=float, default=39.37, help="Final Fantasy XI models: GoldSrc units per FFXI unit")
	c.add_argument("--ffxi-yaw", type=float, default=0.0, help="Final Fantasy XI models: extra degrees to turn about Z")
	c.add_argument("--ffxi-skeleton", metavar="DAT",
		help="Final Fantasy XI: race skeleton DAT for equipment and face DATs that have none of their own")
	c.add_argument("--ffxi-music-wav", action="store_true",
		help="Final Fantasy XI: write .bgw music as WAVs under sound/ffxi/ instead of media/<name>.gcpcm")
	c.add_argument("--ff7-scale", type=float, default=2.5, help="Final Fantasy VII field models: GoldSrc units per FF7 unit")
	c.add_argument("--ff7-yaw", type=float, default=0.0, help="Final Fantasy VII models: extra degrees to turn about Z")
	c.add_argument("--ff7-battle-scale", type=float, default=0.0,
		help="Final Fantasy VII battle models: GoldSrc units per FF7 unit (0 = fit each model to 72 units tall)")
	c.add_argument("--video-width", type=int, default=320, help="GCVID frame width")
	c.add_argument("--video-height", type=int, default=240, help="GCVID frame height")
	c.add_argument("--video-fps", type=int, default=15, help="GCVID frame rate")
	c.add_argument("--video-format", choices=("gcvid", "thp", "both"), default="gcvid",
		help="videos become .gcvid + .gcpcm (the port's player today), .thp (the SDK movie format; see gxbake video), or both")
	c.add_argument("--legacy-gcvid", action="store_true",
		help="write little-endian GCV2/GCPA .gcvid/.gcpcm for port builds whose intro player predates the big-endian GCV3/GCPB")
	c.add_argument("--fit-world", action="store_true",
		help="trim world texture packs' top mips until they fit the engine's MEM1 pool")
	c.add_argument("--wt-pool", default="448K", help="pool size for --fit-world")
	c.add_argument("--wad-dir", action="append", help="extra WAD search folder (repeatable)")
	c.add_argument("--game-dir", action="append", metavar="DIR_OR_VPK",
		help="Source maps: game folder or _dir.vpk to find materials in (repeatable; the map's own pakfile and "
		"the folder above maps/ are searched first)")
	c.add_argument("--map-texture-max", type=int, default=256, help="Source maps: largest embedded texture side")
	c.add_argument("--map-disp-power", type=int, default=2, choices=range(0, 5),
		help="Source maps: displacement detail kept (2 = 5x5 vertices per displacement)")
	c.add_argument("--map-vis-merge", type=int, default=8, metavar="LEAVES",
		help="Source maps: PVS rows that differ by at most this many leaves are stored once as their union "
		"(only adds visible leaves; 0 keeps the exact PVS)")
	c.add_argument("--no-map-hulls", action="store_true",
		help="Source maps: skip building collision hulls 1-3 (faster; players then only collide with hull 0)")
	c.add_argument("--no-map-shadows", action="store_true",
		help="Source 2 maps: light without tracing shadows (faster)")
	c.add_argument("--no-map-props", action="store_true", help="Source maps: don't turn prop_static into cycler_sprite entities")
	c.add_argument("--cache", help="CMPR encode cache folder")
	c.add_argument("--no-sky-detect", action="store_true",
		help="keep big 2:1 images, crosses, strips and .hdr files as textures instead of making skies of them")
	c.add_argument("--sky-yaw", type=float, default=skybox.DEFAULT_YAW,
		help="panorama skies: engine yaw the image centre faces (0 rt, 90 bk, 180 lf, 270 ft)")
	c.add_argument("--sky-fov", type=float, default=180.0, help="flat photos as skies: horizontal degrees the photo covers")
	c.add_argument("--sky-exposure", type=float, default=0.0, help=".hdr panoramas: stops brighter (+) or darker (-) than auto")
	c.set_defaults(fn=_convert)

	fm = sub.add_parser("formats", help="list every image format GxBake reads and which optional packages are missing")
	fm.add_argument("--json", action="store_true", help="print the table as JSON")
	fm.set_defaults(fn=_formats)

	dc = sub.add_parser("decode", help="decode images of any supported format to PNG (to check how they are read)")
	dc.add_argument("images", nargs="+", help="image files or folders")
	dc.add_argument("-o", "--output", default=".", help="folder for the PNGs (default: here)")
	dc.set_defaults(fn=_decode)

	i = sub.add_parser("inspect", help="print what GxBake sees in a file or folder")
	i.add_argument("path", help="file or folder")
	i.set_defaults(fn=_inspect)

	r = sub.add_parser("rs", help="list the NPCs and models in a RuneScape cache")
	r.add_argument("path", help="main_file_cache.dat2 (JS5: OSRS / RS2) or main_file_cache.dat (2004-era), or its folder")
	r.add_argument("--find", help="only NPCs whose name contains this")
	r.add_argument("--all", action="store_true", help="include NPCs named 'null' (variants the client swaps in)")
	r.add_argument("--limit", type=int, default=50, help="NPCs to print (0 = all)")
	r.add_argument("--json", action="store_true", help="print everything as JSON")
	r.set_defaults(fn=_rs)

	f7 = sub.add_parser("ff7", help="look inside Final Fantasy VII field and battle models (.hrc, .p, .a, .tex, <base>aa)")
	f7.add_argument("path", help="a skeleton (.hrc), polygon model (.p), animation (.a), texture (.tex) or battle skeleton (<base>aa)")
	f7.add_argument("--anims", action="store_true", help="for a .hrc: list the .a files beside it with the same bone count")
	f7.add_argument("--json", action="store_true", help="print as JSON")
	f7.set_defaults(fn=_ff7)

	ff = sub.add_parser("ffxi", help="look inside Final Fantasy XI DATs, sounds and file tables")
	ff.add_argument("path", help="a ROM DAT, a .spw/.bgw sound, or the FINAL FANTASY XI folder (with --id)")
	ff.add_argument("--id", type=int, help="resolve this file id through VTABLE/FTABLE and describe that DAT")
	ff.add_argument("--textures", metavar="DIR", help="write the DAT's textures as PNGs here")
	ff.add_argument("--wav", metavar="OUT", help="decode a .spw/.bgw to this WAV")
	ff.add_argument("--obj", metavar="DIR",
		help="zone DATs: write the placed zone as OBJ + MTL + PNG textures here (GoldSrc axes and units)")
	ff.add_argument("--prefabs", action="store_true", help="with --obj: one OBJ per zone prefab instead of the placed zone")
	ff.add_argument("--scale", type=float, default=39.37, help="with --obj: GoldSrc units per FFXI unit")
	ff.add_argument("--yaw", type=float, default=0.0, help="with --obj: extra degrees to turn about Z")
	ff.add_argument("--json", action="store_true", help="print as JSON")
	ff.set_defaults(fn=_ffxi)

	v = sub.add_parser("validate", help="check a staged gamedir like the disc builder does")
	v.add_argument("path", help="staged gamedir")
	v.set_defaults(fn=_validate)

	en = sub.add_parser("endian", help="check that GameCube-native files are big-endian (and the little-endian ones are by spec)")
	en.add_argument("paths", nargs="+", help="files or staged folders")
	en.add_argument("--all", action="store_true", help="list every checked file, not only the byte-swapped ones")
	en.add_argument("--json", action="store_true")
	en.set_defaults(fn=_endian)

	bd = sub.add_parser("budget", help="per-map memory report against the GameCube port's windows")
	bd.add_argument("path", help="staged gamedir (the output of convert)")
	bd.add_argument("--map", action="append", help="only this map (repeatable)")
	bd.add_argument("--include", action="append", metavar="GLOB",
		help="models every map loads, e.g. 'models/v_*.mdl' (repeatable)")
	bd.add_argument("--json", action="store_true", help="print the report as JSON")
	bd.add_argument("--strict", action="store_true", help="exit 1 on warnings too")
	bd.add_argument("-v", "--verbose", action="store_true", help="list the biggest items on every line")
	_add_budget_args(bd)
	bd.set_defaults(fn=_budget)

	f = sub.add_parser("fit", help="trim a .gct's top mips until it fits the world texture budget")
	f.add_argument("path", help="world texture pack (.gct)")
	f.add_argument("-o", "--output", help="write the fitted pack here (otherwise a dry run)")
	f.add_argument("--max-edge", type=int, help="also cap every texture to this size first")
	_add_budget_args(f)
	f.set_defaults(fn=_fit)

	x = sub.add_parser("sfx", help="shrink WAVs under the port's per-file sound cap (20 KiB gameplay, 48 KiB menu)")
	x.add_argument("paths", nargs="+", help=".wav files or folders")
	x.add_argument("-o", "--output", help="write fitted WAVs here, keeping relative paths")
	x.add_argument("--in-place", action="store_true", help="overwrite the source files")
	x.add_argument("--menu", action="store_true", help="use the 48 KiB menu-route cap")
	x.add_argument("--cap", help="explicit cap, e.g. 16K")
	x.add_argument("--min-rate", type=int, default=11025, help="lowest sample rate to fall back to")
	x.add_argument("--keep-stereo", action="store_true", help="never fold stereo to mono")
	x.add_argument("--no-8bit", action="store_true", help="never drop to 8-bit samples")
	x.add_argument("--truncate", action="store_true", help="cut (with a 10 ms fade) what still does not fit")
	x.add_argument("-v", "--verbose", action="store_true", help="also list sounds that already fit")
	x.set_defaults(fn=_sfx)

	dk = sub.add_parser("disc", help="disc usage: sector cost, duplicate files and textures, files no map names")
	dk.add_argument("path", help="staged gamedir")
	dk.add_argument("--include", action="append", metavar="GLOB", help="count these as referenced (repeatable)")
	dk.add_argument("--limit", type=int, default=15, help="rows per section")
	dk.add_argument("--json", action="store_true", help="print the report as JSON")
	dk.set_defaults(fn=_disc)

	x = sub.add_parser("extract", help="unpack a Quake/GoldSrc .pak, Source .vpk, .pk3, Panda3D .mf, FF7 .lgp or .vbf archive")
	x.add_argument("archives", nargs="+", help=".pak, .vpk, .pk3, .mf (e.g. Toontown's phase_3.mf), .lgp or .vbf files")
	x.add_argument("-o", "--output", required=True, help="folder to extract into")
	x.add_argument("--match", action="append", help="only members matching this glob, e.g. 'models/*' (repeatable)")
	x.set_defaults(fn=_extract)

	_add_vbf_parser(sub)

	lp = sub.add_parser("lumps",
		help="list, extract and sort the lumps of a map or of the port's baked map files (.gcd, _lf.gcd, .gcmeta)")
	lp.add_argument("paths", nargs="+",
		help="GoldSrc/Quake/Source .bsp, media/wd_<map>.gcd world bakes, wd_<map>_lf.gcd light faces, "
		"<map>.gcmeta lump indexes, or folders holding them")
	lp.add_argument("-o", "--output",
		help="extract into this folder (one subfolder per file): raw lumps, entities, sorted refs, "
		"textures, face batches and the port's .gcmeta; for .gcd the sections, materials, chunks and lightmap pages")
	lp.add_argument("--textures", action="store_true", help="with -o, also decode a BSP's embedded miptex to PNG")
	lp.add_argument("--names", metavar="FILE",
		help="name a .gcd's materials from this BSP, WAD, .gct pack, texture-names.json or name list "
		"(default: media/wt_<map>.gct or maps/<map>.bsp next to it)")
	lp.add_argument("--no-raw", action="store_true", help="with -o, skip the raw lump and section .bin files")
	lp.add_argument("--limit", type=int, default=20, help="rows per table in the report")
	lp.add_argument("--json", action="store_true", help="print the report as JSON")
	lp.set_defaults(fn=_lumps)

	sl = sub.add_parser("slim", help="show where a studio model's bytes go and thin its animation")
	sl.add_argument("path", help="GoldSrc studio model (.mdl)")
	sl.add_argument("-o", "--output", help="write the slimmed model here (otherwise a dry run)")
	sl.add_argument("--step", type=int, default=1, help="keep every Nth animation frame (fps adjusted, same duration)")
	sl.add_argument("--stub", action="append", metavar="PATTERN", help="reduce matching sequences to one frame")
	sl.add_argument("--keep", action="append", metavar="PATTERN", help="never touch matching sequences")
	sl.add_argument("--anim-tol", type=int, default=0, metavar="UNITS",
		help="hold animation values within ±UNITS so runs get longer (lossy, bounded; 0 = lossless re-encode only)")
	sl.add_argument("--fit-deg", type=float, default=0, metavar="DEG",
		help="resample each sequence to the fewest evenly spaced keys that stay within DEG degrees of every bone")
	sl.add_argument("--fit-units", type=float, metavar="UNITS", help="position tolerance for --fit-deg (default DEG / 10)")
	sl.add_argument("--max-step", type=float, default=8, help="--fit-deg keeps keys at most this many frames apart")
	sl.set_defaults(fn=_slim)

	lm = sub.add_parser("lightmaps", help="pick each face's lightmap size by error and pack the atlas")
	lm.add_argument("path", help="GoldSrc BSP (v30)")
	lm.add_argument("--page", type=int, default=128, help="atlas page side in luxels")
	lm.add_argument("--packer", choices=("quake", "shelf", "skyline"), default="skyline",
		help="rectangle packer (quake = AllocBlock in map order)")
	lm.add_argument("--pad", type=int, default=1, help="luxels of border right and below each face")
	lm.add_argument("--min-db", type=float, default=40.0, help="half resolution only when it stays within this PSNR")
	lm.add_argument("--flat-tol", type=int, default=2, help="a face within ±N of its mean becomes 1×1")
	lm.add_argument("--no-resize", action="store_true", help="keep every face's size; only repack")
	lm.add_argument("--plan", metavar="OUT.json", help="write per-face sizes and atlas positions for a world baker")
	lm.set_defaults(fn=_lightmaps)

	gi = sub.add_parser("gi", help="bake radiosity lightmaps (bounces, sky, emissive textures, AO) into a GoldSrc BSP "
		"and GX atlas pages (TPL + .gclm)")
	gi.add_argument("maps", nargs="+", help="GoldSrc BSPs (v30)")
	gi.add_argument("-o", "--output", required=True, help="folder for the relit .bsp, <map>_lm.tpl, <map>.gclm, <map>_lm.gxm")
	gi.add_argument("--bounces", type=int, default=3, help="light bounces between surfaces (0: direct and sky only)")
	gi.add_argument("--patch", type=float, default=64.0, help="radiosity patch size in world units")
	gi.add_argument("--rays", type=int, default=96, help="hemisphere rays per patch")
	gi.add_argument("--gather", type=int, default=0, help="final-gather rays per luxel (sharper bounce light; slower)")
	gi.add_argument("--ao", type=float, default=0.0, help="ambient occlusion strength 0..1 on indirect and sky light")
	gi.add_argument("--ao-radius", type=float, default=96.0, help="how far ambient occlusion looks, world units")
	gi.add_argument("--rad", action="append", help="lights.rad file: TEXNAME r g b intensity per line (repeatable)")
	gi.add_argument("--texlight", action="append", metavar="NAME=R G B I", help='one texture light, e.g. "~light1=255 255 220 800"')
	gi.add_argument("--wad", action="append", help="WAD file or folder for texture colours (repeatable)")
	gi.add_argument("--light-scale", type=float, default=1.0, help="multiply point and spot lights")
	gi.add_argument("--sun-scale", type=float, default=1.0, help="multiply the light_environment sun")
	gi.add_argument("--sky-scale", type=float, default=1.0, help="multiply the sky's diffuse light")
	gi.add_argument("--texlight-scale", type=float, default=1.0, help="multiply texture lights")
	gi.add_argument("--reflect", type=float, default=1.0, help="multiply texture reflectance (bounce strength)")
	gi.add_argument("--ambient", help="light added everywhere, 0..1 (one value or r g b)")
	gi.add_argument("--exposure", type=float, default=0.0, help="stops over the baked light")
	gi.add_argument("--gamma", type=float, default=0.55, help="BSP bytes = light^gamma (HLRAD's -gamma)")
	gi.add_argument("--calibrate", action="store_true", help="scale to match the map's existing lighting (median)")
	gi.add_argument("--entity-shadows", action="store_true", help="brush entities (doors, func_wall) cast shadows too")
	gi.add_argument("--no-vis", action="store_true", help="do not cull lights with the map's PVS")
	gi.add_argument("--page", type=int, default=256, help="atlas page side (the last page shrinks to fit)")
	gi.add_argument("--format", help="force one GX format for every page (default: auto per page)")
	gi.add_argument("--formats", help="comma list of formats auto may pick (default CMPR,RGB565,I4,I8)")
	gi.add_argument("--min-db", type=float, default=40.0, help="quality floor for format choice and half-size faces")
	gi.add_argument("--budget", metavar="SIZE", help="atlas bytes per map (e.g. 800K, the port's lightmap window)")
	gi.add_argument("--overbright", choices=("auto", "1", "2", "4"), default="auto",
		help="atlas holds light / N for a TEV stage scaled ×N; auto picks the smallest that clips ≤ 0.1 %%")
	gi.add_argument("--tone", choices=("port", "linear"), default="port",
		help="port: pages hold what the port shows for the relit BSP (2 x byte, the x2 lightmap stage), "
		"overbright kept; linear: pages hold light itself")
	gi.add_argument("--atlas-gamma", type=float, default=1.0, help="linear tone: atlas stores (light/N)^(1/gamma)")
	gi.add_argument("--no-shrink", action="store_true", help="keep every face at the engine's grid in the atlas")
	gi.add_argument("--no-bsp", action="store_true", help="do not write the relit BSP")
	gi.add_argument("--no-atlas", action="store_true", help="do not write atlas pages")
	gi.add_argument("--preview", action="store_true", help="also write the pages decoded as GX samples them (preview/)")
	gi.add_argument("--json", action="store_true", help="print the report as JSON")
	gi.set_defaults(fn=_gi)

	sq = sub.add_parser("squeeze", help="measure smarter packing on a staged tree, and write what the port reads today")
	sq.add_argument("path", help="staged gamedir (or one file)")
	sq.add_argument("-o", "--output", help="write the results here, same relative paths (otherwise a report only)")
	sq.add_argument("--emit", action="store_true",
		help="with -o, also write the formats that need port support: .gsk skins, .dsp sound, .yaz0")
	sq.add_argument("--preset", choices=sorted(squeeze.PRESETS), default="balanced",
		help="starting quality: lossless (bit-exact only), balanced (default: ≥40 dB, ≤0.5° animation) or max "
		"(≥34 dB, ≤2°); the options below override it")
	sq.add_argument("--min-db", type=float,
		help="drop a world texture's top mip when the next level magnified is within this PSNR (balanced: 40)")
	sq.add_argument("--anim-tol", type=int, metavar="UNITS", help="studio animation deadband (0 = lossless)")
	sq.add_argument("--anim-fit", type=float, metavar="DEG",
		help="resample studio animation to the fewest keys within DEG degrees (0 = off; balanced: 0.5)")
	sq.add_argument("--skin-db", type=float, help="lossy skin formats must stay within this PSNR of RGB565 (balanced: 40)")
	sq.add_argument("--no-yaz0", action="store_true", help="skip the (slow) Yaz0 estimate (same as --skip yaz0)")
	sq.add_argument("--only", action="append", metavar="LIST",
		help="only these techniques, comma-separated: trim, anim, skins, adpcm, verts, lightmaps, yaz0, dedup, dl")
	sq.add_argument("--dl-pos-tol", type=float, metavar="UNITS",
		help="display lists: worst position error in model units (default 0.125; the port's GCsd allows 0.5)")
	sq.add_argument("--skip", action="append", metavar="LIST", help="leave these techniques out (same names as --only)")
	sq.add_argument("--match", action="append", metavar="GLOB", help="only these relative paths (repeatable)")
	sq.add_argument("--json", action="store_true", help="print every row as JSON")
	sq.add_argument("-v", "--verbose", action="store_true", help="list every file")
	sq.set_defaults(fn=_squeeze)

	dl = sub.add_parser("dl", help="studio models to GX display lists with the smallest vertex format per attribute (.gxdl)")
	dl.add_argument("paths", nargs="+", help="studio .mdl files")
	dl.add_argument("-o", "--output", help="write <name>.gxdl here (otherwise a report only)")
	dl.add_argument("--pos-tol", type=float, default=0.125, metavar="UNITS",
		help="worst position error in model units (default 0.125; the port's GCsd uses 0.5)")
	dl.add_argument("--uv-tol", type=float, default=1 / 16, metavar="TEXELS", help="worst texcoord error (default 1/16)")
	dl.add_argument("--nrm-tol", type=float, default=2.0, metavar="DEG",
		help="worst normal error (default 2; 9 lets the engine's 256-entry octahedral table in)")
	dl.add_argument("--normals", action="store_true", help="send normals (lit models; GCsd draws unlit)")
	dl.add_argument("--colour", action="store_true", help="keep a vertex colour (CLR0)")
	dl.add_argument("--ao", type=float, nargs="?", const=1.0, metavar="STRENGTH",
		help="bake ambient occlusion into the vertex colour (draw with GX_MODULATE); STRENGTH 0..1, default 1")
	dl.add_argument("--ao-rays", type=int, default=48, help="rays per vertex for --ao (default 48)")
	dl.add_argument("--ao-reach", type=float, default=0.2,
		help="AO ray length as a fraction of the model's size (default 0.2; whole scenes want ~0.03)")
	dl.add_argument("--no-recentre", action="store_true", help="keep positions about the model origin")
	dl.add_argument("--no-uv-shift", action="store_true",
		help="do not shift texcoords by whole repeats per command (for GX_CLAMP skins)")
	dl.add_argument("--direct", action="store_true", help="no index arrays: every attribute direct")
	dl.add_argument("--json", action="store_true", help="print the results as JSON")
	dl.set_defaults(fn=_dl)

	cp = sub.add_parser("chanpack", help="pack AO/gloss/height/mask maps (and a colour map) into the fewest GX texture bytes")
	cp.add_argument("channels", nargs="*", metavar="NAME=IMAGE[:r|g|b|a][:invert][@DB]",
		help="a single-channel map: its name, the image, optionally which channel of it, invert, and its own PSNR floor; "
		"name it alpha, opacity or cutout when it is the alpha-test mask")
	cp.add_argument("--base", metavar="IMAGE", help="the colour map, which may take one channel in its alpha")
	cp.add_argument("--material", action="append", metavar="PATH",
		help="find PBR sets by file name (rock_albedo, rock_ao, rock_rough, ORM …) in these files or folders and "
		"pack each; with -o, OUT is a folder")
	cp.add_argument("--db", type=float, default=40.0, help="PSNR floor for every channel without its own (default 40)")
	cp.add_argument("--base-db", type=float, default=38.0, help="PSNR floor for the colour map (default 38)")
	cp.add_argument("--no-remap", action="store_true", help="store channels as they are, without the TEV range lerp")
	cp.add_argument("--name", default="", help="texture name prefix (default: the colour map's or first map's stem)")
	cp.add_argument("-o", "--output", help="write the textures as a TPL (and <name>.json next to it)")
	cp.add_argument("--json", action="store_true", help="print the manifest as JSON")
	cp.set_defaults(fn=_chanpack)

	ad = sub.add_parser("adpcm", help="encode WAV or .gcpcm audio as GameCube DSP ADPCM (.dsp, one per channel)")
	ad.add_argument("paths", nargs="+", help=".wav or .gcpcm files")
	ad.add_argument("-o", "--output", required=True, help="folder for the .dsp files")
	ad.set_defaults(fn=_adpcm)

	yz = sub.add_parser("yaz0", help="Yaz0-compress files (Nintendo LZ), or decompress with -d")
	yz.add_argument("paths", nargs="+", help="files")
	yz.add_argument("-d", "--decompress", action="store_true", help="decompress .yaz0 files")
	yz.add_argument("-o", "--output", help="folder to write into (default: next to the input)")
	yz.set_defaults(fn=_yaz0)

	sk = sub.add_parser("sky", help="turn a panorama, cubemap cross/strip, photo or six faces into the port's sky sides")
	sk.add_argument("inputs", nargs="+",
		help="one image (equirectangular panorama, .hdr, 4:3/3:4 cross, 6:1 strip or a photo), "
		"six face images, a folder holding them, or a procedural sky: @day, @morning, @sunset, @dusk, @night, "
		"@overcast, @storm, @alien, with key=value after a colon (@sunset:sun=5,clouds=0.6,seed=2; "
		"keys: sun azimuth clouds cloud_scale cloud_height haze stars moon moon_el moon_az zenith horizon ground seed)")
	sk.add_argument("-o", "--output", required=True, help="staged gamedir; sides go to media/sky_<name><side>.cmp")
	sk.add_argument("--name", help="sky name (worldspawn \"skyname\"); default from the file name")
	sk.add_argument("--layout", choices=skybox.LAYOUTS, default="auto", help="how to read the input; auto guesses from its shape")
	sk.add_argument("--yaw", type=float, default=skybox.DEFAULT_YAW,
		help="engine yaw the image centre (or the cross's front) faces: 0 rt, 90 bk, 180 lf, 270 ft")
	sk.add_argument("--fov", type=float, default=180.0,
		help="photo layout: horizontal degrees the photo covers; mirrored copies fill the rest")
	sk.add_argument("--exposure", type=float, default=0.0, help=".hdr input: stops brighter (+) or darker (-) than auto")
	sk.add_argument("--tonemap", choices=TONEMAPS, default="aces", help="HDR input (.hdr/.exr/.pfm): tone-mapping curve")
	sk.add_argument("--size", type=int, default=skybox.SKY_SIZE, help="side size; the port loads only 128")
	sk.add_argument("--env", type=int, metavar="SIZE",
		help="also write gfx/env/<name><side>.tga at SIZE (PC builds, the disc builder)")
	sk.add_argument("--preview", metavar="PNG", help="write the decoded sides as a cross to check seams and orientation")
	sk.set_defaults(fn=_sky)

	v = sub.add_parser("video", help="convert any video FFmpeg reads to a THP movie (the GameCube SDK's format: JPEG + DSP ADPCM)")
	v.add_argument("inputs", nargs="+", help="video files (any codec and container FFmpeg reads)")
	v.add_argument("-o", "--output", required=True, help="NAME.thp for one input, otherwise a folder (one <stem>.thp each)")
	v.add_argument("--max", type=_wh, default="512x448", metavar="WxH",
		help="fit the picture inside this box, keeping the aspect; sides round down to multiples of 16, at most 640x480")
	v.add_argument("--size", type=_wh, metavar="WxH", help="exact size instead (multiples of 16); letterboxed unless --stretch")
	v.add_argument("--stretch", action="store_true", help="with --size, stretch to fill instead of letterboxing")
	v.add_argument("--fps", type=float, help="frame rate (default: the source's, halved or thirded to --max-fps)")
	v.add_argument("--max-fps", type=float, default=30.0, help="highest frame rate kept from the source")
	v.add_argument("--quality", type=int, default=80, help="JPEG quality 1-100")
	v.add_argument("--max-kbps", type=float, default=0.0,
		help="cap the video at this many kbit/s: frames over it drop quality, down to --min-quality")
	v.add_argument("--max-size", metavar="SIZE", help="cap the whole file (e.g. 20M); sets the per-frame cap from the length")
	v.add_argument("--min-quality", type=int, default=10, help="lowest JPEG quality a capped frame may drop to")
	v.add_argument("--audio-rate", type=int, choices=(32000, 48000), default=32000, help="audio sample rate (stereo DSP ADPCM)")
	v.add_argument("--audio-track", type=int, default=0, help="which audio stream of the source")
	v.add_argument("--no-audio", action="store_true", help="video only")
	v.add_argument("--start", type=float, default=0.0, help="start this many seconds in")
	v.add_argument("--duration", type=float, default=0.0, help="convert this many seconds (0: to the end)")
	v.add_argument("--json", action="store_true", help="print the results as JSON")
	v.set_defaults(fn=_video)

	it = sub.add_parser("intro", help="startup bumpers: clips to .gcvid + .gcpcm, listed in order in media/StartupVids.txt")
	it.add_argument("inputs", nargs="*", help="clips in play order (any video FFmpeg reads)")
	it.add_argument("-o", "--output", required=True, help="the game folder (writes into its media/)")
	it.add_argument("--name", action="append", metavar="NAME",
		help="playlist name for each clip, in order (default: the file's stem, lower case)")
	it.add_argument("--size", type=_wh, default="320x240", metavar="WxH",
		help="frame size, multiples of 8, at most 320x240 (what the port uploads)")
	it.add_argument("--fps", type=int, default=15, help="frame rate the clip is resampled to")
	it.add_argument("--no-audio", action="store_true", help="skip the .gcpcm sound track")
	it.add_argument("--legacy-gcvid", action="store_true",
		help="write little-endian GCV2/GCPA for port builds whose intro player predates the big-endian GCV3/GCPB")
	it.add_argument("--append", action="store_true", help="add to the clips already listed instead of replacing them")
	it.add_argument("--list", action="store_true", help="show the playlist and which files each entry has")
	it.add_argument("--off", action="store_true", help="write an empty playlist: no intro, straight to the menu")
	it.add_argument("--json", action="store_true", help="print the results as JSON")
	it.set_defaults(fn=_intro)

	_add_pack_parser(sub)
	_add_auto_parsers(sub)
	_add_camera_parser(sub)

	g = sub.add_parser("gui", help="open the desktop app")
	g.add_argument("paths", nargs="*", help="files or folders to open")
	return parser


def subcommands() -> list[str]:
	parser = build_parser()
	sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
	return list(sub.choices)


def main(argv: list[str] | None = None) -> int:
	argv = sys.argv[1:] if argv is None else argv
	parser = build_parser()
	if argv and not argv[0].startswith("-") and argv[0] not in subcommands():
		argv = ["gui", *argv]	# "Open with GxBake" / drag onto the executable
	args = parser.parse_args(argv)
	if args.cmd in (None, "gui"):
		from .gui.app import main as gui_main

		return gui_main([sys.argv[0], *getattr(args, "paths", [])])
	return args.fn(args)


if __name__ == "__main__":
	raise SystemExit(main())
