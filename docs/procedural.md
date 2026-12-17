# Procedural assets: the starter kit, lens flares and imposters

GxBake can make assets as well as convert them. Everything here is generated in GxBake itself (numpy and Pillow, no outside tools), is deterministic (the same seed gives the same bytes), and goes through the same GX format picker and byte budgets as every other texture (`autotex`). The outputs are plain GameCube formats (TPL, BTI) plus small layout files and drop-in C readers in `port/`, so any GameCube-era engine can use them, not only the Xash3D port.

| Command | Makes | Port reader |
| --- | --- | --- |
| `gxbake kit` | Starter assets: particles, decals, tiles, lookups, debug textures, snowflakes, stars, fractals | `kit.h` (indices, flipbook layout, blend) |
| `gxbake flare` | Lens flares: element textures + a placement file | `port/gc_flare.c` |
| `gxbake imposter` | Imposters: a model rendered from many directions into one atlas | `port/gc_imposter.c` |

All three are also `[[kit]]`, `[[flare]]` and `[[imposter]]` rules in a `gxbake.toml` (`gxbake build --init` writes commented examples), and the app's **Generate** tab previews and writes them (source next to the decoded GameCube result, with the format, bytes and PSNR in the Inspector).

## The starter kit (`gxbake kit`)

```sh
gxbake kit --list                                    # every asset, its parameters, the bundles
gxbake kit @basic fire snowflake:style=lace,variants=4 -o build/fx --spr
gxbake kit all -o build/kit --budget 256K
```

An asset is named alone (`glow`) or with parameters after a colon (`fractal:kind=julia,ramp=ice`). `seed=N`, `size=N` and `colour=RRGGBB` work on any asset; `--seed`, `--size` and `--colour` set them for all. Bundles start with `@`:

| Bundle | Assets |
| --- | --- |
| `@basic` | glow, spark, puff, smoke, blob_shadow, sparkle |
| `@combat` | flash, spark, explosion, smoke, shockwave, scorch, bullet_hole |
| `@weather` | rain, 4 stylised snowflakes, 4 crystal-growth snowflakes, clouds, puff |
| `@water` | caustics, water_normal, bubble, puff |
| `@night` | starfield with nebula, sparkle, glow, Koch snowflake |
| `@lookups` | toon_ramp, spec_ramp, fog_ramp, vignette, dither, matcap |
| `@debug` | checker, uv_grid |
| `@fractals` | Mandelbrot, Julia, Burning Ship, Sierpinski carpet |
| `all` | everything |

The assets, by group:

- **fx:** `glow`, `spark`, `flash` (muzzle flash variants), `puff`, `smoke` (16-frame flipbook), `fire` (looping flipbook), `explosion` (fireball to smoke), `shockwave`, `dust`, `bubble`, `rain`, `snowflake`, `sparkle` (star with diffraction spikes), `star` (filled n-point star), `beam` (light shaft)
- **decal:** `blob_shadow`, `scorch`, `bullet_hole`, `splat`
- **tile** (seamless): `noise` (fbm, worley, cells, warp), `clouds`, `caustics` (looping flipbook), `water_normal`, `starfield` (`nebula=0.6` adds colour clouds)
- **foliage:** `grass` (cut-out tuft for billboards)
- **lookup:** `toon_ramp`, `spec_ramp`, `fog_ramp`, `vignette`, `dither` (Bayer), `matcap` (lit ball for `GX_TG_NRM` sphere mapping)
- **debug:** `checker`, `uv_grid`
- **fractal:** `fractal` (`kind=mandelbrot|julia|burning_ship|tricorn`, `ramp=`, `zoom`, `x`, `y`, Julia `cx`/`cy`; a Julia with a seed and no `cx` walks the edge of the main cardioid), `sierpinski` (`kind=carpet` tiles, or `triangle`)

### Snowflakes

`snowflake` has two families:

- `style=branch` (default): a random branching arm drawn once and mirrored into twelve wedges. Stylised, the way games usually draw snow. `depth` sets the branch levels.
- Crystal growth: Reiter's hexagonal cellular automaton (2005), a model of vapour diffusing to a growing ice crystal. Its three numbers (diffusion, background vapour, added vapour) decide the shape; GxBake ships sets for `dendrite`, `fern`, `stellar`, `broad`, `needle`, `feather` and `lace`, and `style=random` (or `crystal`) picks one per seed and varies it a little.
- `style=koch`: the Koch snowflake curve.

`variants=N` packs N seeded flakes into one sheet so particles can pick one each.

### How kit assets are stored

- Additive assets (`glow`, `spark`, `fire`…) store brightness with no alpha (black adds nothing), so a white one lands in I4 or I8 and the TEV supplies the colour.
- Alpha-blended assets (`puff`, `smoke`, decals, snowflakes) are white with graded alpha, so they land in IA4 or IA8. Tint them with the vertex or konst colour.
- Coloured assets (fire, explosion, fractals, skies, matcap) choose among the colour formats.
- Flipbooks and variants share one sheet, frames left to right then down. Sheets get no mip levels (mips bleed between frames) unless a manifest rule sets `mipmaps = true`; single images get them.

`kit.h` has, per asset: its TPL index, `_FRAMES`, `_COLS`, `_ROWS`, `_BLEND` (0 add, 1 alpha, 2 cut-out, 3 opaque, 4 multiply) and `_FPS` for flipbooks. `kit.kit.json` has the same plus the GX format, the stored size and the frame size after any budget shrink. `--spr` also writes GoldSrc sprites (additive or index-alpha); `--png` writes each sheet as PNG for other engines.

## Lens flares (`gxbake flare`)

```sh
gxbake flare --list
gxbake flare sun anamorphic random:7 -o build/flares --preview build/pv
gxbake flare --example > myflare.json      # a definition to edit
gxbake flare myflare.json -o build/flares
```

Presets: `sun` (warm core, 12-ray burst, halo, hexagon ghosts, spectral ring), `lamp` (small, for street lights), `anamorphic` (horizontal blue streaks and oval ghosts), `scifi` (cross streak, iris ghosts along the axis), `subtle` (a glow and two faint ghosts) and `random:SEED`. `--aperture N` sets the ghost polygon's sides.

A flare is a few white **shapes** and a list of **elements** that place them:

```json
{
  "name": "mine",
  "fade_edge": 0.2,
  "base_size": 0.5,
  "shapes": ["glow", "star8", "ghost6", "spectral"],
  "elements": [
    {"shape": "glow", "pos": 0, "scale": 0.8, "colour": "fff0d8"},
    {"shape": "star8", "pos": 0, "scale": 0.7, "alpha": 180},
    {"shape": "ghost6", "pos": 1.4, "scale": 0.12, "colour": "9cc4ff", "alpha": 80},
    {"shape": "spectral", "pos": 2.0, "scale": 0.9, "alpha": 60}
  ]
}
```

Shapes: `glow`, `halo`, `ring`, `star<N>` (N rays), `streak` (anamorphic; give the element an `aspect`), `ghost<N>` and `iris<N>` (N-sided aperture), `disc` (bokeh), `spectral` (rainbow ring, the only coloured one). A TOML file works too, and `{"preset": "sun", "aperture": 8}` starts from a preset.

Placement, the same in GxBake's preview and in `gc_flare_layout`:

- `pos` 0 is the light, 1 the screen centre, 2 the light mirrored through the centre.
- An element is `scale × base_size × screen height` tall and `aspect` times that wide.
- `rotate: true` turns it with the light→centre axis (plus `rotation` degrees).
- Its alpha is the element's alpha × the visibility you pass × an edge fade, which falls from 1 to 0 over the last `fade_edge` of the way to the screen border.

Outputs: `NAME.tpl` (shapes, in the order the layout uses), `NAME.gcflare` (20-byte header + 24 bytes per element, big-endian), `NAME.flare.json`, and with `--spr` additive sprites, with `--preview` a 640×480 shot drawn from the decoded GameCube textures.

### Drawing a flare (`port/gc_flare.c`)

1. Project the light into screen pixels (y down). Work out how visible it is, 0 to 1: `GX_PeekZ` at the light's pixel against its depth, a few traces against the world, or an occlusion query. Smooth it over a few frames so the flare fades rather than pops.
2. `gc_flare_layout( &flare, lx, ly, 640, 480, vis, quads, 64 )` gives one quad per element: centre, half size, angle and colour (alpha already includes visibility and edge fade).
3. With an orthographic projection loaded and vertex format 0 set to position (f32 xyz), colour (rgba8) and one texcoord (f32), `gc_flare_draw` (behind `GC_FLARE_GX`) draws them additively. Its `bind` callback loads each shape's texture: `gc_tpl_bind` from `gc_mat.c` does that from the TPL. Set the TEV to texture × rasterised colour.

## Imposters (`gxbake imposter`)

```sh
gxbake imposter props/tree.obj --yaws 8 --pitches 0,30 -o build/imp --spr
gxbake imposter models/barney.mdl --layout octa --grid 8 --frame 32 -o build/imp
gxbake imposter tree:4 rock:2 -o build/imp       # procedural meshes, to try it without a model
```

GxBake renders the model with its own software rasteriser (orthographic, z-buffered, textured, supersampled for clean edges), dilates colour into the empty texels so filtering and CMPR don't pull dark fringes in, and packs the views into a power-of-two atlas with a gutter around each frame.

- **ring** (default): `--yaws` views around the model at each `--pitches` elevation. Draw it as an upright quad that turns about Z. Frame k is seen from yaw 360·k/yaws; yaw 0 is a camera at +X looking at the model's front (GoldSrc models face +X).
- **octa**: a `--grid`×grid hemi-octahedral map of the whole upper hemisphere. Draw it as a camera-facing quad. Better for things seen from above.

`--frame` is the atlas cell in texels (64 ring, 32 octa by default), `--alpha cutout` (default) gives 1-bit edges that CMPR keeps, `--alpha soft` keeps coverage for RGB5A3. `--shade` (0.4) bakes in a little top light so the shape reads without lighting; 0 bakes flat albedo. `--normals` adds a second atlas of view-space normals for lit imposters. `--mipmaps` builds mip levels (off by default, since frames share the atlas; the 2-texel gutter keeps the first levels apart).

Models: anything GxBake imports (Assimp formats, Source, Source 2, DMX, Quake, USD), GoldSrc studio `.mdl` (bind pose, skins), and Wavefront `.obj` with its `.mtl` even without Assimp. `--scale` converts OBJ/Assimp units.

Outputs: `NAME.tpl` (colour atlas, plus the normal atlas), `NAME.gcimp` (44-byte header, then the pitch list and the gutter, big-endian), `NAME.imposter.json`, `--spr` (the first ring as an upright GoldSrc sprite) and `--png`. Under `--budget`, GxBake may halve the atlas; the `.gcimp` it writes describes what was stored.

### Drawing an imposter (`port/gc_imposter.c`)

1. Load `NAME.tpl` and `NAME.gcimp`. `gc_imp_parse`.
2. Each frame, take the vector from the object to the camera and turn it into the object's own space (undo its yaw). `gc_imp_pick` gives the nearest frame `a`, the next one `b`, and `b`'s weight `t`.
3. `gc_imp_corners( &imp, origin, yaw, camera_pos, corners )` gives the world-space quad, centred where the bake centred the model; `gc_imp_uv` gives a frame's texture rectangle.
4. Draw with alpha test (`GX_SetAlphaCompare( GX_GEQUAL, 128, … )`) using frame `a`, or cross-fade by drawing `a` and `b` with alphas `1 − t` and `t`. `gc_imp_draw` (behind `GC_IMP_GX`) emits the quad.

A typical LOD: draw the real model up close and switch to the imposter past a distance where one frame's texels are about a pixel.

## Procedural skies (`gxbake sky @preset`)

Any sky input that starts with `@` is generated instead of read: `@PRESET` or `@PRESET:key=value,...`. It bakes into the same six 128² CMPR sides as an image sky, so it works with `gxbake sky`, `[[sky]]` manifest rules and the app's Generate tab (kind **Sky**).

```sh
gxbake sky @sunset -o staged/valve --name dusk1 --preview dusk1.png
gxbake sky "@day:clouds=0.7,azimuth=120,seed=4" -o staged/valve --name meadow
gxbake sky @night:moon=0.5 -o staged/valve --name night
```

Presets: `day`, `morning`, `sunset`, `dusk`, `night`, `overcast`, `storm`, `alien`. Keys: `sun` (sun elevation in degrees; the sky colours follow it from night to noon), `azimuth`, `clouds` (cover 0–1), `cloud_scale`, `cloud_height`, `haze`, `stars` (brightness 0–1, fading in after sunset), `moon` (phase, 0 new to 1 full), `moon_el`, `moon_az`, `zenith`/`horizon`/`ground` (RRGGBB colours that override the palette) and `seed`. Stars are hashed from the view direction and clouds sit on a flat layer, so all six sides meet without seams.

```toml
[[sky]]
inputs = ["@sunset:clouds=0.4"]
name = "dusk1"
```

## What is verified

The C readers are compiled on the host with `-std=c89 -pedantic -Werror` and checked against GxBake's Python: flare quads and corners match to a thousandth of a pixel, imposter frame picks match exactly over hundreds of random directions, and the GX draw calls are checked against the recording stub. None of this has run on GameCube hardware or in Dolphin, and nothing is wired into the Xash3D port yet. The asset looks were checked by eye in GxBake's previews only.
