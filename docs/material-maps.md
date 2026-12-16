# Material maps

Two generators, one set of front ends (CLI, `gxbake build` rules, the **Material Maps…** window):

| | `gxbake maps` (`core/normalmap.py`) | `gxbake material` (`core/matgen.py`) |
|---|---|---|
| Input | a height/bump picture, or four photos lit from above, left, right and below | an ordinary colour photo or diffuse texture |
| Output | normal, displacement, ambient occlusion, specular | albedo, normal, height, bump, roughness, metallic, AO, specular |
| Maths | NormalMap-Online's shaders, reproduced exactly | GxBake's own estimators (below), plus optional ONNX models |

Both write `<name>_normal.png`, `_height`, `_ao`, `_specular`, `_roughness`, `_metallic`, `_albedo` (the suffixes `gxbake pbr` recognises), so generated sets feed straight into the PBR bake, the packers and the GX encoders.

## From a height picture: `gxbake maps`

A native reimplementation of [NormalMap-Online](https://github.com/cpetry/NormalMap-Online) (MIT, Christian Petry). Every control of the web app is here:

| Map | Settings (web-app defaults) |
|---|---|
| normal | `--strength` 2.5 (0.01–5), `--level` 7 (4–10, higher is flatter), `--blur-sharp` 0 (−32 blur … 32 sharpen), `--filter sobel\|scharr`, `--invert-r`, `--invert-g`, `--invert-height`, `--z-range full\|half` |
| displacement | `--disp-contrast` −0.5 (−1…1), `--disp-invert`, `--disp-blur-sharp` |
| ambient occlusion | `--ao-strength` 0.5, `--ao-mean` 1, `--ao-range` 1, `--ao-invert`, `--ao-blur-sharp` |
| specular | `--spec-strength` 1, `--spec-mean` 1, `--spec-range` 1, `--spec-falloff none\|linear\|square`, `--spec-invert`, `--spec-blur-sharp` |

The normal's slope scale is `dz = (1 + 2^level) / strength`, Sobel or Scharr on a height that wraps at the edges (maps tile when the height does). Blur/sharpen is the app's 9-tap Gaussian run down then across, taps `|amount|/5` px apart; a positive amount sharpens (2·src − blur, once per pass). AO and specular measure how close each height is to `mean` within `range` (AO: square root, lifted to white by 1 − strength; specular: none/linear/square falloff × strength).

**Four photos.** Name them `<name>_above`, `_left`, `_right`, `_below` (also `top/bottom`, `l/r`, `n/s/e/w`) and pass the folder, or use `--pictures ABOVE LEFT RIGHT BELOW`. Red comes from left/right, green from above/below (overlay-blended, as in the app); their average luminance is the height for the other maps.

**Orientation.** `--convention opengl` (default) gives the usual tangent-space map for a height where white stands out: red = facing right, green = facing up. That is what `gxbake pbr` and the GX indirect preset read. `directx` flips green. `nmo` is the web app's own output, whose red is mirrored (checked by rendering its shaders on a GPU: red grows towards the right-hand neighbour's height). `--z-range full` (the app's "-1 to +1" box, default) stores Z straight into blue; `half` stores Z/2 + ½.

**Exactness.** `--exact` reproduces the web app: 8-bit render targets between passes, nearest-texel blur taps, the red channel as the height, and its blur radius quirk on non-square pictures (vertical taps scaled by the width and horizontal by the height). `tests/nmo_parity/` holds renders of the app's shaders (three.js r80 in headless Chromium) for 14 setting combinations; the tests require GxBake to match them to within 1/255 almost everywhere (a few texels where a tap lands exactly between two texels may differ by up to 4/255). Without `--exact`, everything stays float until the end (smoother on 16-bit heights, within 1/255 of the app on 8-bit pictures), and a colour picture's height is its Rec. 709 luminance (`--channel r|g|b|a|average` to change it).

## From a photo: `gxbake material`

Written for GxBake from the usual ideas (no code from other tools):

- **albedo**: large-scale luminance divided out (`--delight` 0–1, shading radius), leftover shadows lifted (`--shadow-lift`), saturation.
- **height**: three difference-of-Gaussian bands of luminance (fine ≈1–4 px, medium 4–16, coarse 16–64 at 512², each normalised so a faint scale still counts), weighted, bright = high (`--height-invert` for dark = high), contrast, pre-blur against noise. Lighting gradients are wider than the coarse band, so they do not become slopes.
- **normal**: gradient of the height with `--detector sobel|scharr|prewitt|central|roberts`, `--normal-strength` (scaled with resolution so the look does not change with size), `--normal-detail` to mix in the fine band's normals, OpenGL or DirectX green.
- **bump**: the fine band alone, for GX emboss bump.
- **roughness**: base level, darker → rougher, busier (local variance) → rougher, judged on fully delit brightness; contrast, gamma, remap to `[low, high]`, `--gloss` writes 1 − roughness.
- **metallic**: bright, unsaturated texels above `--metal-threshold` (0.85; photos are seldom metal).
- **ao**: cavities, how far the height sits below its blurred surroundings at three radii.
- **specular**: F0 (0.04 for dielectrics, the albedo for metals) × (1 − roughness)², scaled so a smooth dielectric is 0.25.

Every filter uses `--seamless`: `wrap` (default) treats the texture as tiling, so all maps tile and shifting the photo shifts every map; `mirror` and `replicate` pad the edges for photos that do not tile. `--make-tileable 0.1` first cross-fades a half-offset copy into a 10 % border so a photo becomes a tiling texture.

`--preset prelit|lit|emboss|indirect` also bakes the generated set through [the PBR presets](pbr-hdr.md) into TPL + `.gxm` + `.gxmat.json`.

### Learned maps (optional)

`--model` takes any map from a local ONNX image-to-image model instead (`pip install onnxruntime`, or `gxbake[ai]`). Nothing is downloaded and no key or account is needed. Export your PyTorch model with `torch.onnx.export` (one RGB input, N×C×H×W), then:

```sh
gxbake material stone.jpg -o out --model normal=normal_net.onnx --model height:0,roughness:1=franken.onnx
```

`height:0,roughness:1=` says which output channel is which map (a 3-channel map such as `normal` takes three in a row). A sidecar `<model>.json` can say the same plus the value ranges and tiling:

```json
{"maps": {"height": [0], "roughness": [1]}, "input_range": [-1, 1], "output_range": [-1, 1], "bgr": false, "tile": 512, "overlap": 16}
```

Big pictures run in tiles (`--tile`, default 512) with `--overlap` pixels of context, padded with the `--seamless` mode, so neither tiles nor texture edges show seams. Maps the model does not give are generated as usual (a learned height still gets GxBake's normal, AO and so on).

## 3D preview and glTF

`--render sphere|cube|plane` (repeatable) writes `<name>_<shape>.png`: the material ray-traced on that shape in numpy, lit by `--env` (an equirect panorama or HDRI, any format `gxbake hdr` reads) or by a built-in sky with a sun. Diffuse light is the panorama's cosine-convolved irradiance; reflections come from blurred copies picked by roughness, with a split-sum Fresnel fit (Karis' analytic approximation); AO darkens both; ACES tone mapping. `--render-tile` repeats the texture, `--render-size` and `--exposure` do what they say. It shows how the maps read as a PBR material, not what TEV will draw: `gxbake pbr --preview` shows that.

`--glb sphere|cube|plane` writes `<name>.glb`, a binary glTF 2.0 file with the material on that shape and every map embedded (baseColor, normal, occlusion, and roughness/metallic packed as glTF wants: G = roughness, B = metallic), for a look in Blender, any glTF viewer or an engine. Tangents are included; the normal map is OpenGL convention, as glTF requires. `gxbake pbr` reads the file back.

In a manifest: `render = ["sphere", "cube"]`, `render_env = "sky.hdr"`, `render_tile = 2`, `glb = "sphere"`. In the window, the **3D** row picks the shape, turn, repeats and HDRI; the view updates with the sliders, and **Export** also writes the render and the `.glb`.

`gxbake material --gamma 1.2` adjusts the photo's gamma before anything is estimated (above 1 lifts shadows).

## Packing and GX output

`--gx` writes a TPL per source: the normal as IA8 (X in intensity, Y in alpha, Z rebuilt by the indirect stage, as `gxbake pbr` lays it out), the grey maps as I4/I8, all chosen by PSNR under `--min-db`/`--budget` like every other autotex job. `--pack` writes several maps into one texture:

| Pack | Channels |
|---|---|
| `normal-ao` | normal XYZ in RGB, AO in alpha: one RGBA texture instead of two |
| `normal-spec` | normal XYZ in RGB, specular in alpha |
| `orm` | AO, specular, displacement in R, G, B |
| `ia8-normal` | normal X in intensity, Y in alpha (GX IA8) |

## Manifests

```toml
[[maps]]
inputs = ["bumps/*.png"]          # complete _above/_left/_right/_below sets become photo sets
maps = ["normal", "ao"]
gx = true
pack = ["normal-ao"]
normal = { strength = 4, filter = "scharr", convention = "opengl" }
ao = { mean = 0.8 }

[[material]]
inputs = ["photos/*.jpg"]
seamless = "mirror"
make_tileable = 0.1
preset = "lit"
roughness = { low = 0.3, high = 0.95 }
model = ["normal=models/normal.onnx"]
```

Settings can be nested tables or flat keys (`ao_mean = 0.8`); an unknown key is an error, not silently ignored. `gxbake maps|material --save-settings s.json` writes the settings in this form, and `--settings s.json` loads them.

## The window

**Material Maps…** (Ctrl+M) in the app: pick a mode (height picture, four photos, or colour photo), pick or drop the pictures (four direction-named photos switch to the four-photo mode by themselves), and move the sliders: the maps and a lit preview update on a copy reduced to 512 px. **Export** runs the same rule a manifest would, at full size, into the output folder: image files (8 or 16 bit), packs, TPLs, or a GX preset bake. Settings save and load as JSON.
