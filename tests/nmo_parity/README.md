# NormalMap-Online parity fixtures

`reference.npz` holds what the real NormalMap-Online shaders (three.js r80,
WebGL, headless Chromium) render for the pictures in this folder, one array per
case in `cases.json` (shader, uniforms, blur passes). `tests/test_material_maps.py`
checks that `gxbake.core.normalmap` with `exact=True` reproduces them.

To regenerate (needs git, node with Playwright, Python with numpy and Pillow):

	sh tests/nmo_parity/regenerate.sh

The script clones https://github.com/cpetry/NormalMap-Online (MIT) into a
temporary folder, serves its shader files with `harness.html` (which builds the
same render pass + vertical blur + horizontal blur chain the app uses), renders
every case and rewrites `reference.npz`. None of the app's code is kept here.
