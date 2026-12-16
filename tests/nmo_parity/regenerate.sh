#!/bin/sh
# Re-render reference.npz from the real NormalMap-Online shaders (see README.md).
set -e
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
git clone -q --depth 1 https://github.com/cpetry/NormalMap-Online "$tmp/nmo"
mkdir "$tmp/site" "$tmp/in"
js="$tmp/nmo/javascripts"
cp "$js/extern/three.min.js" "$js/extern/CopyShader.js" "$js/extern/EffectComposer.js" "$js/extern/RenderPass.js" \
	"$js/extern/ShaderPass.js" "$js/extern/MaskPass.js" "$js"/shader/*.js "$tmp/site/"
cp "$here/harness.html" "$tmp/site/index.html"
python3 -I "$here/make_inputs.py" "$tmp/in"
node "$here/render_reference.js" "$tmp/site" "$tmp/in" "$tmp/ref.json"
python3 -I - "$tmp/ref.json" "$here" <<'PY'
import json, sys
import numpy as np
ref = json.load(open(sys.argv[1]))
np.savez_compressed(f"{sys.argv[2]}/reference.npz",
	**{k: np.array(v, np.uint8).reshape(ref["H"], ref["W"], 4) for k, v in ref["pixels"].items()})
json.dump({"W": ref["W"], "H": ref["H"], "cases": ref["cases"]}, open(f"{sys.argv[2]}/cases.json", "w"), indent=1)
PY
cp "$tmp"/in/*.png "$here/"
rm -rf "$tmp"
