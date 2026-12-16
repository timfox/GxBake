import numpy as np, sys
from PIL import Image
out = sys.argv[1]
rng = np.random.default_rng(7)
W, H = 40, 24
y, x = np.mgrid[0:H, 0:W]
h = 0.5 + 0.3*np.sin(x/4.0) * np.cos(y/5.0) + 0.15*rng.random((H, W))
h[8:14, 10:20] += 0.3  # raised block, top-left-ish
Image.fromarray(np.clip(h*255, 0, 255).astype(np.uint8)).convert("RGB").save(f"{out}/height.png")
c = np.stack([h, h*0.7, 1-h], -1)
Image.fromarray(np.clip(c*255, 0, 255).astype(np.uint8)).save(f"{out}/colour.png")
for n in ("above", "left", "right", "below"):
	Image.fromarray((rng.random((H, W, 3))*255).astype(np.uint8)).save(f"{out}/{n}.png")
