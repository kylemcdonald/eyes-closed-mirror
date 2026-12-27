# Cut hands out of MediaPipe's public test photo (white background) for the occlusion tests.
# Source: https://storage.googleapis.com/mediapipe-assets/left_hands.jpg (MediaPipe test data, Apache-2.0)
# Usage: python3 bench/make-hands.py path/to/left_hands.jpg
# Writes bench/hands/open.png (fingers up), bench/hands/down.png (fingers down) and bench/hands/point.png (open.png
# with only the index finger raised), RGBA, tightly cropped.
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

src = np.asarray(Image.open(sys.argv[1]).convert('RGB')).astype(np.float32)
out = Path(__file__).parent / 'hands'
out.mkdir(exist_ok=True)

# distance from white: skin's blue channel sits well below the paper's
d = 255 - src.min(axis=2)
alpha = np.clip((d - 18) / 22, 0, 1)
h, w = alpha.shape
for name, xs in [('open', slice(0, w // 2)), ('down', slice(w // 2, w))]:
    a = np.zeros_like(alpha)
    a[:, xs] = alpha[:, xs]
    lab, n = ndimage.label(a > 0.5)
    sizes = ndimage.sum(np.ones_like(a), lab, range(1, n + 1))
    keep = lab == (1 + int(np.argmax(sizes)))
    keep = ndimage.binary_fill_holes(ndimage.binary_dilation(keep, iterations=2))
    a = a * keep
    a = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7))).astype(np.float32) / 255
    ys, xs2 = np.nonzero(a > 0.02)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs2.min(), xs2.max() + 1
    # un-premultiply the white fringe so edges don't glow on darker backgrounds
    rgb = src[y0:y1, x0:x1]
    aa = a[y0:y1, x0:x1, None]
    rgb = np.clip((rgb - 255 * (1 - aa)) / np.maximum(aa, 0.05), 0, 255)
    rgba = np.dstack([rgb, aa[..., 0] * 255]).astype(np.uint8)
    Image.fromarray(rgba, 'RGBA').save(out / f'{name}.png', optimize=True)
    print('wrote', out / f'{name}.png', rgba.shape)

# one raised index finger: the other three are cut away at the knuckles
im = Image.open(out / 'open.png')
keep = Image.new('L', im.size, 255)
ImageDraw.Draw(keep).polygon([(0, 0), (165, 0), (163, 150), (158, 178), (130, 186), (100, 190), (66, 196), (20, 205), (0, 205)], fill=0)
keep = np.asarray(keep.filter(ImageFilter.GaussianBlur(1))).astype(np.float32) / 255
im.putalpha(Image.fromarray((np.asarray(im.getchannel('A')) * keep).astype(np.uint8)))
im.crop(im.getbbox()).save(out / 'point.png', optimize=True)
print('wrote', out / 'point.png')
