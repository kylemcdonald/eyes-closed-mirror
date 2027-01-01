"""People whose eyebrows move, for brows.mjs: the same picture with the brows raised (up), lowered (down) and drawn together (frown).

train/.venv/bin/python bench/brows.py OUT FACE.jpg [FACE.jpg ...]      writes OUT/NAME-as.jpg, NAME-up.jpg, NAME-down.jpg, NAME-frown.jpg

The skin between the crease of the lid and the brow is stretched or pushed together, the eye stays as it is.
"""
import sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'train'))
from eyes import Landmarker

BROWS = [[46, 53, 52, 65, 55], [276, 283, 282, 295, 285]]
MOVES = {'up': (0.24, 0), 'down': (-0.09, 0), 'frown': (-0.07, 0.10)}  # how far, in eye widths: up, and towards the nose
step = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))


def move(img, lm, up, inwards):
    """Every pixel of the result is fetched from where it was before. Solved by iteration, as the shift depends on the old place."""
    h, w = img.shape[:2]; y, x = np.mgrid[0:h, 0:w].astype(np.float32); sx, sy = np.zeros_like(x), np.zeros_like(y)
    for (out, inner), brow in zip(((33, 133), (263, 362)), BROWS):
        a, b = lm[out, :2], lm[inner, :2]; n = np.linalg.norm(b - a); e = (b - a) / n; c = (a + b) / 2; u = np.array([e[1], -e[0]]); u = u if u[1] < 0 else -u
        low = np.mean((lm[brow, :2] - c) @ u) / n; fx, fy = x.copy(), y.copy()
        for _ in range(40):
            p, q = ((fx - c[0]) * e[0] + (fy - c[1]) * e[1]) / n, ((fx - c[0]) * u[0] + (fy - c[1]) * u[1]) / n
            k = step(0.55 * low, low, q) * (1 - step(low + 0.5, low + 1.1, q)) * (1 - step(0.55, 0.95, np.abs(p)))
            dx, dy = n * k * (up * u[0] + inwards * e[0]), n * k * (up * u[1] + inwards * e[1]); fx, fy = fx + 0.3 * (x - dx - fx), fy + 0.3 * (y - dy - fy)
        sx, sy = sx + dx, sy + dy
    return cv2.remap(img, (x - sx).astype(np.float32), (y - sy).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); find = Landmarker()
    for f in map(Path, sys.argv[2:]):
        img = cv2.imread(str(f)); k = 1024 / max(img.shape[:2]); img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
        r = find(img[..., ::-1].copy()); name = f.stem.removesuffix('-as')
        if r is None: print('no face in', f); continue
        for n, v in {'as': img, **{m: move(img, r[0], *d) for m, d in MOVES.items()}}.items(): cv2.imwrite(str(out / f'{name}-{n}.jpg'), v, [cv2.IMWRITE_JPEG_QUALITY, 96])


if __name__ == '__main__':
    main()
