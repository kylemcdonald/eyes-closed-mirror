"""Three things a closed eye can get wrong although it is closed: the color of the lashes, the crease, the camera's noise.

python train/traits.py DIR OPEN CLOSED [CLOSED ...]     e.g. pairs {}-open.jpg {}-closed.jpg     ({} = the name of the person)
Prints numbers only, measured in the eye patches of public/eyelids.js. The closed pictures are lined up with the open one.
"""
import argparse
from pathlib import Path
import cv2, numpy as np
from eyes import Landmarker, patch_matrix
from prepare import match, SIZE, ZOOM

N, U = SIZE, SIZE / ZOOM  # patch with its margin, and the part of it that is the network's patch
y, x = np.mgrid[0:N, 0:N]; X, Y = (x - N / 2) / U * 2, (y - N / 2) / U * 2  # -1..1 across the network's patch
LID = (X / 0.55) ** 2 + ((Y + 0.05) / 0.5) ** 2 < 1        # lid and lashes
SKIN = (abs(X) < 0.8) & (Y > 0.62) & (Y < 1.15)            # the skin below the eye, which nobody changes
BROW = (abs(X) < 0.7) & (Y > -1.45) & (Y < -0.55)

grey = lambda v: v.astype(np.float32) @ np.float32([.3, .59, .11])
high = lambda v, a, b: cv2.GaussianBlur(v, (0, 0), a) - cv2.GaussianBlur(v, (0, 0), b)


def lashes(v):
    """How much darker than the skin around it the darkest line across the lid is, 0..1, and how reddish (red over blue)."""
    g = cv2.GaussianBlur(grey(v), (0, 0), 1.2); cols = np.flatnonzero(abs(X[0]) < 0.42)[::3]; dark, red = [], []
    rows = np.flatnonzero((Y[:, 0] > -0.35) & (Y[:, 0] < 0.5))
    for c in cols:
        line = g[rows, c]; k = rows[line.argmin()]; skin = np.median(g[max(0, k - 60):k + 60, c])
        dark.append(1 - line.min() / max(skin, 8)); p = v[k, c].astype(float) + 4; red.append(np.log(p[0] / p[2]))
    skin = v[SKIN].mean(0) + 4
    return float(np.median(dark)), float(np.median(red) - np.log(skin[0] / skin[2]))


def brow(v):
    g = cv2.GaussianBlur(grey(v), (0, 0), 1.2); return float(1 - np.percentile(g[BROW], 10) / max(np.percentile(g[BROW], 80), 8))


def crease(v):
    """The strongest thin dark line across the lid above the lashes: how much darker than what is above and below, 0..1."""
    g = cv2.GaussianBlur(grey(v), (0, 0), 1.5); best = []
    for c in np.flatnonzero(abs(X[0]) < 0.4)[::3]:
        lash = np.flatnonzero((Y[:, 0] > -0.35) & (Y[:, 0] < 0.5)); lash = lash[g[lash, c].argmin()]
        top = max(12, lash - int(0.75 * U / 2)); bottom = lash - int(0.14 * U / 2)
        if bottom - top < 20: continue
        s = g[:, c]; r = np.arange(top, bottom); d = 8
        best.append(np.max(np.minimum(s[r - d], s[r + d]) - s[r]) / max(np.median(s[r]), 8))
    return float(np.median(best)) if best else np.nan


def grain(v):
    """Noise on the lid next to noise on the skin below, in %: brightness, fine and coarse, and color."""
    g = grey(v); c = v[..., 0].astype(np.float32) - v[..., 2]; calm = LID & (Y < 0.02) & (Y > -0.42)  # above the lashes
    s = lambda f, m: 1.4826 * np.median(abs(f[m] - np.median(f[m]))) + 1e-2
    return [100 * s(f, calm) / s(f, SKIN) for f in (high(g, 0.6, 1.5), high(g, 1.5, 4), high(c, 1, 3))]


def main():
    a = argparse.ArgumentParser(); a.add_argument('dir', type=Path); a.add_argument('open'); a.add_argument('closed', nargs='+'); a.add_argument('--limit', type=int, default=0); a = a.parse_args()
    pre, post = a.open.split('{}'); names = sorted(str(f.relative_to(a.dir))[len(pre):len(str(f.relative_to(a.dir))) - len(post)] for f in a.dir.glob(a.open.replace('{}', '*' if '/' not in a.open else '**/*' if a.open.startswith('{}') else '*')))
    if a.limit: names = names[::max(1, len(names) // a.limit)][:a.limit]
    net = Landmarker(); rows = {k: [] for k in ['photo'] + a.closed}; read = lambda p: None if (v := cv2.imread(str(p))) is None else cv2.resize(v, (1024, 1024), interpolation=cv2.INTER_AREA if v.shape[0] > 1024 else cv2.INTER_CUBIC)[..., ::-1]
    for n in names:
        o = read(a.dir / a.open.replace('{}', n)); f = net(o); cs = [read(a.dir / c.replace('{}', n)) for c in a.closed]
        if f is None or any(c is None for c in cs): continue
        for side in (0, 1):
            m = patch_matrix(f[0], side, N, ZOOM); p = cv2.warpAffine(o, m, (N, N), flags=cv2.INTER_CUBIC); got = [match(p, c, m, 0.5)[0] for c in cs]
            if any(g is None for g in got) or f[1][side] > 0.45: continue
            for k, v in zip(rows, [p] + got): rows[k].append([*lashes(v), crease(v), *grain(v), brow(p)])
    R = {k: np.array(v) for k, v in rows.items()}; b = R['photo'][:, -1]; light = b < np.percentile(b, 25); dark = b > np.percentile(b, 75)
    print(f'{len(b)} eyes. Lash line, % darker than the skin: all | the quarter with the lightest brows | with the darkest | how closely it follows the brows')
    for k, v in R.items():
        q = v[:, 0] * 100; print(f'  {k:28s} {np.median(q):5.0f} | {np.median(q[light]):3.0f} | {np.median(q[dark]):3.0f} | r = {np.corrcoef(b, q)[0, 1]:.2f}   red over blue, lightest brows {np.median(v[light, 1]):+.2f}')
    print('Crease, % darker than the lid around it: median | eyes with a clear one (over 3%)')
    for k, v in R.items(): c = v[:, 2] * 100; print(f'  {k:28s} {np.nanmedian(c):5.1f} | {100 * np.nanmean(c > 3):3.0f}%')
    print('Noise on the lid, % of that on the skin below the eye: fine | coarse | color')
    for k, v in R.items(): print(f'  {k:28s} ' + ' | '.join(f'{np.median(v[:, j]):4.0f}' for j in (3, 4, 5)))
    return R


if __name__ == '__main__':
    main()
