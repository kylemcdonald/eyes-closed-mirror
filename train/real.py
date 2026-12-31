"""What a network does to real camera pictures: do dark lashes stay dark, does the lid keep its color? Made-up faces can't tell: their lashes
are always sharp, and in many a camera picture they are a grey smear.

python train/real.py DIR RUN [RUN ...] [--rows] [--check]      every in.jpg in DIR; RUN is a folder in data/eyelid-net/runs

Prints totals only (--rows: numbers for each eye) and writes no picture. --check: for people with dark lashes. Fails if the last RUN makes them
lighter or more colored than the first one does, eye by eye.
"""
import argparse
from pathlib import Path
import cv2, numpy as np, torch
from eyes import Landmarker, patch_matrix, warp
from model import EyelidNet
from prepare import lash_darkness
from train import ROOT

N = 192
y, x = np.mgrid[0:N, 0:N]; X, Y = (x + .5) / N * 2 - 1, (y + .5) / N * 2 - 1
CALM = (X / 0.42) ** 2 + ((Y + 0.17) / 0.17) ** 2 < 1                    # the lid, above the lashes
AROUND = ((X / 0.95) ** 2 + (Y / 0.95) ** 2 < 1) & (Y > 0.45) | (Y > -0.6) & (Y < 0.5) & (X < -0.85)  # skin that is never painted: below and beside


def lab(v): return cv2.cvtColor(v.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def tint(v):
    """Lid minus the skin around it: lightness, green to red, blue to yellow. Medians, so that a light spot doesn't count much."""
    p = lab(v); return np.median(p[CALM], 0) - np.median(p[AROUND], 0)


def fringe(v):
    """The lashes below the closed edge, where they lie on the skin: how dark they are (%, 0 = like the skin), how strong the strands are that
    are lighter than that skin (%), and how much redder they are (log of red over blue)."""
    v = v.astype(np.float32); g = v @ np.float32([.3, .59, .11]); smooth = cv2.GaussianBlur(g, (0, 0), 1); out = []
    rows = np.flatnonzero((Y[:, 0] > -0.15) & (Y[:, 0] < 0.5))
    for c in np.flatnonzero((X[0] > -0.5) & (X[0] < 0.25)):  # the outer part, where they are long
        k = rows[smooth[rows, c].argmin()]; band = slice(k + 3, k + 17); skin = v[k + 24:k + 34, c]
        if k + 34 > N: continue
        s = max(np.median(skin @ np.float32([.3, .59, .11])), 8); b = v[band, c].mean(0) + 3; q = np.median(skin, 0) + 3
        out.append((100 * (1 - g[band, c].mean() / s), 100 * np.clip(g[band, c] / s - 1, 0, None).mean(), np.log(b[0] / b[2]) - np.log(q[0] / q[2])))
    return np.median(out, 0) * [1, 0, 1] + np.mean(out, 0) * [0, 1, 0] if out else np.full(3, np.nan)


def strands(v, top=15):
    """How much yellower the most colored part of the lashes is than the skin below them (Lab b). Real dark lashes: -3 to 0, in the generated
    pairs -5, ginger ones above +3. The means in fringe() hide single ginger strands."""
    p = lab(v); g = cv2.GaussianBlur(v.astype(np.float32) @ np.float32([.3, .59, .11]), (0, 0), 1); rows = np.flatnonzero((Y[:, 0] > -0.15) & (Y[:, 0] < 0.5)); hair, skin = [], []
    for c in np.flatnonzero((X[0] > -0.5) & (X[0] < 0.45)):
        k = rows[g[rows, c].argmin()]
        if k + 34 <= N: hair.append(p[k + 3:k + 15, c, 2]); skin.append(p[k + 24:k + 34, c, 2])
    return np.percentile(np.concatenate(hair), 100 - top) - np.median(np.concatenate(skin)) if hair else np.nan


def load(run):
    c = torch.load(ROOT / 'runs' / run / 'last.pt', map_location='cpu', weights_only=True); net = EyelidNet(**c['config']).eval(); net.load_state_dict(c['ema']); return net


def close(net, img, lm):
    """As public/eyelids.js does it, without its second tries: both eyes painted into a copy of the picture, and the two patches."""
    out = img.copy(); eyes = []
    for side in (0, 1):
        m = patch_matrix(lm, side, N); p = warp(img, m, N, cv2.INTER_CUBIC)
        with torch.no_grad(): q = net(torch.from_numpy(p.copy()).permute(2, 0, 1)[None].float() / 255)[0].clamp(0, 1).permute(1, 2, 0).numpy() * 255
        h, w = img.shape[:2]; d = cv2.warpAffine(q - p.astype(np.float32), m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)
        out = np.clip(out + d, 0, 255); eyes.append(q)
    return out.round().astype(np.uint8), eyes


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('dir', type=Path); ap.add_argument('runs', nargs='+'); ap.add_argument('--rows', action='store_true'); ap.add_argument('--check', action='store_true'); a = ap.parse_args()
    torch.set_num_threads(8); find = Landmarker(); nets = {r: load(r) for r in a.runs}; rows = []; names = []; drawn = []
    def read(f):
        img = cv2.imread(str(f)); k = 1024 / max(img.shape[:2]); img = img if k >= 1 else cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(img[..., ::-1])
    look = lambda v: (*fringe(v), *tint(v), strands(v))
    for f in sorted(a.dir.glob('**/in.jpg')):
        img = read(f); r = find(img)
        if r is None or max(r[1]) > 0.45: continue
        eyes = [close(net, img, r[0])[1] for net in nets.values()]; other = f.with_name('out.jpg'); o = None
        if other.exists():  # what an image API made of the same photo
            o = read(other); q = find(o); o = None if q is None or min(q[1]) < 0.45 else [warp(o, patch_matrix(q[0], e, N), N, cv2.INTER_CUBIC) for e in (0, 1)]
        for e in (0, 1): rows.append([look(v[e]) for v in eyes]); drawn.append(look(o[e]) if o else [np.nan] * 7); names.append(f'{f.parent.relative_to(a.dir)} {"RL"[e]}')
    v = np.array(rows); d = np.array(drawn); q = lambda z, n=0: '/'.join(f'{p:.{n}f}' for p in np.nanpercentile(z, (10, 50, 90)))
    show = lambda n, w: print(f'{n:12s} lashes: dark {q(w[:, 0])}, light strands {np.nanmean(w[:, 1]):.1f} (over 1 in {(w[:, 1] > 1).sum()}), red {q(w[:, 2], 2)}, strands {q(w[:, 6], 1)} | lid minus skin: light {q(w[:, 3])}, red {q(w[:, 4])}, yellow {q(w[:, 5])}')
    print(f'{len(v)} eyes: 10%/median/90%')
    if np.isfinite(d).any(): show('image API', d)
    for i, n in enumerate(nets):
        show(n, v[:, i])
        if i: c = v[:, i, 0] - v[:, 0, 0]; print(f'{"":12s} against {a.runs[0]}: lashes lighter by >8 in {(c < -8).sum()}, darker by >8 in {(c > 8).sum()}; median {np.nanmedian(c):+.1f}')
    if a.rows:
        for k, r in zip(names, v): print(f'{k:26s} ' + ' | '.join(f'{n} {z[0]:3.0f}/{z[1]:.1f}/{z[2]:+.2f} L{z[3]:+4.0f} a{z[4]:+4.0f} b{z[5]:+4.0f}' for n, z in zip(nets, r)))

    if a.check:
        c = np.nan_to_num(v[:, -1] - v[:, 0]); dark, color = np.median(c[:, 0]), np.median(c[:, 6]); lighter, ginger = (c[:, 0] < -8).mean(), (c[:, 6] > 1.5).mean()
        faults = [t for t, bad in ((f'lashes lighter by {-dark:.1f}', dark < -1), (f'by more than 8 in {lighter:.0%} of the eyes', lighter > 0.05),
                                   (f'more colored by {color:.1f}', color > 0.3), (f'by more than 1.5 in {ginger:.0%} of the eyes', ginger > 0.1)) if bad]
        print('FAILED: ' + '; '.join(faults) if faults else 'passed: dark lashes stay dark'); raise SystemExit(bool(faults))


if __name__ == '__main__':
    main()
