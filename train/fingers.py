"""What does a network do when a hand is in front of the eye? Held-out people, photographed hands it never trained on.

python fingers.py RUN [RUN ...] [--sheet OUT.png]
A run is good when the hand stays as it was and the part of the eye that still shows is closed as well as without a hand.
"""
import argparse
from pathlib import Path
import cv2, numpy as np, torch
from model import EyelidNet, window
from train import ROOT, Covers, crop

N, SPAN = 512, 0.24


def test_hands(path):
    """The cutouts in bench/hands at the scale of hands.py: 512 px for 24 cm."""
    out = []
    for f in sorted((Path(__file__).resolve().parent.parent / 'bench/hands').glob('*.png')):
        v = cv2.imread(str(f), -1).astype(np.float32)[..., [2, 1, 0, 3]]
        k = N / SPAN * (0.19 / 416 if 'cover' in f.stem else 0.185 / 340)  # px of a hand's length in each kind of cutout
        v[..., :3] *= v[..., 3:] / 255; v = cv2.resize(v, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        ys, xs = np.nonzero(v[..., 3] > 128); y, x = ys.min(), (xs.min() + xs.max()) // 2
        m = np.float32([[1, 0, N / 2 - x], [0, 1, 40 - y]])
        v = cv2.warpAffine(v, m, (N, N)); v[..., :3] = np.where(v[..., 3:] > 1, v[..., :3] * 255 / np.maximum(v[..., 3:], 1), 0)
        out.append(v.round().clip(0, 255).astype(np.uint8))
    np.savez(path, rgba=np.array(out), kind=np.zeros(len(out), int))


def main():
    p = argparse.ArgumentParser(); p.add_argument('runs', nargs='+'); p.add_argument('--sheet'); a = p.parse_args()
    if not (ROOT / 'covers-test.npz').exists(): test_hands(ROOT / 'covers-test.npz')
    d = np.load(ROOT / 'patches.npz'); held = d['who'] // 2 % 12 == 0
    A, B = (torch.from_numpy(d[k][held]).permute(0, 3, 1, 2).float() / 255 for k in ('open', 'closed'))
    covers = Covers('cpu', 'covers-test.npz'); rows = []
    for run in a.runs:
        c = torch.load(ROOT / 'runs' / run / 'model.pt', map_location='cpu', weights_only=True)
        net = EyelidNet(**c['config']).eval(); net.load_state_dict(c['ema']); n = c['config']['size']
        x0, y0 = crop(A, B, n, False); torch.manual_seed(5)
        parts = [covers.lay(x0, y0, 1) for _ in range(3)]; x, y, m = (torch.cat(v) for v in zip(*parts))
        with torch.no_grad(): g, g0 = (torch.cat([net(v) for v in t.split(32)]).clamp(0, 1) for t in (x, x0))
        yy, xx = np.mgrid[0:n, 0:n] / n * 2 - 1; lid = torch.from_numpy(((xx / 0.6) ** 2 + ((yy + 0.05) / 0.35) ** 2) < 1)[None, None]
        hand = (m > 0.95) & (window(n) > 0.5); bare = (m < 0.02) & lid; err = lambda u, v: (u - v).abs().mean(1, keepdim=True)
        kept = err(g, x)
        partly = ((m > 0.95) & lid).float().mean((1, 2, 3)) / lid.float().mean(); use = (partly > 0.15) & (partly < 0.85)
        w = bare & use[:, None, None, None]
        print(f'{run:14s} hand changed by {kept[hand].mean() * 255:4.1f} of 255 ({(kept[hand] > 0.06).float().mean():4.0%} of it visibly)   '
              f'lid next to a hand off by {err(g, y)[w].mean() * 255:4.1f}, open eye there was {err(x, y)[w].mean() * 255:4.1f}   '
              f'without a hand {err(g0, y0)[lid.expand(len(g0), 1, n, n)].mean() * 255:4.1f}')
        pick = torch.nonzero(use).flatten()[:14]; row = lambda v: torch.cat(list(v[pick]), 2)
        rows += [row(x)] * (not rows) + [row(g)]; last = row(y)
    if a.sheet:
        s = torch.cat(rows + [last], 1).permute(1, 2, 0).numpy()
        cv2.imwrite(a.sheet, (s * 255).round().astype(np.uint8)[..., ::-1])


if __name__ == '__main__':
    main()
