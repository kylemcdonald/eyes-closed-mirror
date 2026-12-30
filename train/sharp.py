"""Where the sharpness goes: fine detail on the lid and lashes at each step, in percent of Qwen's own closed eye.

python sharp.py RUN... [--sheet FILE]     on people held out from training, at the resolution of the generated photos
"""
import argparse, sys
from pathlib import Path
import cv2, numpy as np, torch, torch.nn.functional as F
from model import EyelidNet

ROOT = Path(__file__).resolve().parent.parent / 'data/eyelid-net'
P = 256  # a patch in the saved crops (384 px at zoom 1.5)
V = 170  # and at about the size it has in the page's photo, where the detail is measured


def load(run, which='model.pt'):
    c = torch.load(ROOT / 'runs' / run / which, map_location='cuda', weights_only=True)
    net = EyelidNet(**c['config']).cuda().eval(); net.load_state_dict(c['ema']); return net


def down(v, n): return F.interpolate(v, size=(n, n), mode='bilinear', antialias=True, align_corners=False)
def up(v): return F.interpolate(v, size=(P, P), mode='bicubic', align_corners=False).clamp(0, 1)


def bands(v):
    """Mean contrast (0-255) of the finest and the next finest detail, over the lid and along the lashes."""
    v = down(v, V); g = (v * torch.tensor([.3, .59, .11], device=v.device)[None, :, None, None]).sum(1, keepdim=True).cpu().numpy()[:, 0] * 255
    y, x = (np.mgrid[0:V, 0:V] + .5) / V * 2 - 1
    lid = ((x / .6) ** 2 + ((y + .06) / .32) ** 2) < 1; out = []
    for im in g:
        b = [im] + [cv2.GaussianBlur(im, (0, 0), s) for s in (1, 2, 4)]
        out.append([np.abs(b[k] - b[k + 1])[lid].mean() for k in range(3)])
    return np.array(out)


def main():
    a = argparse.ArgumentParser(); a.add_argument('runs', nargs='*'); a.add_argument('--half', action='store_true', help='the eyes on their way down'); a.add_argument('--sheet'); a.add_argument('--last', action='store_true'); a = a.parse_args()
    d = np.load(ROOT / 'patches384.npz'); held = (d['who'] // 2) % 12 == 0; m = (384 - P) // 2
    if a.half: of = d['half_of']; use = held[of] & ~d['half_shut']
    t = lambda k: torch.from_numpy((d[k][held] if not a.half else d['half'][use] if k == 'open' else d[k][of[use]])[:, m:m + P, m:m + P]).permute(0, 3, 1, 2).cuda().float() / 255
    x, y = t('open'), t('closed'); base = bands(y); see = [('open', x), ('Qwen', y)]
    show = lambda name, v: print(f'{name:34s} finest {100 * np.median(bands(v)[:, 0] / base[:, 0]):4.0f}%   fine {100 * np.median(bands(v)[:, 1] / base[:, 1]):4.0f}%   medium {100 * np.median(bands(v)[:, 2] / base[:, 2]):4.0f}%', flush=True)
    print(len(x), 'eyes'); show('Qwen', y)
    for n in (128, 160, 192): show(f'Qwen through {n} px and back', up(down(y, n)))
    with torch.no_grad():
        for r in a.runs:
            net = load(r, 'last.pt' if a.last else 'model.pt'); n = net.config['size']; g = torch.cat([net(v) for v in down(x, n).split(32)]).clamp(0, 1)
            show(f'{r} ({n} px)', up(g)); see.append((r, up(g)))
    if a.sheet:
        k = np.linspace(0, len(x) - 1, 12).astype(int); rows = [np.concatenate([v[i].permute(1, 2, 0).cpu().numpy() for i in k], 1) for _, v in see]
        img = (np.concatenate(rows, 0) * 255).round().astype(np.uint8)[..., ::-1]; img = cv2.resize(img, None, fx=.85, fy=.85, interpolation=cv2.INTER_CUBIC)
        for i, (name, _) in enumerate(see): cv2.putText(img, name, (6, int(i * P * .85) + 16), 0, .5, (0, 255, 255), 1)
        cv2.imwrite(a.sheet, img)


if __name__ == '__main__': main()
