"""Measure what the eye catches: eyelid color, lost skin texture, and whether anything of the open eye shows through.

python evaluate.py RUN [RUN ...]   (runs on held-out people only)
"""
import sys
from pathlib import Path
import cv2, numpy as np, torch
from model import EyelidNet
from train import ROOT, crop

d = np.load(ROOT / 'patches.npz'); held = d['who'] // 2 % 12 == 0
A, B = (torch.from_numpy(d[k][held]).permute(0, 3, 1, 2).float() / 255 for k in ('open', 'closed'))
lab = lambda v: np.stack([cv2.cvtColor(i.permute(1, 2, 0).numpy().astype(np.float32), cv2.COLOR_RGB2LAB) for i in v.clamp(0, 1)])
print(f'{len(A)} held-out eyes. Differences are network minus target; a* is green-red, b* is blue-yellow, 2-3 is just visible')
for run in sys.argv[1:]:
    c = torch.load(ROOT / 'runs' / run / 'model.pt', map_location='cpu', weights_only=True)
    net = EyelidNet(**c['config']).eval(); net.load_state_dict(c['ema']); n = c['config']['size']
    a, b = crop(A, B, n, False)
    with torch.no_grad(): y = torch.cat([net(v) for v in a.split(32)]).clamp(0, 1)
    yy, xx = np.mgrid[0:n, 0:n] / n * 2 - 1
    lid = ((xx / 0.45) ** 2 + ((yy + 0.12) / 0.22) ** 2) < 1
    P, T, O = lab(y), lab(b), lab(a)
    dc = (P - T)[:, lid].mean(1); light = np.median(O[..., 0].reshape(len(O), -1), 1)
    tex = lambda v: np.array([(i[..., 0] - cv2.GaussianBlur(i[..., 0], (0, 0), n / 64))[lid].std() for i in v])
    pale = light > np.percentile(light, 60)
    show = lambda m: 'L %+.1f  a* %+.1f  b* %+.1f  (spread a* %.1f b* %.1f)' % (*dc[m].mean(0), dc[m, 1].std(), dc[m, 2].std())
    print(f'\n{run}: {n}px\n  all eyes   {show(slice(None))}\n  pale skin  {show(pale)}\n  dark skin  {show(~pale)}\n  lid texture kept: {np.mean(tex(P)) / np.mean(tex(T)):.0%} of the target')
    # clouds of wrong color: how much the blurred color error varies across one lid
    soft = np.stack([cv2.GaussianBlur(e[..., 1:], (0, 0), n / 24) for e in P - T])[:, lid]
    print(f'  color clouds on the lid: {np.hypot(*soft.std(1).T).mean():.2f} (0 = none)')
    s = O[:, lid].mean(1); ring = ~((xx / 0.95) ** 2 + (yy / 0.95) ** 2 < 1)
    print('  target lid vs. surrounding skin on pale faces: a* %+.1f b* %+.1f' % tuple((T[:, lid].mean(1) - T[:, ring].mean(1))[pale][:, 1:].mean(0)))
