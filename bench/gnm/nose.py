"""How well does the nose cover the far eye? Compares the mirror's opacity with the true edge of the nose.

    bench/gnm/python.sh bench/gnm/nose.py edges [ID ...]       # once per head: the edge from the 3D model
    bench/gnm/python.sh bench/gnm/nose.py score RUN [ID ...]   # after bench/replay.mjs --geometry --run RUN

The edge is where a row of pixels jumps from the side of the nose to a point further out on the face.
Spill is the opacity on the 6% of the eye distance before the edge (on the nose), gap the missing opacity on
the visible part of the open far eye, bridge the opacity on the middle of the nose. Spill only counts rows with an
open eye or closed lid right behind the nose, the others every frame turned by more than 8 degrees.
"""

import json
import sys

import cv2
import numpy as np
from head import ROOT
from render import CAMERA, FOCAL, HEADS, SIZE
from sequence import motion
from surface import Surface

BAND = 0.06


def edges(name):
    s = Surface(name, False, 2 * SIZE)
    eyes = s.h.joints[2:, :2]
    span = 1.42 * np.ptp(eyes[:, 0]) * FOCAL / (CAMERA - 0.09)  # outer corners, in frontal texture units
    out = []
    for rot, v, center, focal in motion(name, s.h, s.eye, s.center, False):
        s.draw(v, center, focal)
        rec = s.labels()
        u, vv, part = rec[..., 0], rec[..., 1], rec[..., 2]
        side = 1 if rot[1] > 0 else -1  # the far eye: the subject's left (right in the picture) at a positive yaw
        far = side * (u - 0.5)
        ok = rec[..., 3] >= 0
        rows = {}
        if abs(rot[1]) > 8:
            for y in range(1, 2 * SIZE, 2):
                near = np.nonzero((np.abs(far[y]) < 0.012) & (part[y] == 0) & (vv[y] > 0.40) & (vv[y] < 0.56))[0]
                if not len(near):
                    continue
                x = near.max() if side > 0 else near.min()
                line = far[y, x:] if side > 0 else far[y, x::-1]
                seen = (part[y, x:] if side > 0 else part[y, x::-1])
                eye = (seen >= 1) & (seen <= 3)
                lid = (rec[y, x:, 3] if side > 0 else rec[y, x::-1, 3]) > 0.5
                hit = np.nonzero(eye | lid)[0]
                if not len(hit):
                    continue
                step = np.diff(line[: hit[0] + 3])
                jump = np.nonzero(step > 0.012)[0]
                if not len(jump) or line[jump[0]] > 0.12:
                    continue
                # Only where the eye itself starts behind the nose.
                if hit[0] - jump[0] > 6:
                    continue
                rows[y // 2] = (x + side * (jump[0] + 1)) / 2
        out.append({"yaw": rot[1], "pitch": rot[0], "side": side, "rows": rows, "span": span * SIZE * focal / FOCAL})
    (s.dir / "edges.json").write_text(json.dumps(out))
    n = [len(f["rows"]) for f in out]
    print(name, "frames with an edge", sum(k > 0 for k in n), "rows", max(n), flush=True)


def score(name, run, quiet=False):
    d = ROOT / name
    cache = ROOT.parent / "replay" / f"gnm{name}.mp4"
    truth = json.loads((d / "edges.json").read_text())
    masks = np.load(d / "masks.npz")
    offset, regions = masks["offsets"], masks["samples"]
    rows = []
    for i, f in enumerate(truth):
        if abs(f["yaw"]) < 8:
            continue
        a = cv2.imread(str(cache / f"{run}-alpha/{i}.png"), cv2.IMREAD_GRAYSCALE) / 255.0
        w = max(2, int(round(BAND * f["span"])))
        spill = [a[int(y), int(x) - w if f["side"] > 0 else int(x) + 1 :][:w] for y, x in f["rows"].items()]
        x, y, region = regions[offset[i] : offset[i + 1]].T
        eye = region == (2 if f["side"] > 0 else 1)
        gap = 1 - a[y[eye], x[eye]].mean() if eye.sum() >= 20 else None
        bridge = a[y[region == 0], x[region == 0]].mean() if (region == 0).any() else 0
        rows.append((i, f["yaw"], float(np.mean(spill)) if spill else None, gap, float(bridge)))
    if not quiet and rows:
        text = f"{name}  {len(rows):3d} turned frames"
        for label, k in (("spill", 2), ("gap", 3), ("bridge", 4)):
            some = [r for r in rows if r[k] is not None]
            if some:
                worst = max(some, key=lambda r: r[k])
                text += f"  | {label} {100 * np.mean([r[k] for r in some]):5.1f}%, worst {100 * worst[k]:3.0f}% (frame {worst[0]}, {worst[1]:.0f} deg)"
        print(text, flush=True)
    return rows


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    if what == "edges":
        for name in rest or HEADS:
            edges(name)
    else:
        for name in rest[1:] or HEADS:
            score(name, rest[0])
