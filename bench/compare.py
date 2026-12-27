# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "opencv-python-headless"]
# ///
"""Compare replays of one clip using the same visible eyes and same local motion.

The optical-flow residual is a proxy, not ground truth. A moving hand can dominate
the neighbourhood of a visible eye. Use the reported times to check the video.
"""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def local_motion(prev, curr, x, y, width):
    """Fit a similarity to surrounding texture, excluding the lid and iris."""
    radius = int(0.86 * width)
    x0, y0 = max(int(x) - radius, 0), max(int(y) - radius, 0)
    patch = prev[y0:int(y) + radius, x0:int(x) + radius]
    if not patch.size:
        return None
    points = cv.goodFeaturesToTrack(patch, 70, 0.012, max(3, 0.08 * width), blockSize=5)
    if points is None:
        return None
    pts = points[:, 0] + np.array([x0, y0], np.float32)
    pts = pts[(pts[:, 0] - x)**2 + 2.8 * (pts[:, 1] - y)**2 > (0.36 * width)**2]
    if len(pts) < 6:
        return None
    options = dict(winSize=(13, 13), maxLevel=3,
                   criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 12, 0.02))
    nxt, ok, error = cv.calcOpticalFlowPyrLK(prev, curr, pts, None, **options)
    back, returned, _ = cv.calcOpticalFlowPyrLK(curr, prev, nxt, None, **options)
    good = (ok[:, 0] > 0) & (returned[:, 0] > 0) & (error[:, 0] < 18)
    good &= np.linalg.norm(back - pts, axis=1) < 0.8
    if good.sum() < 6:
        return None
    mat, inliers = cv.estimateAffinePartial2D(pts[good], nxt[good], ransacReprojThreshold=max(1, 0.02 * width))
    return mat if mat is not None and inliers.mean() >= 0.5 else None


def compare(root, names):
    rows = [json.loads((root / f"{name}.json").read_text()) for name in names]
    t = np.array([r["t"] for r in rows[0]]) / 1000
    if any([r["t"] for r in run] != [r["t"] for r in rows[0]] for run in rows[1:]):
        raise ValueError("Run timestamps do not match")
    h, w = cv.imread(str(root / "frame.png"), cv.IMREAD_GRAYSCALE).shape
    frames = np.memmap(root / "frames.rgba", dtype=np.uint8, mode="r").reshape(len(t), h, w, 4)
    eyes = np.full((len(names), len(t), 2, 4), np.nan)
    for j, run in enumerate(rows):
        for k, row in enumerate(run):
            if row["active"]:
                for side, e in enumerate(row["eyes"]):
                    eyes[j, k, side] = e["x"], e["y"], e["size"], e["opacity"]
    errors = np.full(eyes.shape[:3], np.nan)
    prev = cv.cvtColor(frames[0], cv.COLOR_RGBA2GRAY)
    for k in range(1, len(t)):
        curr = cv.cvtColor(frames[k], cv.COLOR_RGBA2GRAY)
        for side in (0, 1):
            if not (eyes[:, k-1:k+1, side, 3] >= 0.7).all():
                continue
            old = eyes[:, k-1, side, :3]
            motion = local_motion(prev, curr, *np.median(old, axis=0))
            if motion is None:
                continue
            predicted = old[:, :2] @ motion[:, :2].T + motion[:, 2]
            errors[:, k, side] = np.linalg.norm(eyes[:, k, side, :2] - predicted, axis=1)
        prev = curr

    print(f"{root.name}   {len(t)} frames   {np.isfinite(errors[0]).sum()} shared visible eye transitions")
    for name, run, eye, error in zip(names, rows, eyes, errors):
        size = np.abs(np.diff(eye[:, :, 2], axis=0))
        accel = np.linalg.norm(np.diff(eye[:, :, :2], n=2, axis=0), axis=2)
        print(f"{name}   detector misses {sum(not r['detected'] for r in run)}   "
              f"inactive {sum(not r['active'] for r in run)}   "
              f"redraw drops {sum(r['refreshDrop'] for r in run)}")
        if not np.isfinite(size).any():
            continue
        print(f"  Largest width step {np.nanmax(size):.2f} px   "
              f"largest second difference of centre {np.nanmax(accel):.2f} px/frame²")
        if np.isfinite(error).any():
            median, p95, p99 = np.nanpercentile(error, [50, 95, 99])
            print(f"  Local motion residual in px   median {median:.2f}   p95 {p95:.2f}   "
                  f"p99 {p99:.2f}   over 3 px {np.sum(error > 3)}")
            peak = np.max(np.nan_to_num(error), axis=1)
            worst = np.argsort(-peak)[:5]
            print("  Check", ", ".join(f"{t[k]:.2f}s ({peak[k]:.1f}px)" for k in worst if peak[k]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="data/replay/<clip filename>")
    parser.add_argument("runs", nargs="+", help="two or more --run names")
    args = parser.parse_args()
    if len(args.runs) < 2:
        parser.error("provide at least two run names")
    cv.setNumThreads(1)
    compare(args.directory, args.runs)
