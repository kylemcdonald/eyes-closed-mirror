"""Compare final pixels, compositing opacity and projected texture coordinates."""

import argparse
import json

import cv2
import numpy as np
from head import ROOT
from render import SUBJECTS
from scipy.spatial import Delaunay


def projection(mapping):
    # Use exactly the triangles in the WebGL warp, including its interpolation
    # across the eyelids. Fail if the triangulators disagree.
    src = np.array(mapping["src"]).reshape(-1, 2)
    tri = Delaunay(src)

    def faces(indices):
        return {tuple(sorted(i)) for i in indices}

    if faces(tri.simplices) != faces(np.array(mapping["triangles"]).reshape(-1, 3)):
        raise ValueError("Reference triangle mismatch")
    return tri


def residual(tri, q, screen, positions):
    face = tri.find_simplex(q)
    if np.any(face < 0):
        raise ValueError("Reference eyelid outside the mirror mesh")
    xf = tri.transform[face]
    b = np.einsum("ijk,ik->ij", xf[:, :2], q - xf[:, 2])
    weights = np.c_[b, 1 - b.sum(axis=1)]
    return np.einsum("ij,ijk->ik", weights, positions[tri.simplices[face]]) - screen


def evaluate(name, run, stress=False):
    d = ROOT / name
    stem = f"gnm-stress-{name}.mp4" if stress else f"gnm{name}.mp4"
    cache = ROOT.parent / "replay" / stem
    scene = ROOT / "stress" / name if stress else d
    hands = np.load(scene / "hand.npy") if stress else None
    rows = json.loads((cache / f"{run}.json").read_text())
    tri = projection(json.loads((cache / f"{run}.mapping.json").read_text()))
    motion = json.loads((d / "truth.json").read_text())
    if any(frame["eyeballSamples"] for frame in motion):
        raise ValueError(f"Eye geometry still visible in closed reference {name}")
    target, video = [cv2.VideoCapture(str(p)) for p in (scene / "target.mp4", cache / f"{run}.mp4")]
    masks = np.load(d / "masks.npz")
    refs = np.load(d / "visible.npz")
    ix, xy, uv = refs["offsets"], refs["xy"], refs["uv"].astype(float) / 65535
    q = uv @ refs["align"][:2, :2].T + refs["align"][:2, 2]
    offset, regions = masks["offsets"], masks["samples"]
    if len(rows) != len(motion) or len(ix) != len(rows) + 1 or len(offset) != len(ix):
        raise ValueError("Mismatched frame count")
    if stress and len(hands) != len(rows):
        raise ValueError("Mismatched hand mask count")
    errors = []
    for i, row in enumerate(rows):
        gt = target.read()[1]
        out = video.read()[1]
        if gt is None or out is None:
            raise ValueError("Short movie")
        if row["xy"]:
            alpha = cv2.imread(str(cache / f"{run}-alpha/{i}.png"), cv2.IMREAD_GRAYSCALE)
            if alpha is None:
                raise ValueError("Replay requires --geometry")
        else:
            alpha = np.zeros(gt.shape[:2], np.uint8)
        x, y, region = regions[offset[i] : offset[i + 1]].T
        opacity = alpha[y, x] / 255.0
        # These are the same cameras and poses as the clean sequences.
        # Intersect the original visibility buffers with the new depth pass.
        hand = np.unpackbits(hands[i], axis=1).astype(bool) if stress else None
        occluded = hand[y, x] if stress else np.zeros_like(x, bool)
        bridge = (region == 0) & ~occluded
        nose = float(np.mean(opacity[bridge])) if bridge.any() else None
        area = slice(ix[i], ix[i + 1])
        pts = xy[area]
        x, y = pts.T
        over = hand[y, x] if stress else np.zeros_like(x, bool)
        hand_alpha = alpha[y, x] / 255.0
        delta = np.abs(gt[y, x].astype(float) - out[y, x]).mean(axis=1)
        err = None
        if row["xy"] and row["active"]:
            err = residual(tri, q[area], pts + 0.75, np.array(row["xy"]).reshape(-1, 2))
        for side in range(2):
            eye = (region == side + 1) & ~occluded
            skin = (uv[area, 0] > 0.5) == side
            if not skin.any():
                continue
            exposed = skin & ~over
            covered = skin & over
            measurable = not stress or exposed.sum() >= 20
            shift = err[exposed] if err is not None and measurable else None
            pitch, yaw, roll = motion[i]["rotation"]
            errors.append(
                {
                    "clip": name,
                    "frame": i,
                    "side": side,
                    "pitch": pitch,
                    "yaw": yaw,
                    "roll": roll,
                    "far": (yaw > 0) == bool(side),
                    "nose": nose,
                    "covered": int(covered.sum()),
                    "spill": float(hand_alpha[covered].sum()),
                    "exposed": int(exposed.sum()),
                    "detected": row["detected"],
                    "size": int(eye.sum()),
                    "samples": int(skin.sum()),
                    "opacity": float(np.mean(opacity[eye])) if eye.any() else None,
                    "mae": float(delta[exposed].mean()) if measurable else None,
                    "active": row["active"],
                    "distance": float(np.linalg.norm(shift, axis=1).mean())
                    if shift is not None
                    else None,
                    "bias": shift.mean(axis=0).tolist() if shift is not None else None,
                }
            )
    target.release()
    video.release()
    (scene / f"{run}-error.json").write_text(json.dumps(errors, allow_nan=False))
    return errors


def summary(rows):
    eyes = [r for r in rows if r["size"] >= 20]
    dist = [r for r in rows if r["distance"] is not None]
    # Subtract the known motion before measuring changes in error. Each
    # clip restarts at frame zero. Skip gaps and changes of visible side.
    last = {}
    steps = []
    for r in dist:
        prev = last.get(r["side"])
        if prev and r.get("clip") == prev.get("clip") and r["frame"] == prev["frame"] + 1:
            steps.append(np.linalg.norm(np.subtract(r["bias"], prev["bias"])))
        last[r["side"]] = r

    def mean(data, key):
        values = [r[key] for r in data if r[key] is not None]
        return float(np.mean(values)) if values else None

    count = sum(r.get("covered", 0) for r in rows)
    frames = {(r.get("clip"), r["frame"]): r for r in rows}.values()
    return {
        "hand": sum(r.get("spill", 0) for r in rows) / count if count else None,
        "missed": sum(not r.get("detected", True) for r in frames),
        "mae": mean(rows, "mae"),
        "distance": mean(dist, "distance"),
        "step95": float(np.percentile(steps, 95)) if steps else None,
        "nose": mean(rows, "nose"),
        "coverage": mean(eyes, "opacity"),
        "low": sum(r["opacity"] < 0.5 for r in eyes),
        "tests": len(eyes),
        "inactive": sum(not r["active"] for r in frames),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stress", action="store_true")
    p.add_argument("run")
    p.add_argument("names", nargs="*")
    a = p.parse_args()
    all_rows = []
    for name in a.names or SUBJECTS:
        rows = evaluate(name, a.run, a.stress)
        all_rows.extend(rows)
        for label, sample in [
            (name, rows),
            ("side", [r for r in rows if r["far"] and abs(r["yaw"]) > 35]),
        ]:
            print(
                label,
                {k: round(v, 4) if v is not None else None for k, v in summary(sample).items()},
                flush=True,
            )
    print("all", summary(all_rows))
