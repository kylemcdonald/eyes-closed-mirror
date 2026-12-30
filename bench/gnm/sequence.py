"""Deterministic paired motion clips and z-tested correspondences to the frontal texture."""

import argparse
import json
import subprocess

import cv2
import numpy as np
from render import FOCAL, HEADS, SIZE, SUBJECTS, closed_pose
from scipy.interpolate import CubicSpline
from surface import Surface

FPS = 30
COUNT = FPS * 8
# One key per second, in degrees (pitch, yaw, roll).
KEYS = {
    "01": [
        [0, 0, 0],
        [-3, 25, 2],
        [4, 56, 3],
        [1, 27, 0],
        [-2, -16, -3],
        [3, -55, -3],
        [4, -35, 2],
        [-1, 11, -2],
        [0, 0, 0],
    ],
    "02": [
        [0, 0, 0],
        [22, -9, 0],
        [-15, 7, 8],
        [6, 19, 25],
        [19, 43, 8],
        [-12, -10, -12],
        [4, -44, -23],
        [14, -15, -2],
        [0, 0, 0],
    ],
    "03": [
        [0, 0, 0],
        [-5, -31, 1],
        [5, -48, 8],
        [11, 9, 4],
        [0, 53, -4],
        [-8, 18, 0],
        [10, -42, -6],
        [3, 23, -2],
        [0, 0, 0],
    ],
    "04": [
        [0, 0, 0],
        [2, 12, -20],
        [-6, 39, -23],
        [7, -32, 14],
        [-7, -50, 20],
        [13, 10, -2],
        [8, 44, 12],
        [-8, -27, -11],
        [0, 0, 0],
    ],
}


def trajectory(name):
    time = np.arange(COUNT) / FPS
    curve = CubicSpline(np.arange(9), KEYS[name], bc_type="clamped")
    return curve(time)


def pose(name, t, rotation):
    pitch, yaw, _roll = rotation
    ramp = min(1, t * 2, (8 - t) * 2)
    talk = name == "03"
    glance = name == "04"
    s = np.sin
    gaze = np.array([-0.22 * pitch, -0.17 * yaw + glance * 9 * s(5 * t) * ramp, 0])
    joints = np.array([0.16 * rotation, 0.84 * rotation, gaze, gaze])
    smile = ramp * (0.5 - 0.5 * np.cos(3 * t))
    speech = ramp * (0.5 + 0.5 * s(14 * t + s(5 * t))) if talk else 0
    expression = {
        10: -1.08 * speech,
        11: -0.6 * smile,
        12: 0.36 * ramp * s(2 * t),
        13: -0.48 * smile - 0.45 * speech,
        14: -0.28 * speech,
    }
    return joints, expression


def motion(name, h, eye, origin, closed):
    # Follow part of the rigid motion with the same virtual camera for both passes.
    nose = np.argmin(np.linalg.norm(h.neutral - [0, eye[1], 0.13], axis=1))
    path = HEADS[name].get("path", name)
    for i, rot in enumerate(trajectory(path)):
        t = i / FPS
        joints, expression = pose(path, t, rot)
        base = h.mesh(expression, joints)
        center = origin + (base[nose, :2] - h.neutral[nose, :2]) * [0.36, 0.66]
        focal = FOCAL * (1 + (0.12 if path == "04" else 0.035) * np.sin(np.pi * t / 8) ** 2)
        v = h.mesh({**expression, **closed_pose(name)}, joints) if closed else base
        yield rot, v, center, focal


def track(s):
    for rot, v, center, focal in motion(s.name, s.h, s.eye, s.center, s.closed):
        s.draw(v, center, focal)
        yield rot


def masks(name):
    s = Surface(name, False, 2 * SIZE)
    counts = [0]
    samples = []
    for _ in track(s):
        rec = s.labels()[1::2, 1::2]
        u, v, part = rec[:, :, :3].transpose(2, 0, 1)
        # Open sclera, iris and pupil. Measure the nose separately so painting
        # the entire face cannot improve the coverage score undetected.
        eye = (part >= 1) & (part <= 3)
        bridge = (part == 0) & (np.abs(u - 0.5) < 0.043) & (v > 0.41) & (v < 0.52)
        y, x = np.nonzero(eye | bridge)
        side = np.where(bridge[y, x], 0, np.where(u[y, x] < 0.5, 1, 2))
        samples.append(np.c_[x, y, side].astype("u2"))
        counts.append(counts[-1] + len(y))
    np.savez(s.dir / "masks.npz", offsets=counts, samples=np.vstack(samples))


def render(name, closed, run="before"):
    s = Surface(name, closed, 2 * SIZE, run)
    out = s.dir / ("target.mp4" if closed else f"gnm{name}.mp4")
    if out.exists():
        raise FileExistsError(
            f"{out} already exists. Preserve or move the old dataset before regenerating."
        )
    temp = out.with_suffix(".partial.mp4")
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{SIZE}x{SIZE}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264rgb",
            "-threads",
            "6",
            "-preset",
            "ultrafast",
            "-crf",
            "0",
            "-y",
            str(temp),
        ],
        stdin=subprocess.PIPE,
    )
    frames = []
    pixels = []
    texels = []
    counts = [0]
    try:
        for rot in track(s):
            rgb = cv2.resize(s.pixels()[:, :, :3], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            proc.stdin.write(rgb.tobytes())
            if closed:
                labels = s.labels()
                part = labels[:, :, 2]
                leak = int(np.sum((part >= 1) & (part <= 3)))
                # Sample a depth-tested subpixel of each output pixel. Only
                # visible eyelid skin contributes, even behind the nose.
                sub = labels[1::2, 1::2]
                y, x = np.nonzero(sub[:, :, 3] > 0.5)
                uv = sub[y, x, :2]
                counts.append(counts[-1] + len(x))
                pixels.append(np.stack([x, y], axis=1).astype("u2"))
                texels.append((uv * 65535).round().astype("u2"))
                frames.append(
                    {
                        "rotation": rot.tolist(),
                        "eyeballSamples": leak,
                        "center": (uv.mean(axis=0)).tolist(),
                        "pixels": len(x),
                    }
                )
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("encoder failed")
    finally:
        proc.kill()
        proc.wait()
    if closed:
        np.savez(
            s.dir / "visible.npz",
            offsets=counts,
            xy=np.vstack(pixels),
            uv=np.vstack(texels),
            align=s.align,
        )
        (s.dir / "truth.json").write_text(json.dumps(frames))
        print(name, "max visible eyeball samples", max(row["eyeballSamples"] for row in frames))
    temp.replace(out)
    print(out, COUNT, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pass_name", choices=["input", "target", "masks"])
    p.add_argument("names", nargs="*")
    p.add_argument("--run", default="before")
    a = p.parse_args()
    cv2.setNumThreads(2)
    for name in a.names or SUBJECTS:
        if a.pass_name == "masks":
            masks(name)
        else:
            render(name, a.pass_name == "target", a.run)
