"""Render synchronized, locally reviewable comparison films."""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from head import ROOT, Head
from measure import summary
from PIL import Image, ImageDraw, ImageFont
from render import SIZE, SUBJECTS, project
from sequence import COUNT, FPS, motion

REVIEW = ROOT / "review"
WIDTH, HEIGHT = 1920, 912
CELL = 456
INSET = 24
STEP = 472
ZOOM = 228
ACCENT = "#a9f2ce"
WHITE = "#f3f4f7"
MUTED = "#acb5c4"
INK = "#10151c"


def font(size, bold=False):
    family = "Noto Sans:style=Bold" if bold else "Noto Sans:style=Regular"
    file = subprocess.check_output(["fc-match", "-f", "%{file}", family], text=True)
    return ImageFont.truetype(file, size)


def title(name):
    sheet = Image.new("RGB", (WIDTH, HEIGHT), INK)
    pen = ImageDraw.Draw(sheet)
    pen.text((24, 17), f"{name}    {SUBJECTS[name]['motion']}", font=font(32, True), fill=WHITE)
    pen.text(
        (1894, 39),
        "EYES CLOSED MIRROR     /     GNM   +   MAI",
        anchor="rm",
        font=font(21, True),
        fill=MUTED,
    )
    for k, label in enumerate(["Open eyes", "Original mirror", "Updated mirror", "3D reference"]):
        x = INSET + k * STEP
        tone = [MUTED, "#f7c79c", ACCENT, "#b1caff"][k]
        pen.rectangle((x, 78, x + CELL - 1, 80), tone)
        pen.text((x, 99), label, font=font(24, True), fill=tone, anchor="lm")
    pen.text((24, 862), "2.3×   EYE DETAIL", font=font(22, True), fill=MUTED, anchor="lm")
    return np.asarray(sheet)[:, :, ::-1].copy()


def camera(name):
    # One continuous crop path for all four columns. No tracking predictions
    # enter the comparison camera, even with one eye completely out of sight.
    h = Head(SUBJECTS[name]["identity"])
    center = np.array([0.0, h.joints[2, 1] - 0.014], dtype="f")
    eye = h.joints[2, :2] - [0, 0.001]
    markers = [np.argmin(np.linalg.norm(h.neutral - (p + [0, 0, 0.012]), axis=1)) for p in h.joints[2:]]
    for rot, v, c, f in motion(name, h, eye, center, False):
        yield rot, project(v[markers], c, f).mean(axis=0) * SIZE


def film(name, before, after):
    d = ROOT / name
    cache = ROOT.parent / "replay" / f"gnm{name}.mp4"
    src = [d / f"gnm{name}.mp4", cache / f"{before}.mp4", cache / f"{after}.mp4", d / "target.mp4"]
    caps = [cv2.VideoCapture(str(f)) for f in src]
    out = REVIEW / f"head-{name}.mp4"
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-pix_fmt",
            "bgr24",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-map_metadata",
            "-1",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "8",
            "-crf",
            "15",
            "-preset",
            "fast",
            "-g",
            str(FPS),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-y",
            str(out),
        ],
        stdin=subprocess.PIPE,
    )
    base = title(name)
    label, number = font(21, True), font(26, True)
    try:
        for i, (rot, center) in enumerate(camera(name)):
            frame = base.copy()
            # Pixel centres in OpenCV are at integer coordinates.
            scale = SIZE / (CELL * 2.3)
            x0, y0 = center - 0.5 * scale * np.array([CELL - 1, ZOOM - 1]) - 0.5
            matrix = np.array([[scale, 0, x0], [0, scale, y0]])
            for k, cap in enumerate(caps):
                ok, img = cap.read()
                if not ok or img.shape[:2] != (SIZE, SIZE):
                    raise ValueError(f"Bad frame {i} in {src[k]}")
                x = INSET + k * STEP
                frame[128 : 128 + CELL, x : x + CELL] = cv2.resize(
                    img, (CELL, CELL), interpolation=cv2.INTER_AREA
                )
                frame[594 : 594 + ZOOM, x : x + CELL] = cv2.warpAffine(
                    img, matrix, (CELL, ZOOM), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
                )
            pitch, yaw, roll = rot
            strip = Image.new("RGB", (1400, 65), INK)
            pen = ImageDraw.Draw(strip)
            for j, (axis, angle) in enumerate([("YAW", yaw), ("PITCH", pitch), ("ROLL", roll)]):
                pen.text((j * 270, 31), axis, font=label, fill=MUTED, anchor="lm")
                pen.text((j * 270 + 92, 31), f"{angle:+.1f}°", font=number, fill=WHITE, anchor="lm")
            pen.text(
                (1397, 31),
                f"FRAME   {i + 1:03d}   /   {COUNT}      ·      {FPS} FPS",
                anchor="rm",
                font=label,
                fill=MUTED,
            )
            frame[831:896, 496:1896] = np.asarray(strip)[:, :, ::-1]
            frame[-6:] = [53, 45, 39]
            frame[-6:, : round(WIDTH * (i + 1) / COUNT)] = [206, 242, 169]
            proc.stdin.write(frame.tobytes())
        if any(cap.read()[0] for cap in caps):
            raise ValueError("Long input")
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Comparison encode failed")
    finally:
        for cap in caps:
            cap.release()
        proc.kill()
        proc.wait()
    print(out, flush=True)


def stats(name, run):
    return json.loads((ROOT / name / f"{run}-error.json").read_text())


def gallery(before, after):
    entries = []
    total = [[], []]
    for name, spec in SUBJECTS.items():
        entry = {"name": name, "motion": spec["motion"]}
        for k, run in enumerate([before, after]):
            records = stats(name, run)
            total[k].extend(records)
            entry[["before", "after"][k]] = summary(records)
        failures = [r for r in records if r["size"] >= 20 and r["opacity"] < 0.5]
        if failures:
            entry["inspect"] = min(failures, key=lambda r: r["opacity"])["frame"]
        entries.append(entry)
    data = {
        "clips": entries,
        "before": summary(total[0]),
        "after": summary(total[1]),
        "fps": FPS,
        "frames": COUNT,
    }
    html = Path(__file__).with_name("review.html").read_text()
    (REVIEW / "index.html").write_text(html.replace("/*RESULTS*/", json.dumps(data, allow_nan=False)))
    (ROOT / "scores.json").write_text(json.dumps(data, indent=2))
    playlist = ROOT / "playlist.txt"
    playlist.write_text("".join(f"file 'review/head-{name}.mp4'\n" for name in SUBJECTS))
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "concat",
            "-i",
            str(playlist),
            "-an",
            "-c",
            "copy",
            "-map_metadata",
            "-1",
            "-movflags",
            "+faststart",
            "-y",
            str(REVIEW / "comparison.mp4"),
        ],
        check=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("names", nargs="*")
    p.add_argument("--gallery-only", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(2)
    REVIEW.mkdir(exist_ok=True)
    if not a.gallery_only:
        for name in a.names or SUBJECTS:
            film(name, a.before, a.after)
    if not a.names or a.gallery_only:
        gallery(a.before, a.after)
