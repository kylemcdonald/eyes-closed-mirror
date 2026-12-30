"""Could the network replace the tracker, the mesh warp and the hand mask? Run it alone on every frame of a recording.

python video.py RUN CLIP [--mirror RUN_OF_REPLAY] [--truth target.mp4] [--smooth 0.5] [--out OUT.mp4] [--sheet OUT.jpg]
CLIP is a folder in data/replay (bench/replay.mjs). Output: camera | today's mirror | network on every frame. Prints how much
the eyes flicker: how much the picture around them changes from frame to frame, beyond what the camera picture itself does.
"""
import argparse, subprocess
import cv2, numpy as np, torch
from eyes import Landmarker, patch_matrix, warp, R_OUT, L_OUT
from model import EyelidNet
from train import ROOT

SMALL = np.ones((9, 9), np.uint8)


def border(n):
    a = (np.arange(n) + 0.5) / n * 2 - 1; y, x = np.meshgrid(a, a, indexing='ij')
    t = ((1 - np.hypot(x / 0.97, (y + 0.04) / 0.86)) / 0.14).clip(0, 1); return (t * t * (3 - 2 * t)).astype(np.float32)


class Closer:
    """The network on the eyes of one frame, laid over it as in public/eyelids.js. smooth: how much of the change is kept from
    the frame before, where the input barely changed (0 = every frame on its own)."""
    def __init__(self, run, smooth=0):
        c = torch.load(ROOT / 'runs' / run / 'model.pt', map_location='cpu', weights_only=True)
        self.net = EyelidNet(**c['config']).eval(); self.net.load_state_dict(c['ema']); self.n = self.net.config['size']; self.edge = border(self.n)
        self.smooth, self.last = smooth, None

    def __call__(self, img, lm):
        ms = [patch_matrix(lm, s, self.n) for s in (0, 1)]; x = np.stack([warp(img, m, self.n) for m in ms]).astype(np.float32) / 255
        with torch.no_grad(): y = self.net(torch.from_numpy(x).permute(0, 3, 1, 2)).permute(0, 2, 3, 1).numpy()
        d = y - x
        if self.smooth and self.last is not None:
            px, pd = self.last; soft = lambda v: cv2.GaussianBlur(np.abs(v).max(-1), (0, 0), 3)
            keep = np.stack([np.clip(1.5 - soft(a - b) / 0.03, 0, 1) for a, b in zip(x, px)])[..., None] * self.smooth
            d = d * (1 - keep) + pd * keep
        self.last = (x, d); y = (x + d).clip(0, 1); out = img.astype(np.float32); h, w = img.shape[:2]
        for m, a, b, dd in zip(ms, x, y, d):
            mix = cv2.blur(((cv2.dilate(np.abs(dd).max(-1), SMALL) - 0.04) / 0.06).clip(0, 1).astype(np.float32), (9, 9)) * self.edge
            inv = cv2.invertAffineTransform(m); at = lambda v, f=cv2.INTER_LINEAR: cv2.warpAffine(v, inv, (w, h), flags=f)
            k = at(mix)[..., None]; out = out * (1 - k) + at(b.astype(np.float32), cv2.INTER_CUBIC) * 255 * k
        return out.clip(0, 255).round().astype(np.uint8)


def clip(path):
    v = cv2.VideoCapture(str(path)); out = []
    while (r := v.read())[0]: out.append(r[1][..., ::-1])
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument('run'); p.add_argument('clip'); p.add_argument('--mirror'); p.add_argument('--truth')
    p.add_argument('--smooth', type=float, default=0); p.add_argument('--out'); p.add_argument('--sheet'); p.add_argument('--from', type=int, default=0, dest='start'); p.add_argument('--frames', type=int, default=240)
    a = p.parse_args(); torch.set_num_threads(6); folder = ROOT.parent / 'replay' / a.clip; mirror = clip(folder / f'{a.mirror}.mp4') if a.mirror else None
    h, w = cv2.imread(str(folder / 'frame.png')).shape[:2]; raw = np.memmap(folder / 'frames.rgba', np.uint8, 'r').reshape(-1, h, w, 4)
    truth = clip(a.truth) if a.truth else None
    face, close = Landmarker(), Closer(a.run, a.smooth); lm = None; lost = 0; rows = []; prev = None; sums = {}
    for i in range(a.start, min(len(raw), a.start + a.frames)):
        img = np.array(raw[i][..., :3]); r = face(img); lost += r is None; lm = r[0] if r else lm
        if lm is None: continue
        views = {'camera': img, 'mirror': mirror[i] if mirror and i < len(mirror) else img, 'network': close(img, lm)}
        if truth: views['truth'] = truth[i]
        # everything level and at one scale around the eyes, so that head motion doesn't count as flicker
        c, d = (lm[R_OUT, :2] + lm[L_OUT, :2]) / 2, lm[L_OUT, :2] - lm[R_OUT, :2]; s = 260 / np.hypot(*d); u = d / np.hypot(*d) * s
        m = np.array([[u[0], u[1], 210 - u @ c], [-u[1], u[0], 100 - (-u[1] * c[0] + u[0] * c[1])]])
        cut = {k: cv2.warpAffine(v, m, (420, 210), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR) for k, v in views.items()}
        if prev is not None and r is not None:
            ref = 'truth' if truth else 'camera'; own = lambda v, k: v[k].astype(np.float32)
            for k in cut:  # change since the last frame, minus the change of the reference, at the eyes
                e = np.abs((own(cut, k) - own(prev, k)) - (own(cut, ref) - own(prev, ref)))[60:140, 60:360].mean(); sums.setdefault(k, []).append(e)
        prev = cut; rows.append((i, np.concatenate(list(cut.values()), 1)))
    print(f'{a.clip}: {len(rows)} frames, face lost in {lost}. Flicker at the eyes against the {ref} (0-255):  ' + '  '.join(f'{k} {np.mean(v):.2f} (p95 {np.percentile(v, 95):.1f})' for k, v in sums.items() if k != ref))
    if a.out:
        hh, ww = rows[0][1].shape[:2]
        f = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{ww}x{hh}', '-r', '30', '-i', '-', '-pix_fmt', 'yuv420p', '-crf', '18', a.out], stdin=subprocess.PIPE)
        for _, v in rows: f.stdin.write(v.tobytes())
        f.stdin.close(); f.wait()
    if a.sheet: cv2.imwrite(a.sheet, np.concatenate([rows[int(k)][1] for k in np.linspace(0, len(rows) - 1, 9)])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == '__main__':
    main()
