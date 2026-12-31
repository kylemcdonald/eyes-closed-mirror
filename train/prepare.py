"""Turn portrait pairs into aligned eye patches and drop the pairs where the edit went wrong.

Each edit is registered to its original on the skin around the eyes and matched to its color there, so the only
difference left to learn is the eyelid. The same for the pictures with the eyes on their way down (generate.py --half),
whose answer is the closed photo too, or themselves where that eye is closed already.  python prepare.py [--sheet]
"""
import argparse, collections, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
from eyes import Landmarker, STABLE, R_OUT, L_OUT, patch_matrix, warp

ROOT = Path(__file__).resolve().parent.parent / 'data/eyelid-net'
SIZE, ZOOM = 384, 1.5  # saved with a margin, for random shifts and zooms in training
net = None


def ring_mask():
    """The skin that should not change: everything except the eye itself, in patch coordinates (1 = compare here)."""
    y, x = np.mgrid[0:SIZE, 0:SIZE] / SIZE - 0.5
    x, y = x * ZOOM, y * ZOOM  # in patch widths
    return (((x / 0.42) ** 2 + ((y + 0.03) / 0.30) ** 2) > 1) & (abs(x) < 0.7) & (abs(y) < 0.7)


RING = ring_mask()


def match(a, img, m, limit):
    """The patch m of img moved onto a and given its colors, judged by the skin around the eye. Or None and why not."""
    b = warp(img, m, SIZE); ga, gb = (cv2.cvtColor(v, cv2.COLOR_RGB2GRAY).astype(np.float32) for v in (a, b)); w = np.eye(2, 3, dtype=np.float32)
    # half the size is plenty for finding the way, and four times faster
    h = SIZE // 2; small = lambda v: cv2.resize(v, (h, h), interpolation=cv2.INTER_AREA)
    try:
        _, w = cv2.findTransformECC(small(ga), small(gb), w, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5), small(RING.astype(np.uint8)), 5)
    except cv2.error:
        return None, 'could not align'
    if np.abs(w[:, 2]).max() > 0.08 * h or np.abs(w[:, :2] - np.eye(2)).max() > 0.12:
        return None, 'could not align'
    w[:, 2] = w[:, 2] * 2 + (w[:, :2].sum(1) - 1) * 0.5  # pixel centers
    # cut it out again in one go: resampling the patch a second time made every closed eye softer than its open one
    b = warp(img, (np.linalg.inv(np.vstack([w, [0, 0, 1]])) @ np.vstack([m, [0, 0, 1]]))[:2], SIZE, cv2.INTER_CUBIC).astype(np.float32)
    fa = a.astype(np.float32)
    b = np.clip((b - b[RING].mean(0)) * np.clip(fa[RING].std(0) / (b[RING].std(0) + 1e-3), 0.8, 1.25) + fa[RING].mean(0), 0, 255)
    blur = lambda v: cv2.GaussianBlur(v, (0, 0), 3 * SIZE / 256)
    err = np.abs(blur(fa) - blur(b))[RING].mean() / (fa[RING].std() + 8)
    return (b.round().astype(np.uint8), 'kept') if err < limit else (None, 'skin changed')


UPPER = [[33, 246, 161, 160, 159, 158, 157, 173, 133], [263, 466, 388, 387, 386, 385, 384, 398, 362]]  # the edge of the upper lid
LOWER = [[33, 7, 163, 144, 145, 153, 154, 155, 133], [263, 249, 390, 373, 374, 380, 381, 382, 362]]


def lash_darkness(img, lm, side, closed):
    """How dark the lashes are, 0 = like the skin of the cheek, 1 = black: the darkest place across the edge of the upper lid, on
    the outer half of the eye, where no iris is behind it."""
    q = lm[:, :2].astype(np.float32); iod = np.linalg.norm(q[R_OUT] - q[L_OUT]); h, w = img.shape[:2]
    g = cv2.GaussianBlur(img, (0, 0), iod / 270).astype(np.float32) @ np.float32([.3, .59, .11])
    at = lambda p: g[np.clip(p[..., 1], 0, h - 1).astype(int), np.clip(p[..., 0], 0, w - 1).astype(int)]
    edge = np.stack([np.interp(np.linspace(.54, 3.5, 22), range(9), q[UPPER[side], k]) for k in (0, 1)], 1)
    x = (q[L_OUT] - q[R_OUT]) / iod; up = np.float32([x[1], -x[0]]); lo, hi = (-.12, .05) if closed else (-.05, .09)
    across = np.arange(lo, hi, .004)[:, None] * iod * up
    cheek = q[LOWER[side]].mean(0) - up * .16 * iod; spot = np.stack(np.meshgrid(np.linspace(-.07, .07, 15), np.linspace(-.045, .045, 11)), -1) * iod
    return float(1 - np.median(at(edge[:, None] + across).min(1)) / max(np.median(at(cheek + spot)), 6))


def process(i):
    global net
    cv2.setNumThreads(1)
    net = net or Landmarker()
    o, c = (cv2.imread(str(ROOT / f'pairs/{i}-{k}.jpg'))[..., ::-1] for k in ('open', 'closed'))
    fo, fc = net(o), net(c)
    if fo is None or fc is None:
        return i, 'no single face', []
    (lo, bo), (lc, bc) = fo, fc
    dist = np.hypot(*(lo[R_OUT] - lo[L_OUT])[:2])
    if np.hypot(*(lo[STABLE] - lc[STABLE])[:, :2].T).mean() / dist > 0.08:
        return i, 'face moved', []
    # Drawn with the eyes closed first, and then the open lashes came out much darker than the closed ones: that would teach the
    # network to bleach dark lashes.
    if json.loads((ROOT / f'pairs/{i}.json').read_text()).get('first') == 'closed' and np.mean([lash_darkness(c, lc, s, True) - lash_darkness(o, lo, s, False) for s in (0, 1)]) < -0.16:
        return i, 'other lashes', []
    out = []; why = 'kept'; half = None; kind = None
    if (ROOT / f'pairs/{i}-half.json').exists():
        half = cv2.imread(str(ROOT / f'pairs/{i}-half.jpg'))[..., ::-1]; kind = json.loads((ROOT / f'pairs/{i}-half.json').read_text())['kind']
        fh = net(half)
        if fh is None or np.hypot(*(lo[STABLE] - fh[0][STABLE])[:, :2].T).mean() / dist > 0.08: half = None
    for side in (0, 1):
        if bo[side] > 0.45: why = 'was not open'; continue
        if bc[side] < 0.35: why = 'did not close'; continue
        m = patch_matrix(lo, side, SIZE, ZOOM)
        a = warp(o, m, SIZE, cv2.INTER_CUBIC); b, how = match(a, c, m, 0.22)
        if b is None: why = how; continue
        h = None; shut = kind == ('left', 'right')[side]  # as seen in the picture: the subject's right eye is on the left
        # the open eye of a wink is just another open eye; a wink that didn't happen teaches nothing
        if half is not None and (shut or kind not in ('left', 'right')) and (fh[1][side] > bo[side] + (0.2 if shut else 0.06)):
            h, _ = match(a, half, m, 0.3)
        out.append((side, a, b, h, shut))
    return i, why if len(out) < 2 else 'kept', out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--sheet', action='store_true'); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', default='patches384.npz')
    args = ap.parse_args()
    ids = sorted(p.stem for p in (ROOT / 'pairs').glob('?????.json'))
    why = collections.Counter(); A, B, who, H, of, shut = [], [], [], [], [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, reason, patches in pool.map(process, ids, chunksize=4):
            why[reason] += 1
            for side, a, b, h, s in patches:
                if h is not None: H.append(h); of.append(len(A)); shut.append(s)
                A.append(a); B.append(b); who.append(int(i) * 2 + side)
    np.savez(ROOT / args.out, open=np.array(A), closed=np.array(B), who=np.array(who), half=np.array(H), half_of=np.array(of), half_shut=np.array(shut))
    print(f'{len(ids)} pairs -> {len(A)} eye patches;', dict(why), f'{len(H)} on their way down, {sum(shut)} of them closed already')
    if args.sheet:
        n = min(len(A), 60)
        half = dict(zip(of, H)); show = [j for j in range(len(A)) if j in half][::max(1, len(H) // 60)][:60] or range(n); n = len(show)
        rows = [np.concatenate([np.concatenate([A[j], half.get(j, A[j]), B[j]], 0) for j in show[k:k + 12]], 1) for k in range(0, n - n % 12 or n, 12)]
        w = max(r.shape[1] for r in rows)
        sheet = np.concatenate([np.pad(r, ((0, 6), (0, w - r.shape[1]), (0, 0))) for r in rows], 0)
        cv2.imwrite(str(ROOT / 'patches.jpg'), cv2.resize(sheet, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)[..., ::-1])


if __name__ == '__main__':
    main()
