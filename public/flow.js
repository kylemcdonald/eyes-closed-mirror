// Frame-to-frame point tracking: pyramidal Lucas-Kanade (Bouguet) on a grayscale ROI, plus a fused tracker
// that combines optical flow (zero lag, very low jitter, but drifts) with per-frame landmark detection
// (no drift, but noisy) as a complementary filter.

const LEVELS = 4;     // pyramid levels: 1, 1/2, 1/4, 1/8
export let HW = 8;    // LK window half-size -> 17x17
const MAX_ITER = 12;

// ---------------------------------------------------------------- grayscale pyramid of a region of the frame
export function buildPyramid(rgba, w, h, x0, y0, reuse) {
  const levels = [];
  let lw = w, lh = h;
  let g = reuse?.levels[0]?.data.length === w * h ? reuse.levels[0].data : new Float32Array(w * h);
  for (let i = 0, j = 0; i < w * h; i++, j += 4) g[i] = 0.299 * rgba[j] + 0.587 * rgba[j + 1] + 0.114 * rgba[j + 2];
  levels.push({ data: g, w: lw, h: lh });
  for (let L = 1; L < LEVELS; L++) {
    const src = levels[L - 1];
    const nw = src.w >> 1, nh = src.h >> 1;
    const prevBuf = reuse?.levels[L]?.data;
    const d = prevBuf && prevBuf.length === nw * nh ? prevBuf : new Float32Array(nw * nh);
    const s = src.data, sw = src.w;
    for (let y = 0; y < nh; y++) {
      const r0 = 2 * y * sw, r1 = r0 + sw;
      for (let x = 0; x < nw; x++) {
        const c = 2 * x;
        d[y * nw + x] = 0.25 * (s[r0 + c] + s[r0 + c + 1] + s[r1 + c] + s[r1 + c + 1]);
      }
    }
    levels.push({ data: d, w: nw, h: nh });
  }
  for (let L = 0; L < LEVELS; L++) gradients(levels[L], reuse?.levels[L]);
  return { levels, x0, y0, w, h };
}

// Central-difference gradients of a level, once per frame (the LK template step used to recompute them
// for every window pixel of every point).
function gradients(l, reuse) {
  const { data: d, w, h } = l, n = w * h;
  const gx = reuse?.gx?.length === n ? reuse.gx : new Float32Array(n);
  const gy = reuse?.gy?.length === n ? reuse.gy : new Float32Array(n);
  for (let y = 0; y < h; y++) {
    const r = y * w, up = y > 0 ? r - w : r, dn = y < h - 1 ? r + w : r;
    const ky = y > 0 && y < h - 1 ? 0.5 : 1;
    for (let x = 0; x < w; x++) {
      const i = r + x;
      gx[i] = x > 0 && x < w - 1 ? 0.5 * (d[i + 1] - d[i - 1]) : x === 0 ? d[i + 1] - d[i] : d[i] - d[i - 1];
      gy[i] = ky * (d[dn + x] - d[up + x]);
    }
  }
  l.gx = gx; l.gy = gy;
}

function sample(l, x, y) {
  const w = l.w, h = l.h;
  if (x < 0) x = 0; else if (x > w - 1.001) x = w - 1.001;
  if (y < 0) y = 0; else if (y > h - 1.001) y = h - 1.001;
  const ix = x | 0, iy = y | 0, fx = x - ix, fy = y - iy;
  const i = iy * w + ix, d = l.data;
  const a = d[i] + (d[i + 1] - d[i]) * fx;
  const b = d[i + w] + (d[i + w + 1] - d[i + w]) * fx;
  return a + (b - a) * fy;
}

// Fill `out` with the (2HW+1)^2 window of `d` (a level's data, gx or gy) centred at (x, y), bilinear.
// Every pixel of a window shares the same sub-pixel fraction, so the weights are computed once; only windows
// that touch the border take the slow clamped path.
function sampleWin(l, d, x, y, out) {
  const w = l.w, h = l.h;
  const ix = Math.floor(x), iy = Math.floor(y);
  if (ix - HW < 0 || iy - HW < 0 || ix + HW + 1 > w - 1 || iy + HW + 1 > h - 1) {
    const src = { w, h, data: d };
    let k = 0;
    for (let wy = -HW; wy <= HW; wy++) for (let wx = -HW; wx <= HW; wx++) out[k++] = sample(src, x + wx, y + wy);
    return;
  }
  const fx = x - ix, fy = y - iy;
  const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
  let k = 0;
  for (let wy = -HW; wy <= HW; wy++) {
    let i = (iy + wy) * w + ix - HW;
    for (let wx = -HW; wx <= HW; wx++, i++) out[k++] = w00 * d[i] + w10 * d[i + 1] + w01 * d[i + w] + w11 * d[i + w + 1];
  }
}

// Same, but the window is warped by the 2x2 linear map A = [a, b, c, d] (sample at (x, y) + A (wx, wy)).
function sampleWinAffine(l, d, x, y, A, out) {
  const w = l.w, h = l.h, [a, b, c, e] = A;
  const rx = HW * (Math.abs(a) + Math.abs(b)) + 1, ry = HW * (Math.abs(c) + Math.abs(e)) + 1;
  const inside = x - rx >= 0 && y - ry >= 0 && x + rx < w - 1 && y + ry < h - 1;
  const src = inside ? null : { w, h, data: d };
  let k = 0;
  for (let wy = -HW; wy <= HW; wy++) {
    for (let wx = -HW; wx <= HW; wx++, k++) {
      const px = x + a * wx + b * wy, py = y + c * wx + e * wy;
      if (!inside) { out[k] = sample(src, px, py); continue; }
      const ix = px | 0, iy = py | 0, fx = px - ix, fy = py - iy, i = iy * w + ix;
      const top = d[i] + (d[i + 1] - d[i]) * fx, bot = d[i + w] + (d[i + w + 1] - d[i + w]) * fx;
      out[k] = top + (bot - top) * fy;
    }
  }
}

let N_WIN, T, GX, GY, J;
export function setWindow(hw) { HW = hw; N_WIN = (2 * HW + 1) ** 2; T = new Float32Array(N_WIN); GX = new Float32Array(N_WIN); GY = new Float32Array(N_WIN); J = new Float32Array(N_WIN); }
setWindow(HW);

// Track n points (frame pixel coords in `pts`) from pyramid `prev` to `cur`.
// guess: optional initial displacement per point. Writes positions to `out`, and per point
// quality (min eigenvalue of the structure tensor per pixel, 0 = failed) and residual (mean |dI|).
// warp: optional 2x2 linear map from the previous (template) image to the current one, e.g. the head's rotation
// and scale since a keyframe; the template window is matched against the correspondingly warped current window.
export function lucasKanade(prev, cur, pts, n, guess, out, quality, residual, skip = null, eps2 = 1e-4, warp = null) {
  for (let i = 0; i < n; i++) {
    if (skip?.[i]) { quality[i] = 0; residual[i] = 1e9; continue; }
    const px = pts[2 * i], py = pts[2 * i + 1];
    let gx = guess ? guess[2 * i] / (1 << (LEVELS - 1)) : 0;
    let gy = guess ? guess[2 * i + 1] / (1 << (LEVELS - 1)) : 0;
    let ok = true, minEig = 0, res = 0;
    for (let L = LEVELS - 1; L >= 0; L--) {
      const s = 1 / (1 << L);
      const P = prev.levels[L], C = cur.levels[L];
      const ux = (px - prev.x0) * s, uy = (py - prev.y0) * s;
      const ox = (prev.x0 - cur.x0) * s, oy = (prev.y0 - cur.y0) * s;
      sampleWin(P, P.data, ux, uy, T); sampleWin(P, P.gx, ux, uy, GX); sampleWin(P, P.gy, ux, uy, GY);
      let g11 = 0, g12 = 0, g22 = 0, k = 0;
      for (k = 0; k < N_WIN; k++) { const ix = GX[k], iy = GY[k]; g11 += ix * ix; g12 += ix * iy; g22 += iy * iy; }
      const det = g11 * g22 - g12 * g12;
      if (det < 1e-6) { ok = false; break; }
      let meanT = 0;
      for (let j = 0; j < N_WIN; j++) meanT += T[j];
      meanT /= N_WIN;
      if (L === 0) {
        const tr = g11 + g22;
        minEig = (tr - Math.sqrt(Math.max(0, tr * tr - 4 * det))) / 2 / N_WIN;
      }
      let vx = 0, vy = 0;
      for (let it = 0; it < MAX_ITER; it++) {
        let bx = 0, by = 0, e = 0, meanJ = 0;
        const cx = ux + gx + vx + ox, cy = uy + gy + vy + oy;
        if (warp) sampleWinAffine(C, C.data, cx, cy, warp, J); else sampleWin(C, C.data, cx, cy, J);
        for (k = 0; k < N_WIN; k++) meanJ += J[k];
        // brightness offset compensation: camera auto-exposure shouldn't read as motion
        const off = meanT - meanJ / N_WIN;
        for (k = 0; k < N_WIN; k++) {
          const dI = T[k] - J[k] - off;
          bx += dI * GX[k]; by += dI * GY[k]; e += Math.abs(dI);
        }
        res = e / N_WIN;
        const ex = (g22 * bx - g12 * by) / det, ey = (g11 * by - g12 * bx) / det;
        // the step is in template coordinates; map it into the current image
        if (warp) { vx += warp[0] * ex + warp[1] * ey; vy += warp[2] * ex + warp[3] * ey; } else { vx += ex; vy += ey; }
        if (ex * ex + ey * ey < eps2) break;
      }
      if (L > 0) { gx = 2 * (gx + vx); gy = 2 * (gy + vy); } else { gx += vx; gy += vy; }
    }
    out[2 * i] = px + gx; out[2 * i + 1] = py + gy;
    quality[i] = ok ? minEig : 0;
    residual[i] = ok ? res : 1e9;
  }
}

// Weighted least-squares 2D affine fit src -> dst. Returns [a, b, c, d, tx, ty]: x' = a x + b y + tx, y' = c x + d y + ty.
export function fitAffine(src, dst, w, n) {
  let sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0, su = 0, sv = 0, sxu = 0, syu = 0, sxv = 0, syv = 0;
  for (let i = 0; i < n; i++) {
    const wi = w[i]; if (!wi) continue;
    const x = src[2 * i], y = src[2 * i + 1], u = dst[2 * i], v = dst[2 * i + 1];
    sw += wi; sx += wi * x; sy += wi * y; sxx += wi * x * x; sxy += wi * x * y; syy += wi * y * y;
    su += wi * u; sv += wi * v; sxu += wi * x * u; syu += wi * y * u; sxv += wi * x * v; syv += wi * y * v;
  }
  if (sw < 3) return null;
  // centre for conditioning
  const mx = sx / sw, my = sy / sw, mu = su / sw, mv = sv / sw;
  const cxx = sxx / sw - mx * mx, cxy = sxy / sw - mx * my, cyy = syy / sw - my * my;
  const cxu = sxu / sw - mx * mu, cyu = syu / sw - my * mu, cxv = sxv / sw - mx * mv, cyv = syv / sw - my * mv;
  const det = cxx * cyy - cxy * cxy;
  if (Math.abs(det) < 1e-9) return null;
  const a = (cxu * cyy - cyu * cxy) / det, b = (cyu * cxx - cxu * cxy) / det;
  const c = (cxv * cyy - cyv * cxy) / det, d = (cyv * cxx - cxv * cxy) / det;
  return [a, b, c, d, mu - a * mx - b * my, mv - c * mx - d * my];
}

export let KEY_EPS2 = 1e-3;
export const setKeyEps = (e) => { KEY_EPS2 = e * e; };

// ---------------------------------------------------------------- rigid head model
// The eye region is bolted to the skull. While a hand covers part of the face, the visible rest of the head
// (forehead, nose, cheekbones, the other eye) still says exactly where the covered part is.
// Model: a 3D reference shape X (the person's own landmarks, x/y in px plus the detector's depth, from a recent
// frame with nothing in front of the face) under weak perspective: p = s * (R X)_xy + t. Six parameters (3
// rotation, scale, 2 translation), so yaw and pitch are modelled properly instead of approximated by an affine.
// Fitted by Gauss-Newton with robust weights (Huber, then Tukey), so flow dragged by fingers is rejected.
export class RigidHead {
  constructor(m) {
    this.m = m;
    this.X = new Float64Array(3 * m);
    this.R = new Float64Array(9); this.s = 1; this.t = [0, 0];
    this.valid = false; this.rms = 0; this.inliers = 0;
  }
  setReference(xy, z) {
    const m = this.m;
    let cx = 0, cy = 0, cz = 0;
    for (let i = 0; i < m; i++) { cx += xy[2 * i]; cy += xy[2 * i + 1]; cz += z[i]; }
    cx /= m; cy /= m; cz /= m;
    for (let i = 0; i < m; i++) { this.X[3 * i] = xy[2 * i] - cx; this.X[3 * i + 1] = xy[2 * i + 1] - cy; this.X[3 * i + 2] = z[i] - cz; }
    this.R.set([1, 0, 0, 0, 1, 0, 0, 0, 1]); this.s = 1; this.t = [cx, cy];
    this.valid = true;
  }
  project(i, out, k) {
    const R = this.R, X = this.X, a = X[3 * i], b = X[3 * i + 1], c = X[3 * i + 2];
    out[k] = this.s * (R[0] * a + R[1] * b + R[2] * c) + this.t[0];
    out[k + 1] = this.s * (R[3] * a + R[4] * b + R[5] * c) + this.t[1];
  }
  depth(i) { const R = this.R, X = this.X; return this.s * (R[6] * X[3 * i] + R[7] * X[3 * i + 1] + R[8] * X[3 * i + 2]); }
  // Measurements j: reference point idx[j] observed at (meas[2j], meas[2j+1]) with weight w[j].
  fit(idx, meas, w, count, iters = 5) {
    const H = new Float64Array(36), g = new Float64Array(6), d = new Float64Array(6);
    const err = this.err?.length >= count ? this.err : (this.err = new Float64Array(Math.max(count, 64)));
    const R = this.R, X = this.X;
    let c = Infinity;
    for (let it = 0; it < iters; it++) {
      H.fill(0); g.fill(0);
      let wsum = 0, used = 0;
      for (let j = 0; j < count; j++) {
        if (!w[j]) continue;
        const i = idx[j], a = X[3 * i], b = X[3 * i + 1], cz = X[3 * i + 2];
        const Y0 = R[0] * a + R[1] * b + R[2] * cz, Y1 = R[3] * a + R[4] * b + R[5] * cz, Y2 = R[6] * a + R[7] * b + R[8] * cz;
        const s = this.s;
        const ex = s * Y0 + this.t[0] - meas[2 * j], ey = s * Y1 + this.t[1] - meas[2 * j + 1];
        const e = Math.hypot(ex, ey); err[j] = e;
        // Huber (1.5 px) for the first passes, then Tukey with a cut-off from the residual spread
        const hw = w[j] * (it < 2 ? (e < 1.5 ? 1 : 1.5 / e) : e < c ? (1 - (e / c) ** 2) ** 2 : 0);
        if (!hw) continue;
        wsum += hw; used++;
        const Jx = [0, s * Y2, -s * Y1, s * Y0, 1, 0], Jy = [-s * Y2, 0, s * Y0, s * Y1, 0, 1];
        for (let r = 0; r < 6; r++) {
          g[r] += hw * (Jx[r] * ex + Jy[r] * ey);
          for (let q = r; q < 6; q++) H[r * 6 + q] += hw * (Jx[r] * Jx[q] + Jy[r] * Jy[q]);
        }
      }
      if (used < 6 || wsum <= 0) return false;
      for (let r = 0; r < 6; r++) for (let q = 0; q < r; q++) H[r * 6 + q] = H[q * 6 + r];
      // Damping. Out-of-plane rotation (yaw, pitch) is weakly determined when few points are visible, so it
      // also gets a mild pull towards the current estimate, which acts as a temporal smoother.
      for (let r = 0; r < 6; r++) H[r * 7] *= 1.01;
      H[0] += 0.2 * H[0] + 25 * wsum; H[7] += 0.2 * H[7] + 25 * wsum;
      if (this.planar) { H[0] += 1e9; H[7] += 1e9; } // in-plane only (similarity), for comparisons
      if (!solve6(H, g, d)) return false;
      const th = Math.hypot(-d[0], -d[1], -d[2]);
      if (th > 1e-9) rotateLeft(R, -d[0] / th, -d[1] / th, -d[2] / th, th);
      this.s *= Math.exp(-d[3]); this.t[0] -= d[4]; this.t[1] -= d[5];
      if (it >= 1) { // Tukey cut-off: 4x the median residual of the points still in play, at least 4 px
        const es = []; for (let j = 0; j < count; j++) if (w[j]) es.push(err[j]);
        es.sort((p, q) => p - q);
        c = Math.max(4, 4 * es[es.length >> 1]);
      }
    }
    let n = 0, se = 0;
    for (let j = 0; j < count; j++) if (w[j] && err[j] < c) { n++; se += err[j] ** 2; }
    this.inliers = n; this.rms = n ? Math.sqrt(se / n) : Infinity;
    return true;
  }
}
// R <- Rot(axis, angle) * R  (Rodrigues)
function rotateLeft(R, x, y, z, a) {
  const c = Math.cos(a), s = Math.sin(a), C = 1 - c;
  const M = [c + x * x * C, x * y * C - z * s, x * z * C + y * s,
    y * x * C + z * s, c + y * y * C, y * z * C - x * s,
    z * x * C - y * s, z * y * C + x * s, c + z * z * C];
  const o = Array.from(R);
  for (let r = 0; r < 3; r++) for (let q = 0; q < 3; q++) R[r * 3 + q] = M[r * 3] * o[q] + M[r * 3 + 1] * o[3 + q] + M[r * 3 + 2] * o[6 + q];
}
// 6x6 linear solve, Gaussian elimination with partial pivoting. H is overwritten.
function solve6(H, g, out) {
  const A = H, b = Array.from(g);
  for (let c = 0; c < 6; c++) {
    let p = c; for (let r = c + 1; r < 6; r++) if (Math.abs(A[r * 6 + c]) > Math.abs(A[p * 6 + c])) p = r;
    if (Math.abs(A[p * 6 + c]) < 1e-12) return false;
    if (p !== c) { for (let q = 0; q < 6; q++) { const t = A[c * 6 + q]; A[c * 6 + q] = A[p * 6 + q]; A[p * 6 + q] = t; } const t = b[c]; b[c] = b[p]; b[p] = t; }
    for (let r = c + 1; r < 6; r++) {
      const f = A[r * 6 + c] / A[c * 6 + c];
      for (let q = c; q < 6; q++) A[r * 6 + q] -= f * A[c * 6 + q];
      b[r] -= f * b[c];
    }
  }
  for (let r = 5; r >= 0; r--) { let s = b[r]; for (let q = r + 1; q < 6; q++) s -= A[r * 6 + q] * out[q]; out[r] = s / A[r * 6 + r]; }
  return true;
}

// ---------------------------------------------------------------- fused tracker
// Points 0..nEye-1 are the eye band (what gets drawn); nEye..n-1 are head anchors (forehead, nose, cheekbones),
// tracked only to hold the head pose. The rigid head model also knows nRef-n projection-only points (the eye
// contours, which blink and so can't be tracked) so their position is known while the detector is unreliable.
//
// Two modes:
//   normal: per point, optical flow (constrained by a robust affine per group) fused with the detector.
//           Follows non-rigid motion (brows) and is the most precise when the face is clear.
//   rigid:  while something covers the face (wantRigid, set by the caller from the occlusion mask), every point
//           is placed by the rigid head pose, fitted to the flow and the detector at the visible points only.
//           Nothing under or next to the hand can pull the eye band, and the detector going missing for a
//           while only removes the drift correction, so tracking can carry on from flow alone.
const EYE_L0 = 31; // index of the other eye's outer corner in STABLE (index 0 is the first eye's)
export class FusedTracker {
  constructor(n, nEye = n, nRef = n) {
    this.n = n; this.nEye = nEye; this.nRef = nRef;
    this.pts = null;                       // current fused estimate (frame px)
    this.vel = new Float32Array(2 * n);    // last per-point displacement, used as LK initial guess
    this.flow = new Float32Array(2 * n);
    this.q = new Float32Array(n); this.r = new Float32Array(n); this.w = new Float32Array(n);
    this.ignore = new Uint8Array(n);       // 1 = point is covered (e.g. by a hand): its flow follows the occluder
    this.pyr = null; this.spare = null;
    this.alpha = 0.1;    // detector weight per frame for small (noise-level) disagreements
    this.sigmaFrac = 0.012; // disagreement scale (fraction of eye-band width) above which the detector takes over
    this.snapPx = 12;    // if detection and prediction disagree by more than this (median), re-sync
    this.mode = 'affine'; // 'affine': all points follow one robust affine fit of the flow; 'points': per-point flow
    this.head = new RigidHead(nRef);
    this.rigidOn = true;   // allow rigid mode at all (?rigid=0 turns it off for comparisons)
    this.wantRigid = false; // set by the caller each frame
    this.rigid = false; this.clearFrames = 0;
    this.refs = [];        // recent clean frames: candidate reference shapes for the rigid model
    this.refPts = new Float32Array(2 * nRef); // all reference points projected by the head pose (rigid mode)
    this.key = null; this.keyPts = new Float32Array(2 * n); this.keySkip = new Uint8Array(n); this.skipNow = new Uint8Array(n); this.guess = new Float32Array(2 * n);
    this.badDet = 0; this.maxRms = 3.5; this.maxRes = 15; this.refreshRms = 2; this.refreshAngle = 0.1; this.reanchorPx = 8; this.warpKey = true;
    this.mIdx = new Int32Array(3 * n); this.mXY = new Float32Array(6 * n); this.mW = new Float32Array(3 * n); this.mT = new Uint8Array(3 * n);
    this.visible = new Int8Array(n); this.lost = 0; this.farDet = 0; this.chained = 0; this.home = null; this.source = '';
    this.poseVel = null; this.coast = 0; this.unsure = false; this.peakSpeed = 0;
    this.stats = {};
  }
  // The reference shapes survive a reset: it is (almost always) the same head, and entering rigid mode aligns
  // the reference to wherever the head is now.
  reset() { this.pts = null; this.pyr = null; this.rigid = false; this.rigidOk = false; this.head.valid = false; this.key = this.home = null; this.unsure = false; }

  // ctx: 2D context holding the current frame. det: detected points (frame px, n of them) or null.
  // ref3d: {xy, z} for all nRef reference points from the detector (frame px), or null.
  update(ctx, W, H, det, useFlow = true, ref3d = null) {
    return this.track(ctx, W, H, det, useFlow, ref3d);
  }

  track(ctx, W, H, det, useFlow, ref3d) {
    const n = this.n;
    if (!useFlow) { this.pts = det ? det.slice() : null; this.pyr = null; return this.pts; }
    const ref = this.pts || det;
    if (!ref) return null;
    // ROI: bbox of current points + margin for motion and the LK window at the coarsest level.
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (let i = 0; i < n; i++) {
      const x = ref[2 * i], y = ref[2 * i + 1];
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
    }
    const M = 64 + 0.25 * (x1 - x0);
    const A = 1 << (LEVELS - 1); // align ROI to the coarsest pixel grid so pyramids line up between frames
    x0 = Math.max(0, Math.floor((x0 - M) / A) * A); y0 = Math.max(0, Math.floor((y0 - M) / A) * A);
    x1 = Math.min(Math.floor(W / A) * A, Math.ceil((x1 + M) / A) * A); y1 = Math.min(Math.floor(H / A) * A, Math.ceil((y1 + M) / A) * A);
    const rw = x1 - x0, rh = y1 - y0;
    if (rw < 32 || rh < 32) { this.reset(); return det; }
    const t0 = performance.now();
    const img = ctx.getImageData(x0, y0, rw, rh);
    const cur = buildPyramid(img.data, rw, rh, x0, y0, this.spare);
    const t1 = performance.now();

    if (!this.pts || !this.pyr) {
      if (!det) return null;
      this.pts = det.slice(); this.vel.fill(0); this.age = 0;
      this.spare = this.pyr; this.pyr = cur;
      return this.pts;
    }

    this.age++;
    // 1. optical flow. Normally from the previous frame. In rigid mode from the keyframe instead (the last frame
    // before the hand arrived): every point is matched against its own clean patch, so errors can't accumulate
    // from frame to frame, and a patch now covered by the hand simply fails to match (high residual).
    if (this.rigid && this.key) {
      this.matchKey(this, cur); // covered points too, to check the mask (see verify)
    } else {
      lucasKanade(this.pyr, cur, this.pts, n, this.vel, this.flow, this.q, this.r);
    }
    if (this.debug) { // raw flow, before the fusion below overwrites it (debug page)
      const from = this.rigid && this.key ? this.keyPts : this.pts;
      this.raw = { from: from.slice(), prev: this.pts.slice(), to: this.flow.slice(), q: this.q.slice(), r: this.r.slice(), key: this.rigid && !!this.key };
    }
    const t2 = performance.now();

    // 2. rigid mode while the face is partly covered
    if (this.rigidOn && this.wantRigid && !this.rigid && this.refs.length) {
      // reference shape from a few frames back: the frame just before the mask fired may already be contaminated
      const r = this.refs[0];
      this.head.setReference(r.xy, r.z);
      // align it to the current (previous-frame) positions of the uncovered points; the reference may be old
      let k = 0;
      for (let i = 0; i < n; i++) if (!this.ignore[i]) { this.mIdx[k] = i; this.mXY[2 * k] = this.pts[2 * i]; this.mXY[2 * k + 1] = this.pts[2 * i + 1]; this.mW[k++] = 1; }
      this.head.fit(this.mIdx, this.mXY, this.mW, k, 10);
      this.rigid = true; this.clearFrames = 0; this.badDet = 0; this.coast = 0; this.lost = 0; this.farDet = 0; this.chained = 0; this.visible.fill(0);
      // head velocity so far: the mean motion of the tracked points over the last frame
      let vx = 0, vy = 0; for (let i = 0; i < n; i++) { vx += this.vel[2 * i]; vy += this.vel[2 * i + 1]; }
      this.poseVel = [vx / n, vy / n];
      // too little history (the tracker just restarted): assume the head is moving
      this.peakSpeed = this.age < 10 ? Infinity : Math.hypot(vx / n, vy / n);
      // keyframe: the previous frame, with points that were already covered left out. Patch positions come from
      // the aligned model, not this.pts: right after a restart those are raw detections, guesses near the hand.
      this.key = this.pyr; this.keySkip.set(this.ignore);
      for (let i = 0; i < n; i++) this.head.project(i, this.keyPts, 2 * i);
      this.keyR = this.head.R.slice(); this.keyS = this.head.s; this.keyAge = 0;
      this.home = { key: this.key, keyPts: this.keyPts.slice(), keySkip: this.keySkip.slice(), keyR: this.keyR, keyS: this.keyS };
    }
    if (this.rigid) {
      this.clearFrames = this.wantRigid ? 0 : this.clearFrames + 1;
      if (this.clearFrames >= 6 && det) { this.rigid = false; this.key = this.home = null; } // clear for 0.2 s: back to normal
    }
    if (this.rigid) {
      this.trackRigid(det, cur);
      // Refresh the keyframe once the head has turned or scaled enough that the old patches stop matching
      // (translation-only LK tolerates ~10 deg), but only from a confident fit: each refresh carries the current
      // error into the new keyframe, so refreshing rarely keeps the drift a slow random walk.
      this.keyAge++;
      if (this.rigidOk && this.source === 'keyframe' && this.head.rms < this.refreshRms && this.keyAge >= 10) {
        const R = this.head.R, K = this.keyR;
        let tr = 0; for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) tr += R[r * 3 + c] * K[r * 3 + c];
        const angle = Math.acos(Math.max(-1, Math.min(1, (tr - 1) / 2))), dScale = Math.abs(Math.log(this.head.s / this.keyS));
        if (angle > this.refreshAngle || dScale > 0.08) {
          this.key = cur; this.keyPts.set(this.pts);
          for (let i = 0; i < n; i++) this.keySkip[i] = this.ignore[i] || this.visible[i] < 0 ? 1 : 0;
          this.keyR = R.slice(); this.keyS = this.head.s; this.keyAge = 0;
          this.stats.refreshes = (this.stats.refreshes || 0) + 1;
        }
      }
    } else {
      this.trackNormal(det, x1 - x0 - 2 * M);
      this.head.valid = false;
      // remember clean frames as references for when something covers the face
      let covered = 0; for (let i = 0; i < n; i++) covered += this.ignore[i];
      if (ref3d && det && !covered && (!this.wantRigid || this.forceRigid)) {
        const r = this.refs.length >= 8 ? this.refs.shift() : { xy: new Float32Array(2 * this.nRef), z: new Float32Array(this.nRef) };
        r.xy.set(ref3d.xy); r.xy.set(this.pts, 0); r.z.set(ref3d.z); // tracked points: the precise fused estimate
        this.refs.push(r);
      }
    }
    // last line of defence: never hand non-finite or absurd coordinates to the renderer
    for (let i = 0; i < 2 * n; i++) {
      const v = this.pts[i];
      if (!Number.isFinite(v) || v < -W || v > 2 * W) { this.reset(); return det; }
    }
    this.spare = this.pyr === this.key || this.pyr === this.home?.key ? null : this.pyr; // never recycle the keyframe's buffers
    this.pyr = cur;
    const t3 = performance.now(), ema = (k, v) => { this.stats[k] = this.stats[k] == null ? v : this.stats[k] + (v - this.stats[k]) * 0.05; };
    ema(this.rigid ? 'lkRigidAvg' : 'lkAvg', t2 - t1); ema('readAvg', t1 - t0); ema(this.rigid ? 'fitRigidAvg' : 'fitAvg', t3 - t2);
    Object.assign(this.stats, { roi: `${rw}x${rh}`, readMs: t1 - t0, lkMs: t2 - t1, rigid: this.rigid });
    return this.pts;
  }

  // Match every point's patch from keyframe K against the current frame, starting from constant velocity. The patches
  // are warped by the head's in-image rotation/scale (and foreshortening) since the keyframe, and convergence is looser
  // (KEY_EPS2): a keyframe patch never matches exactly once the head has moved a little.
  matchKey(K, cur) {
    for (let i = 0; i < 2 * this.n; i++) this.guess[i] = this.pts[i] + this.vel[i] - K.keyPts[i];
    let A = null;
    if (this.warpKey && K.keyR) {
      const R = this.head.R, Q = K.keyR, s = this.head.s, k = K.keyS;
      const m = [s * R[0], s * R[1], s * R[3], s * R[4]], q = [k * Q[0], k * Q[1], k * Q[3], k * Q[4]];
      const det = q[0] * q[3] - q[1] * q[2];
      if (Math.abs(det) > 1e-6) {
        const qi = [q[3] / det, -q[1] / det, -q[2] / det, q[0] / det];
        A = [m[0] * qi[0] + m[1] * qi[2], m[0] * qi[1] + m[1] * qi[3], m[2] * qi[0] + m[3] * qi[2], m[2] * qi[1] + m[3] * qi[3]];
      }
    }
    lucasKanade(K.key, cur, K.keyPts, this.n, this.guess, this.flow, this.q, this.r, K.keySkip, KEY_EPS2, A);
  }

  // Who to believe, in order:
  //   1. patches matched against the clean keyframe, at the points the mask leaves uncovered: ~1 px
  //   2. the same against the first keyframe (from before the hand arrived), if a later one has replaced it; then
  //      against the previous frame, for when the keyframe's look no longer fits (blur, light). That can drift, so it
  //      counts as a lock for a second at most
  //   3. the detector, if most of the face is visible. Of a half-covered face it squeezes a whole one into the part it
  //      sees, ~10 px off and jumping, so then it is only used after everything else has failed for a while
  //   4. nothing usable: coast on the last velocity, then hold still
  trackRigid(det, cur) {
    const n = this.n, hd = this.head;
    let covered = 0; for (let i = 0; i < n; i++) covered += this.ignore[i];
    const trustDet = det && covered < 0.2 * n;
    const R0 = hd.R.slice(), s0 = hd.s, t0 = hd.t.slice(), tmp = [0, 0];
    const restore = () => { hd.R.set(R0); hd.s = s0; hd.t = t0.slice(); };
    const sane = () => Number.isFinite(hd.s + hd.t[0] + hd.t[1] + hd.R[0] + hd.R[4] + hd.R[8]) && hd.s > 0.5 && hd.s < 2 &&
      Math.abs(hd.t[0] - t0[0]) < 200 && Math.abs(hd.t[1] - t0[1]) < 200;
    let m = 0;
    const add = (i, src, w, type) => { this.mIdx[m] = i; this.mXY[2 * m] = src[2 * i]; this.mXY[2 * m + 1] = src[2 * i + 1]; this.mT[m] = type; this.mW[m++] = w; };
    // Fit to the patch matches (plus, where it can be trusted, a little detector: noisy but drift-free). Accepted only
    // if the matches themselves agree on it; with a hand over most of the face, what is left is mostly the hand's edge.
    const fitMatches = () => {
      m = 0;
      let k = 0;
      for (let i = 0; i < n; i++) if (!this.ignore[i] && this.q[i] > 2 && this.r[i] < this.maxRes) { add(i, this.flow, Math.min(this.q[i], 50) / 50, 1); k++; }
      if (k < 8) return false;
      if (trustDet) for (let i = 0; i < n; i++) if (!this.ignore[i]) add(i, det, 0.25, 0);
      restore();
      if (!hd.fit(this.mIdx, this.mXY, this.mW, m) || !sane()) return false;
      const es = [];
      for (let j = 0; j < m; j++) if (this.mT[j]) { hd.project(this.mIdx[j], tmp, 0); es.push(Math.hypot(tmp[0] - this.mXY[2 * j], tmp[1] - this.mXY[2 * j + 1])); }
      es.sort((p, q) => p - q);
      const cut = Math.max(4, 3 * es[es.length >> 1]), inl = es.filter((e) => e < cut);
      hd.inliers = inl.length; hd.rms = Math.sqrt(inl.reduce((a, e) => a + e * e, 0) / Math.max(1, inl.length));
      return inl.length >= 8 && hd.rms < this.maxRms;
    };
    let source = 'keyframe', ok = fitMatches();
    if (!ok && this.home && this.home.key !== this.key) { this.matchKey(this.home, cur); ok = fitMatches(); source = 'first keyframe'; }
    if (ok) { this.verify(source === 'keyframe' ? this.keySkip : this.home.keySkip); this.chained = 0; }
    else {
      this.visible.fill(0);
      for (let i = 0; i < n; i++) this.skipNow[i] = this.ignore[i];
      lucasKanade(this.pyr, cur, this.pts, n, this.vel, this.flow, this.q, this.r, this.skipNow);
      ok = fitMatches(); source = 'previous frame'; if (ok) this.chained++;
    }
    const fitDet = (iters) => {
      let k = 0;
      for (let i = 0; i < n; i++) if (!this.ignore[i]) { this.mIdx[k] = i; this.mXY[2 * k] = det[2 * i]; this.mXY[2 * k + 1] = det[2 * i + 1]; this.mW[k++] = 1; }
      return k >= 10 && hd.fit(this.mIdx, this.mXY, this.mW, k, iters) && sane();
    };
    if (ok) {
      this.poseVel = [hd.t[0] - t0[0], hd.t[1] - t0[1]]; this.coast = 0; this.lost = 0;
      // recent peak head speed (decays over ~1 s): a shaking head is momentarily still at every turnaround
      this.peakSpeed = Math.max(Math.hypot(this.poseVel[0], this.poseVel[1]), this.peakSpeed * 0.93);
    } else {
      this.lost++;
      restore();
      if (det && (trustDet || this.lost > 15) && fitDet(6)) { this.coast = 0; source = 'detector'; }
      else {
        restore(); this.coast++; source = 'holding';
        if (this.poseVel && this.coast <= 8) { const f = 0.85 ** this.coast; hd.t[0] += this.poseVel[0] * f; hd.t[1] += this.poseVel[1] * f; }
      }
    }
    // If a detector worth trusting keeps disagreeing with the pose on the visible eye band, re-fit the pose to it
    // (a wrong lock would otherwise reinforce itself).
    if (det && trustDet) {
      const es = [];
      for (let i = 0; i < this.nEye; i++) if (!this.ignore[i]) { hd.project(i, tmp, 0); es.push(Math.hypot(tmp[0] - det[2 * i], tmp[1] - det[2 * i + 1])); }
      es.sort((p, q) => p - q);
      this.badDet = es.length >= 8 && es[es.length >> 1] > this.reanchorPx ? this.badDet + 1 : 0;
      if (this.badDet >= 3) { fitDet(8); this.badDet = 0; this.stats.reanchors = (this.stats.reanchors || 0) + 1; }
    } else this.badDet = 0;
    // Even a detector that sees half a face is not off by much more than 10 px: a pose far from it has latched onto
    // something else, most likely the hand.
    if (det) {
      const es = [], eye = Math.hypot(det[0] - det[2 * EYE_L0], det[1] - det[2 * EYE_L0 + 1]);
      for (let i = 0; i < this.nEye; i++) { hd.project(i, tmp, 0); es.push(Math.hypot(tmp[0] - det[2 * i], tmp[1] - det[2 * i + 1])); }
      es.sort((p, q) => p - q);
      this.farDet = es[es.length >> 1] > 0.2 * eye ? this.farDet + 1 : 0;
      if (this.farDet >= 6) { restore(); if (fitDet(8)) { this.farDet = 0; this.key = this.home.key; Object.assign(this, { keyPts: this.home.keyPts.slice(), keySkip: this.home.keySkip.slice(), keyR: this.home.keyR, keyS: this.home.keyS, keyAge: 0 }); this.stats.reanchors = (this.stats.reanchors || 0) + 1; } }
    }
    this.stats.inliers = hd.inliers; this.stats.rms = hd.rms; this.stats.measurements = m; this.stats.source = source;
    this.rigidOk = ok && this.chained < 30; this.source = source;
    // Unsure = the pose has only been extrapolated for a while and is probably wrong by now: the head was moving
    // (holding a still head's pose is accurate), or there has been no usable information for two seconds.
    this.unsure = this.coast > (this.peakSpeed > 1.5 ? 8 : 60);
    for (let i = 0; i < n; i++) {
      const px = this.pts[2 * i], py = this.pts[2 * i + 1];
      hd.project(i, this.pts, 2 * i);
      this.vel[2 * i] = this.pts[2 * i] - px; this.vel[2 * i + 1] = this.pts[2 * i + 1] - py;
    }
    for (let i = 0; i < this.nRef; i++) hd.project(i, this.refPts, 2 * i);
  }

  // Points whose patch still looks as it did in the clean keyframe, right where the head pose puts them, are visible
  // face, whatever the segmenter says (this.visible: 1 seen, -1 not seen, 0 can't tell: no texture or no keyframe patch).
  verify(skip) {
    const p = [0, 0];
    for (let i = 0; i < this.n; i++) {
      if (skip[i] || this.q[i] <= 2) { this.visible[i] = skip[i] ? 0 : this.r[i] > 1e8 ? 0 : -1; continue; }
      this.head.project(i, p, 0);
      this.visible[i] = this.r[i] < 10 && Math.hypot(p[0] - this.flow[2 * i], p[1] - this.flow[2 * i + 1]) < 3 ? 1 : -1;
    }
  }

  // Robust (IRLS, Huber) affine fit of the flow over points [a, b), leaving out bad and covered points.
  groupAffine(a, b) {
    let visible = 0;
    for (let i = a; i < b; i++) visible += !this.ignore[i];
    const skip = (i) => this.q[i] <= 2 || this.r[i] >= 25 || (visible >= 8 && this.ignore[i]);
    const w = this.w;
    w.fill(0);
    for (let i = a; i < b; i++) w[i] = skip(i) ? 0 : Math.min(this.q[i], 50);
    let Aff = null;
    for (let it = 0; it < 3; it++) {
      Aff = fitAffine(this.pts, this.flow, w, this.n);
      if (!Aff) break;
      for (let i = a; i < b; i++) {
        if (skip(i)) { w[i] = 0; continue; }
        const x = this.pts[2 * i], y = this.pts[2 * i + 1];
        const ex = Aff[0] * x + Aff[1] * y + Aff[4] - this.flow[2 * i], ey = Aff[2] * x + Aff[3] * y + Aff[5] - this.flow[2 * i + 1];
        const e = Math.hypot(ex, ey);
        w[i] = Math.min(this.q[i], 50) * (e < 0.5 ? 1 : 0.5 / e); // texture strength x Huber(0.5 px)
      }
    }
    return { Aff, skip, visible };
  }

  trackNormal(det, bandW) {
    const n = this.n, pred = this.flow;
    let outliers = 0, visible = 0;
    // robust affine motion model per group (eye band, head anchors): rejects bad individual flows; covered
    // points are left out of the fit (unless that would leave too few) and follow the model
    for (const [a, b] of [[0, this.nEye], [this.nEye, n]]) {
      if (b <= a) continue;
      const g = this.groupAffine(a, b);
      if (a === 0) visible = g.visible;
      if (!g.Aff) continue;
      const Aff = g.Aff;
      // prediction: own flow if consistent with the model (allows non-rigid motion like brows), else model
      for (let i = a; i < b; i++) {
        const x = this.pts[2 * i], y = this.pts[2 * i + 1];
        const mx = Aff[0] * x + Aff[1] * y + Aff[4], my = Aff[2] * x + Aff[3] * y + Aff[5];
        const bad = this.mode === 'affine' || g.skip(i) || Math.hypot(pred[2 * i] - mx, pred[2 * i + 1] - my) > 3;
        if (bad) { pred[2 * i] = mx; pred[2 * i + 1] = my; outliers++; }
      }
    }
    // complementary filter with the detector
    let alpha = this.alpha, med = 0;
    const hide = (i) => visible >= 8 && this.ignore[i];
    if (det) {
      // judged on visible eye-band points only: under a hand the detector's landmarks are guesses
      const errs = [];
      for (let i = 0; i < this.nEye; i++) if (!hide(i)) errs.push(Math.hypot(det[2 * i] - pred[2 * i], det[2 * i + 1] - pred[2 * i + 1]));
      med = errs.sort((p, q) => p - q)[errs.length >> 1];
      if (med > this.snapPx) alpha = 1; // lost track: re-sync to the detector
    } else alpha = 0;
    // Per point: small detector/prediction disagreements are detector noise -> heavy filtering (alpha);
    // large ones are real non-rigid motion (brows, cheeks) -> follow the detector quickly.
    const sigma = Math.max(1.5, this.sigmaFrac * bandW);
    for (let i = 0; i < n; i++) {
      let a = alpha;
      if (det && alpha < 1) {
        const e = Math.hypot(det[2 * i] - pred[2 * i], det[2 * i + 1] - pred[2 * i + 1]) / sigma;
        a = alpha + (1 - alpha) * (1 - Math.exp(-0.5 * e * e));
      }
      for (let k = 2 * i; k < 2 * i + 2; k++) {
        const p = det ? pred[k] + a * (det[k] - pred[k]) : pred[k];
        this.vel[k] = p - this.pts[k];
        this.pts[k] = p;
      }
    }
    Object.assign(this.stats, { outliers, med, alpha });
  }
}
