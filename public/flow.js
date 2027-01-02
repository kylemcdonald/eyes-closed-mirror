// Frame-to-frame point tracking: pyramidal Lucas-Kanade (Bouguet) on a grayscale ROI, plus a fused tracker
// that combines optical flow (zero lag, very low jitter, but drifts) with per-frame landmark detection
// (no drift, but noisy) as a complementary filter.

import { free } from './memory.js';
const LEVELS = 4;     // pyramid levels: 1, 1/2, 1/4, 1/8
export let HW = 8;    // LK window half-size -> 17x17
const MAX_ITER = 12;
const PRESERVE = 2;

// ---------------------------------------------------------------- grayscale pyramid of a region of the frame
// A small change in face size changes the crop dimensions. Reuse the
// storage across those changes instead of reallocating every level.
function levelData(old, size) {
  if (old?.length === size) return old;
  if (old && old.buffer.byteLength >= size * 4) return new Float32Array(old.buffer, 0, size);
  const capacity = Math.ceil(size / 4096) * 4096;
  return new Float32Array(new ArrayBuffer(4 * capacity), 0, size);
}
export function buildPyramid(rgba, w, h, x0, y0, reuse) {
  const levels = [];
  const g = levelData(reuse?.levels[0]?.data, w * h);
  // Keep contrast in saturated light. Standard luma throws away most of
  // the texture when a single colour channel carries nearly all the detail.
  for (let i = 0, j = 0; i < w * h; i++, j += 4) {
    const r = rgba[j], green = rgba[j + 1], b = rgba[j + 2];
    g[i] = Math.max(0.299 * r + 0.587 * green + 0.114 * b, 0.72 * Math.max(r, green, b));
  }
  levels.push({ data: g, w, h });
  for (let L = 1; L < LEVELS; L++) {
    const src = levels[L - 1];
    const nw = src.w >> 1, nh = src.h >> 1;
    const d = levelData(reuse?.levels[L]?.data, nw * nh);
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
  return { levels, x0, y0, w, h };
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

// Fill `out` with the (2hw+1)^2 window of a level centred at (x, y), bilinear.
// Every pixel of a window shares the same sub-pixel fraction, so the weights are computed once; only windows
// that touch the border take the slow clamped path.
function sampleWin(l, x, y, out, hw) {
  const d = l.data;
  const w = l.w, h = l.h;
  const ix = Math.floor(x), iy = Math.floor(y);
  if (ix - hw < 0 || iy - hw < 0 || ix + hw + 1 > w - 1 || iy + hw + 1 > h - 1) {
    let k = 0;
    for (let wy = -hw; wy <= hw; wy++) for (let wx = -hw; wx <= hw; wx++) out[k++] = sample(l, x + wx, y + wy);
    return;
  }
  const fx = x - ix, fy = y - iy;
  const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
  let k = 0;
  for (let wy = -hw; wy <= hw; wy++) {
    let i = (iy + wy) * w + ix - hw;
    for (let wx = -hw; wx <= hw; wx++, i++) out[k++] = w00 * d[i] + w10 * d[i + 1] + w01 * d[i + w] + w11 * d[i + w + 1];
  }
}

// Every keyframe patch has the same projected rotation and scale.
// Compute the offsets once for the whole search, across pyramid levels.
function prepareWarp(A) {
  let k = 0;
  for (let y = -HW; y <= HW; y++) for (let x = -HW; x <= HW; x++, k++) {
    offsetX[k] = A[0] * x + A[1] * y;
    offsetY[k] = A[2] * x + A[3] * y;
  }
  extentX = HW * (Math.abs(A[0]) + Math.abs(A[1])) + 1;
  extentY = HW * (Math.abs(A[2]) + Math.abs(A[3])) + 1;
}

function sampleWarp(l, x, y, out) {
  const w = l.w, d = l.data;
  if (x < extentX || y < extentY || x + extentX >= w - 1 || y + extentY >= l.h - 1) {
    for (let k = 0; k < N_WIN; k++) out[k] = sample(l, x + offsetX[k], y + offsetY[k]);
    return;
  }
  for (let k = 0; k < N_WIN; k++) {
    const px = x + offsetX[k], py = y + offsetY[k];
    const ix = px | 0, iy = py | 0, fx = px - ix, fy = py - iy, i = iy * w + ix;
    const top = d[i] + (d[i + 1] - d[i]) * fx, bot = d[i + w] + (d[i + w + 1] - d[i + w]) * fx;
    out[k] = top + (bot - top) * fy;
  }
}

let N_WIN, scratch, J, gradX, gradY, offsetX, offsetY, extentX, extentY;
export function setWindow(hw) {
  HW = hw;
  N_WIN = (2 * HW + 1) ** 2;
  scratch = newPatch();
  J = new Float32Array(N_WIN);
  offsetX = new Float64Array(N_WIN); offsetY = new Float64Array(N_WIN);
  gradX = { data: new Float32Array((2 * HW + 2) ** 2) };
  gradY = { data: new Float32Array((2 * HW + 2) ** 2) };
}
setWindow(HW);

function newPatch() {
  return { T: new Float32Array(N_WIN), GX: new Float32Array(N_WIN), GY: new Float32Array(N_WIN) };
}

// The clean keyframe is matched many times. Its pixels, gradients and
// normal equations are fixed until the keyframe or window changes.
// Previous-frame flow uses a single shared workspace instead.
function templateAt(P, x0, y0, index) {
  let patch = scratch;
  if (index >= 0) {
    const patches = P.patches ??= [];
    patch = patches[index];
    if (!patch || patch.T.length !== N_WIN) patch = patches[index] = newPatch();
    else if (patch.x === x0 && patch.y === y0) return patch;
    patch.x = x0; patch.y = y0;
  }
  const { T, GX, GY } = patch;
  // Differentiate only the source pixels this patch samples, plus
  // the extra row/column for interpolation. At a frame edge retain
  // the one-sided derivatives, even if the rest of the patch is clipped.
  const { w, h, data } = P;
  const x1 = Math.max(0, Math.min(w - 2, Math.floor(x0) - HW));
  const y1 = Math.max(0, Math.min(h - 2, Math.floor(y0) - HW));
  const cols = gradX.w = gradY.w = Math.min(2 * HW + 2, w - x1);
  const rows = gradX.h = gradY.h = Math.min(2 * HW + 2, h - y1);
  for (let y = 0, j = 0; y < rows; y++) {
    const up = y + y1 > 0 ? w : 0, down = y + y1 < h - 1 ? w : 0;
    const sy = up && down ? 0.5 : 1;
    let i = (y + y1) * w + x1;
    for (let x = x1; x < x1 + cols; x++, i++, j++) {
      gradX.data[j] = x === 0 ? data[i + 1] - data[i] : x === w - 1 ? data[i] - data[i - 1] : 0.5 * (data[i + 1] - data[i - 1]);
      gradY.data[j] = sy * (data[i + down] - data[i - up]);
    }
  }
  sampleWin(P, x0, y0, T, HW);
  sampleWin(gradX, x0 - x1, y0 - y1, GX, HW);
  sampleWin(gradY, x0 - x1, y0 - y1, GY, HW);
  let g11 = 0, g12 = 0, g22 = 0, sumX = 0, sumY = 0;
  for (let k = 0; k < N_WIN; k++) {
    const ix = GX[k], iy = GY[k];
    g11 += ix * ix; g12 += ix * iy; g22 += iy * iy;
    sumX += ix; sumY += iy;
  }
  const det = g11 * g22 - g12 * g12;
  patch.g11 = g11; patch.g12 = g12; patch.g22 = g22;
  patch.sumX = sumX; patch.sumY = sumY; patch.det = det;
  const tr = g11 + g22;
  patch.minEig = (tr - Math.sqrt(Math.max(0, tr * tr - 4 * det))) / (2 * N_WIN);
  return patch;
}

// Track n points (frame pixel coords in `pts`) from pyramid `prev` to `cur`.
// guess: optional initial displacement per point. Writes positions to `out`, and per point
// quality (min eigenvalue of the structure tensor per pixel, 0 = failed) and residual (mean |dI|).
// warp: optional 2x2 linear map from the previous (template) image to the current one, e.g. the head's rotation
// and scale since a keyframe; the template window is matched against the correspondingly warped current window.
// corr: normalized texture correlation at the finest level. A skipped patch
// is invalidated unless marked PRESERVE when combining two keyframes.
export function lucasKanade(prev, cur, pts, n, guess, out, quality, residual, skip = null, eps2 = 1e-4, warp = null, corr = null, levels = LEVELS) {
  if (warp) prepareWarp(warp);
  for (let i = 0; i < n; i++) {
    if (skip?.[i] === PRESERVE) continue;
    if (corr) corr[i] = 0;
    if (skip?.[i]) { quality[i] = 0; residual[i] = 1e9; continue; }
    const px = pts[2 * i], py = pts[2 * i + 1];
    // Outside the picture there is only its edge, repeated: that matches itself and says the face isn't moving.
    if (px < prev.x0 || py < prev.y0 || px > prev.x0 + prev.w - 1 || py > prev.y0 + prev.h - 1) { out[2 * i] = px; out[2 * i + 1] = py; quality[i] = 0; residual[i] = 1e9; continue; }
    let gx = guess ? guess[2 * i] / (1 << (levels - 1)) : 0;
    let gy = guess ? guess[2 * i + 1] / (1 << (levels - 1)) : 0;
    let ok = true, minEig = 0, res = 0;
    for (let L = levels - 1; L >= 0; L--) {
      const s = 1 / (1 << L);
      const P = prev.levels[L], C = cur.levels[L];
      // Each pyramid pixel is centred on the block of pixels averaged into it.
      const ux = (px - prev.x0 + 0.5) * s - 0.5, uy = (py - prev.y0 + 0.5) * s - 0.5;
      const ox = (prev.x0 - cur.x0) * s, oy = (prev.y0 - cur.y0) * s;
      const patch = templateAt(P, ux, uy, warp ? i : -1);
      const { T, GX, GY, g11, g12, g22, sumX, sumY, det } = patch;
      if (det < 1e-6) { ok = false; break; }
      if (L === 0) minEig = patch.minEig;
      let k;
      let vx = 0, vy = 0, off = 0;
      for (let it = 0; it < MAX_ITER; it++) {
        let bx = 0, by = 0, sum = 0;
        const cx = ux + gx + vx + ox, cy = uy + gy + vy + oy;
        if (warp) sampleWarp(C, cx, cy, J); else sampleWin(C, cx, cy, J, HW);
        // Factor the mean brightness offset out of the dot products so
        // each iteration reads the current patch only once.
        for (k = 0; k < N_WIN; k++) {
          const diff = T[k] - J[k];
          bx += diff * GX[k]; by += diff * GY[k]; sum += diff;
        }
        off = sum / N_WIN;
        bx -= off * sumX; by -= off * sumY;
        const ex = (g22 * bx - g12 * by) / det, ey = (g11 * by - g12 * bx) / det;
        // the step is in template coordinates; map it into the current image
        if (warp) { vx += warp[0] * ex + warp[1] * ey; vy += warp[2] * ex + warp[3] * ey; } else { vx += ex; vy += ey; }
        if (ex * ex + ey * ey < eps2) break;
      }
      if (L > 0) { gx = 2 * (gx + vx); gy = 2 * (gy + vy); } else { gx += vx; gy += vy; }
      // Only the final full-resolution residual is used for rejection.
      if (L === 0) {
        for (k = 0; k < N_WIN; k++) res += Math.abs(T[k] - J[k] - off);
        res /= N_WIN;
        if (corr) {
          let tt = 0, tj = 0, jj = 0, st = 0, sj = 0;
          for (k = 0; k < N_WIN; k++) {
            const a = T[k], b = J[k];
            tt += a * a; tj += a * b; jj += b * b; st += a; sj += b;
          }
          const energy = (tt - st * st / N_WIN) * (jj - sj * sj / N_WIN);
          corr[i] = (tj - st * sj / N_WIN) / Math.sqrt(Math.max(1, energy));
        }
      }
    }
    out[2 * i] = px + gx; out[2 * i + 1] = py + gy;
    if (px + gx < cur.x0 || py + gy < cur.y0 || px + gx > cur.x0 + cur.w - 1 || py + gy > cur.y0 + cur.h - 1) ok = false;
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

// Closing the eyes also moves the detector's "stable" corner landmarks.
// Match the unchanged skin above and below the eyes once, at edit time.
// Return null when the two photos don't support a shared transform.
export function registerEdit(before, after, corners) {
  const size = before.w;
  const [left, right] = corners;
  const dx = right[0] - left[0], dy = right[1] - left[1];
  const span = Math.hypot(dx, dy) * size;
  if (span < 5 * HW) return null;
  const points = [];
  for (let i = -6; i <= 6; i++) {
    for (const v of [-0.35, -0.21, 0.19, 0.33, 0.47]) {
      const u = 0.5 + i / 10;
      const x = size * (left[0] + u * dx - v * dy);
      const y = size * (left[1] + u * dy + v * dx);
      if (Math.min(x, y, size - x, size - y) > HW) points.push(x, y);
    }
  }
  const n = points.length / 2, dst = new Float32Array(points.length);
  const quality = new Float32Array(n), err = new Float32Array(n), corr = new Float32Array(n);
  lucasKanade(before, after, points, n, null, dst, quality, err, null, 1e-4, null, corr, 3);
  const weights = corr.map((r, i) => r > 0.8 && quality[i] > 1 && err[i] < 14 ? 1 : 0);
  let fit;
  for (const tol of [0.06, 0.035, 0.025]) {
    fit = fitAffine(points, dst, weights, n);
    if (!fit) return null;
    const [a, b, c, d, tx, ty] = fit;
    let count = 0;
    for (let i = 0; i < n; i++) if (weights[i]) {
      const x = points[2 * i], y = points[2 * i + 1];
      const dist = Math.hypot(a * x + b * y + tx - dst[2 * i], c * x + d * y + ty - dst[2 * i + 1]);
      if (dist > tol * span) weights[i] = 0;
      else count++;
    }
    if (count < 12) return null;
  }
  const [a, b, c, d, tx, ty] = fit;
  if (Math.hypot(a - 1, b, c, d - 1) > 0.12) return null;
  return ([x, y]) => [a * x + b * y + tx / size, c * x + d * y + ty / size];
}

// The same region of the picture, `by` times halved: a face right in front of the camera is blurred and moves far from one frame to the next.
// Frame px (x, y) is ((x + 0.5) / 2^by - 0.5) in it.
function smaller(pyr, by) {
  if (!by) return pyr;
  if (pyr.small?.by === by) return pyr.small;
  const levels = pyr.levels.slice(by), f = 1 << by;
  while (levels.length < LEVELS) {
    const S = levels.at(-1), w = S.w >> 1, h = S.h >> 1, data = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = 2 * y * S.w + 2 * x; data[y * w + x] = 0.25 * (S.data[i] + S.data[i + 1] + S.data[i + S.w] + S.data[i + S.w + 1]); }
    levels.push({ data, w, h });
  }
  return (pyr.small = { by, levels, x0: pyr.x0 / f, y0: pyr.y0 / f, w: levels[0].w, h: levels[0].h });
}

// The places in a region of the picture that flow can hold on to, at most one in each cell of a grid: corners and hairs, not smooth skin.
// inside(x, y): may it be here? Returns [x, y, ...] in frame px.
export function corners(pyr, inside, cells = 12, step = 2) {
  const P = pyr.levels[step], f = 1 << step, half = f / 2 - 0.5, { w, h, data } = P, out = [], cw = Math.max(3, Math.floor((w - 6) / cells)), ch = Math.max(3, Math.floor((h - 6) / cells));
  for (let cy = 3; cy + ch <= h - 3; cy += ch) for (let cx = 3; cx + cw <= w - 3; cx += cw) {
    let best = 6, bx = 0, by = 0;
    for (let y = cy; y < cy + ch; y += 2) for (let x = cx; x < cx + cw; x += 2) {
      let a = 0, b = 0, c = 0;
      for (let v = -2; v <= 2; v++) for (let u = -2, i = (y + v) * w + x - 2; u <= 2; u++, i++) { const gx = data[i + 1] - data[i - 1], gy = data[i + w] - data[i - w]; a += gx * gx; b += gx * gy; c += gy * gy; }
      const e = (a + c - Math.sqrt((a - c) ** 2 + 4 * b * b)) / 200; // the smaller eigenvalue per pixel, for half the difference
      if (e > best && inside(pyr.x0 + f * x + half, pyr.y0 + f * y + half)) { best = e; bx = x; by = y; }
    }
    if (best > 6) out.push(pyr.x0 + f * bx + half, pyr.y0 + f * by + half);
  }
  return out;
}
// Turn, size and shift together, [a, b, x, y]: x' = a x - b y + x, y' = b x + a y + y, from points that don't all tell the truth. Null when
// fewer than `least` or less than `share` of them agree.
export function similarity(from, to, good, n, least = 12, share = 0.5) {
  const w = new Float64Array(n), e = new Float64Array(n); let fit = null, all = 0, cut = Infinity; for (let i = 0; i < n; i++) if (good[i]) { w[i] = 1; all++; }
  if (all < least) return null;
  for (let it = 0; it < 8; it++) {
    let s = 0, px = 0, py = 0, qx = 0, qy = 0; for (let i = 0; i < n; i++) if (w[i]) { s += w[i]; px += w[i] * from[2 * i]; py += w[i] * from[2 * i + 1]; qx += w[i] * to[2 * i]; qy += w[i] * to[2 * i + 1]; }
    if (!(s > 3)) return null; px /= s; py /= s; qx /= s; qy /= s;
    let c = 0, d = 0, r = 0; for (let i = 0; i < n; i++) if (w[i]) { const x = from[2 * i] - px, y = from[2 * i + 1] - py, u = to[2 * i] - qx, v = to[2 * i + 1] - qy; c += w[i] * (x * u + y * v); d += w[i] * (x * v - y * u); r += w[i] * (x * x + y * y); }
    if (!(r > 1)) return null; const a = c / r, b = d / r; fit = [a, b, qx - a * px + b * py, qy - b * px - a * py];
    const es = []; for (let i = 0; i < n; i++) if (good[i]) { e[i] = Math.hypot(a * from[2 * i] - b * from[2 * i + 1] + fit[2] - to[2 * i], b * from[2 * i] + a * from[2 * i + 1] + fit[3] - to[2 * i + 1]); es.push(e[i]); }
    es.sort((p, q) => p - q); cut = Math.max(1.5, 3 * es[es.length >> 1]); for (let i = 0; i < n; i++) w[i] = good[i] && e[i] < cut ? (1 - (e[i] / cut) ** 2) ** 2 : 0;
  }
  let count = 0, sum = 0; for (let i = 0; i < n; i++) if (good[i] && e[i] < Math.min(cut, 3)) { count++; sum += e[i] ** 2; }
  return count >= least && count >= share * all ? Object.assign(fit, { count, rms: Math.sqrt(sum / count) }) : null;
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
// tracked only to hold the head pose. The rest of the face mesh is projected
// by the same pose for self-occlusion.
//
// Normal tracking uses robust affine flow and individual landmark corrections.
// Under occlusion the head pose constrains both eyes, including a hidden one.
// Reliable patches steer the motion. Detector corrections are bounded and
// have less influence where a hand makes the landmarks unreliable.
const EYE_L0 = 31; // index of the other eye's outer corner in STABLE (index 0 is the first eye's)
// where to look for a lost head, in distances between the eyes: where it was, then in three rings
const PLACES = [[0, 0], ...[0.22, 0.44, 0.66].flatMap((d) => [0, 1, 2, 3, 4, 5, 6, 7].map((k) => [d * Math.cos(k * Math.PI / 4), d * Math.sin(k * Math.PI / 4)]))];

export class FusedTracker {
  constructor(n, nEye = n, nRef = n) {
    this.n = n; this.nEye = nEye; this.nRef = nRef;
    this.pts = null;                       // current fused estimate (frame px)
    this.vel = new Float32Array(2 * n);    // last per-point displacement, used as LK initial guess
    this.flow = new Float32Array(2 * n);
    this.q = new Float32Array(n); this.r = new Float32Array(n); this.w = new Float32Array(n);
    this.corr = new Float32Array(n);
    this.ignore = new Uint8Array(n);       // 1 = point is covered (e.g. by a hand): its flow follows the occluder
    this.pyr = null; this.spare = null; this.retired = null;
    this.alpha = 0.1;    // detector weight per frame for small (noise-level) disagreements
    this.sigmaFrac = 0.012; // disagreement scale (fraction of eye-band width) above which the detector takes over
    this.snapPx = 12;    // if detection and prediction disagree by more than this (median), re-sync
    this.mode = 'affine'; // 'affine': all points follow one robust affine fit of the flow; 'points': per-point flow
    this.head = new RigidHead(nRef);
    this.bare = 0;         // frames in a row without anything in front of the face
    this.rigidOn = true;   // allow rigid mode at all (?rigid=0 turns it off for comparisons)
    this.wantRigid = false; // set by the caller each frame
    this.rigid = false; this.clearFrames = 0;
    this.reference = null; // recent clean reference shape and its pixels
    this.refPts = new Float32Array(2 * nRef); // all reference points projected by the head pose (rigid mode)
    this.key = null; this.keyPts = new Float32Array(2 * n); this.keySkip = new Uint8Array(n); this.skipNow = new Uint8Array(n); this.guess = new Float32Array(2 * n);
    this.badDet = 0; this.maxRms = 3.5; this.search = 4; this.place = 0; this.sure = this.trail = null; this.maxRes = 15; this.refreshRms = 2; this.refreshAngle = 0.1; this.reanchorPx = 8; this.warpKey = true;
    this.mIdx = new Int32Array(3 * n); this.mXY = new Float32Array(6 * n); this.mW = new Float32Array(3 * n); this.mT = new Uint8Array(3 * n);
    this.visible = new Int8Array(n); this.farDet = 0; this.chained = 0; this.home = null; this.source = '';
    this.poseVel = null; this.coast = 0; this.eyeCover = 0; this.anchor = null;
    this.stats = {};
  }
  reset() {
    this.pts = this.pyr = this.key = this.home = this.reference = this.retired = this.seen = null;
    this.rigid = this.rigidOk = this.head.valid = false;
    this.visible.fill(0);
  }

  // The segmenter runs after tracking. Save the shape with the same frame's
  // pixels only once the caller has checked that mask.
  remember(ref3d, must = false) {
    if (!this.pyr || !this.pts || this.rigid || (this.suspect && !must) || (this.reference && this.age % 5)) return;
    const r = this.reference ??= { xy: new Float32Array(2 * this.nRef), z: new Float32Array(this.nRef) };
    r.xy.set(ref3d.xy); r.xy.set(this.pts); r.z.set(ref3d.z);
    // Pinning the current frame takes one buffer out of circulation.
    // Return the old reference in its place on the next rotation.
    if (r.pyr !== this.pyr) this.retired = r.pyr;
    r.pyr = this.pyr;
  }

  // ctx: 2D context holding the current frame. det: detected points (frame px, n of them) or null.
  update(ctx, W, H, det, useFlow = true) {
    const n = this.n;
    if (!useFlow) {
      this.reset();
      this.pts = det ? det.slice() : null;
      return this.pts;
    }
    const ref = this.pts || det;
    if (!ref) return null;
    // ROI: bbox of current points + margin for motion and the LK window at the coarsest level.
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (let i = 0; i < n; i++) {
      const x = ref[2 * i], y = ref[2 * i + 1];
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
    }
    this.frame = { w: W, h: H };
    const bandW = x1 - x0, M = 64 + 0.25 * bandW;
    const A = 1 << (LEVELS - 1); // align ROI to the coarsest pixel grid so pyramids line up between frames
    x0 = Math.max(0, Math.floor((x0 - M) / A) * A); y0 = Math.max(0, Math.floor((y0 - M) / A) * A);
    x1 = Math.min(Math.floor(W / A) * A, Math.ceil((x1 + M) / A) * A); y1 = Math.min(Math.floor(H / A) * A, Math.ceil((y1 + M) / A) * A);
    const rw = x1 - x0, rh = y1 - y0;
    if (rw < 32 || rh < 32) { this.reset(); return det; }
    const t0 = performance.now();
    const img = ctx.getImageData(x0, y0, rw, rh);
    const cur = buildPyramid(img.data, rw, rh, x0, y0, this.spare);
    free(this.seen?.rgba);
    this.seen = { rgba: img.data, w: rw, h: rh, x0, y0 }; // this frame in colour around the eyes, for nose.js
    const t1 = performance.now();

    if (!this.pts || !this.pyr) {
      if (!det) return null;
      this.pts = det.slice(); this.vel.fill(0); this.age = 0; this.suspect = false;
      this.spare = this.pyr; this.pyr = cur;
      return this.pts;
    }

    this.age++;
    if (this.rigid) {
      this.clearFrames = this.wantRigid ? 0 : this.clearFrames + 1;
      if (this.clearFrames >= 6 && det) { this.rigid = this.rigidOk = false; this.key = this.home = this.sure = this.trail = null; }
    }
    // Enter the head lock before matching, so the very first match also uses a clean frame.
    if (this.rigidOn && this.wantRigid && !this.rigid && this.reference) {
      const r = this.reference;
      this.head.setReference(r.xy, r.z);
      // align it to the current (previous-frame) positions of the uncovered points; the reference may be old
      let k = 0;
      for (let i = 0; i < n; i++) if (!this.ignore[i]) { this.mIdx[k] = i; this.mXY[2 * k] = this.pts[2 * i]; this.mXY[2 * k + 1] = this.pts[2 * i + 1]; this.mW[k++] = 1; }
      this.head.fit(this.mIdx, this.mXY, this.mW, k, 10);
      this.rigid = this.held = true; this.adrift = false; this.clearFrames = 0; this.badDet = 0; this.coast = 0; this.farDet = 0; this.chained = 0; this.visible.fill(0);
      // head velocity so far: the mean motion of the tracked points over the last frame
      let vx = 0, vy = 0; for (let i = 0; i < n; i++) { vx += this.vel[2 * i]; vy += this.vel[2 * i + 1]; }
      this.poseVel = [vx / n, vy / n];
      // Use the actual pixels from the saved shape. Even the last frame before
      // the mask fires may already contain a finger. Matching the whole clean
      // reference also lets us find an eye as soon as it emerges.
      this.key = r.pyr; this.keySkip.fill(0); this.keyPts.set(r.xy.subarray(0, 2 * n));
      this.keyR = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]); this.keyS = 1; this.keyAge = 0;
      this.home = { key: this.key, keyPts: this.keyPts.slice(), keySkip: this.keySkip.slice(), keyR: this.keyR, keyS: this.keyS };
      this.sure = this.trail = null;
    }
    // Match against a keyframe under occlusion, otherwise against the previous frame.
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
      this.trackNormal(det, bandW);
      this.head.valid = false;
    }
    // last line of defence: never hand non-finite or absurd coordinates to the renderer
    for (let i = 0; i < 2 * n; i++) {
      const v = this.pts[i];
      if (!Number.isFinite(v) || Math.abs(v) > 4 * Math.max(W, H)) { this.reset(); return det; }
    }
    // Keep active references out of the reusable pyramid buffers.
    const saved = this.pyr === this.key || this.pyr === this.home?.key || this.pyr === this.reference?.pyr || this.pyr === this.anchor?.pyr;
    this.spare = saved ? this.retired : this.pyr;
    this.retired = null;
    this.pyr = cur;
    const t3 = performance.now(), ema = (k, v) => { this.stats[k] = this.stats[k] == null ? v : this.stats[k] + (v - this.stats[k]) * 0.05; };
    ema(this.rigid ? 'lkRigidAvg' : 'lkAvg', t2 - t1); ema('readAvg', t1 - t0); ema(this.rigid ? 'fitRigidAvg' : 'fitAvg', t3 - t2);
    Object.assign(this.stats, { roi: `${rw}x${rh}`, readMs: t1 - t0, lkMs: t2 - t1, rigid: this.rigid });
    return this.pts;
  }

  // Match every point's patch from keyframe K against the current frame, starting from constant velocity. The patches
  // are warped by the head's in-image rotation/scale (and foreshortening) since the keyframe, and convergence is looser
  // (KEY_EPS2): a keyframe patch never matches exactly once the head has moved a little.
  matchKey(K, cur, skip = K.keySkip) {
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
    // The pose predicts most of the displacement already. A very coarse
    // search window here includes the moving hand even for an uncovered eye.
    lucasKanade(K.key, cur, K.keyPts, this.n, this.guess, this.flow, this.q, this.r, skip, KEY_EPS2, A, this.corr, 3);
    if (K === this && this.home.key !== this.key) {
      // Keep a template for each point. After an occluded refresh use the
      // original for patches we couldn't learn, even under the old mask.
      for (let i = 0; i < this.n; i++) this.skipNow[i] = this.keySkip[i] ? 0 : PRESERVE;
      this.matchKey(this.home, cur, this.skipNow);
    }
  }

  // Try the current and original keyframes, then the previous frame.
  // Only the first two give absolute positions. Chained flow is useful
  // through changes of pose or lighting but accumulates drift.
  trackRigid(det, cur) {
    const n = this.n, hd = this.head;
    let covered = 0; for (let i = 0; i < n; i++) covered += this.ignore[i];
    const trustDet = det && covered < 0.2 * n;
    // Nothing is in front of the face, and hasn't been for a moment. A point or two on the jaw always count as covered: by the neck.
    this.bare = this.eyeCover < 0.02 && covered < 0.06 * n ? this.bare + 1 : 0;
    // A face right in front of the camera is too large for the hand mask, which takes parts of it for a hand.
    const close = this.close = this.nearby(), bare = close || (this.eyeCover < 0.02 && covered < 0.06 * n), clear = trustDet && this.bare > 3;
    const R0 = hd.R.slice(), s0 = hd.s, t0 = hd.t.slice(), tmp = [0, 0];
    const restore = () => { hd.R.set(R0); hd.s = s0; hd.t = t0.slice(); };
    // How much larger or smaller than in the clean picture the head can be. Coming right up to the camera makes it five times as large;
    // a few patches beside a hand must not.
    const [small, big] = bare ? [0.1, 10] : [Math.min(0.5, 0.8 * s0), Math.max(2, 1.25 * s0)];
    const sane = (relocated = false) => Number.isFinite(hd.s + hd.t[0] + hd.t[1] + hd.R[0] + hd.R[4] + hd.R[8]) && hd.s > small && hd.s < big &&
      (relocated || (Math.abs(hd.t[0] - t0[0]) < 200 && Math.abs(hd.t[1] - t0[1]) < 200));
    let m = 0;
    const add = (i, src, w, type) => { this.mIdx[m] = i; this.mXY[2 * m] = src[2 * i]; this.mXY[2 * m + 1] = src[2 * i + 1]; this.mT[m] = type; this.mW[m++] = w; };
    // Fit to the patch matches (plus, where it can be trusted, a little detector: noisy but drift-free). Accepted only
    // if the matches themselves agree on it; with a hand over most of the face, what is left is mostly the hand's edge.
    const fitMatches = (clean) => {
      m = 0;
      let k = 0;
      for (let i = 0; i < n; i++) {
        if (this.q[i] <= 2 || this.r[i] >= this.maxRes || this.corr[i] < 0.55) continue;
        // At a moving mask edge, strong clean texture can be back a frame
        // before the segmenter sees it. Never relax the mask for chained flow.
        if (this.ignore[i] && (!clean || this.corr[i] < 0.9 || this.r[i] > 8)) continue;
        add(i, this.flow, Math.min(this.q[i], 50) / 50 * this.corr[i] ** 2, 1);
        k++;
      }
      if (k < 4) return false;
      // Chained motions and jumps between sources are especially prone to
      // slowly changing scale when only one side of the face is visible.
      const prior = Math.max(0, 24 - k) / n + (clean && !this.chained ? 0 : 0.06 + 0.7 * covered / n);
      if (prior > 0) {
        // When all the evidence is on a sliver of face, a free 6-DOF fit
        // magnifies a small local error into a large swing of the other eye.
        // Use the consensus translation as a weak prior on the hidden side.
        const dx = [], dy = [];
        for (let j = 0; j < k; j++) {
          const i = this.mIdx[j];
          dx.push(this.flow[2 * i] - this.pts[2 * i]);
          dy.push(this.flow[2 * i + 1] - this.pts[2 * i + 1]);
        }
        const x = dx.sort((a, b) => a - b)[k >> 1], y = dy.sort((a, b) => a - b)[k >> 1];
        if (!Number.isFinite(x + y)) return false;
        for (let i = 0; i < n; i += 6) {
          this.mIdx[m] = i;
          this.mXY[2 * m] = this.pts[2 * i] + x;
          this.mXY[2 * m + 1] = this.pts[2 * i + 1] + y;
          this.mT[m] = 0; this.mW[m++] = prior;
        }
      }
      if (trustDet && clean) for (let i = 0; i < n; i++) if (!this.ignore[i]) add(i, det, 0.25, 0);
      restore();
      if (!hd.fit(this.mIdx, this.mXY, this.mW, m) || !sane()) return false;
      const es = [];
      for (let j = 0; j < m; j++) if (this.mT[j]) { hd.project(this.mIdx[j], tmp, 0); es.push(Math.hypot(tmp[0] - this.mXY[2 * j], tmp[1] - this.mXY[2 * j + 1])); }
      es.sort((p, q) => p - q);
      const cut = Math.min(6, Math.max(4, 3 * es[es.length >> 1])), inl = es.filter((e) => e < cut);
      hd.inliers = inl.length; hd.rms = Math.sqrt(inl.reduce((a, e) => a + e * e, 0) / Math.max(1, inl.length));
      return inl.length >= (k < 8 ? 4 : 8) && inl.length >= 0.55 * k &&
        hd.rms < Math.min(this.maxRms, 1 + 0.08 * inl.length);
    };
    // follow() from the last picture in which it worked. If one or two don't fit, in a sudden movement, the one after them often does
    // again. Going on from the one just before it would leave out how far the face has moved in the meantime, for good.
    let lead = null; const was = this.anchor, step = this.step, start = this.coast ? null : { pyr: this.pyr, pts: this.pts.slice(), R: R0, s: s0, t: t0, step, missed: 0, adrift: this.adrift };
    const along = () => {
      if (was) {
        const { pyr, pts } = this, k = was.missed + 1, times = (S, q) => S && [1 + q * (S[0] - 1), q * S[1], q * S[2], q * S[3]];
        hd.R.set(was.R); hd.s = was.s; hd.t = was.t.slice(); Object.assign(this, { pyr: was.pyr, pts: was.pts, step: times(was.step, k) });
        const found = this.follow(cur); Object.assign(this, { pyr, pts });
        if (found) { this.step = times(this.step, 1 / k); lead = [(hd.t[0] - was.t[0]) / k, (hd.t[1] - was.t[1]) / k]; return true; }
        restore(); this.step = step;
      }
      return this.follow(cur);
    };
    let source = 'keyframe', ok = fitMatches(true);
    if (!ok && this.home && this.home.key !== this.key) { restore(); this.matchKey(this.home, cur); ok = fitMatches(true); source = 'first keyframe'; }
    if (ok) { this.verify(); this.chained = 0; }
    else {
      this.visible.fill(0);
      restore();
      if (bare && along()) { ok = true; source = 'follow'; this.chained++; } else {
      // When nearly all of the face is covered, the coarsest window
      // usually contains more of the palm than the visible skin.
      const levels = covered > n / 2 ? 2 : LEVELS;
      lucasKanade(this.pyr, cur, this.pts, n, this.vel, this.flow, this.q, this.r, this.ignore, 1e-4, null, this.corr, levels);
      ok = fitMatches(false); source = 'previous frame'; if (ok) this.chained++;
      else if (!det && !bare) { restore(); if (this.follow(cur, 16, 0.65)) { ok = true; source = 'follow'; this.chained++; } } // what is beside the hand
      }
      // only from a place that was certain: a hand may have moved the face while nothing could be seen
      if (source !== 'follow') this.step = null;
      if (!(source === 'follow' && ok && this.held) && !det && this.search && this.sure && this.home && this.searchFrom(cur)) { ok = true; source = 'search'; this.chained = 0; }
    }
    if (ok && source !== 'previous frame' && source !== 'follow') this.trail = null;
    if (!bare || (ok && (source !== 'follow' || lead || !was))) this.anchor = null;
    else { this.anchor = was ?? start; if (this.anchor && ++this.anchor.missed > 4) this.anchor = null; }
    if (lead && !was.adrift) this.adrift = false;
    // Nothing to hold on to for several frames, and nothing in front of the face: what flow says after that can't be known to be right,
    // until the detector or the clean picture finds the face again.
    if (trustDet || (ok && (source.endsWith('keyframe') || source === 'search'))) this.adrift = false; else if (!ok && bare && this.coast >= 2) this.adrift = true;
    this.held = ok && source !== 'previous frame' && (this.held || !!trustDet); // never out of sight since the detector had it
    // Keep the drift correction separate from the robust motion fit.
    // Otherwise an accumulated offset can put *all* the detections outside
    // Tukey's cutoff. When flow is lost, coast briefly and follow a returning
    // detection immediately, with less weight on the guessed, hidden side.
    if (!ok) {
      restore();
      this.coast++;
      source = 'holding';
      if (this.coast <= 5) {
        const f = 0.8 ** this.coast;
        hd.t[0] += this.poseVel[0] * f; hd.t[1] += this.poseVel[1] * f;
      }
    } else {
      this.coast = 0;
    }
    // Measure velocity before the detector pulls us back onto the face.
    // A relock after occlusion can be a whole eye-span away. Extrapolating
    // that correction on the next missed frame can send the head offscreen.
    const [vx, vy] = lead ?? [hd.t[0] - t0[0], hd.t[1] - t0[1]];
    if (det) {
      const span = Math.hypot(det[0] - det[2 * EYE_L0], det[1] - det[2 * EYE_L0 + 1]);
      const errors = [];
      for (let i = 0; i < n; i++) {
        const j = 2 * i;
        hd.project(i, this.mXY, j);
        if (i < this.nEye) errors.push(Math.hypot(this.mXY[j] - det[j], this.mXY[j + 1] - det[j + 1]));
      }
      errors.sort((a, b) => a - b);
      const e = errors[errors.length >> 1];
      // A single phantom face can appear in the palm. Before a large
      // relocation require two detections that agree with one another,
      // even if the coast timer ran out long ago.
      const cx = (det[0] + det[2 * EYE_L0]) / 2, cy = (det[1] + det[2 * EYE_L0 + 1]) / 2;
      const consistent = this.farDet && Math.hypot(cx - this.detX, cy - this.detY) < 0.22 * span;
      this.farDet = e > 0.28 * span ? (consistent ? 2 : 1) : 0;
      this.detX = cx; this.detY = cy;
      this.badDet = trustDet && e > this.reanchorPx ? this.badDet + 1 : 0;
      // The camera was swung around: the flow has lost the face, but the detector finds it in this very frame. The doubts above
      // are about hands. Waiting for a second detection in the same place left the eyes behind for as long as the swing lasted.
      const strong = this.farDet >= 2 || (clear && !ok);
      let gain = 0;
      if (!ok) gain = trustDet ? 0.66 : 0.46;
      else if (source === 'previous frame' || source === 'follow') gain = trustDet ? 0.21 : 0.09;
      if (this.badDet >= 3) gain = Math.max(gain, 0.3);
      if (this.chained > 6 && !trustDet && e > 0.06 * span) gain = Math.max(gain, 0.3);
      if (this.farDet || strong) gain = strong ? 1 : 0;
      else if (clear && (source === 'previous frame' || source === 'follow') && e > 0.06 * span) gain = 0.8;
      if (gain) {
        const inliers = hd.inliers, rms = hd.rms;
        const limit = strong || clear ? Infinity : span * (ok ? 0.1 : 0.18);
        for (let i = 0; i < n; i++) {
          const j = 2 * i;
          const dx = det[j] - this.mXY[j], dy = det[j + 1] - this.mXY[j + 1];
          const a = gain * Math.min(1, limit / Math.max(1, Math.hypot(dx, dy)));
          this.mIdx[i] = i; this.mW[i] = !strong && this.ignore[i] ? 0.2 : 1;
          this.mXY[j] += a * dx; this.mXY[j + 1] += a * dy;
        }
        // The mask and translation bound belong to the old pose. For a
        // confirmed return seed the fit at the new centre of the eyes.
        if (strong) {
          hd.t[0] += cx - (this.pts[0] + this.pts[2 * EYE_L0]) / 2;
          hd.t[1] += cy - (this.pts[1] + this.pts[2 * EYE_L0 + 1]) / 2;
        }
        if (!hd.fit(this.mIdx, this.mXY, this.mW, n, strong ? 10 : 3) || !sane(strong)) {
          restore(); ok = false; source = 'holding';
        } else if (!ok || strong) {
          source = 'detector';
          this.coast = 0;
          if (strong) this.stats.reanchors = (this.stats.reanchors || 0) + 1;
        } else {
          hd.inliers = inliers; hd.rms = rms;
        }
      }
    } else this.badDet = this.farDet = 0;
    // Check the eyes themselves when no landmarks survive the hand and
    // the few remaining patches could be moving with it. An individual
    // eye can constrain translation, but cannot measure yaw or scale.
    if (!det && !close && this.eyes && this.eyeCover < 0.94 && (!ok || (source === 'previous frame' && hd.inliers < 24))) {
      let best = null;
      for (let i = 0; i < 2; i++) {
        const a = i * EYE_L0;
        hd.project(a, tmp, 0); hd.project(a + 1, tmp, 2);
        const hit = this.eyes[i].locate(cur, ...tmp);
        if (hit && (!best || hit.score > best.score)) best = hit;
      }
      if (best) {
        hd.t[0] += best.dx; hd.t[1] += best.dy;
        source = 'eye';
      }
    }
    const relock = source === 'detector' || source === 'eye' || source === 'search';
    if (relock) this.poseVel.fill(0);
    else if (ok) {
      const span = Math.hypot(this.pts[0] - this.pts[2 * EYE_L0], this.pts[1] - this.pts[2 * EYE_L0 + 1]);
      const f = Math.min(1, 0.065 * span / Math.max(1, Math.hypot(vx, vy)));
      this.poseVel[0] = f * vx; this.poseVel[1] = f * vy;
    }
    this.stats.inliers = hd.inliers; this.stats.rms = hd.rms; this.stats.measurements = m; this.stats.source = source;
    this.rigidOk = (!relock || source === 'search') && ok && this.chained < (source === 'follow' ? 120 : 30); this.source = source;
    if (det && this.rigidOk && !this.farDet) this.sure = { R: hd.R.slice(), s: hd.s, t: hd.t.slice(), span: Math.hypot(this.pts[0] - this.pts[2 * EYE_L0], this.pts[1] - this.pts[2 * EYE_L0 + 1]) };
    for (let i = 0; i < n; i++) {
      const px = this.pts[2 * i], py = this.pts[2 * i + 1];
      hd.project(i, this.pts, 2 * i);
      this.vel[2 * i] = relock ? 0 : this.pts[2 * i] - px; this.vel[2 * i + 1] = relock ? 0 : this.pts[2 * i + 1] - py;
    }
    for (let i = 0; i < this.nRef; i++) hd.project(i, this.refPts, 2 * i);
  }

  // So close that the face is larger than the picture, or cut off so that an eye is missing.
  nearby() {
    const { w, h } = this.frame ?? {}, a = this.pts, b = 2 * EYE_L0; if (!w) return false;
    return Math.hypot(a[0] - a[b], a[1] - a[b + 1]) > 0.45 * Math.min(w, h) || [0, b].some((i) => a[i] < 0 || a[i + 1] < 0 || a[i] > w || a[i + 1] > h);
  }

  // The detector has lost the face, and nothing is in front of it: it is too close, or partly outside the picture. The points that are
  // tracked otherwise are outside as well then, or on smooth skin. So take whatever there is to hold on to on the part of the face that can
  // be seen, and move the head along with it, sideways, in size and in tilt.
  follow(cur, least = 12, share = 0.5) {
    const hd = this.head, P = this.refPts, m = this.nRef; let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    const ax = this.pts[2 * EYE_L0] - this.pts[0], ay = this.pts[2 * EYE_L0 + 1] - this.pts[1], d = Math.hypot(ax, ay) || 1, c = ax / d, s = ay / d;
    for (let i = 0; i < m; i++) hd.project(i, P, 2 * i);
    for (let i = 0; i < m; i++) { const u = c * P[2 * i] + s * P[2 * i + 1], v = c * P[2 * i + 1] - s * P[2 * i]; if (u < x0) x0 = u; if (u > x1) x1 = u; if (v < y0) y0 = v; if (v > y1) y1 = v; }
    // Everything below is measured in the smaller picture, where the eyes are 200 to 400 px apart at most.
    const by = d > 800 ? 2 : d > 400 ? 1 : 0, f = 1 << by, half = (f - 1) / 2, A = smaller(this.pyr, by), B = smaller(cur, by);
    const mx = (x0 + x1) / 2, my = (y0 + y1) / 2, rx = 0.46 * (x1 - x0), ry = 0.48 * (y1 - y0), on = (u, v) => { const x = f * u + half, y = f * v + half; return !this.covers?.(x, y) && ((c * x + s * y - mx) / rx) ** 2 + ((c * y - s * x - my) / ry) ** 2 < 1; };
    const from = corners(A, on, 12, by ? 1 : 2), n = from.length / 2, last = this.step ?? [1, 0, 0, 0]; if (n < least) return false;
    const F = (this.room?.to.length ?? 0) >= 2 * n ? this.room : (this.room = { to: new Float32Array(2 * n), q: new Float32Array(n), r: new Float32Array(n), corr: new Float32Array(n) }), good = new Uint8Array(n);
    const back = (S) => { S[2] = f * S[2] + half * (1 - S[0] + S[1]); S[3] = f * S[3] + half * (1 - S[0] - S[1]); return S; }; // to the full picture: p = f u + half
    // first the way it moved in the last frame, then as if it had stopped
    for (const [a, b, x, y] of [last, [1, 0, 0, 0]]) {
      const guess = Float32Array.from(from, (_, j) => (j % 2 ? b * from[j - 1] + (a - 1) * from[j] + y / f : (a - 1) * from[j] - b * from[j + 1] + x / f));
      lucasKanade(A, B, from, n, guess, F.to, F.q, F.r, null, 1e-4, null, F.corr);
      for (let i = 0; i < n; i++) good[i] = F.q[i] > 2 && F.r[i] < this.maxRes && F.corr[i] > 0.75 ? 1 : 0;
      const S = similarity(from, F.to, good, n, least, share), k = S && Math.hypot(S[0], S[1]), fits = S && k > 0.75 && k < 1.33 && S.rms <= 1.6;
      // A head that turns or nods is no flat picture: then more of the points agree on a motion in space.
      if (!fits || S.count < 0.85 * good.reduce((p, v) => p + v, 0)) { if (this.turn(from, F.to, good, n, f, half, least, share, fits ? 1.1 * S.count : 0)) { if (fits) this.step = back(S); return true; } }
      if (!fits) continue;
      back(S);
      rotateLeft(hd.R, 0, 0, 1, Math.atan2(S[1], S[0])); hd.s *= k;
      hd.t = [S[0] * hd.t[0] - S[1] * hd.t[1] + S[2], S[1] * hd.t[0] + S[0] * hd.t[1] + S[3]]; hd.inliers = S.count; hd.rms = S.rms; this.step = S; return true;
    }
    this.step = null; return false;
  }
  // The same with the head in space: each point gets the depth of the face where it is. More than `more` points have to agree.
  turn(from, to, good, n, f, half, least, share, more) {
    const hd = this.head, P = this.refPts, m = this.nRef, T = new RigidHead(n), idx = new Int32Array(n), w = new Float64Array(n), R = hd.R, p = [0, 0]; let all = 0;
    for (let i = 0; i < n; i++) {
      idx[i] = i; if (!good[i]) continue; w[i] = 1; all++;
      const x = f * from[2 * i] + half, y = f * from[2 * i + 1] + half; let sum = 0, z = 0;
      for (let j = 0; j < m; j++) { const a = P[2 * j] - x, b = P[2 * j + 1] - y, v = 1 / (a * a + b * b + 1) ** 2; sum += v; z += v * hd.depth(j); }
      const a = (x - hd.t[0]) / hd.s, b = (y - hd.t[1]) / hd.s, c = z / sum / hd.s;
      for (let q = 0; q < 3; q++) T.X[3 * i + q] = R[q] * a + R[3 + q] * b + R[6 + q] * c;
    }
    if (all < least) return false;
    T.R.set(R); T.s = hd.s / f; T.t = [(hd.t[0] - half) / f, (hd.t[1] - half) / f]; const s = T.s;
    const dx = [], dy = []; for (let i = 0; i < n; i++) if (good[i]) { dx.push(to[2 * i] - from[2 * i]); dy.push(to[2 * i + 1] - from[2 * i + 1]); }
    T.t[0] += dx.sort((a, b) => a - b)[all >> 1]; T.t[1] += dy.sort((a, b) => a - b)[all >> 1];
    if (!T.fit(idx, to, w, n, 10)) return false;
    let count = 0, sum = 0; for (let i = 0; i < n; i++) if (good[i]) { T.project(i, p, 0); const e = Math.hypot(p[0] - to[2 * i], p[1] - to[2 * i + 1]); if (e < 3) { count++; sum += e * e; } }
    let tr = 0; for (let q = 0; q < 9; q++) tr += R[q] * T.R[q];
    const rms = Math.sqrt(sum / count), k = T.s / s; if (!(count >= least && count >= share * all && count > more && rms < 1.6 && k > 0.75 && k < 1.33 && tr > 1 + 2 * Math.cos(0.3))) return false;
    hd.R.set(T.R); hd.s = f * T.s; hd.t = [f * T.t[0] + half, f * T.t[1] + half]; hd.inliers = count; hd.rms = rms; this.step = [1, 0, f * dx[all >> 1], f * dy[all >> 1]]; return true;
  }

  // The hand took the face along, or hid all of it, and no landmarks are found: compare the clean picture again where the head was
  // last known to be, and around there. Without this the tracker only looked where the hand had left it, and an eye that came out
  // from behind the hand stayed open until the whole face was free. One place per frame, with a quarter of the points, and with all
  // of them only where those fit: matching everything everywhere took 24 ms, up to 180 on a slow device.
  searchFrom(cur) {
    const n = this.n, hd = this.head, S = this.sure, p = [0, 0], own = [this.pts, this.vel, this.flow, this.q, this.r, this.corr], old = own.map((a) => a.slice()), pose = [hd.R.slice(), hd.s, hd.t.slice()];
    const match = (part) => { // the points that fit here, `part`: only every so many
      let m = 0;
      for (let i = 0; i < n; i++) { hd.project(i, this.pts, 2 * i); this.skipNow[i] = this.home.keySkip[i] || (i + this.place + Math.floor(this.place / PLACES.length)) % part ? 1 : 0; }
      this.vel.fill(0); this.matchKey(this.home, cur, this.skipNow);
      for (let i = 0; i < n; i++) if (this.q[i] > 2 && this.r[i] < this.maxRes && this.corr[i] >= 0.7) { this.mIdx[m] = i; this.mXY[2 * m] = this.flow[2 * i]; this.mXY[2 * m + 1] = this.flow[2 * i + 1]; this.mT[m] = 1; this.mW[m++] = this.corr[i] ** 2; }
      return m >= 8 / part ? m : 0;
    };
    let next = null, m = 1, tries = 0;
    if (this.trail) { ({ tries } = this.trail); hd.R.set(this.trail.R); hd.s = this.trail.s; hd.t = this.trail.t; }
    else {
      const [dx, dy] = PLACES[this.place++ % PLACES.length]; hd.R.set(S.R); hd.s = S.s; hd.t = [S.t[0] + dx * S.span, S.t[1] + dy * S.span, ...S.t.slice(2)];
      m = match(this.search);
    }
    if (m && (m = match(1))) {
      const mid = (c) => Array.from({ length: m }, (_, j) => this.mXY[2 * j + c] - this.pts[2 * this.mIdx[j] + c]).sort((a, b) => a - b)[m >> 1], x = mid(0), y = mid(1), matched = m;
      for (let i = 0; i < n; i += 6) { this.mIdx[m] = i; this.mXY[2 * m] = this.pts[2 * i] + x; this.mXY[2 * m + 1] = this.pts[2 * i + 1] + y; this.mW[m++] = 0.1; }
      hd.t[0] += x; hd.t[1] += y;
      if (hd.fit(this.mIdx, this.mXY, this.mW, m) && hd.s > 0.5 && hd.s < 2) {
        let good = 0, sum = 0;
        for (let j = 0; j < matched; j++) { hd.project(this.mIdx[j], p, 0); const e = Math.hypot(p[0] - this.mXY[2 * j], p[1] - this.mXY[2 * j + 1]); if (e < 4) { good++; sum += e * e; } }
        // most of them have to agree on where the head is, or it is chance
        if (good >= 14 && good >= 0.6 * matched && Math.sqrt(sum / good) < 2.2) { this.pts.set(old[0]); hd.inliers = good; hd.rms = Math.sqrt(sum / good); this.verify(); this.place = 0; this.trail = null; return true; }
        if (tries < 2 && good >= 6 && good >= 0.4 * matched) next = { R: hd.R.slice(), s: hd.s, t: hd.t.slice(), tries: tries + 1 }; // more may fit from here: go on in the next frame
      }
    }
    this.trail = next; own.forEach((a, i) => a.set(old[i])); hd.R.set(pose[0]); hd.s = pose[1]; hd.t = pose[2];
    return false;
  }

  // Points whose patch still looks as it did in the clean keyframe, right where the head pose puts them, are visible
  // face, whatever the segmenter says (this.visible: 1 seen, -1 not seen, 0 can't tell: no texture or no keyframe patch).
  verify() {
    const p = [0, 0];
    for (let i = 0; i < this.n; i++) {
      if (this.q[i] <= 2) { this.visible[i] = this.r[i] > 1e8 ? 0 : -1; continue; }
      this.head.project(i, p, 0);
      this.visible[i] = this.r[i] < 10 && this.corr[i] >= 0.65 && Math.hypot(p[0] - this.flow[2 * i], p[1] - this.flow[2 * i + 1]) < 3 ? 1 : -1;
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
    this.suspect = false;
    // robust affine motion model per group (eye band, head anchors): rejects bad individual flows; covered
    // points are left out of the fit (unless that would leave too few) and follow the model
    for (const [a, b] of [[0, this.nEye], [this.nEye, n]]) {
      if (b <= a) continue;
      const g = this.groupAffine(a, b);
      if (a === 0) visible = g.visible;
      if (!g.Aff) {
        // Avoid deforming individual triangles when no coherent flow exists.
        for (let k = 2 * a; k < 2 * b; k++) pred[k] = det ? det[k] : this.pts[k];
        continue;
      }
      const Aff = g.Aff;
      // A hand can arrive before the next mask. If the flow wants to
      // shear or rescale a whole eye in one frame, use the detector's
      // consensus translation and let the ordinary filter recover shape.
      if (Math.hypot(Aff[0] - 1, Aff[1], Aff[2], Aff[3] - 1) > 0.075) {
        if (!det) {
          pred.set(this.pts.subarray(2 * a, 2 * b), 2 * a);
          continue;
        }
        const dx = [], dy = [];
        for (let i = a; i < b; i++) {
          dx.push(det[2 * i] - this.pts[2 * i]);
          dy.push(det[2 * i + 1] - this.pts[2 * i + 1]);
        }
        const x = dx.sort((p, q) => p - q)[dx.length >> 1], y = dy.sort((p, q) => p - q)[dy.length >> 1];
        for (let i = a; i < b; i++) {
          pred[2 * i] = this.pts[2 * i] + x;
          pred[2 * i + 1] = this.pts[2 * i + 1] + y;
        }
        this.suspect = true;
        continue;
      }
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
        // Flow already carries fast head motion. A one-frame landmark
        // outlier (a blink or a finger entering) should not resize the eye.
        a = alpha + (1 - alpha) * 0.25 * (1 - Math.exp(-0.5 * e * e));
      }
      for (let k = 2 * i; k < 2 * i + 2; k++) {
        const p = det ? pred[k] + a * (det[k] - pred[k]) : pred[k];
        this.vel[k] = alpha === 1 ? 0 : p - this.pts[k];
        this.pts[k] = p;
      }
    }
    Object.assign(this.stats, { outliers, med, alpha });
  }
}

// Stabilize the mask in coordinates attached to each eye. A hard decision for
// the whole eye toggles the lid when just a few patches disappear behind a
// finger. Here even a narrow gap between fingers has its own visibility test.
// All distances are relative to the two eye corners (32 samples apart).
const EW = 48, EH = 32, EN = EW * EH;
const ramp = (v, lo, hi) => Math.max(0, Math.min(1, (v - lo) / (hi - lo)));
export class EyeTemplate {
  constructor() {
    this.ref = new Float32Array(EN);
    this.cleanMask = new Float32Array(EN);
    this.live = new Float32Array(EN);
    this.last = new Float32Array(EN);
    this.history = new Float32Array(EN);
    this.mask = new Float32Array(EN);
    this.reset();
  }
  reset() { this.ready = this.previous = false; }

  // Register an exposed eye in a wider window than LK can reach. Sample
  // twice as coarsely as the mask, once for the whole search. Compare
  // vertical differences to remove the brightness ramp across a palm.
  locate(pyr, ax, ay, bx, by) {
    if (!this.ready) return;
    const dx = (bx - ax) / 16, dy = (by - ay) / 16;
    if (dx * dx + dy * dy < 1) return;
    const cx = (ax + bx) / 2 - pyr.x0, cy = (ay + by) / 2 - pyr.y0;
    const w = 48, h = 28, level = pyr.levels[0];
    const area = this.area ??= new Float32Array(w * h);
    const target = this.target ??= new Float32Array(117);
    for (let j = 0, y = -h / 2; y < h / 2; y++) for (let x = -w / 2; x < w / 2; x++) {
      area[j++] = sample(level, cx + dx * x - dy * y, cy + dy * x + dx * y);
    }
    let energy = 0;
    for (let j = 0, y = -4; y <= 4; y++) for (let x = -6; x <= 6; x++) {
      const k = (EH / 2 + y * 2) * EW + EW / 2 + x * 2;
      const a = this.ref[k + 2 * EW] - this.ref[k - 2 * EW];
      energy += a * a;
      target[j++] = a;
    }
    if (energy < target.length * 100) return;
    let score = 0.61, best = null;
    for (let y = -8; y <= 8; y++) for (let x = -16; x <= 16; x++) {
      const start = (y + h / 2 - 4) * w + x + w / 2 - 6;
      let aa = 0, ab = 0;
      for (let j = 0, v = start; v <= start + 8 * w; v += w) for (let k = v; k < v + 13; k++) {
        const b = area[k + w] - area[k - w];
        aa += b * b; ab += target[j++] * b;
      }
      if (aa < 0.10 * energy || aa > 6 * energy) continue;
      const s = ab / Math.sqrt(aa * energy) - 0.006 * (Math.abs(x) + Math.abs(y));
      if (s > score) {
        score = s;
        best = { score, dx: (dx * x - dy * y) * 0.8, dy: (dy * x + dx * y) * 0.8 };
      }
    }
    return best;
  }

  // Zero-mean normalized cross correlation. A low variance patch or a
  // large change of contrast is weak evidence even with high correlation.
  similarity(i, j) {
    const a = this.ref, b = this.live;
    let sa = 0, sb = 0, aa = 0, bb = 0, ab = 0;
    for (let y = -4; y <= 4; y++) for (let k = y * EW - 4; k <= y * EW + 4; k++) {
      const u = a[i + k], v = b[j + k];
      sa += u; sb += v; aa += u * u; bb += v * v; ab += u * v;
    }
    aa -= sa * sa / 81; bb -= sb * sb / 81; ab -= sa * sb / 81;
    const energy = Math.min(aa, bb);
    if (energy < 81 * 25 || energy < 0.18 * Math.max(aa, bb)) return 0;
    return ab / Math.sqrt(aa * bb) * ramp(energy / 81, 25, 100);
  }

  refine(pyr, ax, ay, bx, by, mask, body, x0, y0, step, n, canLearn, holding = false) {
    const dx = (bx - ax) / 32, dy = (by - ay) / 32, d2 = dx * dx + dy * dy;
    if (!(d2 > 0.2)) { this.reset(); return; }
    const cx = (ax + bx) / 2, cy = (ay + by) / 2;
    const { live, ref, last, history } = this;
    let covered = 0;
    for (let v = 0, j = 0; v < EH; v++) for (let u = 0; u < EW; u++, j++) {
      const x = cx + dx * (u - EW / 2) - dy * (v - EH / 2);
      const y = cy + dy * (u - EW / 2) + dx * (v - EH / 2);
      const mx = Math.floor((x - x0) / step), my = Math.floor((y - y0) / step);
      const i = mx >= 0 && mx < n && my >= 0 && my < n ? my * n + mx : -1;
      live[j] = sample(pyr.levels[0], x - pyr.x0, y - pyr.y0);
      this.mask[j] = mask[i] ?? 255;
      if (i < 0 || body[i] > 80) covered++;
    }
    // Never teach the template a hand. A blink or a passing shadow has only
    // a small influence, and one covered eye cannot corrupt the other.
    if (canLearn && !covered) {
      const a = this.ready ? 0.08 : 1;
      for (let i = 0; i < EN; i++) {
        ref[i] += a * (live[i] - ref[i]);
        this.cleanMask[i] += a * (this.mask[i] - this.cleanMask[i]);
      }
      this.ready = true;
    }
    if (this.ready && (covered || holding)) {
      for (let v = 5; v < EH - 5; v++) for (let u = 5; u < EW - 5; u++) {
        const i = v * EW + u;
        // When even the motion estimate has expired, newly uncovered
        // skin could be a cheek. Require the eye to reappear there.
        if (holding && this.previous) this.mask[i] = Math.max(this.mask[i], history[i]);
        if (this.mask[i] < 16) continue;
        let score = this.similarity(i, i);
        // Allow a little local motion relative to the projected head.
        if (score < 0.9) for (let y = -1; y <= 1; y++) for (let x = -1; x <= 1; x++) {
          if (x || y) score = Math.max(score, this.similarity(i + y * EW + x, i));
        }
        // A finger edge can briefly resemble a lid. Require another frame
        // of evidence to clear a previously hidden patch against the mask.
        const confidence = ramp(score, 0.68, 0.93);
        const clear = confidence * (1 - 0.55 * ramp(history[i], 95, 215));
        this.mask[i] -= clear * Math.max(0, this.mask[i] - this.cleanMask[i]);
      }
    }
    // Similar pixels can keep their history. A new hand must cover the
    // lid immediately. On the way out, ease the mask across the two crops.
    for (let i = 0; i < EN; i++) {
      let delta = Math.abs(live[i] - last[i]);
      if (i >= EW && i < EN - EW) {
        delta = (delta + Math.abs(live[i - 1] - last[i - 1]) + Math.abs(live[i + 1] - last[i + 1])
          + Math.abs(live[i - EW] - last[i - EW]) + Math.abs(live[i + EW] - last[i + EW])) * 0.2;
      }
      const keep = this.previous ? Math.max(0.8 * (1 - ramp(delta, 6, 22)), 0.32 * ramp(history[i], 95, 215)) : 0;
      // A finger can enter with the same brightness as the cheek. Give
      // large increases in occlusion priority even if the pixels match.
      // During a hold only verified matches can reduce the previous mask.
      let memory = keep;
      if (this.mask[i] > history[i] + 80) memory = Math.min(keep, 0.16);
      else if (holding && this.mask[i] < history[i]) memory = Math.min(keep, 0.32);
      history[i] = this.mask[i] + memory * (history[i] - this.mask[i]);
    }
    last.set(live); this.previous = true;
    if (!this.ready) return;
    // Feather the local confidence over about 1/32 of an eye width.
    for (let i = EW; i < EN - EW; i++) {
      this.mask[i] = (4 * history[i] + 2 * (history[i - 1] + history[i + 1] + history[i - EW] + history[i + EW])
        + history[i - EW - 1] + history[i - EW + 1] + history[i + EW - 1] + history[i + EW + 1]) / 16;
    }
    const layer = { data: this.mask, w: EW, h: EH };
    const radius = Math.ceil(30 * Math.sqrt(d2) / step);
    const mx = (cx - x0) / step - 0.5, my = (cy - y0) / step - 0.5;
    for (let y = Math.max(0, Math.floor(my) - radius); y <= Math.min(n - 1, my + radius); y++) {
      for (let x = Math.max(0, Math.floor(mx) - radius); x <= Math.min(n - 1, mx + radius); x++) {
        const u = ((x - mx) * dx + (y - my) * dy) * step / d2 + EW / 2;
        const v = ((y - my) * dx - (x - mx) * dy) * step / d2 + EH / 2;
        const fade = ramp(Math.min(u, v, EW - 1 - u, EH - 1 - v), 4, 8);
        if (!fade) continue;
        const i = y * n + x;
        const value = sample(layer, u, v);
        mask[i] += fade * (value - mask[i]);
      }
    }
  }
}
