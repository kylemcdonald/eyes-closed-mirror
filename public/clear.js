// Is the way to each eye free? Closed eyes that are painted on a strand of hair, or on the cheek of somebody who leans in, are a smudge for as long
// as the visitor stays. So each eye is checked three times: in the camera frames before a photo is taken (veils), in the photo itself (disagree,
// overlap), and afterwards against the eye in the mirror (EyeCheck): that finds whatever got through, and there is another photo.
import { OUTLINE } from './people.js';

const EYES = [[33, 133, 1], [263, 362, -1]]; // the outer and the inner corner of the right and the left eye, and which way the nose is
// Where to look, from the outer corner on: towards the nose, and down, in distances between the outer eye corners. And how much of it may be something
// else than the skin of a face. In 517 faces with nothing in front of them, more than that was only found in 2 of 80 with glasses (reflections).
const AREAS = [[0, 0.3, -0.06, 0.06, 0.2], [-0.1, 0.06, -0.08, 0.08, 0.5], [-0.12, 0.42, -0.2, 0.2, 0.24]];
const APART = 0.04;          // distances between the eyes. The two landmark models never disagreed by more than 0.035 in those faces
const OVER = 0.02;           // share of an eye's patch that may be within the outline of another face
const WIDER = 1.15;          // than the landmarks of that face: hair, ears

// The axes of the eyes: along them, and down. In px.
function axes(lm, w, h) {
  const p = (i) => [lm[i].x * w, lm[i].y * h], a = p(33), b = p(263), iod = Math.hypot(b[0] - a[0], b[1] - a[1]);
  return { p, iod, ux: (b[0] - a[0]) / iod, uy: (b[1] - a[1]) / iod };
}
// How much there is in front of each eye, [right, left]. 1 is the most there may be. `mask`: n x n, 0-255, how much each place isn't the
// skin of this face, for the square `rect` [x, y, w, h] in 0..1 of the picture.
const M = 16;
export function veils(mask, n, rect, lm, w, h) {
  const { p, iod, ux, uy } = axes(lm, w, h);
  return EYES.map(([out, , side]) => {
    const [x, y] = p(out);
    return Math.max(...AREAS.map(([u0, u1, v0, v1, limit]) => {
      let hit = 0, all = 0;
      for (let j = 0; j < M; j++) for (let i = 0; i < M; i++) {
        const a = (u0 + (u1 - u0) * (i + 0.5) / M) * iod * side, b = (v0 + (v1 - v0) * (j + 0.5) / M) * iod;
        const u = Math.floor(((x + a * ux - b * uy) / w - rect[0]) / rect[2] * n), v = Math.floor(((y + a * uy + b * ux) / h - rect[1]) / rect[3] * n);
        if (u < 0 || v < 0 || u >= n || v >= n) continue;
        all++; if (mask[v * n + u] > 128) hit++;
      }
      return all ? hit / all / limit : 0;
    }));
  });
}

// How far apart two sets of landmarks of the same picture are at the corners of the eyes, [right, left], 1 is the most there may be. Where something is in front of an eye, or the
// picture is blurred, two models don't guess the same.
export function disagree(a, b, w = 1, h = 1) {
  const { iod } = axes(a, w, h);
  return EYES.map(([out, inner]) => Math.max(...[out, inner].map((i) => Math.hypot((a[i].x - b[i].x) * w, (a[i].y - b[i].y) * h))) / iod / APART);
}
// Whether another face in the picture, one that isn't further away, is in front of an eye, [right, left]. `others`: the landmarks of those faces.
export function overlap(lm, others, w = 1, h = 1) {
  const { p, iod, ux, uy } = axes(lm, w, h);
  const faces = (others ?? []).filter((o) => axes(o, w, h).iod > 0.9 * iod).map((o) => wider(OUTLINE.map((i) => [o[i].x * w, o[i].y * h])));
  function wider(f) { const mx = f.reduce((s, q) => s + q[0], 0) / f.length, my = f.reduce((s, q) => s + q[1], 0) / f.length; return f.map(([x, y]) => [mx + WIDER * (x - mx), my + WIDER * (y - my)]); }
  const inside = (f, x, y) => { let c = false; for (let i = 0, j = f.length - 1; i < f.length; j = i++) if ((f[i][1] > y) !== (f[j][1] > y) && x < (f[j][0] - f[i][0]) * (y - f[i][1]) / (f[j][1] - f[i][1]) + f[i][0]) c = !c; return c; };
  const [u0, u1, v0, v1] = AREAS[2];
  return EYES.map(([out, , side]) => {
    const [x, y] = p(out); let hit = 0;
    for (let j = 0; j < M; j++) for (let i = 0; i < M; i++) {
      const a = (u0 + (u1 - u0) * (i + 0.5) / M) * iod * side, b = (v0 + (v1 - v0) * (j + 0.5) / M) * iod;
      if (faces.some((f) => inside(f, x + a * ux - b * uy, y + a * uy + b * ux))) hit++;
    }
    return hit / M / M / OVER;
  });
}

// What each eye and the skin around it look like, open as they are: how bright each place is compared to the rest, without how the light falls off across it.
const C = 14, R = 10;
let probe;
export function prints(image, lm, w, h) {
  probe ??= Object.assign(document.createElement('canvas'), { width: C, height: 2 * R }).getContext('2d', { alpha: false, willReadFrequently: true });
  const { p, iod, ux, uy } = axes(lm, w, h), k = C / (0.56 * iod); probe.imageSmoothingQuality = 'medium';
  EYES.forEach(([out, , side], e) => {
    const [x, y] = p(out), f = side * k, cx = x + 0.14 * iod * side * ux, cy = y + 0.14 * iod * side * uy; // the middle of the patch
    probe.save(); probe.beginPath(); probe.rect(0, e * R, C, R); probe.clip();
    probe.setTransform(f * ux, -k * uy, f * uy, k * ux, C / 2 - f * (ux * cx + uy * cy), e * R + R / 2 - k * (ux * cy - uy * cx));
    probe.drawImage(image, 0, 0); probe.restore();
  });
  const d = probe.getImageData(0, 0, C, 2 * R).data;
  return [0, 1].map((e) => level(Float32Array.from({ length: C * R }, (_, i) => { const o = 4 * (e * C * R + i); return Math.log(8 + 0.3 * d[o] + 0.59 * d[o + 1] + 0.11 * d[o + 2]); })));
}
// Without its mean and its slope, and of length 1
export function level(v) {
  let m = 0, sx = 0, sy = 0, xx = 0, yy = 0;
  v.forEach((a, i) => { const x = i % C - (C - 1) / 2, y = Math.floor(i / C) - (R - 1) / 2; m += a; sx += a * x; sy += a * y; xx += x * x; yy += y * y; });
  const out = v.map((a, i) => a - m / v.length - sx / xx * (i % C - (C - 1) / 2) - sy / yy * (Math.floor(i / C) - (R - 1) / 2)), len = Math.hypot(...out) || 1;
  return out.map((a) => a / len);
}
// 0: the same, 1: nothing in common
export const unlike = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return 1 - s; };

// Does the photo still look like the eyes that are in the mirror now? If it doesn't, several times in a row, while those look the same all the time, then
// something was in front of an eye in the photo, or it was cut out next to it. Another expression or a squint can look like that as well. Then there is a
// photo for nothing, so each one makes the next wait longer.
const EVERY = 300, TIMES = 4, UNLIKE = 0.4, STEADY = 0.15, AGAIN = 8000;
export const POSE = 0.15;    // how differently the head may be turned (turned() in people.js) for that
export class EyeCheck {
  constructor() { this.alarms = []; this.reset(); }
  reset() { this.log = []; this.next = 0; this.last = null; } // for another photo
  due(t) { return t >= this.next; }
  // `now`: prints() of a frame with nothing in front of the eyes, `photo`: those of the photo. Returns whether the photo is no good.
  look(now, photo, t) {
    if (t - this.next > 3 * EVERY) this.log = [];
    this.next = t + EVERY; this.last = now.map((v, e) => unlike(v, photo[e]));
    this.log.push({ now, off: this.last }); if (this.log.length > TIMES) this.log.shift();
    this.alarms = this.alarms.filter((a) => t - a < 120000);
    if (this.log.length < TIMES || t - (this.alarms.at(-1) ?? -1e9) < AGAIN * 2 ** (this.alarms.length - 1)) return false;
    const bad = [0, 1].some((e) => this.log.every((l) => l.off[e] > UNLIKE && unlike(l.now[e], now[e]) < STEADY)); if (bad) this.alarms.push(t);
    return bad;
  }
}
