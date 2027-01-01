// Where the eyebrows begin above each eye, in the photo and in the camera picture. They move, the lids of the photo must not take a piece of
// them along: nothing above this edge is ever used from the photo, and nothing above it is painted over in the camera picture.
//
// Everything is measured from the eye itself: u along the line through its corners (-0.5 to 0.5 between them, to the right in the picture), h up
// from a point a little above that line, both in widths of the eye. The edge is a curve h = a + b u + c u^2.
//
// The face mesh only knows roughly where the hair begins, and is off by more when the brows are raised or drawn together. So look: from the
// darkest place of the brow down to where the skin is as light as on the lid. In the camera picture that is done in every frame.
import { STABLE, BROWS } from './face.js';

const CORNERS = [[33, 133], [263, 362]].map((v) => v.map((i) => STABLE.indexOf(i)));
const LOWER = BROWS.map((v) => v.map((i) => STABLE.indexOf(i)));
export const RAISE = 0.05;                       // the middle of an eye is taken this much above the line through its corners
const WIDE = 0.8;                                // the curve goes on level beyond this
const COLS = 15, FAR = 0.63, ROWS = 90, ROW = 0.01; // where the photo is looked at
const SKIN = 0.3, FAINT = 0.1, OFF = 0.3, AWAY = 0.2; // how much of the brow's darkness still counts as skin; too pale to see; most the mesh can be
                                                 // off by; how far from the mesh's edge the darkest part of the brow can be
const HAIR = 0.035, NEAR = 0.02;                 // single hairs below the edge; how far before it the lids end in the camera picture
const FADE = 0.12, LASH = 0.03;                  // how wide the lids fade out below the brow; what belongs to the open eye above its upper lid
const REACH = 0.12;                              // the lids go at most this far beyond the photo's edge: there the camera has better skin
const UP = 90, DOWN = 25;                        // ms, smoothing: a brow that comes down must not be taken for dark skin, not even briefly
const UPPER = [[161, 160, 159, 158, 157], [388, 387, 386, 385, 384]]; // upper lids

// [x, y, ax, ay] of an eye: its middle in pixels, and the vector that gives u. `z`: how much deeper one corner is than the other.
export function eyeFrame(pts, side, w, h, z, out = new Float32Array(4)) {
  const [a, b] = CORNERS[side], x = pts[2 * a] * w, y = pts[2 * a + 1] * h, dx = pts[2 * b] * w - x, dy = pts[2 * b + 1] * h - y, sign = side ? -1 : 1;
  const k = sign / Math.max(1, dx * dx + dy * dy), span = Math.max(1, Math.hypot(dx, dy));
  out.set([x + dx / 2 + RAISE * dy * sign, y + dy / 2 - RAISE * dx * sign, dx * k, dy * k]);
  return { frame: out, aspect: Math.max(0.35, span / Math.hypot(span, z)) };
}

// Least squares through [u, h, weight].
export function curve(points) {
  const m = new Float64Array(12);
  for (const [u, h, w = 1] of points) { const p = [1, u, u * u]; for (let i = 0; i < 3; i++) { for (let j = 0; j < 3; j++) m[4 * i + j] += w * p[i] * p[j]; m[4 * i + 3] += w * p[i] * h; } }
  for (let i = 0; i < 3; i++) m[5 * i] += 1e-6;
  for (let i = 0; i < 3; i++) for (let r = 0; r < 3; r++) if (r !== i) { const f = m[4 * r + i] / m[5 * i]; for (let j = i; j < 4; j++) m[4 * r + j] -= f * m[4 * i + j]; }
  return [m[3] / m[0], m[7] / m[5], m[11] / m[10]];
}
export const edgeAt = (c, u) => { u = Math.max(-WIDE, Math.min(WIDE, u)); return c[0] + u * (c[1] + u * c[2]); };

// The edge as the mesh has it.
export function meshEdge(pts, side, w, h, { frame: f, aspect }) {
  return curve(LOWER[side].map((i) => { const x = pts[2 * i] * w - f[0], y = pts[2 * i + 1] * h - f[1]; return [x * f[2] + y * f[3], (x * f[3] - y * f[2]) * aspect]; }));
}

// How far the hair begins from `mesh`, as a curve to add to it, or null if there is none to be seen. grey(u, h): brightness there, NaN outside
// the picture or where something is in front. Below h = `least` is the eye.
export function hairOffset(grey, mesh, least = 0.08) {
  const low = Math.round(least / ROW);
  const found = [];
  for (let i = 0; i < COLS; i++) {
    const u = FAR * (2 * i / (COLS - 1) - 1), edge = edgeAt(mesh, u), g = new Float32Array(ROWS);
    const from = Math.max(low + 3, Math.round((edge - AWAY) / ROW)), to = Math.min(ROWS - 1, Math.round((edge + AWAY) / ROW)); let k = low;
    while (k <= to && !Number.isNaN(g[k] = grey(u, k * ROW))) k++;
    if (k <= to) continue; k = from;
    for (let j = from, least = Infinity; j <= to; j++) { const v = g[j] * (1 + 0.5 * Math.abs(j * ROW - edge)); if (v < least) { least = v; k = j; } }
    const skin = [...g.slice(low, k)].sort((a, b) => b - a), light = skin[skin.length >> 2], dark = light - g[k]; if (!(dark > FAINT * light)) continue;
    while (k > low && g[k] < light - SKIN * dark) k--;
    found.push([u, k * ROW - edge]);
  }
  if (found.length < COLS / 3) return null;
  const mid = found.map((p) => p[1]).sort((a, b) => a - b)[found.length >> 1]; let c = [mid, 0, 0];
  for (let n = 0; n < 4; n++) c = curve(found.map(([u, h]) => [u, h, 1 / (1 + ((h - edgeAt(c, u)) / 0.03) ** 2)]).concat([[-WIDE, mid, 0.5], [WIDE, mid, 0.5]])); // a strand of hair or the frame of glasses must not bend it
  const worst = Math.max(...[-WIDE, 0, WIDE].map((u) => Math.abs(edgeAt(c, u))));
  return worst > OFF ? c.map((v) => v * OFF / worst) : c;
}

// For a photo (anything drawImage takes): per eye its frame and aspect, `off` (see above), and the edge above which it must not be used.
export function photoBrows(image, w, h, pts, zs) {
  const c = Object.assign(document.createElement('canvas'), { width: 180, height: 100 }), x = c.getContext('2d', { willReadFrequently: true });
  return [0, 1].map((side) => {
    const eye = eyeFrame(pts, side, w, h, zs[side]), f = eye.frame, s = 100, mesh = meshEdge(pts, side, w, h, eye), a = eye.aspect;
    // 100 pixels to a width of the eye, u = 0 in the middle, h = 0 in the last row
    x.setTransform(s * f[2], -s * a * f[3], s * f[3], s * a * f[2], 90 - s * (f[0] * f[2] + f[1] * f[3]), 99 - s * a * (f[1] * f[2] - f[0] * f[3]));
    x.clearRect(-1e5, -1e5, 2e5, 2e5); x.imageSmoothingQuality = 'high'; x.drawImage(image, 0, 0, w, h);
    const d = x.getImageData(0, 0, 180, 100).data;
    const off = hairOffset((u, v) => {
      let t = 0; const i = Math.round(90 + s * u), j = Math.max(1, Math.min(98, Math.round(99 - s * v)));
      for (let m = -3; m <= 3; m++) for (let n = -1; n <= 1; n++) { const k = 4 * ((j + n) * 180 + i + m); t += 0.3 * d[k] + 0.59 * d[k + 1] + 0.11 * d[k + 2]; }
      return t / 21;
    }, mesh) ?? [0, 0, 0];
    return { ...eye, off, edge: mesh.map((v, i) => v + off[i] - (i ? 0 : HAIR)) };
  });
}

// The brows in the camera picture, from frame to frame. `edge` is, per eye, the curve above which nothing is painted, and how wide the lids fade
// out below it. But always far enough up to cover the open eye: if a brow hangs that low, rather a few hairs less.
export class LiveBrows {
  // `lift`: how much that is above where the hair begins. Hair doesn't count as skin when brightness and color are compared.
  constructor() { this.lift = new Float32Array(2); this.edge = [0, 1].map(() => new Float32Array([0, 0, 0, FADE])); this.reset(); }
  // `hair`: the edge, once it has been seen; `off`: how far that was from the mesh
  reset() { this.hair = [null, null]; this.off = [null, null]; this.top = [0.12, 0.12]; this.t = -1e9; }

  // How high the eyes are open. lm: 478 landmarks of this frame, 0 to 1
  lids(lm, w, h) {
    for (const side of [0, 1]) {
      const [a, b] = CORNERS[side].map((i) => lm[STABLE[i]]), pts = { [2 * CORNERS[side][0]]: a.x, [2 * CORNERS[side][0] + 1]: a.y, [2 * CORNERS[side][1]]: b.x, [2 * CORNERS[side][1] + 1]: b.y };
      const { frame: f, aspect } = eyeFrame(pts, side, w, h, (a.z - b.z) * w); let top = 0;
      for (const i of UPPER[side]) top = Math.max(top, ((lm[i].x * w - f[0]) * f[3] - (lm[i].y * h - f[1]) * f[2]) * aspect);
      this.top[side] = Math.max(top, this.top[side] + 0.25 * (top - this.top[side])); // a blink opens again at once
    }
  }

  // seen: { data, w, h, x0, y0, covered }, this frame in grey around the eyes, or null; covered(x, y): is a hand or a sleeve in front there?
  // lm as above, or null: the points that are followed from frame to frame are steadier, but slow when somebody frowns. Where the hair can't be
  // seen, it moves with the mesh.
  look(seen, lm, pts, w, h, zs, t) {
    const dt = this.t < t - 500 ? Infinity : t - this.t; this.t = t; if (!seen && !lm) return;
    if (lm) pts = STABLE.flatMap((i) => [lm[i].x, lm[i].y]);
    for (const side of [0, 1]) {
      const { frame: f, aspect } = eyeFrame(pts, side, w, h, zs[side]), q = 1 / (f[2] * f[2] + f[3] * f[3]), { data, x0, y0, covered } = seen ?? {}, old = this.hair[side];
      const mesh = lm || !old ? meshEdge(pts, side, w, h, { frame: f, aspect }) : old;
      const off = seen && hairOffset((u, v) => {
        let s = 0; if (covered?.(f[0] + q * (u * f[2] + v / aspect * f[3]), f[1] + q * (u * f[3] - v / aspect * f[2]))) return NaN;
        for (const e of [-0.025, 0, 0.025]) { const x = Math.round(f[0] + q * ((u + e) * f[2] + v / aspect * f[3]) - x0), y = Math.round(f[1] + q * ((u + e) * f[3] - v / aspect * f[2]) - y0); if (x < 0 || y < 0 || x >= seen.w || y >= seen.h) return NaN; s += data[y * seen.w + x]; }
        return s / 3;
      }, mesh, Math.max(0.08, this.top[side] + LASH));
      if (off && lm) this.off[side] = off;
      if (!off && old && !(lm && this.off[side])) continue;
      const now = mesh.map((v, i) => v + (off ?? this.off[side] ?? [0, 0, 0])[i]), k = old ? 1 - Math.exp(-dt / (now[0] < old[0] ? DOWN : UP)) : 1;
      this.hair[side] = old ? old.map((v, i) => v + k * (now[i] - v)) : now;
    }
  }

  // For the eye as it is drawn now. off, edge: of the photo; what the mesh was off by there counts until something has been seen here
  at(pts, side, w, h, eye, { off, edge }) {
    const c = this.edge[side], hair = this.hair[side] ?? meshEdge(pts, side, w, h, eye).map((v, i) => v + off[i]);
    for (let i = 0; i < 3; i++) c[i] = hair[i] - (i ? 0 : NEAR);
    c[0] = Math.min(c[0], Math.max(edgeAt(edge, 0) + REACH, this.top[side] + LASH + FADE));
    let room = Infinity; for (const u of [-0.3, -0.15, 0, 0.15, 0.3]) room = Math.min(room, edgeAt(c, u) - (this.top[side] + LASH) * (1 - (u / 0.6) ** 2));
    this.lift[side] = Math.max(0, 0.045 - room); c[0] += this.lift[side]; room += this.lift[side];
    c[3] = Math.min(FADE, room);
    return c;
  }
}
