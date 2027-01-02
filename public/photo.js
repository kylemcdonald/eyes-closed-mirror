// When is a camera frame good enough for the photo that gets its eyes closed? The photo is on screen for as long as the
// visitor stays, so a second of patience pays off.
//
// Never without: a face, both eyes inside the picture, large enough. Wanted: some room around the eyes, a face towards the
// camera, no hand in front of it, and a head that holds still, for a moment. Of the frames in that moment the sharpest becomes the photo. Whoever
// can't give us that (a tablet at a fixed angle, a child) still gets the best frame there was, after a while.
import { EYE_R, EYE_L } from './face.js';

export const ROOM = 0.3;     // from the eyelids to the edge of the camera picture, in distances between the outer eye corners
export const SEEN = 0.15;    // the same to the edge of the part that the screen shows
export const SPEED = 0.7;    // of the eyes, in the same distance per second. In dim light the shutter is open for a whole
                             // frame, 1/30 s, and then this is a blur of 2.3%
export const HAND = 0.01;           // share of the patches around the eyes (handShare) that is a hand: a fingertip at the edge
const CLEAR = 300;           // ms since the last sign of a hand. Its edge is blurred and it throws a shadow
export const HOLD = { first: 250, later: 700 }; // ms that all of it has to last
const WINDOW = 120;          // ms over which the speed is measured: the landmarks tremble from frame to frame
const PATIENCE = 3000;       // ms with both eyes in the picture, then the best frame so far has to do
const VEILED = 2500;         // ms with something else in front of an eye (clear.js: hair, another head). It may always be there, like glasses that reflect,
export const MUCH = 2;            // but those never cover that much more than they may. That is somebody else, and about to go
const COVERED = 8000;        // ms with a hand in the way. It may be none (a beard, glasses), so take a photo then, but only until there is a better one
const SLOW = 500;            // ms before "hold still" or "center your face" shows because of what is only wanted
const CENTER = 'Center your face', FACE = 'Face the camera', EYES = 'Show both eyes', STILL = 'Hold still';
const N = 48;                // size of an eye when its sharpness is measured

// How the face is placed: `lm` in 0..1 of a picture of w x h, of which the screen shows the middle viewW x viewH part (scaled
// to cover it). All lengths in distances between the outer eye corners.
export function placed(lm, w, h, viewW = w, viewH = h) {
  const iod = Math.hypot((lm[33].x - lm[263].x) * w, (lm[33].y - lm[263].y) * h), scale = Math.max(viewW / w, viewH / h);
  const outX = (w - viewW / scale) / 2, outY = (h - viewH / scale) / 2;
  let room = Infinity, seen = Infinity;
  for (const i of [...EYE_R, ...EYE_L]) {
    const x = lm[i].x * w, y = lm[i].y * h, edge = Math.min(x, w - x), end = Math.min(y, h - y);
    room = Math.min(room, edge, end); seen = Math.min(seen, edge - outX, end - outY);
  }
  return { iod, room: room / iod, seen: seen / iod };
}

// How sharp the eyes are: the mean step from pixel to pixel in both, cut out level and at a fixed size.
let probe;
export function sharpness(image, lm, w, h) {
  probe ??= Object.assign(document.createElement('canvas'), { width: 2 * N, height: N }).getContext('2d', { alpha: false, willReadFrequently: true });
  const a = [lm[33].x * w, lm[33].y * h], b = [lm[263].x * w, lm[263].y * h], iod = Math.hypot(b[0] - a[0], b[1] - a[1]), c = (b[0] - a[0]) / iod, s = (b[1] - a[1]) / iod, k = N / (0.42 * iod);
  probe.imageSmoothingQuality = 'medium';
  [[a, 1], [b, -1]].forEach(([p, side], e) => {
    const x = p[0] + side * 0.15 * iod * c, y = p[1] + side * 0.15 * iod * s;
    probe.save(); probe.beginPath(); probe.rect(e * N, 0, N, N); probe.clip();
    probe.setTransform(k * c, -k * s, k * s, k * c, e * N + N / 2 - k * (c * x + s * y), N / 2 - k * (c * y - s * x));
    probe.drawImage(image, 0, 0); probe.restore();
  });
  return steps(probe.getImageData(0, 0, 2 * N, N).data, 2 * N, N);
}
export function steps(d, w, h) {
  const v = new Uint16Array(w * h); let sum = 0, n = 0;
  for (let i = 0; i < v.length; i++) v[i] = d[4 * i] + d[4 * i + 1] + d[4 * i + 2]; // all three: red light leaves nothing in green
  for (let y = 0; y < h - 1; y++) for (let x = 0; x < w - 1; x++) {
    if (x === w / 2 - 1) continue; // where the two eyes meet
    const i = y * w + x;
    sum += (v[i + 1] - v[i]) ** 2 + (v[i + w] - v[i]) ** 2; n++;
  }
  return Math.sqrt(sum / n) / 3;
}

export class PhotoGuard {
  // `keep()`: put this frame aside, it is the best one so far.
  constructor(keep = () => {}) { this.keep = keep; this.reset(); }
  reset() { this.path = []; this.good = this.spent = this.covered = this.veiled = 0; this.veilAt = this.muchAt = -1e9; this.blind = false; this.handAt = -1e9; this.last = -1e9; this.best = null; this.wait = { why: '', since: 0 }; this.speed = 0; }

  // One frame with a face. `pose`: capturePose() of it. `sharp()`: how sharp the eyes are. `blocked`: another reason against
  // a photo. `hand`: how much of the patches around the eyes is one, 0..1, or null as long as nobody knows, but will soon.
  // `veil`: how much else there is in front of an eye, 1 is the most there may be.
  // `must`: there is a photo already, take only a good one. Returns
  // why this frame isn't good (''), the `hint` for the visitor, and whether to `take` the best one now.
  look({ lm, w, h, viewW, viewH, pose, sharp, hold = HOLD.first, blocked = '', hand = 0, veil = 0, must = false, t }) {
    if (t - this.last > 500) this.reset();
    const passed = Math.min(100, t - this.last); this.last = t;
    const { iod, room, seen } = placed(lm, w, h, viewW, viewH), speed = this.speed = this.moving(lm, w, h, iod, t);
    const never = !pose.framed ? CENTER : iod <= 40 ? 'Move closer' : blocked;
    if (never) { this.good = 0; return { ...this.say(never, t, 0), take: false }; }
    if (hand > HAND) this.handAt = t;
    const covered = t - this.handAt < CLEAR; // no patience with a hand: it would be in the picture for as long as the visitor stays
    if (veil > 1) this.veilAt = t; if (veil > MUCH) this.muchAt = t;
    const veiled = !covered && t - this.veilAt < CLEAR;
    if (covered) this.covered += passed; else { this.spent += passed; if (veiled) this.veiled += passed * (t - this.muchAt < CLEAR ? VEILED / COVERED : 1); }
    // Frames from before the hands were known may have one in front of the eyes, also if there is none any more: it may have just gone.
    if (this.blind && hand !== null) this.best = null;
    this.blind = hand === null;
    const tight = room < ROOM || seen < SEEN, why = covered || veiled ? EYES : tight ? CENTER : !pose.facing ? FACE : speed > SPEED ? STILL : '';
    // A good frame is better than any other, and any other is better than one with a hand. Among those it counts how much is
    // wrong, more than how sharp they are.
    const over = (v, limit) => Math.max(0, v / limit - 1), good = why ? covered ? 0 : veiled ? 0.5 : 1 : 2;
    const score = sharp() / (1 + over(speed, SPEED) + 3 * over(pose.turn, 1) + 20 * (hand ?? 0) + 3 * over(veil, 1) + (tight ? 2 : 0));
    // Whether the head moves. One frame can't tell, nor can two in quick succession, but a slow device has no more than two in this time.
    const known = this.path.length > 2 || (this.path.length === 2 && t - this.path[0][4] >= WINDOW);
    if (known && (!this.best || good > this.best.good || (good === this.best.good && score > this.best.score))) { this.best = { good, score, why, t, covered: covered || veiled }; this.keep(); }
    this.good = why ? 0 : this.good || t;
    return { ...this.say(why, t, why === FACE ? 0 : SLOW), take: !this.blind && ((!why && t - this.good >= hold) || (!must && ((this.spent >= PATIENCE && !covered && !this.best?.covered) || (this.veiled >= VEILED && !covered && !!this.best) || this.covered >= COVERED))) };
  }
  // A hint that comes and goes with every tremble helps nobody.
  say(why, t, delay) {
    if (why !== this.wait.why) this.wait = { why, since: t };
    return { why, hint: why && t - this.wait.since >= delay ? why : '' };
  }
  // Of the faster of the two outer eye corners: that also catches a head that turns, rolls or comes closer.
  moving(lm, w, h, iod, t) {
    const now = [lm[33].x * w, lm[33].y * h, lm[263].x * w, lm[263].y * h, t], path = this.path;
    path.push(now); while (path.length > 2 && t - path[1][4] >= WINDOW) path.shift();
    const old = path[0], dt = (t - old[4]) / 1000;
    return dt > 0 ? Math.max(Math.hypot(now[0] - old[0], now[1] - old[1]), Math.hypot(now[2] - old[2], now[3] - old[3])) / iod / dt : 0;
  }
}

// How much of what the closed eyes are painted on is a hand. `mask`: n x n, 0-255, how much each place looks like a hand or a
// sleeve, for the square `rect` [x, y, w, h] in 0..1 of the picture. The patches are those of eyelids.js, with a margin.
// `cloth`: how much of that is cloth. A headscarf or a beanie is next to the eyes for as long as somebody is there, and is no hand: with those, 26 of 345
// people waited 8 s for nothing. So cloth only counts where the closed eye is painted, and there it may be twice as much.
const CLOTH = 0.02;
const PATCH = 0.55 * 1.4;    // their side, in distances between the outer eye corners
export function handShare(mask, n, rect, lm, w, h, cloth = null) {
  const ax = lm[33].x * w, ay = lm[33].y * h, bx = lm[263].x * w, by = lm[263].y * h, iod = Math.hypot(bx - ax, by - ay), ux = (bx - ax) / iod, uy = (by - ay) / iod;
  let most = 0;
  for (const [out, inner] of [[33, 133], [263, 362]]) {
    const cx = (lm[out].x + lm[inner].x) * w / 2, cy = (lm[out].y + lm[inner].y) * h / 2; let hit = 0, all = 0, worn = 0, painted = 0;
    for (let j = 0; j < 24; j++) for (let i = 0; i < 24; i++) {
      const paint = Math.hypot(((i + 0.5) / 12 - 1) * 1.4 / 0.97, (((j + 0.5) / 12 - 1) * 1.4 + 0.04) / 0.86) < 0.95; // feather() in eyelids.js
      const a = ((i + 0.5) / 24 - 0.5) * PATCH * iod, b = ((j + 0.5) / 24 - 0.5) * PATCH * iod;
      const u = Math.floor(((cx + a * ux - b * uy) / w - rect[0]) / rect[2] * n), v = Math.floor(((cy + a * uy + b * ux) / h - rect[1]) / rect[3] * n);
      if (u < 0 || v < 0 || u >= n || v >= n) continue;
      const k = v * n + u; all++; if (paint) painted++;
      if (mask[k] > 90) { if (!cloth || 2 * cloth[k] <= mask[k]) hit++; else if (paint) worn++; }
    }
    if (all) most = Math.max(most, hit / all, painted ? worn / painted * HAND / CLOTH : 0);
  }
  return most;
}
