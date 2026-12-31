// Has the light on the face changed so much that the photo with the closed eyes doesn't fit any more? The composite matches
// the lids to the brightness and color of the skin around them, so more or less of the same light is fine. What it can't do is
// move the shading: light from one side instead of from everywhere, or a face that was in the dark and now faces a lamp.
//
// Twelve spots on the forehead, the cheeks and the nose are compared with the same spots in the photo, several times a second.
const N = 32, SPAN = 1.6; // the face around the eyes, cut out level, this many distances between the outer eye corners wide
const SPOTS = [[-0.36, -0.5], [0, -0.55], [0.36, -0.5], [-0.5, 0.3], [0.5, 0.3], [-0.27, 0.32], [0.27, 0.32], [-0.36, 0.56], [0.36, 0.56], [0, 0.12], [-0.15, 0.42], [0.15, 0.42]];
const FLOOR = 0.006;         // added to the brightness (0..1, linear): differences between black and nearly black don't count
// In stops (a factor of 2 each). Measured on eight test people: from here on the lids of the old photo are visibly off, by 4 to 17 of 255
// in the worst place. Half as much light, warm light or 1.3 times as much light: 1 to 4.
export const LIMIT = { pattern: 0.35, brighter: 0.65, darker: 1.8 };
const CHECK = [66, 200];     // ms from one look to the next: the first, or longer where a look takes more than SHARE of the time
const SHARE = 0.02;
const STEADY = 500;          // ms without a change: not while the head turns, a shadow passes or the camera adjusts its exposure
const WANDER = 2000;         // ms with other shading, after which it may still get brighter and darker: some rooms and cameras never settle
const SWAP = 1000;           // ms from one change back to an earlier photo to the next
const PAUSE = 2500;          // ms from one photo to the next, longer with every other one in the last minute

let probe;
// The brightness of the spots in stops. `lm` in 0..1 of an image of w x h.
export function lightOf(image, lm, w, h) {
  probe ??= Object.assign(document.createElement('canvas'), { width: N, height: N }).getContext('2d', { alpha: false, willReadFrequently: true });
  const ax = lm[33].x * w, ay = lm[33].y * h, bx = lm[263].x * w, by = lm[263].y * h, iod = Math.hypot(bx - ax, by - ay);
  const c = (bx - ax) / iod, s = (by - ay) / iod, k = N / (SPAN * iod), x = (ax + bx) / 2, y = (ay + by) / 2;
  probe.imageSmoothingQuality = 'medium';
  probe.setTransform(k * c, -k * s, k * s, k * c, N / 2 - k * (c * x + s * y), N / 2 - k * (c * y - s * x));
  probe.drawImage(image, 0, 0);
  return spots(probe.getImageData(0, 0, N, N).data);
}
export function spots(d) {
  return Float32Array.from(SPOTS, ([x, y]) => {
    const cx = Math.round((x / SPAN + 0.5) * N - 0.5), cy = Math.round((y / SPAN + 0.5) * N - 0.5); let sum = 0;
    for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) { const p = 4 * ((cy + j) * N + cx + i); sum += 0.3 * (d[p] / 255) ** 2.2 + 0.59 * (d[p + 1] / 255) ** 2.2 + 0.11 * (d[p + 2] / 255) ** 2.2; }
    return Math.log2(sum / 9 + FLOOR);
  });
}

// From light a to light b, in stops: how much brighter all of it is, and how differently it is spread. The two spots that
// stand out most don't count: a strand of hair, a reflection on glasses.
export function change(a, b) {
  const d = Array.from(a, (v, i) => b[i] - v), mean = d.slice().sort((p, q) => p - q).slice(3, -3).reduce((p, q) => p + q) / (d.length - 6);
  const rest = d.map((v) => (v - mean) ** 2).sort((p, q) => p - q).slice(0, -2);
  return { mean, pattern: Math.sqrt(rest.reduce((p, q) => p + q) / rest.length) };
}
// 1 and more: another light altogether
export function score(a, b) {
  const { mean, pattern } = change(a, b);
  return Math.max(pattern / LIMIT.pattern, mean / LIMIT.brighter, -mean / LIMIT.darker);
}

export class LightWatch {
  constructor() { this.cost = 0; this.reset(); }
  get every() { return Math.max(CHECK[0], Math.min(CHECK[1], this.cost / SHARE)); }
  // How long a look took. Some browsers only count whole ms, so it is an average.
  spent(ms) { this.cost += (Math.min(ms, 20) - this.cost) * (this.cost ? 0.1 : 1); }
  reset() { this.photo = null; this.log = []; this.next = this.rest = 0; this.wanted = false; this.score = 0; this.taken = []; this.other = this.guess = null; this.swapped = -1e9; this.until = 0; }
  // There is a new photo, taken in this light.
  took(light, t) {
    this.photo = light; this.log = []; this.wanted = false; this.other = null; this.next = t + this.every;
    this.taken = this.taken.filter((v) => t - v < 60000); this.pause(PAUSE * 1.6 ** this.taken.length, t); this.taken.push(t);
  }
  pause(ms, t) { this.rest = t + Math.min(ms, 20000); this.wanted = false; }
  due(t) { return !!this.photo && t >= this.next; }
  // Returns whether there should be another photo.
  look(light, t) {
    this.next = t + this.every; this.score = score(this.photo, light);
    // To be steady it has to agree with looks 200 ms apart. With more of them, a room that flickers would never be steady.
    this.now = light; if (!this.log.length || t - this.log.at(-1)[0] >= CHECK[1] - 5) this.log.push([t, light]);
    while (this.log.length > 1 && t - this.log[1][0] >= STEADY) this.log.shift();
    this.other = change(this.photo, light).pattern < LIMIT.pattern ? null : this.other ?? t;
    const loose = this.other !== null && t - this.other >= WANDER ? 2.5 : 1;
    const steady = t - this.log[0][0] >= STEADY && this.log.every(([, v]) => { const { mean, pattern } = change(v, light); return pattern < 0.15 * loose && Math.abs(mean) < 0.2 * loose; });
    // The answer holds until 200 ms later: a photo needs a moment in which it is wanted.
    const yes = steady && t >= this.rest && this.score >= (this.wanted ? 0.7 : 1); if (yes) this.until = t + CHECK[1] - 5;
    return (this.wanted = yes || (this.wanted && t < this.until && this.score >= 0.7));
  }
  // After look(): which of these photos fits the light much better than the one in use? It is there already, so going back to it
  // doesn't wait until the light is steady: two looks in a row are enough. Nor does it have to fit well if the one in use is wrong.
  better(photos, t) {
    const now = this.now, fit = (v) => score(v.light, now), best = photos.filter((v) => v.light).sort((a, b) => fit(a) - fit(b))[0];
    const good = this.score >= 0.4 && t - this.swapped >= SWAP && best && fit(best) < 0.6 * this.score && (fit(best) < 0.5 || this.score >= 1), sure = good && this.guess === best;
    this.guess = good && !sure ? best : null; if (this.guess) this.next = t + 80;
    return sure ? best : null;
  }
  // An earlier photo is back in use. If it doesn't fit well either, there can be a new one as soon as without it.
  back(light, t) { this.photo = light; this.wanted = false; this.other = null; this.swapped = t; }
}
