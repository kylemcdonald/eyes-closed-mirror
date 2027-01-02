// Two people in front of the mirror: who is who, and whether this device has the time for two (Company). The worst that can happen is that somebody gets the eyes of the other
// one: when they change places, or one of them walks past behind the other. So everybody is followed from frame to frame, and their
// faces are compared with what they looked like. As long as it isn't clear who is who, nobody gets closed eyes. What a face looks
// like is only kept while the page is open, and never leaves it.
const S = 96, WIDE = 3; // a level picture of the face, this many distances between the outer eye corners wide
let probe, near = null;

// What a face looks like: how bright it is at each of the 468 points of the face mesh, compared to the points around it. So it
// hardly depends on the light, and as the points turn with the head, not on where the face looks either. Without the eyes, which
// blink, and the mouth, which talks. `lm` in 0..1 of an image of w x h.
export function looks(image, lm, w, h) {
  probe ??= Object.assign(document.createElement('canvas'), { width: S, height: S }).getContext('2d', { alpha: false, willReadFrequently: true });
  const ax = lm[33].x * w, ay = lm[33].y * h, bx = lm[263].x * w, by = lm[263].y * h, iod = Math.hypot(bx - ax, by - ay);
  const c = (bx - ax) / iod, s = (by - ay) / iod, k = S / (WIDE * iod), mx = (ax + bx) / 2, my = (ay + by) / 2;
  probe.setTransform(1, 0, 0, 1, 0, 0); probe.fillStyle = '#808080'; probe.fillRect(0, 0, S, S);
  probe.imageSmoothingQuality = 'medium'; probe.setTransform(k * c, -k * s, k * s, k * c, S / 2 - k * (c * mx + s * my), S * 0.42 - k * (c * my - s * mx));
  probe.drawImage(image, 0, 0);
  const at = new Float32Array(468 * 3);
  for (let i = 0; i < 468; i++) { const x = lm[i].x * w - mx, y = lm[i].y * h - my; at[3 * i] = k * (c * x + s * y) + S / 2; at[3 * i + 1] = k * (c * y - s * x) + S * 0.42; at[3 * i + 2] = lm[i].z * w * k; }
  return compare(probe.getImageData(0, 0, S, S).data, at);
}
// Which points count, and the points around each. The same for everybody, taken from the first face.
function surroundings(at) {
  const iod = S / WIDE, d = (i, j) => Math.hypot(at[3 * i] - at[3 * j], at[3 * i + 1] - at[3 * j + 1], at[3 * i + 2] - at[3 * j + 2]);
  const mid = (i, j) => [(at[3 * i] + at[3 * j]) / 2, (at[3 * i + 1] + at[3 * j + 1]) / 2];
  const off = (i, [x, y], a, b) => Math.hypot((at[3 * i] - x) / a, (at[3 * i + 1] - y) / b) > iod, right = mid(33, 133), left = mid(263, 362), mouth = mid(13, 14);
  const use = Array.from({ length: 468 }, (_, i) => i).filter((i) => off(i, right, 0.27, 0.13) && off(i, left, 0.27, 0.13) && off(i, mouth, 0.42, 0.3));
  return use.map((i) => { const list = use.map((j) => [j, Math.exp(-((d(i, j) / (0.33 * iod)) ** 2) / 2)]).filter(([, v]) => v > 0.05), sum = list.reduce((a, [, v]) => a + v, 0); return { i, list: list.map(([j, v]) => [j, v / sum]) }; });
}
export function compare(d, at) {
  near ??= surroundings(at);
  const v = new Float32Array(468), out = new Float32Array(near.length);
  for (let i = 0; i < 468; i++) {
    const x = Math.max(1, Math.min(S - 2, Math.round(at[3 * i]))), y = Math.max(1, Math.min(S - 2, Math.round(at[3 * i + 1]))); let sum = 0;
    for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) { const p = 4 * ((y + b) * S + x + a), f = (a ? 1 : 2) * (b ? 1 : 2); sum += f * (0.3 * d[p] + 0.59 * d[p + 1] + 0.11 * d[p + 2]); }
    v[i] = Math.log(sum / 16 + 12);
  }
  let mean = 0; near.forEach(({ i, list }, n) => { let a = 0; for (const [j, f] of list) a += f * v[j]; mean += out[n] = v[i] - a; }); mean /= out.length;
  return unit(out.map((x) => x - mean));
}
const unit = (v) => { const e = Math.hypot(...v) || 1; return v.map((x) => x / e); };
// 1: the same picture, 0: nothing in common
export const alike = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

// Which way a face looks: to the side, twice (by the nose and by the depth of the eyes), and up or down. 1 is as far as the head may turn for a photo (capturePose).
export function facing(lm, w, h) {
  const a = lm[33], b = lm[263], dx = (b.x - a.x) * w, dy = (b.y - a.y) * h, iod = Math.hypot(dx, dy), tall = Math.hypot((lm[152].x - lm[10].x) * w, (lm[152].y - lm[10].y) * h);
  return [((lm[1].x - (a.x + b.x) / 2) * w * dx + (lm[1].y - (a.y + b.y) / 2) * h * dy) / (iod * iod) / 0.16, (b.z - a.z) * w / (0.28 * iod), (lm[152].z - lm[10].z) * w / (0.4 * tall)];
}
export const turned = (a, b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));

// The outline of a face, in the order of the points along it
export const OUTLINE = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
// So large that a part of it is outside the picture: nobody can tell whose face it is, it looks like nobody's.
export function tooLarge(lm, w, h) {
  return Math.hypot((lm[263].x - lm[33].x) * w, (lm[263].y - lm[33].y) * h) > 0.28 * Math.min(w, h) && OUTLINE.some((i) => lm[i].x < 0 || lm[i].y < 0 || lm[i].x > 1 || lm[i].y > 1);
}
// Marks a face in a square mask of n x n that shows the part of the picture from x, y on, `s` px wide: whatever is there belongs to that face.
export function mark(mask, n, lm, w, h, x, y, s, value = 255) {
  const p = OUTLINE.map((i) => [(lm[i].x * w - x) / s * n, (lm[i].y * h - y) / s * n]), mx = p.reduce((a, q) => a + q[0], 0) / p.length, my = p.reduce((a, q) => a + q[1], 0) / p.length;
  for (const q of p) { q[0] = mx + 1.05 * (q[0] - mx); q[1] = my + 1.05 * (q[1] - my); }
  for (let j = Math.max(0, Math.ceil(Math.min(...p.map((q) => q[1])))); j < n && j <= Math.max(...p.map((q) => q[1])); j++) {
    let from = Infinity, to = -Infinity; // the outline is convex, more or less: one stretch in each row
    p.forEach(([ax, ay], i) => { const [bx, by] = p[(i + 1) % p.length]; if ((ay <= j) === (by <= j)) return; const q = ax + (j - ay) / (by - ay) * (bx - ax); from = Math.min(from, q); to = Math.max(to, q); });
    if (from < n && to > 0) mask.fill(value, j * n + Math.max(0, Math.floor(from)), j * n + Math.min(n, Math.ceil(to)));
  }
}

// Where a face is and how big, in px of the frame. `d`: the distance between the outer eye corners, at least 0.6 of the height of the
// upper face, because that distance shrinks when the head turns.
export function place(lm, w, h) {
  const p = (i) => [lm[i].x * w, lm[i].y * h], [ax, ay] = p(33), [bx, by] = p(263), [tx, ty] = p(10), [nx, ny] = p(2);
  return { x: (ax + bx) / 2, y: (ay + by) / 2, d: Math.max(Math.hypot(bx - ax, by - ay), 0.6 * Math.hypot(tx - nx, ty - ny)) };
}
export const apart = (a, b) => Math.hypot(a.x - b.x, a.y - b.y) / Math.max(a.d, b.d); // two heads side by side: 1.6 and more

const SAME = 0.5;        // closer together than this they are one and the same face
const CLOSE = 0.95;      // one is so far in front of the other that only their eyes can be seen
const TOUCH = 1.1;       // one is a little in front of the other: from here on they may be mixed up
const NEAR = 1.6;        // side by side: they are compared more often
const CHECK = 250, HURRY = 70; // ms from one comparison to the next: when all is well, and when it isn't
const SURE = 0.5;        // so much evidence, added up over the comparisons, settles it. A single one counts for 0.35 at most
const KNOWN = 0.5, OTHER = 0.3; // more alike than KNOWN: the same person is back. Less than OTHER: it is somebody else
const AGAIN = 0.7;       // if nobody else is known, a face has to be this much alike to be the same person again
const BRIEF = 700;       // ms that a face can be lost while its person is still there
const LOST = 10000;      // ms until somebody who can't be seen is forgotten here
const PUZZLE = 2500;     // ms without an answer: then it is taken for somebody new

const nobody = () => ({ lm: null, at: -1e9, place: null, looks: null, stranger: 0, behind: false, sum: 0, like: 0, unclear: 0, learned: 0, asked: false });
export class Crowd {
  constructor() { this.slots = [nobody(), nobody()]; this.touching = false; this.front = 0; this.next = 0; this.nextSearch = 0; }
  // Somebody's photo has been taken: this is what they look like.
  met(k, l) { Object.assign(this.slots[k], { looks: l, sum: 1, like: 1, unclear: 0 }); }
  forget(k) { Object.assign(this.slots[k], nobody()); }
  // Up to now there was one person here, `k`. `known`: what they looked like in their photo, if there is one, `now`: how they look now.
  // Somebody else may have come between them and the camera just now, and then it has to be shown again who this is.
  // `suspect`: there was a reason to think so.
  begin(k, { lm, known, now, suspect = false }, w, h, t) {
    this.forget(0); this.forget(1); Object.assign(this, { touching: false, front: k, next: t, nextSearch: 0 });
    const like = known && now ? alike(known, now) : 0;
    Object.assign(this.slots[k], { lm, at: t, place: place(lm, w, h), looks: known ?? null, sum: like >= CAREFUL ? 1 : like >= KNOWN && !suspect ? 0.55 : 0.2, like, asked: suspect });
  }
  // Is this the person whose photo was taken?
  certain(k) { return !this.slots[k].looks || this.slots[k].sum > SURE; }
  // The face that is in front of this one, or right next to it.
  before(k) {
    const [s, o] = [this.slots[k], this.slots[1 - k]]; return this.front !== k && o.lm && s.place && apart(s.place, o.place) < 2 ? o.lm : null;
  }
  // Those of all the faces in the picture that belong to nobody yet, the two largest, each with the one in front of it.
  unseen(found, faces, w, h) {
    const there = faces.filter(Boolean).map((lm) => ({ lm, ...place(lm, w, h) }));
    return found.map((lm) => ({ lm, ...place(lm, w, h) })).filter((f) => !there.some((o) => apart(o, f) < SAME)).sort((a, b) => b.d - a.d).slice(0, 2)
      .map((f) => ({ lm: f.lm, cover: there.find((o) => apart(o, f) < 2 && o.d > 0.9 * f.d)?.lm ?? null }));
  }
  // Whether to look for faces in the whole picture: always as long as nobody is there, often after somebody got lost, now and then for somebody new.
  search(t) {
    const there = this.slots.filter((s) => s.lm).length;
    if (there === 2 || t < this.nextSearch) return false;
    this.nextSearch = there ? t + (this.slots.some((s) => !s.lm && s.at > t - 3000) ? 120 : 500) : t;
    return true;
  }
  // One frame. `faces`: for each person, the face that was found where theirs was in the frame before, or null. `found`: all the faces
  // in the picture, if somebody searched it. `see(lm)`: looks() of a face in this frame. Returns for each person { lm, hide, fresh, moved }:
  // hide: no closed eyes now. fresh: this is somebody else than before. moved: the face is not where theirs was. doubt: probably the
  // same person as before, but a new photo would be better.
  look(faces, found, see, w, h, t) {
    const S = this.slots, out = S.map(() => ({ lm: null, hide: false, fresh: false, moved: false, doubt: false })), at = (lm) => place(lm, w, h), seen = new Map();
    const view = (n) => { if (!seen.has(n.lm)) seen.set(n.lm, see(n.lm)); return seen.get(n.lm); };
    const ask = (k, sum = 0.2) => { S[k].sum = Math.min(S[k].sum, sum); S[k].asked = true; this.next = t; }; // it has to be shown again who this is
    let now = faces.map((lm) => lm && { lm, ...at(lm) });
    // Both have ended up on the same face: that of whoever is in front. Whose is it?
    if (now[0] && now[1] && apart(now[0], now[1]) < SAME) {
      const v = S.map((s) => (s.looks ? alike(view(now[0]), s.looks) : 0)), k = v[1] > v[0] ? 1 : 0; now[1 - k] = null; S[1 - k].behind = true; ask(k);
    }
    const both = !now[0] && !now[1]; // lost at the same time
    // Faces that nobody has yet
    for (const f of (found ?? []).map((lm) => ({ lm, ...at(lm) })).sort((a, b) => b.d - a.d)) {
      if (now.some((n) => n && apart(n, f) < SAME)) continue;
      const open = [0, 1].filter((k) => !now[k]); if (!open.length) break;
      const l = view(f), like = (s) => (s.looks ? alike(l, s.looks) : -1), k = open.sort((a, b) => like(S[b]) - like(S[a]))[0], s = S[k], v = like(s);
      const take = (fresh) => { now[k] = f; out[k].moved = true; out[k].fresh = fresh; s.stranger = 0; if (fresh) s.looks = null; s.like = s.looks ? v : 0; };
      if (!s.looks) { take(s.place && t - s.at > 300); continue; }
      const gone = t - s.at, there = !s.place || apart(s.place, f) < CLOSE, other = like(S[1 - k]);
      if (there && gone < BRIEF && v >= OTHER && !s.behind && (!S[1 - k].looks || (!both && S[1 - k].sum > SURE))) { take(false); continue; }
      if ((there || s.behind || gone < BRIEF) && v >= KNOWN && v > other + 0.1) { take(false); ask(k, !S[1 - k].looks ? (v >= CAREFUL ? 1 : 0.2) : both ? -0.3 : 0); continue; } // one look can be chance
      s.stranger ||= t;
      if (t - s.stranger >= (v < OTHER ? 250 : there || s.behind ? 1000 : 0)) take(true); // whoever has left the picture gets a new photo, the same person too
    }
    // They have met, or one has gone behind the other or come out again: from now on it isn't clear who is who.
    const gap = now[0] && now[1] ? apart(now[0], now[1]) : null, touching = gap != null && gap < (this.touching ? TOUCH + 0.1 : TOUCH);
    if (touching && !this.touching) { ask(0); ask(1); }
    this.touching = touching;
    S.forEach((s, k) => {
      const o = now[1 - k]; if (now[k]) { if (s.behind) { ask(k, 0); if (o) ask(1 - k); } s.behind = false; return; }
      if (!s.place) return;
      if (!s.behind && o && t - s.at < BRIEF && apart(s.place, o) < NEAR) { s.behind = true; ask(1 - k); }
      // Behind the other one, or out of the picture: nothing may be painted there.
      const { x, y, d } = s.place, outside = Math.min(x, w - x, y, h - y) < 0.9 * d; if (s.behind || outside) out[k].hide = true;
      if (outside && !s.behind && t - s.at > BRIEF) s.looks = null;
    });
    if (t >= this.next && S.some((s) => s.looks) && (now[0] || now[1])) {
      const l = now.map((n) => n && view(n)), v = this.evidence(l);
      S.forEach((s, k) => { if (l[k]) s.like = s.looks ? s.like + (alike(l[k], s.looks) - s.like) * 0.5 : 0; });
      S.forEach((s, k) => { if (v[k] < -0.1) s.sum = Math.min(s.sum, 0.2); if (v[k] != null) s.sum = Math.max(-1, Math.min(1, s.sum + Math.max(-0.35, Math.min(0.35, v[k])))); });
      const no = S.map((s, k) => !!now[k] && s.sum < -SURE), yes = S.map((s, k) => !!now[k] && s.sum > SURE);
      if ((no[0] && (no[1] || (!now[1] && S[1].looks))) || (no[1] && !now[0] && S[0].looks)) { // the other way round
        now = [now[1], now[0]]; for (const o of out) o.moved = true; out.reverse();
        const [a, b] = S.map(({ at, place, behind, sum }) => ({ at, place, behind, sum: Math.abs(sum), like: KNOWN })); Object.assign(S[0], b); Object.assign(S[1], a);
      } else for (const k of [0, 1]) if (no[k] && yes[1 - k] && S[k].looks) { now[k] = null; out[k].hide = S[k].behind = true; S[k].sum = 0; } // both are on the face of the other one
      if (S.every((s, k) => !now[k] || !s.looks || s.sum > SURE) && !touching) S.forEach((s, k) => { // keep up with the light, and with how they look from other sides
        if (now[k] && s.looks && t - s.learned > 1000 && l[k] && v[k] > 0.1 && alike(l[k], s.looks) > 0.4) { s.looks = unit(s.looks.map((x, i) => 0.9 * x + 0.1 * l[k][i])); s.learned = t; }
      });
      this.next = t + (gap < NEAR && gap != null || S.some((s, k) => now[k] && s.looks && s.sum <= SURE) ? HURRY : CHECK);
    }
    // One covers the other so far that only the eyes of the one in front can be seen: that is the face that looks more like its owner.
    // The other one is often taken for a face halfway between the two. Then it is better to look for it again.
    if (gap > 2 || gap == null) this.front = now[1] && !now[0] ? 1 : now[0] && !now[1] ? 0 : now[0] && now[0].d > now[1].d ? 0 : 1;
    else if (S[1 - this.front].like > S[this.front].like + 0.15) this.front = 1 - this.front;
    if (now[0] && now[1] && gap < CLOSE && S.some((s) => s.looks)) {
      const k = 1 - this.front; out[k].hide = true;
      if (S[k].like < KNOWN) { now[k] = null; S[k].behind = true; }
    }
    S.forEach((s, k) => { // recognized again, but only because nobody else is known who could look like this
      if (!now[k] || !s.asked || !s.looks || s.sum <= SURE) return;
      s.asked = false; out[k].doubt = !S[1 - k].looks && s.like < CERTAIN;
    });
    S.forEach((s, k) => {
      const n = now[k];
      if (n && s.looks && s.sum <= SURE) { out[k].hide = true; s.unclear ||= t; if (t - s.unclear > PUZZLE) { out[k].fresh = true; s.looks = null; s.unclear = 0; } } else s.unclear = 0;
      s.lm = out[k].lm = n?.lm ?? null;
      if (n) { s.at = t; s.place = { x: n.x, y: n.y, d: n.d }; } else if (s.place && t - s.at > LOST) this.forget(k);
    });
    return out;
  }
  // For each person, whether their face is their own (above 0) or that of the other one (below). `seen`: looks() of the faces.
  evidence(seen) {
    const S = this.slots, like = (k, j) => alike(seen[k], S[j].looks);
    if (S[0].looks && S[1].looks) { // the more alike the two are, the more a small difference says
      const weight = 0.65 / Math.sqrt(Math.max(0.03, 1 - alike(S[0].looks, S[1].looks)));
      return [0, 1].map((k) => (seen[k] ? weight * (like(k, k) - like(k, 1 - k)) : null));
    }
    const j = S[0].looks ? 0 : 1, o = 1 - j, v = [null, null]; // the only one whose photo has been taken
    if (seen[j] && seen[o]) { v[j] = like(j, j) - like(o, j); v[o] = v[j]; } // which of the two faces fits better?
    // Only one face, and only one is known. Two people can look alike, so in between it stays unclear, and that ends with a new photo.
    else if (S[j].sum <= SURE && seen[j]) v[j] = 2 * (like(j, j) - AGAIN);
    else if (seen[o]) v[o] = 2 * (CAREFUL - like(o, j));
    return v;
  }
}

// What the face detector says, for each of its 896 anchors: 16 numbers in px of its picture of s x s (the box, then right eye, left eye,
// nose, mouth and ears) and a score. Returns the faces, the surest first: { x, y, d } like place().
let anchors = null;
export function eyesOf(boxes, scores, s) {
  anchors ??= [[16, 2], [8, 6]].flatMap(([n, each]) => Array.from({ length: n * n * each }, (_, i) => { const c = Math.floor(i / each); return [(c % n + 0.5) / n, (Math.floor(c / n) + 0.5) / n]; }));
  const all = [];
  anchors.forEach(([ax, ay], i) => {
    if (!(scores[i] > 0)) return; // before the sigmoid: under 50% sure
    const v = (j) => boxes[16 * i + j], [rx, ry, lx, ly] = [v(4) + ax * s, v(5) + ay * s, v(6) + ax * s, v(7) + ay * s];
    // The two points are in the middle of the eyes. That distance shrinks when the head turns, the height of the face doesn't.
    all.push({ x: (rx + lx) / 2, y: (ry + ly) / 2, d: Math.max(1.45 * Math.hypot(lx - rx, ly - ry), 0.55 * v(3)), score: scores[i] });
  });
  return all.sort((a, b) => b.score - a.score).reduce((faces, f) => (faces.some((o) => apart(o, f) < SAME) ? faces : [...faces, f]), []);
}

// Is the mirror for one or for two? With one person it does what it always did, and only looks around now and then, for no more than 3%
// of the time. For somebody else there has to be time: this device shows how long it takes for one, and later for both.
export const TWICE = 1.8;    // two people take about this many times as long as one: 1.1 to 1.6 on computers, 2.1 on an iPhone
const TOO_SLOW = 62;         // ms from a camera picture to the screen: with more than this there is no room for two
const LEARN = 10;            // pictures before anything is known about this device
const LOOK = [200, 1500], SHARE = 0.03, SOON = 120; // ms from one look around to the next, and to the one that has to confirm it
const EXPECT = { first: 10000, back: 30000 };      // ms in which somebody is likely to come, so looking may take 10% of the time: after the start, and after somebody has left
const STRANGE = 0.6;         // less alike than this, several times in a row: somebody else. The same person is nearly always above it
const CAREFUL = 0.75;        // more alike than this: probably the same person. 93% of other people are below
const CERTAIN = 0.8;         // more alike than this: still the same person, whatever happened. 97% of other people are below
const MISSED = 500;          // ms without a face, long enough for somebody else to come
const JUMP = 0.012;          // distances between the eyes per ms: nobody moves that fast
const GONE = 3000;           // ms alone, then the mirror is for one again
const PATIENCE = 2000;       // ms that it may take too long
export class Company {
  constructor(always = false) { Object.assign(this, { always, two: always, one: 0, both: 0, n: 0, m: 0, look: 4, next: 0, hits: 0, until: 0, pause: 30000, doubt: 2000, seen: 0, met: false, slow: 0, over: false, odd: 0, like: 1, likes: 0, compared: 0, suspect: false, since: 0, last: null, doubts: 0, alarms: [0, 0, 0] }); }
  // One picture took `ms`. `busy`: somebody's eyes are being closed right now, which slows everything down for a moment.
  frame(ms, t, busy) {
    if (busy) { this.slow = 0; return; }
    if (!this.two) { this.n++; this.one += (ms - this.one) * Math.max(1 / this.n, 0.05); return; }
    this.m++; this.both += (ms - this.both) * Math.max(1 / this.m, 0.05);
    if (this.m < 15 || this.both <= TOO_SLOW) this.slow = 0; else this.slow ||= t;
    if (!this.always && this.slow && t - this.slow > PATIENCE) this.over = true;
  }
  get known() { return this.n >= LEARN; }
  get room() { return this.known && (this.proven || this.one * TWICE <= TOO_SLOW); } // `proven`: it was fast enough for two a moment ago
  // Alone: is it time to look at the face again, and does it make sense to look for another one too?
  due(t) { this.expect ??= t + EXPECT.first; return !this.two && this.known && t >= this.next; }
  wanted(t) { return this.room && t >= this.until; }
  // How much the face looks like the one in the photo (alike). 2: this is somebody else, who has taken the place of the first one.
  // 1: it could be. Then a new photo is faded in over the eyes that are there. If it was the same person after all, nobody will notice.
  stranger(like, t) {
    if (t - this.compared > 5 * SOON) this.odd = this.doubts = 0;
    Object.assign(this, { like, compared: t, likes: this.likes + 1, odd: like < STRANGE ? this.odd + 1 : 0, doubts: this.suspect && like < CERTAIN ? this.doubts + 1 : 0 });
    if (like >= CERTAIN) this.suspect = false;
    return this.settle(this.odd >= (this.suspect ? 3 : 5) ? 2 : this.doubts >= 3 ? 1 : 0);
  }
  // Whether the memory of how this person looks may follow what is seen now
  learns(like) { return !this.suspect && like > CAREFUL; }
  settle(v) { if (v) Object.assign(this, { suspect: false, odd: 0, doubts: 0 }); return v; }
  // There was a reason to suspect something, but this head is turned another way than in the photo, and nothing can be compared: don't wait for long.
  unseen(t) { return this.settle(this.suspect && t - this.since > 1000 ? 1 : 0); }
  // Every picture with one person: `p` is the place() of the face, or null. If it was gone for long or has jumped, it may belong to somebody else now.
  // True: it has jumped.
  follow(p, t) {
    if (!p) return false; // in dim light a face is often lost for a moment, and that alone means nothing
    const l = this.last, gap = l ? t - l.t : 0, jumped = !!l && apart(p, l) > Math.max(0.5, Math.min(1, JUMP * gap));
    if (jumped || gap > MISSED) Object.assign(this, { suspect: true, since: t });
    if (jumped) this.next = Math.min(this.next, t);
    this.last = { ...p, t }; return jumped;
  }
  // Somebody has looked, for `ms`. True: from now on the mirror is for two. One look can be wrong, unless it was very sure (`other` is 2).
  looked(other, t, ms) {
    this.look += (ms - this.look) * 0.2; this.hits = other ? this.hits + other : 0;
    this.next = t + (other || this.odd || this.doubts ? SOON : Math.max(LOOK[0], Math.min(LOOK[1], this.look / (t < this.expect ? 0.1 : SHARE))));
    if (this.hits < 2) return false;
    Object.assign(this, { two: true, hits: 0, odd: 0, seen: t, met: false, slow: 0, over: false, m: 0, both: 0 });
    return true;
  }
  // With two: `n` of them are there. True: one has been alone for long enough.
  there(n, t) { if (n === 2) { this.seen = t; this.met = true; this.doubt = 2000; } return !this.always && t - this.seen > GONE; }
  // For one again. If it was too slow, or if there never was a second face, the next attempt has to wait, longer every time.
  alone(t) {
    this.proven = this.met && !this.over && this.m >= 15 && this.both <= TOO_SLOW;
    if (this.over) { this.until = t + this.pause; this.pause *= 4; } else if (!this.met) { this.until = t + this.doubt; this.doubt = Math.min(60000, 2 * this.doubt); }
    if (this.met) this.expect = t + EXPECT.back;
    Object.assign(this, { two: false, over: false, slow: 0, hits: 0, odd: 0, doubts: 0, last: null, next: t + LOOK[0] });
  }
}
