import test from 'node:test';
import assert from 'node:assert/strict';
import { Crowd, Company, alike, eyesOf, tooLarge } from '../public/people.js';

const W = 1000, H = 600, A = Float32Array.from([1, 0, 0]), B = Float32Array.from([0, 1, 0]), C = Float32Array.from([0, 0, 1]);
// a face at x, y with the eyes d apart; `who`: what it looks like
const face = (who, x, y = 300, d = 100) => { const lm = []; const at = (i, dx, dy) => { lm[i] = { x: (x + dx) / W, y: (y + dy) / H, z: 0 }; }; at(33, -d / 2, 0); at(263, d / 2, 0); at(10, 0, -0.7 * d); at(2, 0, 0.5 * d); lm.who = who; return lm; };
const where = (lm) => (lm[33].x + lm[263].x) / 2 * W, noisy = (v, k, much = 0.35) => { const n = v.map((x, i) => x + much * Math.sin(k * 7.3 + i * 2.1)); const e = Math.hypot(...n); return n.map((x) => x / e); };
// Lets a scene run. `scene(t)`: the faces that can be seen, nearest first. Each person is followed the way gpu.js does it: it takes
// the face that is nearest to where theirs was. Closed eyes belong to whoever `met` was called for.
function run(scene, ms, { known = [], photo = 400, blurred = () => false } = {}) {
  const c = new Crowd(), eyes = known.slice(), since = [0, 0], log = []; known.forEach((v, k) => { if (v) c.met(k, v); });
  for (let t = 0, n = 0; t < ms; t += 33, n++) {
    const all = scene(t), faces = c.slots.map((s) => { const p = s.lm && where(s.lm), f = s.lm && all.map((lm) => [Math.abs(where(lm) - p), lm]).sort((a, b) => a[0] - b[0])[0]; return f && f[0] < 90 ? f[1] : null; });
    const r = c.look(faces, c.search(t) ? all : null, (lm) => noisy(lm.who, n, blurred(t) ? 3 : 0.35), W, H, t);
    r.forEach((v, k) => { if (v.fresh) { eyes[k] = null; since[k] = t; } if (v.lm && !eyes[k] && !v.hide && !blurred(t)) { if (t - since[k] > photo) { eyes[k] = v.lm.who; c.met(k, noisy(v.lm.who, n)); } } });
    log.push({ t, shown: r.map((v, k) => (v.lm && eyes[k] && !v.hide ? { on: v.lm.who, eyes: eyes[k] } : null)), hide: r.map((v) => v.hide) });
  }
  return { log, wrong: log.filter((l) => l.shown.some((s) => s && alike(s.on, s.eyes) < 0.9)), both: (from, to) => log.filter((l) => l.t >= from && l.t < to).filter((l) => l.shown[0] && l.shown[1]).length / log.filter((l) => l.t >= from && l.t < to).length };
}
const ramp = (t, a, b, from, to) => a + (b - a) * Math.max(0, Math.min(1, (t - from) / (to - from)));

test('two people next to each other get their own closed eyes and keep them', () => {
  const r = run(() => [face(A, 300), face(B, 700)], 8000); assert.equal(r.wrong.length, 0); assert.equal(r.both(1500, 8000), 1);
});

test('they change places, one in front of the other: never the wrong eyes, and both have theirs again soon', () => {
  for (const ms of [500, 1000, 2500]) {
    const r = run((t) => { const a = ramp(t, 300, 700, 3000, 3000 + ms), b = ramp(t, 700, 300, 3000, 3000 + ms), f = face(A, a, 300, 115), g = face(B, b); return Math.abs(a - b) < 75 ? [f] : [f, g]; }, 9000);
    assert.equal(r.wrong.length, 0, `${ms}`); assert.ok(r.both(4500 + ms, 9000) > 0.95, `${ms}: ${r.both(4500 + ms, 9000)}`);
  }
});

test('they stand close and one hides behind the other for a while', () => {
  const r = run((t) => { const b = t < 5000 ? ramp(t, 700, 330, 2500, 3300) : ramp(t, 330, 700, 6000, 6800), f = face(A, 300, 300, 120), g = face(B, b, 280, 90); return Math.abs(b - 300) < 80 ? [f] : [f, g]; }, 10000);
  assert.equal(r.wrong.length, 0); assert.ok(r.both(8000, 10000) > 0.95);
});

test('whoever leaves the picture gets new eyes when they are back, and so does somebody else', () => {
  const gone = (t) => t > 3000 && t < 4500, other = run((t) => [face(A, 300), ...(gone(t) ? [] : [face(t < 3500 ? B : C, 700)])], 9000);
  assert.equal(other.wrong.length, 0); assert.ok(other.both(6500, 9000) > 0.95);
  const back = run((t) => [face(A, 300), ...(gone(t) ? [] : [face(B, 700)])], 9000, { photo: 400 }); assert.equal(back.wrong.length, 0); assert.ok(back.both(4900, 9000) > 0.95);
});

test('one goes and the other takes their place in the same moment', () => {
  const r = run((t) => [face(t < 3000 ? A : B, 300), ...(t < 3000 ? [face(B, 700)] : [])], 7000); assert.ok(r.wrong.length <= 8, String(r.wrong.length)); // a quarter of a second at most
});

test('while one is behind the other, the one in front keeps their closed eyes, without a flicker', () => {
  const r = run((t) => { const b = t < 5000 ? ramp(t, 700, 330, 2500, 3300) : ramp(t, 330, 700, 6000, 6800), f = face(A, 300, 300, 120), g = face(B, b, 280, 90); return Math.abs(b - 300) < 80 ? [f] : [f, g]; }, 10000);
  const front = r.log.filter((l) => l.t > 1500).map((l) => l.shown.some((s) => s?.on === A)); assert.ok(front.filter((v, i) => i && v !== front[i - 1]).length <= 6, 'on and off'); assert.ok(front.filter(Boolean).length / front.length > 0.9);
});

test('cheek to cheek, one a little in front: both keep theirs', () => {
  const r = run((t) => [face(A, 440, 300, 110), face(B, ramp(t, 700, 565, 2500, 3500), 290, 100)], 9000); assert.equal(r.wrong.length, 0); assert.ok(r.both(4200, 9000) > 0.95, String(r.both(4200, 9000)));
});

test('they pass each other so fast that nobody can be made out for a while: no closed eyes until it is clear who is who', () => {
  let hidden = 0;
  for (let shift = 0; shift < 330; shift += 33) { // both faces are gone for a moment, and then the other way round
    const at = 3000 + shift, r = run((t) => (t < at ? [face(A, 415), face(B, 585)] : t < at + 200 ? [] : [face(B, 415), face(A, 585)]), 8000, { known: [A, B], blurred: (t) => t > at - 100 && t < at + 900 });
    assert.equal(r.wrong.length, 0, `${shift}: ${r.wrong.map((w) => w.t).join(' ')}`); assert.ok(r.both(at + 2500, 8000) > 0.9, `${shift}: ${r.both(at + 2500, 8000)}`); hidden += r.log.filter((l) => l.t > at && l.hide[0]).length;
  }
  assert.ok(hidden > 0);
});

test('a third person gets nothing, and takes nothing away', () => {
  const r = run((t) => [face(A, 200), face(B, 800), ...(t > 2000 ? [face(C, 500, 300, 80)] : [])], 8000); assert.equal(r.wrong.length, 0); assert.ok(r.both(1500, 8000) > 0.95);
});

// One picture after the other, `ms(t)` each, on a device whose camera gives 30 a second. `faces(t)`: how many people are there.
function visit(faces, ms, until, c = new Company(), { t = 0, twice = 1.5, find = 4 } = {}) {
  const log = { began: [], ended: [], looks: 0, spent: 0, odd: 0 };
  for (; t < until; t += Math.max(33, ms(t) * (c.two ? twice : 1))) {
    c.frame(ms(t) * (c.two ? twice : 1), t, false);
    if (c.two) { if (c.over || c.there(faces(t), t)) { c.alone(t); log.ended.push(t); } continue; }
    if (!c.due(t)) continue;
    const wanted = c.wanted(t); log.looks++; log.spent += wanted ? find : 1;
    if (c.looked(wanted && faces(t) > 1 ? 1 : 0, t, wanted ? find : 1)) log.began.push(t);
  }
  return { c, ...log };
}

test('with one person the mirror stays the one for one, and looking around takes next to no time', () => {
  for (const [ms, find] of [[12, 3], [25, 12], [29, 40]]) {
    const r = visit(() => 1, () => ms, 60000, undefined, { find }); assert.deepEqual(r.began, []); assert.ok(r.spent / 60000 < 0.045, `${ms}: ${r.spent}`); assert.ok(r.looks > 25);
  }
});

test('somebody else comes: the mirror is for two within half a second, and for one again 3 s after they left', () => {
  const r = visit((t) => (t > 5000 && t < 12000 ? 2 : 1), () => 15, 20000);
  assert.equal(r.began.length, 1); assert.ok(r.began[0] - 5000 < 500, String(r.began[0])); assert.equal(r.ended.length, 1); assert.ok(r.ended[0] > 14900 && r.ended[0] < 15100, String(r.ended[0]));
});

test('a device that needs too long for two never tries', () => {
  const r = visit(() => 2, () => 42, 60000); assert.deepEqual(r.began, []);
});

test('a device that gets too slow with two goes back to one, and waits longer every time before it tries again', () => {
  const r = visit(() => 2, () => 25, 400000, undefined, { twice: 3 }), waits = r.began.slice(1).map((t, i) => t - r.ended[i]);
  assert.ok(r.ended[0] - r.began[0] < 3500, String(r.ended[0] - r.began[0])); assert.ok(waits[0] >= 30000 && waits[0] < 31000); assert.ok(waits[1] >= 120000); assert.ok(r.began.length <= 3);
});

test('a moment in which everything is slow is no reason to go back', () => {
  const r = visit(() => 2, (t) => (t > 8000 && t < 9000 ? 90 : 20), 20000); assert.deepEqual(r.ended, []); assert.equal(r.began.length, 1);
});

test('a face on a poster that only the detector believes in: fewer and fewer attempts', () => {
  const c = new Company(); let began = 0;
  for (let t = 0; t < 300000; t += 33) { c.frame(15, t, false); if (c.two) { if (c.there(1, t)) c.alone(t); } else if (c.due(t) && c.looked(c.wanted(t) ? 1 : 0, t, 4)) began++; }
  assert.ok(began <= 9, String(began));
});

test('somebody else in the same place is noticed, but not one look that went wrong', () => {
  const c = new Company(), look = (likes, from) => likes.map((v, i) => c.stranger(v, from + 130 * i));
  assert.deepEqual([...new Set(look([0.9, 0.3, 0.9, 0.2, 0.2, 0.2, 0.9], 0))], [0]); assert.deepEqual(look([0.3, 0.3, 0.2, 0.4, 0.3], 5000), [0, 0, 0, 0, 2]);
  const d = new Company(); assert.ok(![0, 1, 2, 3, 4, 5].some((i) => d.stranger(0.3, 2000 * i)), 'far apart: a head that turned away in between');
});

test('after a jump or a gap a face has to look more like the one in the photo, or there is a new one', () => {
  const c = new Company(), p = (x) => ({ x, y: 300, d: 100 }), look = (v, from, of = c) => Math.max(...[0, 1, 2, 3, 4].map((i) => of.stranger(v, from + 130 * i)));
  for (let t = 0; t < 1000; t += 33) c.follow(p(300 + 20 * Math.sin(t / 100)), t);
  assert.equal(look(0.65, 1000), 0); // a turned head
  c.follow(p(310), 2000); assert.equal(c.follow(p(700), 2033), true); assert.equal(look(0.65, 2100), 1); // from one picture to the next at the other side
  c.follow(p(300), 3000); assert.equal(look(0.3, 3000), 2);
  const d = new Company(); d.follow(p(300), 0); d.follow(null, 33); d.follow(p(300), 66); assert.equal(d.suspect, false, 'lost for one picture'); d.follow(null, 99); d.follow(p(310), 700); assert.equal(d.suspect, true);
  d.stranger(0.9, 100); assert.equal(d.suspect, false, 'still the same person');
});

test('two from now on: the first one keeps their eyes, unless somebody else has their place', () => {
  const start = (now) => { const c = new Crowd(); c.begin(0, { lm: face(now, 300), known: A, now }, W, H, 0); return c; };
  const same = start(A).look([face(A, 300), null], [face(A, 300), face(B, 700)], (lm) => lm.who, W, H, 0); assert.equal(same[0].hide, false); assert.equal(same[1].lm.who, B);
  const c = start(B); let r; for (let t = 0; t < 700; t += 33) { r = c.look(c.slots.map((s, k) => (t ? (s.lm && (where(s.lm) < 500 ? face(B, 300) : face(A, 700))) : k ? null : face(B, 300))), c.search(t) ? [face(B, 300), face(A, 700)] : null, (lm) => lm.who, W, H, t); assert.ok(!(r[0].lm?.who === B && !r[0].hide), `${t}: B with the eyes of A`); }
  assert.equal(r[0].lm.who, A); assert.equal(r[0].hide, false);
});

test('the answer of the face detector becomes places of faces, each once', () => {
  const boxes = new Float32Array(896 * 16), scores = new Float32Array(896).fill(-5), put = (i, ax, ay, x, y, d, score) => { const v = [x, y, 2 * d, 1.8 * d, x - d / 2 / 1.45, y, x + d / 2 / 1.45, y]; v.forEach((n, j) => { boxes[16 * i + j] = j === 2 || j === 3 ? n : n - 128 * (j % 2 ? ay : ax); }); scores[i] = score; };
  put(2 * (16 * 5 + 4), 4.5 / 16, 5.5 / 16, 35, 45, 20, 3); put(2 * (16 * 5 + 5), 5.5 / 16, 5.5 / 16, 36, 45, 21, 2); put(512 + 6 * (8 * 4 + 5), 5.5 / 8, 4.5 / 8, 90, 70, 30, 1);
  const f = eyesOf(boxes, scores, 128); assert.equal(f.length, 2); [[35, 45, 20], [90, 70, 30]].forEach(([x, y, d], i) => { assert.ok(Math.abs(f[i].x - x) < 0.1 && Math.abs(f[i].y - y) < 0.1 && Math.abs(f[i].d - d) < 0.1, JSON.stringify(f[i])); });
});

test('somebody who looks like the first person takes their place while the mirror switches to two: there is a new photo', () => {
  const near = (v) => { const n = Float32Array.from([v, Math.sqrt(1 - v * v), 0]); return n; }; let doubts = 0;
  const c = new Crowd(), twin = near(0.78); c.begin(0, { lm: face(A, 100), known: A, now: twin, suspect: true }, W, H, 0);
  for (let t = 0; t < 1500; t += 33) doubts += c.look([face(twin, 500), null], null, (lm) => lm.who, W, H, t).filter((r) => r.doubt).length;
  assert.equal(doubts, 1);
  const d = new Crowd(); d.begin(0, { lm: face(A, 500), known: A, now: A, suspect: true }, W, H, 0); let n = 0;
  for (let t = 0; t < 1500; t += 33) n += d.look([face(A, 500), null], null, (lm) => lm.who, W, H, t).filter((r) => r.doubt).length;
  assert.equal(n, 0);
});

test('a face that is partly outside the picture because it is so close: nobody can tell whose it is', () => {
  const face = (k, y = 0.5) => { const lm = Array.from({ length: 478 }, () => ({ x: 0.5, y, z: 0 })); lm[33] = { x: 0.5 - k / 2, y, z: 0 }; lm[263] = { x: 0.5 + k / 2, y, z: 0 }; lm[152] = { x: 0.5, y: y + 0.9 * k, z: 0 }; return lm; };
  assert.equal(tooLarge(face(0.25), 720, 1280), false); assert.equal(tooLarge(face(0.25, 0.9), 720, 1280), false); // small, at the edge: as before
  assert.equal(tooLarge(face(0.5), 720, 1280), false); assert.equal(tooLarge(face(0.5, 0.7), 720, 1280), true);
});

test('a device that was fast enough for two a moment ago still is, also if it is a little slower just now', () => {
  const c = new Company(); let t = 0; const go = (ms, n, faces) => { for (let i = 0; i < n; i++, t += 40) { c.frame(ms, t, false); if (c.two) { if (c.there(faces, t)) c.alone(t); } else if (c.due(t)) c.looked(c.wanted(t) && faces > 1 ? 1 : 0, t, 4); } };
  go(25, 50, 1); go(50, 100, 2); assert.equal(c.two, true); go(50, 100, 1); assert.equal(c.two, false); go(40, 60, 1); assert.equal(c.room, true); go(40, 30, 2); assert.equal(c.two, true);
  const d = new Company(); for (let i = 0; i < 50; i++) d.frame(40, 40 * i, false); assert.equal(d.room, false);
});
