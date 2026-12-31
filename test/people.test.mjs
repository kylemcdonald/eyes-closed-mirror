import test from 'node:test';
import assert from 'node:assert/strict';
import { Crowd, alike } from '../public/people.js';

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
