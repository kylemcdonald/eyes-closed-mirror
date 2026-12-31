import test from 'node:test';
import assert from 'node:assert/strict';
import { LightWatch, change, score, spots, LIMIT } from '../public/light.js';

const even = new Float32Array(12).fill(-3), side = Float32Array.from([0.9, 0, -0.9, 1, -1, 0.7, -0.7, 1, -1, 0, 0.6, -0.6], (v) => -3 + v);
const plus = (v, by) => v.map((x) => x + by);
// A camera with 30 frames a second. Returns the times at which it wants another photo, which it then gets. `cost`: ms for each look
let cost = 0.4;
function watch(light, seconds, gets = true) {
  const w = new LightWatch(), at = []; w.spent(cost); w.took(light(0), 0);
  for (let f = 1, t; (t = f * 100 / 3) < seconds * 1000; f++) if (w.due(t) && w.look(light(t), t)) { at.push(t); if (gets) w.took(light(t), t); }
  return at;
}

test('more or less of the same light is no reason, light from the side or much more of it is', () => {
  assert.ok(score(even, plus(even, 0.4)) < 0.7); assert.ok(score(even, plus(even, -1)) < 0.7);
  assert.ok(score(even, side) > 1); assert.ok(score(even, plus(even, 0.9)) > 1);
  const { mean, pattern } = change(even, plus(side, 0.5)); assert.ok(Math.abs(mean - 0.5) < 0.1 && pattern > LIMIT.pattern);
});

test('a strand of hair or a reflection on glasses is no other light', () => {
  const v = even.slice(); v[1] = -7; v[5] = 0; assert.ok(score(even, v) < 0.2);
});

for (const ms of [0.4, 2.4, 9]) test('one new photo once the new light has settled, and it is the one to compare with from then on' + ` (${ms} ms for a look)`, () => {
  cost = ms;
  const at = watch((t) => (t < 5000 ? even : side), 30); assert.equal(at.length, 1); assert.ok(at[0] >= 5400 && at[0] <= 6000, String(at));
  assert.deepEqual(watch((t) => plus(even, -t / 60000), 30), []); // the evening comes
});

for (const ms of [0.4, 2.4, 9]) test('nothing while the light moves: a shadow that passes, a flickering room, the exposure of the camera' + ` (${ms} ms for a look)`, () => {
  cost = ms;
  assert.deepEqual(watch((t) => (t > 5000 && t < 5400 ? side : even), 20), []);
  assert.deepEqual(watch((t) => (Math.floor(t / 300) % 2 ? side : even), 60), []);
  assert.deepEqual(watch((t) => plus(even, t > 5000 ? 1.2 * Math.exp((5000 - t) / 700) : 0), 20), []);
});

for (const ms of [0.4, 2.4, 9]) test('a room that never settles: a new photo for light from the side all the same, but none for the wandering' + ` (${ms} ms for a look)`, () => {
  cost = ms;
  const wander = (t) => 0.4 * Math.sin(t / 122) + 0.1 * Math.sin(t / 39);
  assert.deepEqual(watch((t) => plus(even, wander(t)), 60), []);
  const at = watch((t) => plus(t < 5000 ? even : side, wander(t)), 30); assert.ok(at.length >= 1 && at[0] >= 6900 && at[0] < 10000, String(at));
});

test('looking more often makes nobody wait longer: a flickering room, where a photo needs 250 ms in which it is wanted', () => {
  const shake = (t) => 0.1 * Math.sin(t / 1000 * 2 * Math.PI * 1.3) + 0.05 * Math.sin(t / 1000 * 2 * Math.PI * 4.1);
  const got = (ms) => { let n = 0; for (let k = 0; k < 60; k++) {
    const w = new LightWatch(), light = (t) => plus(t < 5000 ? even : side, 3 * shake(t + 137 * k)); w.spent(ms); w.took(light(0), 0);
    for (let f = 1, t, since = null; (t = f * 100 / 3) < 10000; f++) { if (w.due(t)) w.look(light(t), t); since = w.wanted ? since ?? t : null; if (since !== null && t - since >= 250) { n++; break; } }
  } return n; };
  const often = got(0.4), seldom = got(9); assert.ok(seldom > 15 && often >= seldom, `${often} and ${seldom} of 60`);
});

test('back to an earlier photo as soon as that fits much better, even if the one in use is not wrong enough for a new one', () => {
  const bright = plus(even, 1), w = new LightWatch(), photos = [{ light: null }, { light: side }, { light: even }]; w.took(bright, 0);
  w.look(bright, 200); assert.equal(w.better(photos, 200), null);
  w.look(even, 400); assert.equal(w.better(photos, 400), null); assert.ok(w.due(480)); // once can be chance
  assert.equal(w.look(even, 480), false); assert.equal(w.better(photos, 480), photos[2]); assert.equal(w.better(photos.slice(0, 2), 480), null);
  w.back(even, 480); for (let t = 700; t <= 3000; t += 200) { w.look(even, t); assert.equal(w.better([{ light: plus(even, 0.05) }, { light: bright }], t), null); } // that one fits as well
});

test('from the left to the right: first the photo from the even light, and a new one no later than without it', () => {
  const other = Float32Array.from(side, (v) => -6 - v), w = new LightWatch(), photos = [{ light: even }]; w.took(even, 0); w.took(side, 100000); let old, at;
  for (let t = 100200; t < 110000 && !at; t += 200) { const wanted = w.look(t < 105000 ? side : other, t), v = w.better(photos, t); if (v) { old = t; w.back(v.light, t); } else if (wanted) at = t; }
  assert.ok(old >= 105000 && old <= 105400, String(old)); assert.ok(at >= 105400 && at <= 106000, String(at));
});

test('light that keeps changing between two photos: no more than one change a second', () => {
  const w = new LightWatch(), A = { light: even }, B = { light: side }; let use = A, n = 0; w.took(even, 0);
  for (let t = 200; t < 20000; t += 100) if (w.due(t)) { w.look(Math.floor(t / 300) % 2 ? side : even, t); const v = w.better([use === A ? B : A], t); if (v) { use = v; n++; w.back(v.light, t); } }
  assert.ok(n <= 20, String(n));
});

for (const ms of [0.4, 2.4, 9]) test('back and forth all the time: fewer and fewer photos' + ` (${ms} ms for a look)`, () => {
  cost = ms;
  const at = watch((t) => (Math.floor(t / 4000) % 2 ? side : even), 60); assert.ok(at.length >= 3 && at.length <= 8, String(at));
});

test('looks as often as it costs no more than 2% of the time, 5 to 15 times a second', () => {
  const rate = (ms) => { const w = new LightWatch(); for (let i = 0; i < 60; i++) w.spent(ms); w.took(even, 0); let n = 0; for (let t = 0; t < 10000; t += 1000 / 60) if (w.due(t)) { w.look(even, t); n++; } return n / 10; };
  assert.ok(rate(0.4) > 12 && rate(0.4) <= 15.2, String(rate(0.4))); assert.ok(rate(2) > 8 && rate(2) <= 10, String(rate(2))); assert.ok(rate(15) >= 4.5 && rate(15) <= 5, String(rate(15)));
});

test('the spots are where the face is, and black is as good as nearly black', () => {
  const d = new Uint8ClampedArray(32 * 32 * 4).fill(128), half = d.slice(); for (let i = 0; i < half.length; i++) if ((i / 4 | 0) % 32 > 16) half[i] = 30;
  assert.ok(score(spots(d), spots(half)) > 1); assert.ok(score(spots(d.map(() => 0)), spots(d.map(() => 8))) < 0.3);
});
