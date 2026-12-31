import test from 'node:test';
import assert from 'node:assert/strict';
import { LightWatch, change, score, spots, LIMIT } from '../public/light.js';

const even = new Float32Array(12).fill(-3), side = Float32Array.from([0.9, 0, -0.9, 1, -1, 0.7, -0.7, 1, -1, 0, 0.6, -0.6], (v) => -3 + v);
const plus = (v, by) => v.map((x) => x + by);
// Looks at `light(t)` every 200 ms. Returns the times at which it wants another photo, which it then gets.
function watch(light, seconds, gets = true) {
  const w = new LightWatch(), at = []; w.took(light(0), 0);
  for (let t = 200; t < seconds * 1000; t += 200) if (w.due(t) && w.look(light(t), t)) { at.push(t); if (gets) w.took(light(t), t); }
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

test('one new photo once the new light has settled, and it is the one to compare with from then on', () => {
  const at = watch((t) => (t < 5000 ? even : side), 30); assert.equal(at.length, 1); assert.ok(at[0] >= 5400 && at[0] <= 6000, String(at));
  assert.deepEqual(watch((t) => plus(even, -t / 60000), 30), []); // the evening comes
});

test('nothing while the light moves: a shadow that passes, a flickering room, the exposure of the camera', () => {
  assert.deepEqual(watch((t) => (t > 5000 && t < 5400 ? side : even), 20), []);
  assert.deepEqual(watch((t) => (Math.floor(t / 300) % 2 ? side : even), 60), []);
  assert.deepEqual(watch((t) => plus(even, t > 5000 ? 1.2 * Math.exp((5000 - t) / 700) : 0), 20), []);
});

test('a room that never settles: a new photo for light from the side all the same, but none for the wandering', () => {
  const wander = (t) => 0.4 * Math.sin(t / 122) + 0.1 * Math.sin(t / 39);
  assert.deepEqual(watch((t) => plus(even, wander(t)), 60), []);
  const at = watch((t) => plus(t < 5000 ? even : side, wander(t)), 30); assert.ok(at.length >= 1 && at[0] >= 6900 && at[0] < 10000, String(at));
});

test('back to an earlier photo when that fits much better, even if the one in use is not wrong enough for a new one', () => {
  const bright = plus(even, 1), w = new LightWatch(), photos = [{ light: null }, { light: side }, { light: even }]; w.took(bright, 0);
  for (let t = 200; t <= 1000; t += 200) { assert.equal(w.look(even, t), false); if (t < 600) assert.equal(w.better(photos), null); }
  assert.equal(w.better(photos), photos[2]); assert.equal(w.better(photos.slice(0, 2)), null);
  w.took(even, 1000); for (let t = 1200; t <= 2000; t += 200) w.look(even, t); assert.equal(w.better([{ light: even }]), null); // that one fits as well
});

test('back and forth all the time: fewer and fewer photos', () => {
  const at = watch((t) => (Math.floor(t / 4000) % 2 ? side : even), 60); assert.ok(at.length >= 3 && at.length <= 8, String(at));
});

test('the spots are where the face is, and black is as good as nearly black', () => {
  const d = new Uint8ClampedArray(32 * 32 * 4).fill(128), half = d.slice(); for (let i = 0; i < half.length; i++) if ((i / 4 | 0) % 32 > 16) half[i] = 30;
  assert.ok(score(spots(d), spots(half)) > 1); assert.ok(score(spots(d.map(() => 0)), spots(d.map(() => 8))) < 0.3);
});
