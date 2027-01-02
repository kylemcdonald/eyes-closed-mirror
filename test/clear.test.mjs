import test from 'node:test';
import assert from 'node:assert/strict';
import { veils, disagree, overlap, level, trust, brightness, EyeCheck } from '../public/clear.js';
import { PhotoGuard, handShare, HAND } from '../public/photo.js';
import { OUTLINE } from '../public/people.js';
import { capturePose } from '../public/face.js';

// A face that looks at the camera: the outer eye corners 0.1 apart, in a square picture
const face = (cx = 0.5, cy = 0.5, d = 0.1) => {
  const lm = Array.from({ length: 478 }, () => ({ x: cx, y: cy, z: 0 })), put = (i, x, y) => { lm[i] = { x: cx + x * d, y: cy + y * d, z: 0 }; };
  OUTLINE.forEach((i, k) => { const a = 2 * Math.PI * k / OUTLINE.length; put(i, 0.8 * Math.sin(a), 0.35 - 1.15 * Math.cos(a)); });
  put(33, -0.5, 0); put(133, -0.18, 0); put(362, 0.18, 0); put(263, 0.5, 0); put(1, 0, 0.45);
  return lm;
};
const N = 256, whole = [0, 0, 1, 1];
const mask = (hit) => Uint8Array.from({ length: N * N }, (_, i) => (hit((i % N + 0.5) / N, (Math.floor(i / N) + 0.5) / N) ? 255 : 0));

test('something in front of the outer corner counts for that eye only', () => {
  assert.deepEqual(veils(mask(() => false), N, whole, face(), 1, 1), [0, 0]);
  const [right, left] = veils(mask((x) => x < 0.46), N, whole, face(), 1, 1); // the right eye goes from 0.45 to 0.482
  assert.ok(right > 1, `${right}`); assert.equal(left, 0);
});
test('hair at the temple and eyebrows are no reason to wait', () => {
  const v = veils(mask((x) => x < 0.443 || x > 0.557), N, whole, face(), 1, 1); assert.ok(Math.max(...v) < 1, `${v}`);
});
test('two models that see an eye in different places', () => {
  const a = face(), b = face(); assert.deepEqual(disagree(a, b), [0, 0]);
  b[263] = { ...b[263], x: b[263].x + 0.006 }; const [right, left] = disagree(a, b); assert.equal(right, 0); assert.ok(left > 1);
});
test('another face counts where it is in front of an eye, and not if it is further away', () => {
  assert.deepEqual(overlap(face(), [face(0.72)]), [0, 0]);
  const [right, left] = overlap(face(), [face(0.62)]); assert.equal(right, 0); assert.ok(left > 1);
  assert.deepEqual(overlap(face(), [face(0.6, 0.5, 0.07)]), [0, 0]);
});

const eye = (seed) => level(Float32Array.from({ length: 140 }, (_, i) => Math.sin(i * 1.7 + seed) + Math.sin(i * 0.31 * (1 + seed))));
test('a photo that does not look like the eye any more is noticed, but not again and again', () => {
  const c = new EyeCheck(), good = [eye(0), eye(1)], bad = [eye(2), eye(1)]; let t = 0; const run = (photo, n) => { let k = 0; for (let i = 0; i < n; i++, t += 300) if (c.look(good, photo, t)) k++; return k; };
  assert.equal(run(good, 100), 0);
  assert.equal(run(bad, 4), 1); c.reset();
  assert.equal(run(bad, 20), 0); // 6 s later
  assert.ok(run(bad, 300) <= 4); // 90 s
});
test('an eye that looks different all the time says nothing about the photo', () => {
  const c = new EyeCheck(); for (let i = 0; i < 40; i++) assert.equal(c.look([eye(i % 5 + 3), eye(1)], [eye(0), eye(1)], i * 300), false);
});

const W = 1280, guard = (veil, ms, more = {}) => {
  const g = new PhotoGuard(), lm = face(0.5, 0.5, 0.15); let took = null;
  for (let t = 0; t <= ms; t += 40) { const r = g.look({ lm, w: W, h: W, viewW: W, viewH: W, pose: { ...capturePose(lm, W, W), framed: true, facing: true, turn: 0 }, sharp: () => 10, t: 1000 + t, veil: typeof veil === 'function' ? veil(t) : veil, ...more }); if (r.take && took === null) took = t; }
  return { took, best: g.best };
};
test('a photo waits until nothing is in front of the eyes', () => {
  assert.ok(guard(0, 1000).took <= 400);
  const { took, best } = guard((t) => (t < 1200 ? 3 : 0), 3000); assert.ok(took > 1200 && took < 2100, `${took}`); assert.equal(best.covered, false);
});
test('glasses that always reflect get a photo for now after 2.5 s, a head in front of the eye not before 8 s', () => {
  const a = guard(1.3, 4000); assert.ok(a.took >= 2400 && a.took < 3000, `${a.took}`); assert.equal(a.best.covered, true);
  assert.equal(guard(3, 2900).took, null);
  assert.ok(guard(3, 9000).took >= 7500, `${guard(3, 9000).took}`);
});
test('closed eyes that are there already are never replaced by covered ones', () => assert.equal(guard(1.3, 12000, { must: true }).took, null));

test('a headscarf next to the eyes is no hand, skin at the same place is, and so is a sleeve over an eye', () => {
  const near = mask((x) => x < 0.44), none = mask(() => false), lm = face(), share = (m, cloth) => handShare(m, N, whole, lm, 1, 1, cloth);
  assert.ok(share(near, none) > HAND); assert.ok(share(near, near) <= HAND, `${share(near, near)}`); assert.ok(share(near) > HAND);
  const sleeve = mask((x) => x < 0.46); assert.ok(share(sleeve, sleeve) > HAND);
});
test('a crop that sees no face where there is one does not count in very weak light, and does in any other', () => {
  const crop = (live, body) => ({ live: mask(() => live), body: mask(() => body), x: 0, y: 0, s: 100 }), band = [30, 30, 70, 50], face = crop(false, false), nothing = crop(true, false), hand = crop(true, true);
  assert.deepEqual(trust([face, nothing], N, band, 8), [1, 0]);
  assert.deepEqual(trust([face, nothing], N, band, 90), [0.5, 0.5]);
  assert.deepEqual(trust([face, nothing], N, band, 20), [0.75, 0.25]);
  for (const pair of [[face, face], [nothing, nothing], [hand, hand], [face, hand]]) assert.deepEqual(trust(pair, N, band, 8), [0.5, 0.5]);
});
test('the brightness of a part of the picture comes from the coarsest level', () => {
  const data = new Uint8Array(100).map((_, i) => (i % 10 < 5 ? 10 : 200)), pyr = { x0: 80, y0: 0, levels: [null, null, null, { w: 10, h: 10, data }] };
  assert.equal(brightness(pyr, [80, 8, 120, 40]), 10); assert.equal(brightness(pyr, [120, 8, 160, 40]), 200);
});
