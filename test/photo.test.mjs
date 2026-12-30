import assert from 'node:assert/strict';
import test from 'node:test';
import { PhotoGuard, placed, steps, SPEED } from '../public/photo.js';
import { capturePose, EYE_L, EYE_R } from '../public/face.js';

// A face looking at the camera, eyes 100 px apart, in a picture of 720 x 1280
const W = 720, H = 1280;
function face(x = 360, y = 640, turn = 0) {
  const at = (dx, dy, z = 0) => ({ x: (x + dx) / W, y: (y + dy) / H, z: z / W });
  const lm = Array.from({ length: 478 }, () => at(0, 0));
  EYE_R.forEach((i, k) => { lm[i] = at(-50 + 28 * k / 15, 0); }); EYE_L.forEach((i, k) => { lm[i] = at(50 - 28 * k / 15, 0); });
  lm[33] = at(-50, 0); lm[263] = at(50, 0); lm[1] = at(turn * 100, 40); lm[10] = at(0, -60); lm[152] = at(0, 120);
  return lm;
}
// Frames 1/30 s apart. `scene(k)`: { lm, sharp, hand, blocked }. Returns the frame of the photo, when it was taken, and the hints.
function visit(scene, n = 300, guard) {
  let kept = null, k; const hints = []; guard ??= new PhotoGuard(() => { kept = k; });
  for (k = 0; k < n; k++) {
    const { lm = face(), sharp = 10, ...more } = scene(k) ?? {}; if (scene(k) === null) continue;
    const r = guard.look({ lm, w: W, h: H, viewW: 390, viewH: 844, pose: capturePose(lm, W, H, 390, 844), sharp: () => sharp, t: 1000 + k * 1000 / 30, ...more });
    if (r.hint && r.hint !== hints.at(-1)) hints.push(r.hint);
    if (r.take) return { kept, at: k, hints };
  }
  return { kept: null, at: null, hints };
}

test('a face that holds still is taken after a quarter of a second, and the sharpest frame of that time', () => {
  const r = visit((k) => ({ sharp: k === 5 ? 20 : 10 }));
  assert.deepEqual(r, { kept: 5, at: 8, hints: [] });
});

test('waits while the head moves, says so, and takes the photo after that', () => {
  const v = 1.5 * 100 / 30; // px per frame at 1.5 eye distances per second
  const r = visit((k) => ({ lm: face(360 + v * Math.min(k, 40) - 100), sharp: k < 40 ? 30 : 10 }));
  assert.ok(r.kept >= 40 && r.at < 55, JSON.stringify(r));
  assert.deepEqual(r.hints, ['Hold still']);
});

test('the trembling of the landmarks is not movement', () => {
  const r = visit((k) => ({ lm: face(360 + (k % 2 ? 0.4 : -0.4), 640 + (k % 3 ? 0.3 : -0.3)) }));
  assert.ok(r.at <= 9 && !r.hints.length, JSON.stringify(r));
});

test('wants room around the eyes, but only insists on whole eyes', () => {
  assert.ok(placed(face(110), W, H).room < 0.7);
  const near = visit(() => ({ lm: face(64 + 50 + 10) }));           // 10 px from the edge of what the screen shows
  assert.deepEqual(near.hints, ['Center your face']); assert.ok(near.at > 85 && near.at < 95, `${near.at}`);
  const cut = visit(() => ({ lm: face(64 + 50 - 5) }));             // one eye corner is outside of it
  assert.equal(cut.at, null); assert.deepEqual(cut.hints, ['Center your face']);
});

test('nobody gets stuck: whoever never holds still or looks up at a tablet gets the best frame there was', () => {
  const v = 1.5 * SPEED * 100 / 30, round = (k) => face(360 + 60 * Math.cos(k * v / 60), 640 + 60 * Math.sin(k * v / 60));
  const moving = visit((k) => ({ lm: round(k), sharp: k === 33 ? 20 : 10 }));
  assert.ok(moving.kept === 33 && moving.at > 85 && moving.at < 95, JSON.stringify(moving));
  const turned = visit((k) => ({ lm: face(360, 640, k === 50 ? 0.2 : 0.3) }));
  assert.ok(turned.kept === 50 && turned.at < 95, JSON.stringify(turned)); assert.deepEqual(turned.hints, ['Face the camera']);
});

test('a hand in front of an eye is never the better photo, however sharp its edges are', () => {
  const r = visit((k) => ({ hand: k < 60 ? 0.3 : 0, sharp: k < 60 ? 40 : 10 }));
  assert.ok(r.kept >= 60, JSON.stringify(r)); assert.deepEqual(r.hints, ['Show both eyes']);
  const always = visit((k) => ({ hand: k === 20 ? 0.1 : 0.4, sharp: k === 20 ? 10 : 20 }));
  assert.equal(always.kept, 20);
});

test('as long as nobody knows about hands there is no photo, and none of a hand once it is known', () => {
  const r = visit((k) => ({ sharp: k < 20 ? 90 : 10, hand: k < 20 ? null : k < 50 ? 0.4 : 0 }));
  assert.ok(r.kept >= 50 && r.at > 50, JSON.stringify(r)); assert.deepEqual(r.hints, ['Show both eyes']);
  const calm = visit((k) => ({ sharp: k === 15 ? 20 : 10, hand: k < 20 ? null : 0 })); // no hand: no time lost, and the sharpest frame of just now
  assert.deepEqual(calm, { kept: 15, at: 20, hints: [] });
  const stays = visit((k) => ({ hand: k < 100 ? null : 0.4 })); // and nobody gets stuck
  assert.ok(stays.at > 100 && stays.at <= 146, JSON.stringify(stays));
});

test('somebody else starts from the beginning', () => {
  const r = visit((k) => (k < 6 ? { sharp: 50 } : k < 40 ? null : {}));
  assert.ok(r.kept >= 40, JSON.stringify(r));
});

test('sharpness: an edge counts more than its blurred copy, and the seam between the eyes not at all', () => {
  const w = 40, h = 20, make = (f) => { const d = new Uint8ClampedArray(w * h * 4); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) d.fill(f(x), 4 * (y * w + x), 4 * (y * w + x) + 3); return d; };
  assert.ok(steps(make((x) => (x % 20 < 10 ? 50 : 150)), w, h) > 1.5 * steps(make((x) => 50 + 100 * Math.max(0, Math.min(1, (x % 20 - 7) / 6))), w, h));
  assert.equal(steps(make((x) => (x < 20 ? 50 : 150)), w, h), 0);
});
