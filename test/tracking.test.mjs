import assert from 'node:assert/strict';
import test from 'node:test';
import { EyeTemplate, FusedTracker, HW, buildPyramid, lucasKanade, registerEdit, setWindow } from '../public/flow.js';

// A reproducible surface with two-dimensional detail, optionally lit by
// a single colour. The occluder has different motion from the surface.
const size = 192;
function frame(shift = 0, cover = 0, red = false) {
  return {
    getImageData(x0, y0, w, h) {
      const data = new Uint8ClampedArray(w * h * 4);
      for (let v = 0; v < h; v++) for (let u = 0; u < w; u++) {
        const x = u + x0 - shift, y = v + y0, i = (v * w + u) * 4;
        const value = u + x0 < cover ? 241 :
          108 + 40 * Math.sin(x / 4) + 30 * Math.cos(y / 3) + 26 * Math.sin((x + y) / 2);
        data[i] = value;
        if (!red) data[i + 1] = data[i + 2] = value;
        data[i + 3] = 255;
      }
      return { data };
    },
  };
}
const points = new Float32Array(Array.from({ length: 64 }, (_, i) =>
  [48 + 12 * (i % 8), 60 + 9 * Math.floor(i / 8)]).flat());
const ref = { xy: points, z: new Float32Array(64) };

test('clipped windows keep one-sided image gradients before interpolation', t => {
  const initial = HW;
  t.after(() => setWindow(initial));
  setWindow(2);
  const pixels = new Uint8ClampedArray(16 * 16 * 4);
  for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) {
    const i = 4 * (16 * y + x);
    pixels.fill(x * x + y * y, i, i + 3);
  }
  const p = buildPyramid(pixels, 16, 16, 0, 0);
  const q = [], out = [];
  lucasKanade(p, p, [0, 0], 1, null, out, q, [], null, 1e-4, null, null, 1);
  assert.deepEqual(out, [0, 0]);
  // The clamped derivatives along each axis are [1, 1, 1, 2, 4].
  // The structure tensor has diagonal entries 115 and cross term 81.
  assert.equal(q[0], (115 - 81) / 25);
});

test('cached matches follow changes in point, window and recycled image storage', t => {
  const initial = HW;
  t.after(() => setWindow(initial));
  const pyramid = (shift, w, reuse) =>
    buildPyramid(frame(shift).getImageData(0, 0, w, size).data, w, size, 0, 0, reuse);
  const cur = pyramid(3, size);
  const match = (prev, x) => {
    const out = [], q = [], r = [], corr = [];
    lucasKanade(prev, cur, [x, 60.5], 1, null, out, q, r, null, 1e-4, [1, 0, 0, 1], corr, 3);
    assert.ok(q[0] > 0 && corr[0] > 0.99);
    return { out, q, r, corr };
  };
  const ref = pyramid(0, size);
  const first = match(ref, 62);
  assert.deepEqual(match(ref, 62), first);
  assert.deepEqual(match(ref, 73), match(pyramid(0, size), 73));
  setWindow(6);
  assert.deepEqual(match(ref, 73), match(pyramid(0, size), 73));
  const smaller = pyramid(2, size - 8, ref);
  assert.equal(smaller.levels[0].data.buffer, ref.levels[0].data.buffer);
  assert.equal(smaller.levels[0].data.length, (size - 8) * size);
  assert.deepEqual(match(smaller, 73), match(pyramid(2, size - 8), 73));
});

test('rotating clean references reuses three pyramids without overwriting the active one', () => {
  const tracker = new FusedTracker(64);
  const buffers = new Set();
  for (let i = 0; i < 16; i++) {
    const pinned = tracker.reference?.pyr;
    tracker.update(frame(), size, size, points);
    const storage = tracker.pyr.levels[0].data.buffer;
    assert.notEqual(storage, pinned?.levels[0].data.buffer);
    buffers.add(storage);
    tracker.remember(ref);
  }
  assert.equal(buffers.size, 3);
});

test('both sides follow the visible texture during a detector dropout', () => {
  const tracker = new FusedTracker(64);
  tracker.update(frame(0, 0, true), size, size, points);
  tracker.remember(ref);
  const original = tracker.reference.pyr.levels[0].data.slice();
  tracker.wantRigid = true;
  for (let i = 0; i < 64; i++) tracker.ignore[i] = i % 8 < 5;
  for (let t = 1; t <= 9; t++) {
    const result = tracker.update(frame(t, 95 + (t % 3) * 3, true), size, size, null);
    assert.ok(tracker.rigidOk);
    for (const i of [0, 7, 56, 63]) {
      assert.ok(Math.abs(result[2 * i] - points[2 * i] - t) < 1.5);
      assert.ok(Math.abs(result[2 * i + 1] - points[2 * i + 1]) < 1.5);
    }
    tracker.remember(ref);
  }
  assert.deepEqual(tracker.reference.pyr.levels[0].data, original);
  tracker.reset();
  assert.equal(tracker.reference, null);
  assert.equal(tracker.key, null);
  assert.equal(tracker.update(frame(), size, size, null), null);
});

test('a relock needs consistent detections and cannot launch the face on the next dropout', () => {
  const tracker = new FusedTracker(64);
  tracker.update(frame(), size, size, points);
  tracker.remember(ref);
  tracker.wantRigid = true;
  tracker.ignore.fill(1);
  const hidden = frame(0, size);
  const move = x => points.map((p, i) => i % 2 ? p : p + x);
  for (let i = 0; i < 6; i++) tracker.update(hidden, size, size, null);
  for (const x of [-36, 42]) {
    const xy = tracker.update(hidden, size, size, move(x));
    assert.equal(tracker.source, 'holding');
    assert.ok(Math.abs(xy[0] - points[0]) < 1);
  }
  const found = tracker.update(hidden, size, size, move(43)).slice();
  assert.equal(tracker.source, 'detector');
  assert.ok(Math.abs(found[0] - points[0] - 43) < 1);
  assert.ok(tracker.vel.every(v => v === 0));
  for (let i = 0; i < 5; i++) {
    const next = tracker.update(hidden, size, size, null);
    assert.ok(Math.abs(next[0] - found[0]) < 0.01);
  }
});

test('a head that the hand has taken along is found again without landmarks', () => {
  const bump = (x, y) => Math.sin(x * 0.31 + 2 * Math.sin(y * 0.083)) * Math.cos(y * 0.27 + 3 * Math.sin(x * 0.061)); // never the same twice
  const face = (hidden = false) => ({ getImageData(x0, y0, w, h) {
    const data = new Uint8ClampedArray(w * h * 4);
    for (let v = 0; v < h; v++) for (let u = 0; u < w; u++) data.fill(hidden ? 128 : 128 + 70 * bump(u + x0, v + y0), 4 * (v * w + u), 4 * (v * w + u) + 3), data[4 * (v * w + u) + 3] = 255;
    return { data };
  } });
  const offAfter = (search, last = false) => { // `last`: it may also compare with the last picture that fitted
    const tracker = new FusedTracker(64); tracker.search = search;
    tracker.update(face(), size, size, points); tracker.remember(ref); tracker.wantRigid = true;
    for (let k = 0; k < 3; k++) tracker.update(face(), size, size, points);
    tracker.update(face(true), size, size, null); if (!last) tracker.anchor = null;
    tracker.head.t[0] += 30; tracker.head.t[1] += 12; for (let i = 0; i < 64; i++) { tracker.pts[2 * i] += 30; tracker.pts[2 * i + 1] += 12; }
    let xy; for (let k = 0; k < 30; k++) xy = tracker.update(face(), size, size, null);
    return Math.hypot(xy[0] - points[0], xy[1] - points[1]);
  };
  assert.ok(offAfter(0) > 15, `without the search: ${offAfter(0)}`);
  assert.ok(offAfter(4) < 1.5, `with it: ${offAfter(4)}`);
  assert.ok(offAfter(0, true) < 1.5, `after one picture, compared with the last one that fitted: ${offAfter(0, true)}`);
});

test('one frame of coherent but implausible scale cannot be saved as the next reference', () => {
  const tracker = new FusedTracker(64);
  tracker.update(frame(), size, size, points);
  tracker.q.fill(30);
  tracker.flow.set(points.map(x => 96 + 1.35 * (x - 96)));
  tracker.trackNormal(points, 84);
  assert.deepEqual(tracker.pts, points);
  tracker.remember(ref);
  assert.equal(tracker.reference, null);
});

test('an eye can recover its translation under a brightness change but rejects blank skin', () => {
  const template = new EyeTemplate();
  const image = (shift, lift, cover = 0) => {
    const pixels = frame(shift, cover).getImageData(0, 0, size, size).data;
    for (let i = 0; i < pixels.length; i++) pixels[i] += lift;
    return buildPyramid(pixels, size, size, 0, 0);
  };
  const mask = new Uint8Array(size * size);
  const corners = [80, 96, 112, 96];
  template.refine(image(0, 0), ...corners, mask, mask.slice(), 0, 0, 1, size, true);
  const hit = template.locate(image(6, 30), ...corners);
  assert.ok(hit && hit.dx > 4 && hit.dx <= 6 && Math.abs(hit.dy) < 1);
  assert.equal(template.locate(image(0, 0, size), ...corners), null);
});

test('a false hand label can clear locally without learning a real occluder', () => {
  const template = new EyeTemplate();
  const refine = (image, covered, held = false) => {
    const pixels = image.getImageData(0, 0, size, size).data;
    const pyramid = buildPyramid(pixels, size, size, 0, 0);
    const mask = new Uint8Array(size * size).fill(covered ? 255 : 0);
    const body = mask.slice();
    template.refine(pyramid, 80, 96, 112, 96, mask, body, 0, 0, 1, size, !held, held);
    assert.equal(body[96 * size + 96], covered ? 255 : 0);
    return mask;
  };
  refine(frame(), false);
  const clean = template.ref.slice();
  const partial = refine(frame(0, 96), true);
  assert.ok(partial[96 * size + 87] > 200);
  assert.ok(partial[96 * size + 105] < 40);
  for (let i = 0; i < 4; i++) refine(frame(0, size), true);
  assert.ok(refine(frame(0, size), false, true)[96 * size + 96] > 200);
  for (let i = 0; i < 4; i++) refine(frame(), false, true);
  assert.ok(refine(frame(), false, true)[96 * size + 96] < 40);
  assert.deepEqual(template.ref, clean);
  template.reset();
  assert.equal(refine(frame(), true)[96 * size + 96], 255);
});

test('edit alignment follows skin through an eyelid change and rejects an untextured edit', () => {
  const corners = [[0.27, 0.45], [0.73, 0.45]];
  const surface = (shift, shut) => {
    const pixels = frame(shift).getImageData(0, 0, size, size).data;
    if (shut) pixels.fill(75, 80 * size * 4, 94 * size * 4);
    return buildPyramid(pixels, size, size, 0, 0);
  };
  const before = surface(0, false);
  const map = registerEdit(before, surface(2, true), corners);
  assert.ok(map);
  for (const p of corners) {
    const [x, y] = map(p);
    assert.ok(Math.abs((x - p[0]) * size - 2) < 0.2);
    assert.ok(Math.abs((y - p[1]) * size) < 0.2);
  }
  const blank = buildPyramid(new Uint8ClampedArray(size * size * 4), size, size, 0, 0);
  assert.equal(registerEdit(before, blank, corners), null);
});
