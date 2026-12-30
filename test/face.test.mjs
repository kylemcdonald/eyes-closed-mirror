import assert from 'node:assert/strict';
import test from 'node:test';
import { drawSquare, STABLE, EYE_L, EYE_R, EYE_BANDS, faceNormal, projectLids, bridgePlane, capturePose, captureHint } from '../public/face.js';

// A level face in a 1000 × 500 camera image. As in the detector, z uses
// units of image width even for a non-square input.
function frontal() {
  const lm = Array.from({ length: 468 }, () => ({ x: 0.5, y: 0.4, z: 0 }));
  for (const i of EYE_L) lm[i].x = 0.575;
  for (const i of EYE_R) lm[i].x = 0.425;
  lm[33].x = 0.4; lm[263].x = 0.6;
  lm[133].x = 0.45; lm[362].x = 0.55;
  lm[10].y = 0.1; lm[152].y = 0.9;
  lm[1].y = 0.6; lm[197].y = 0.47;
  return lm;
}

test('capture needs the whole of both eyes in the sensor and the displayed crop', () => {
  const hint = (lm, ...view) => captureHint(capturePose(lm, 1000, 500, ...view));
  assert.equal(captureHint(null), 'Center your face');
  assert.equal(hint(frontal()), '');
  const lm = frontal();
  lm[159].y = 0.005; // corners in frame but the top lid is clipped
  assert.equal(hint(lm), 'Center your face');
  lm[159].y = 0.4;
  lm[386].y = -0.01;
  assert.equal(hint(lm), 'Center your face');
  const shifted = frontal();
  for (const p of shifted) p.x += 0.08;
  assert.equal(hint(shifted), '');
  assert.equal(hint(shifted, 500, 1000), 'Center your face');
  assert.equal(hint(frontal(), 500, 1000), '');
});

test('forward pose uses head direction, tolerates roll and rejects turns and nods', () => {
  const hint = lm => captureHint(capturePose(lm, 1000, 500));
  for (const sign of [-1, 1]) {
    const lm = frontal();
    lm[263].z = sign * 0.09;
    assert.equal(hint(lm), 'Face the camera');
    lm[263].z = 0;
    lm[1].x += sign * 0.05;
    assert.equal(hint(lm), 'Face the camera');
    lm[1].x = 0.5;
    lm[152].z = sign * 0.2;
    assert.equal(hint(lm), 'Face the camera');
  }
  const rolled = frontal();
  for (const p of rolled) {
    const x = p.x - 0.5, y = (p.y - 0.4) / 2;
    p.x = 0.5 + 0.8 * x - 0.6 * y;
    p.y = 0.4 + 2 * (0.6 * x + 0.8 * y);
  }
  assert.equal(hint(rolled), '');
});

test('nose clipping switches sides, moves with the head and ignores collapsed ridges', () => {
  const depth = { bridge: new Float32Array(4) };
  const lm = frontal();
  const project = (dz, t) => bridgePlane(depth, STABLE.flatMap(i => [lm[i].x, lm[i].y]), 1000, 500, dz, 32, t);
  const distance = (x, y) => depth.bridge[0] * x + depth.bridge[1] * y - depth.bridge[2];
  assert.equal(project(0, 0), 0);
  for (const side of [-1, 1]) {
    assert.equal(project(side * 150, 33), side);
    assert.ok(distance(500, 200) < 0);
    assert.ok(distance(500 + side * 30, 200) > 0);
  }
  project(150, 500); // start a fresh track at a fixed angle
  const prev = distance(530, 200);
  for (const p of lm) p.x += 0.12;
  project(150, 533);
  assert.ok(Math.abs(distance(650, 200) - prev) < 1e-4);
  lm[197] = lm[168];
  assert.equal(project(150, 566), 0);
});

test('uncertain turns protect the far side without double-clipping a profile', () => {
  const lm = frontal(), pts = STABLE.flatMap(i => [lm[i].x, lm[i].y]);
  const margin = (dz, drift) => {
    const depth = { bridge: new Float32Array(4) };
    bridgePlane(depth, pts, 1000, 500, dz, 32, 0, null, 0, drift);
    return depth.bridge[2];
  };
  for (const sign of [-1, 1]) {
    assert.equal(margin(sign * 25, 0), margin(sign * 25, 1));
    assert.ok(margin(sign * 120, 1) > margin(sign * 120, 0));
    assert.equal(margin(sign * 300, 0), margin(sign * 300, 1));
  }
});

test('lid parallax follows head rotation without moving the tracker, bridge or brow', () => {
  const normal = faceNormal(4, 0, 3, 0, 8, 0);
  const rolled = faceNormal(0, 4, 3, -8, 0, 0);
  assert.deepEqual(normal, [0.6, 0]);
  assert.deepEqual(rolled, [0, 0.6]);
  assert.deepEqual(faceNormal(0, 0, 0, 0, 0, 0), [0, 0]);
  const src = new Float32Array(STABLE.length * 2).fill(0.5);
  const out = new Float32Array(src.length);
  const left = EYE_BANDS[0][0] * 2, right = EYE_BANDS[1][0] * 2;
  projectLids(out, src, 800, 400, 150, 90, normal, normal);
  assert.deepEqual(out, src);
  projectLids(out, src, 800, 400, 150, 90, normal, [0, 0]);
  assert.ok(out[left] > out[right] && out[right] > 0.5);
  const pixels = (out[left] - 0.5) * 800;
  assert.equal(out[left + 1], 0.5);
  assert.equal(out[STABLE.indexOf(168) * 2], 0.5);
  assert.equal(out[STABLE.indexOf(46) * 2], 0.5);
  projectLids(out, src, 800, 400, 150, 90, rolled, [0, 0]);
  assert.equal(out[left], 0.5);
  assert.ok(Math.abs((out[left + 1] - 0.5) * 400 - pixels) < 0.001);
  assert.ok(src.every(v => v === 0.5));
});

test('a turned ridge uses less than the full projected nose radius', () => {
  const pts = STABLE.flatMap(i => [frontal()[i].x, frontal()[i].y]);
  const state = { bridge: new Float32Array(4) };
  bridgePlane(state, pts, 1000, 500, 150, 40, 0);
  const extent = state.bridge[2] - 500;
  assert.ok(extent > 0 && extent < state.radius * 250 * 0.6);
});

test('only a narrowing far eye widens the bridge during a detector dropout', () => {
  const lm = frontal();
  const pts = STABLE.flatMap(i => [lm[i].x, lm[i].y]);
  const seen = Float32Array.from(pts, (v, i) => v * (i % 2 ? 500 : 1000));
  const d = { bridge: new Float32Array(4) };
  const clip = (t, lost) => {
    bridgePlane(d, pts, 1000, 500, 150, 40, t, seen, lost);
    return d.bridge[2];
  };
  const initial = clip(0, 0);
  assert.equal(clip(33, 200), initial);
  seen[2 * STABLE.indexOf(263)] -= 25;
  const tight = clip(66, 0);
  assert.ok(tight > initial);
  const lost = clip(99, 200);
  assert.ok(lost > tight);
  seen[2 * STABLE.indexOf(263)] += 25;
  assert.ok(clip(132, 0) < lost);
  assert.equal(clip(700, 0), initial);
});

test('a square that sticks out of the picture only asks for pixels that exist, and puts them in the same place', () => {
  const img = { width: 720, height: 1280 }, calls = [], ctx = { drawImage: (i, ...a) => calls.push(a) };
  drawSquare(ctx, img, -120, 140, 960, 480); // twice as large as drawn, 120 px over both sides
  assert.deepEqual(calls.pop(), [0, 140, 720, 960, 60, 0, 360, 480]);
  drawSquare(ctx, img, 100, 200, 400, 400); // inside: as it is
  assert.deepEqual(calls.pop(), [100, 200, 400, 400, 0, 0, 400, 400]);
  drawSquare(ctx, img, 800, 0, 100, 256); // nothing of it is in the picture
  assert.equal(calls.length, 0);
});
