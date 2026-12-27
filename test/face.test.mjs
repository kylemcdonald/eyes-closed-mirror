import assert from 'node:assert/strict';
import test from 'node:test';
import { STABLE, EYE_L, EYE_R, bridgePlane, capturePose, captureHint } from '../public/face.js';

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
