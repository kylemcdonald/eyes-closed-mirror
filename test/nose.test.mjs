import assert from 'node:assert/strict';
import test from 'node:test';
import { NoseEdge } from '../public/nose.js';

// A made-up nose: light skin up to an edge that runs along x = 300 + bend, something darker behind it, a wall further out.
const W = 600, H = 400, UNIT = 300;
function picture({ edge = (y) => 330 + 0.15 * (y - 200), behind = 90, wall = 430, noise = 6, side = 1 }) {
  const px = new Uint8ClampedArray(W * H * 4); let seed = 1;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    seed = (seed * 16807) % 2147483647;
    const v = (x < edge(y) ? 190 - 0.05 * (x - 300) : x < wall ? behind : 240) + (seed / 2147483647 - 0.5) * 2 * noise;
    const i = 4 * (y * W + (side > 0 ? x : W - 1 - x));
    px[i] = v; px[i + 1] = v * 0.76; px[i + 2] = v * 0.66; px[i + 3] = 255;
  }
  return px;
}
const place = (side = 1, more) => ({ ox: side > 0 ? 300 : W - 1 - 300, oy: 200, nx: side, ny: 0, side, unit: UNIT, guess: 0.04, t: 0, ...more });
const at = (nose, s) => nose.arc[0] + nose.arc[1] * s + nose.arc[2] * s * s;

test('finds the edge of the nose on either side, not the wall behind the face', () => {
  for (const side of [1, -1]) {
    const nose = new NoseEdge().update(picture({ side }), W, H, 0, 0, place(side));
    for (const s of [-0.15, 0, 0.1]) assert.ok(Math.abs(at(nose, s) - (0.1 + 0.15 * s)) < 0.015, `side ${side}, ${s}: ${at(nose, s)}`);
    assert.ok(nose.sure > 0.6);
  }
});

test('stays with the geometry when nothing can be seen', () => {
  const nose = new NoseEdge().update(picture({ behind: 188, wall: 9999 }), W, H, 0, 0, place());
  assert.ok(nose.sure < 0.2 && Math.abs(nose.arc[0] - 0.04) < 0.03, `${nose.arc} ${nose.sure}`);
});

test('moves back at once when the eye comes out from behind the nose', () => {
  const nose = new NoseEdge();
  for (let k = 0; k < 30; k++) nose.update(picture({ edge: () => 350 }), W, H, 0, 0, place(1, { t: k * 33 }));
  assert.ok(Math.abs(nose.arc[0] - 50 / 300) < 0.015, `${nose.arc}`);
  for (let k = 30; k < 33; k++) nose.update(picture({ edge: () => 315 }), W, H, 0, 0, place(1, { t: k * 33 }));
  assert.ok(Math.abs(nose.arc[0] - 15 / 300) < 0.02, `${nose.arc}`);
});

test('does not look while a hand is in front', () => {
  const nose = new NoseEdge().update(picture({}), W, H, 0, 0, place());
  const before = nose.arc[0];
  nose.update(picture({ edge: () => 380 }), W, H, 0, 0, place(1, { t: 33, blind: true }));
  assert.ok(Math.abs(nose.arc[0] - before) < 0.005);
});
