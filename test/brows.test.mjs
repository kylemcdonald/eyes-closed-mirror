import test from 'node:test';
import assert from 'node:assert/strict';
import { curve, edgeAt, eyeFrame, hairOffset, LiveBrows, meshEdge } from '../public/brows.js';
import { STABLE, BROWS } from '../public/face.js';

const near = (a, b, d = 0.012) => assert.ok(Math.abs(a - b) < d, `${a} is not ${b}`);
// A face with level eyes 100 px wide, the right one's corners at (100, 300) and (200, 300); brows `high` above, turned by `roll`.
function face(high, roll = 0) {
  const pts = new Float32Array(STABLE.length * 2), c = Math.cos(roll), s = Math.sin(roll), put = (i, x, y) => pts.set([((x - 250) * c - (y - 300) * s + 250) / 640, ((x - 250) * s + (y - 300) * c + 300) / 480], 2 * STABLE.indexOf(i));
  put(33, 100, 300); put(133, 200, 300); put(263, 400, 300); put(362, 300, 300);
  for (const [n, mid] of [[0, 150], [1, 350]]) BROWS[n].forEach((i, k) => put(i, mid + (n ? -1 : 1) * 30 * (k - 2), 300 - high));
  return pts;
}

test('the edge of both brows, in widths of the eye, however the head is tilted', () => {
  for (const roll of [0, 0.4, -0.7]) for (const side of [0, 1]) {
    const pts = face(45, roll), e = meshEdge(pts, side, 640, 480, eyeFrame(pts, side, 640, 480, 0));
    for (const u of [-0.5, 0, 0.5]) near(edgeAt(e, u), 0.45 - 0.05);
  }
});

test('a curve through points, and level outside', () => {
  const c = curve([-0.6, -0.3, 0, 0.3, 0.6].map((u) => [u, 0.4 + 0.1 * u - 0.2 * u * u]));
  near(c[0], 0.4); near(c[1], 0.1); near(c[2], -0.2); assert.equal(edgeAt(c, 2), edgeAt(c, 0.8));
});

const brow = (from, dark = 60) => (u, h) => (h > from(u) && h < from(u) + 0.2 ? dark : h < 0.06 ? 70 : 180);
test('finds where the hair really begins when the mesh is off', () => {
  for (const off of [-0.1, 0, 0.08]) { const c = hairOffset(brow(() => 0.4 + off), [0.4, 0, 0]); for (const u of [-0.5, 0, 0.5]) near(edgeAt(c, u), off, 0.02); }
});
test('a slanted brow', () => { const c = hairOffset(brow((u) => 0.4 + 0.1 * u), [0.4, 0, 0]); near(edgeAt(c, -0.5), -0.05, 0.02); near(edgeAt(c, 0.5), 0.05, 0.02); });
test('a strand of hair down to the lid changes little', () => {
  const b = brow(() => 0.4), c = hairOffset((u, h) => (Math.abs(u - 0.4) < 0.06 && h > 0.15 ? 50 : b(u, h)), [0.4, 0, 0]);
  for (const u of [-0.5, 0, 0.5]) near(edgeAt(c, u), 0, 0.035);
});
test('white brows that nobody sees: nothing found', () => assert.equal(hairOffset(brow(() => 0.3, 172), [0.4, 0, 0]), null));
test('never further off than the mesh can be', () => { const c = hairOffset(brow((u) => 0.4 + 0.9 * u), [0.4, 0, 0]); for (const u of [-0.8, 0, 0.8]) assert.ok(Math.abs(edgeAt(c, u)) < 0.301); });

// A grey picture with the brows from `high` up, and the mesh where face() has it
const picture = (high) => { const data = new Float32Array(640 * 480).fill(180); for (let y = 0; y < 480; y++) for (let x = 0; x < 640; x++) if (y < 300 - high && y > 280 - high) data[y * 640 + x] = 50; return { data, w: 640, h: 480, x0: 0, y0: 0 }; };
const zs = [0, 0], edgeOf = (b, pts, side = 0) => { const c = b.at(pts, side, 640, 480, eyeFrame(pts, side, 640, 480, 0), { off: [0, 0, 0], edge: [0.9, 0, 0] }); return edgeAt(c, 0); };
test('the lids end below the real brow, not where the mesh thinks it is', () => {
  const b = new LiveBrows(), pts = face(45);
  for (let t = 0; t < 900; t += 33) b.look(picture(55), null, pts, 640, 480, zs, t);
  for (const side of [0, 1]) near(edgeOf(b, pts, side), 0.55 - 0.05 - 0.02, 0.025);
});
test('a brow that comes down is not skin, even if the points on it have not moved yet', () => {
  const b = new LiveBrows(), pts = face(50); let t = 0; for (; t < 900; t += 33) b.look(picture(55), null, pts, 640, 480, zs, t);
  for (const end = t + 66; t <= end; t += 33) b.look(picture(35), null, pts, 640, 480, zs, t); near(edgeOf(b, pts), 0.35 - 0.05 - 0.02, 0.04);
});
test('with a hand in front: as before it came', () => {
  const b = new LiveBrows(), pts = face(45); for (let t = 0; t < 900; t += 33) b.look(picture(55), null, pts, 640, 480, zs, t);
  const before = edgeOf(b, pts); for (let t = 900; t < 1500; t += 33) b.look(null, null, pts, 640, 480, zs, t); near(edgeOf(b, pts), before, 0.001);
});
test('the open eye stays covered, even if the brow hangs over it', () => {
  const b = new LiveBrows(), pts = face(20); b.top = [0.2, 0.2]; const c = b.at(pts, 0, 640, 480, eyeFrame(pts, 0, 640, 480, 0), { off: [0, 0, 0], edge: [0.9, 0, 0] });
  assert.ok(edgeAt(c, 0) - c[3] >= 0.229, `${edgeAt(c, 0) - c[3]}`);
});
test('a hand over one brow: that edge moves with the mesh, the other is still looked at', () => {
  const b = new LiveBrows(), lm = (high) => { const pts = face(high), v = Array.from({ length: 478 }, () => ({ x: 0, y: 0, z: 0 })); STABLE.forEach((i, k) => { v[i] = { x: pts[2 * k], y: pts[2 * k + 1], z: 0 }; }); return v; };
  let t = 0; for (; t < 900; t += 33) b.look(picture(55), lm(45), face(45), 640, 480, zs, t);
  const seen = { ...picture(51), covered: (x) => x < 250 };
  for (const end = t + 600; t < end; t += 33) b.look(seen, lm(35), face(35), 640, 480, zs, t);
  near(edgeOf(b, face(35), 0), 0.45 - 0.05 - 0.02, 0.025); near(edgeOf(b, face(35), 1), 0.51 - 0.05 - 0.02, 0.025);
});
test('a photo taken with a frown: with the brows up, the lids only go as far as the open eye needs', () => {
  const b = new LiveBrows(), pts = face(60); b.top = [0.2, 0.2]; for (let t = 0; t < 900; t += 33) b.look(picture(65), null, pts, 640, 480, zs, t);
  const c = b.at(pts, 0, 640, 480, eyeFrame(pts, 0, 640, 480, 0), { off: [0, 0, 0], edge: [0.13, 0, 0] }); near(edgeAt(c, 0), 0.35, 0.001); near(c[3], 0.12, 0.001);
});
