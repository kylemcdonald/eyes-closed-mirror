import test from 'node:test';
import assert from 'node:assert/strict';
import { parseMeasurement } from '../lib/measure.js';

const good = { id: '2026-12-31T04-19-57-181Z', device: 'iPhone', done: true, touch: true, camera: true, models: 'WebGPU', width: 720, height: 1280, os: [26, 2], screen: [402, 874, 3], company: { one: 18.234, both: 25, look: 3, room: true },
  closed: [{ at: 5000.5, ms: 800, on: 'wasm', tries: 1 }], phases: { 'one person': { fps: 30, behind: 18, stages: { 'landmarks (WebGPU)>wait for the GPU': { mean: 5, median: 5, p90: 7 } } } } };

test('timings come through', () => {
  const r = parseMeasurement(good);
  assert.equal(r.company.one, 18.23); assert.equal(r.closed[0].ms, 800); assert.equal(r.phases['one person'].stages['landmarks (WebGPU)>wait for the GPU'].p90, 7); assert.deepEqual(r.os, [26, 2]);
});

test('nothing else does', () => {
  const r = parseMeasurement({ ...good, agent: 'Mozilla', photo: 'data:image/jpeg;base64,AAAA', width: 'x', os: ['a', 1], closed: [{ ms: 'x', on: 'http://x', name: 'y' }], phases: { 'one person': { fps: 30, note: 'secret', stages: { '<script>': { mean: 1 }, draw: { mean: 'x', p90: 2, text: 'secret' } } }, 'Data:image': { fps: 1 } } });
  assert.ok(!/Mozilla|base64|secret|script|http|name|Data/.test(JSON.stringify(r)), JSON.stringify(r)); assert.deepEqual(r.phases['one person'].stages, { draw: { p90: 2 } });
});

test('what is no measurement is refused', () => {
  for (const bad of [null, {}, 'x', [], { ...good, id: '../../pairs/x' }, { ...good, device: 'fridge' }]) assert.equal(parseMeasurement(bad), null);
});
