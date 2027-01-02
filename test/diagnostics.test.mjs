import assert from 'node:assert/strict';
import test from 'node:test';
import { captureTag, parseDiagnostics } from '../lib/diagnostics.js';
import { eyeSample } from '../public/diagnostics.js';
import worker from '../worker/index.js';

const page = '000011112222333344445555';
const edit = '012345678-abcdef';
const origin = 'https://mirror.invalid';
const event = { event: 'reveal', ms: 2040, attempt: 2, phase: 'error', active: false, edit };
const batch = { page, events: [event] };

test('only bounded, machine-generated capture tags can be archived', () => {
  assert.deepEqual(captureTag(page + '.2.face-return'), { page, attempt: 2, cause: 'face-return' });
  for (const tag of [null, '', page + '.0.retry', page + '.1.unknown', page + '.3.reset.extra', 'a.3.retry']) {
    assert.deepEqual(captureTag(tag), {});
  }
});

test('reports never forward free text, arbitrary arrays or unexpected types', () => {
  const extra = { ...event, __proto__: null, message: 'secret', error: 'raw stack', url: 'x',
    constructor: 'test', pixels: [0], amount: '10', detected: 1, stage: ['decode'], gl: -1 };
  assert.deepEqual(parseDiagnostics({ page, visitor: 'x', events: [extra] }), batch);
  for (const events of [[], Array(7).fill(event), [null], [{ ...event, ms: -1 }], [{ ...event, event: 'private' }]]) {
    assert.equal(parseDiagnostics({ page, events }), null);
  }
  assert.equal(parseDiagnostics({ page: [page], events: [event] }), null);
});

test('why the network did not start is one of a few words, never the text of the error', () => {
  const failed = { event: 'eyelids-failed', ms: 10, attempt: 1, why: 'memory', tries: 2 };
  assert.deepEqual(parseDiagnostics({ page, events: [failed] }).events, [failed]);
  const { why, ...rest } = failed;
  assert.deepEqual(parseDiagnostics({ page, events: [{ ...failed, why: 'RangeError: Out of memory' }] }).events, [rest]);
});

test('how the last visit ended and how much this one has are numbers', () => {
  const start = { event: 'start', ms: 10, attempt: 0, stopped: true, ago: 2100, lastSeconds: 148, lastPeople: 2, lastPhotos: 13, lastMb: 60, times: 1, self: false };
  const running = { event: 'running', ms: 60000, attempt: 1, seconds: 60, people: 2, photos: 5, mb: 48, heap: 90, spare: false };
  assert.deepEqual(parseDiagnostics({ page, events: [start, running] }).events, [start, running]);
  assert.deepEqual(parseDiagnostics({ page, events: [{ ...running, people: 'two names', mb: [1] }] }).events.map((e) => [e.people, e.mb]), [[undefined, undefined]]);
});

test('diagnostics have separate limits and log just the validated events', async t => {
  const logs = [];
  t.mock.method(console, 'log', row => logs.push(row));
  const post = async (body, headers = {}, success = true) => {
    const req = new Request(origin + '/api/diagnostics', { method: 'POST', body,
      headers: { origin, 'content-type': 'application/json', 'content-length': String(body.length), ...headers } });
    const res = await worker.fetch(req, {
      DIAGNOSTIC_LIMITER: { limit: () => ({ success }) },
      EDIT_LIMITER: { limit: () => assert.fail('consumed an edit') },
    });
    return res.status;
  };
  const data = JSON.stringify({ page, events: [{ ...event, photo: 'private' }] });
  assert.equal(await post(data, { origin: 'https://elsewhere.invalid' }), 403);
  assert.equal(await post(data, { 'content-type': 'text/plain' }), 403);
  assert.equal(await post('x'.repeat(4097)), 413);
  assert.equal(await post(data, {}, false), 429);
  assert.equal(await post('{'), 400);
  assert.equal(await post('{}'), 400);
  assert.equal(await post(data), 204);
  assert.deepEqual(logs, [{ message: 'mirror.browser', page, ...event }]);
});

test('the Worker links response, log and archived metadata to the same capture', async t => {
  const logs = [], tasks = [];
  let meta;
  t.mock.method(console, 'log', row => logs.push(row));
  t.mock.method(globalThis, 'fetch', async () => Response.json({ data: [{ b64_json: 'aGVsbG8=' }] }));
  const body = new Uint8Array(1100);
  body.set([0xff, 0xd8]);
  const req = new Request(origin + '/api/edit', {
    method: 'POST', headers: { 'X-Mirror-Trace': page + '.2.retry' }, body,
  });
  const env = { OPENAI_API_KEY: 'test', PAIRS: { put(path, value) {
    if (path.endsWith('/meta.json')) meta = JSON.parse(value);
  } } };
  const res = await worker.fetch(req, env, { waitUntil: p => tasks.push(p) });
  await Promise.all(tasks);
  assert.equal(res.status, 200);
  assert.equal(meta.id, res.headers.get('X-Edit-Id'));
  assert.equal(meta.page, page);
  assert.equal(meta.attempt, 2);
  assert.equal(meta.cause, 'retry');
  assert.deepEqual(logs, [{ message: 'mirror.edit', page, attempt: 2, cause: 'retry', edit: meta.id }]);
});

test('compare the same pixels across camera and WebGL orientations, accounting for mirroring', () => {
  const raw = Uint8Array.from({ length: 256 }, (_, i) => i % 153);
  const camera = { getImageData(x, y, w, h) {
    assert.deepEqual([x, y, w, h], [6, 8, 8, 8]);
    return { data: raw };
  } };
  const occ = { on: true, rect: [0, 0, 1, 1], mask: new Uint8Array([0, 0, 128, 0]) };
  for (const mirror of [false, true]) for (const delta of [0, 35]) {
    const gl = { drawingBufferWidth: 32, drawingBufferHeight: 20, readPixels(x, y, w, h, format, type, out) {
      assert.deepEqual([x, y, w, h], [mirror ? 18 : 6, 4, 8, 8]);
      for (let i = 0; i < 64; i++) {
        const j = (7 - Math.floor(i / 8)) * 8 + (mirror ? 7 - (i % 8) : i % 8);
        for (let k = 0; k < 3; k++) out[i * 4 + k] = raw[j * 4 + k] + delta;
      }
    } };
    assert.deepEqual(eyeSample(gl, camera, 10, 12, mirror, occ), { delta, mask: 50 });
    assert.deepEqual(eyeSample(gl, camera, 1, 2, mirror, occ), {});
  }
});

test('the eye check logs percentages of known parts and nothing else', () => {
  const event = { event: 'look', ms: 10, attempt: 1, part: 'mask', leftOuter: 100, leftInner: 8, rightOuter: 8, rightInner: 0, hand: 0, gpu: true };
  const [kept] = parseDiagnostics({ page: 'a'.repeat(24), events: [{ ...event, image: 'data:image/png;base64,AAAA', points: [[0.1, 0.2]] }] }).events;
  assert.deepEqual(kept, event);
  assert.equal('part' in parseDiagnostics({ page: 'a'.repeat(24), events: [{ ...event, part: 'anything' }] }).events[0], false);
});
