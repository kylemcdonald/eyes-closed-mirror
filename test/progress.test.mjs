import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { FILES, TIMES, Progress, course, countDownloads } from '../public/progress.js';

const NET = Object.keys(FILES.network), TRACKER = Object.keys(FILES.tracker);
const at = (steps, ms) => { // where a course is after `ms`
  const i = steps.findIndex(([t]) => t > ms); if (i < 0) return steps.at(-1)[1];
  const [[t0, p0], [t1, p1]] = [steps[i - 1], steps[i]]; return p0 + (p1 - p0) * (ms - t0) / (t1 - t0);
};
// The bar as mirror.js moves it: a new course with every event, and every 250 ms while something is downloading.
function run(progress, events, { from, end }) {
  let dark = 1, since = from, steps = null, furthest = 0; const path = [];
  const steer = (t) => { if (steps) dark *= 1 - at(steps, t - since); steps = course(...progress.remaining(t)); since = t; };
  for (let t = 0; t <= end; t += 10) {
    let news = t === from || (t > from && progress.downloading && t % 250 === 0);
    for (const e of events) if (e[0] === t) { e[1](t); news = true; } else if (e.length > 2 && t >= e[0] && t < e[2]) e[1](t);
    if (t >= from && news) steer(t);
    if (t >= from) path.push(1 - dark * (1 - at(steps, t - since)));
  }
  path.forEach((p, i) => {
    assert.ok(!i || p >= path[i - 1] - 1e-9, 'never goes back');
    furthest = Math.max(furthest, Math.abs(p - i / (path.length - 1)));
  });
  return { furthest, last: path.at(-1), path };
}
const download = (progress, name, from, to) => { // a file at a steady speed, in steps of 10 ms
  const [wire, size = wire] = FILES[name] ?? { ...FILES.tracker, ...FILES.network }[name], n = (to - from) / 10;
  return [[from, (t) => progress.begin(name, t)], [from, (t) => progress.got(name, size / n, t), to], [to, (t) => progress.end(name, t)]];
};

test('the sizes are those of the files in use', () => {
  const source = (name) => fs.readFileSync(new URL(`../public/${name}`, import.meta.url), 'utf8');
  assert.equal(fs.statSync(new URL('../public/models/eyelids.onnx', import.meta.url)).size, FILES.network['eyelids.onnx'][0]);
  // measured for these versions: with a new one, look up the sizes again (curl -H 'Accept-Encoding: br')
  assert.match(source('eyelids.js'), /onnxruntime-web@1\.31\.1\//);
  assert.match(source('face.js'), /MP_VERSION = '0\.10\.14'/);
});

test('without the GPU there is less to load', () => {
  const sum = (network) => Object.values(new Progress({ network }).groups.network.files).reduce((n, f) => n + f.wire, 0);
  assert.ok(sum('cpu') < sum(true) - 3e6);
  assert.equal(new Progress({ network: false }).groups.network, undefined);
  const source = fs.readFileSync(new URL('../public/eyelids.js', import.meta.url), 'utf8'); // its runtime is the one for the CPU alone
  assert.match(source, /ep === 'wasm' \? 'wasm' : 'webgpu'/);
});

test('a course starts where the bar is, moves on, and never arrives by itself', () => {
  for (const [now, next] of [[20000, 550], [750, 550], [0, 550], [550, 0], [0, 0], [1e9, 550]]) {
    const steps = course(now, next);
    assert.deepEqual(steps[0], [0, 0]);
    steps.forEach(([t, p], i) => { if (i) assert.ok(t > steps[i - 1][0] && p > steps[i - 1][1], `${now}+${next}`); });
    assert.ok(steps.at(-1)[1] < 1);
  }
  assert.ok(Math.abs(at(course(1000, 1000), 1000) - 0.5) < 1e-9);
});

// The times of the last visit in the log of the iPhone, everything in its cache: camera on, 658 ms to the photo, 490 to the reveal.
test('on the iPhone the bar arrives as the mirror opens', () => {
  const progress = new Progress();
  const events = [...TRACKER, ...NET].flatMap((name) => download(progress, name, 100, 200));
  events.push([1380, (t) => { progress.step('face', t); progress.ready('tracker', t); }], [1700, (t) => progress.ready('network', t)],
    [2040, (t) => { progress.step('taken', t); progress.step('photo', t); }]);
  const { furthest, last } = run(progress, events, { from: 1380, end: 2530 });
  assert.ok(furthest < 0.15, `${furthest} from a straight line`);
  assert.ok(last > 0.85 && last < 0.99, `at ${last} when the mirror opens`);
});

test('on a slow connection it follows the download', () => {
  const progress = new Progress(), bytes = (name) => ({ ...FILES.tracker, ...FILES.network })[name][0], events = [];
  let t = 200; // one after the other, at 1 MB/s
  for (const name of [...TRACKER, ...NET]) { const end = t + Math.round(bytes(name) / 1000 / 10) * 10; events.push(...download(progress, name, t, end)); if (name === TRACKER[1]) events.push([end + 700, (now) => { progress.ready('tracker', now); }], [end + 1450, (now) => progress.step('taken', now)]); t = end; }
  events.push([1000, (now) => progress.step('face', now)], [t + 700, (now) => { progress.ready('network', now); progress.step('photo', now); }]);
  const { furthest, last } = run(progress, events, { from: 1000, end: t + 1200 });
  assert.ok(furthest < 0.05, `${furthest} from a straight line`);
  assert.ok(last > 0.9 && last < 1);
});

test('with nobody there it waits where the photo would be taken', () => {
  const progress = new Progress();
  const events = [[0, (t) => { progress.ready('tracker', t); progress.ready('network', t); progress.step('face', t); }]];
  const { last } = run(progress, events, { from: 0, end: 120000 });
  assert.ok(last > 0.5 && last < 0.8, `at ${last}`);
});

test('files that never show up do not hold up the bar', () => {
  const progress = new Progress();
  progress.ready('tracker', 1000); progress.ready('network', 1200);
  assert.equal(progress.downloading, false);
  progress.step('photo', 1300);
  assert.deepEqual(progress.remaining(1300), [TIMES.photo, 0]);
});

test('counting leaves the answer as it is', async () => {
  const real = globalThis.fetch, big = new Uint8Array(100000).fill(7);
  globalThis.fetch = async (url) => (String(url).endsWith('missing.wasm') ? new Response('no', { status: 404 }) : new Response(big, { headers: { 'Content-Length': '100000' } }));
  try {
    const progress = new Progress(); let now = 0;
    countDownloads(progress, () => (now += 200));
    const got = new Uint8Array(await (await fetch('https://example.com/models/eyelids.onnx?1')).arrayBuffer());
    assert.deepEqual(got, big);
    await new Promise((r) => setTimeout(r, 20));
    const file = progress.file('eyelids.onnx');
    assert.equal(file.got, 100000); assert.equal(file.done, true); assert.equal(file.wire, 100000); // the server's size counts
    assert.equal((await fetch('missing.wasm')).status, 404);
    assert.equal(progress.file(TRACKER[0]).done, false);
  } finally { globalThis.fetch = real; }
});
