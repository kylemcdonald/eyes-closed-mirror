import test from 'node:test';
import assert from 'node:assert/strict';
import { read, keepNote, again } from '../public/visit.js';
import { free, letGo } from '../public/memory.js';

const tab = () => { const m = new Map(); return { getItem: (k) => m.get(k) ?? null, setItem: (k, v) => m.set(k, String(v)), removeItem: (k) => m.delete(k), size: () => m.size }; };
const place = () => Object.assign(new EventTarget(), { hidden: false });
const go = (target, name, more) => target.dispatchEvent(Object.assign(new Event(name), more));
const about = (seconds) => () => ({ seconds, people: 2, photos: 13, mb: 60 });

test('a page that was ended in the middle leaves its note, one that was closed or left does not', () => {
  const to = tab(), page = place(), win = new EventTarget(), stop = keepNote(about(148), { to, page, win, before: null }), now = Date.now();
  const note = to.getItem('ecm.visit'); assert.ok(note); // ended here: nothing else happens
  assert.deepEqual(read({ getItem: () => note, removeItem() {} }, now + 3000), { ago: 3000, seconds: 148, people: 2, photos: 13, mb: 60, times: 1, self: false });
  page.hidden = true; go(page, 'visibilitychange'); assert.equal(to.size(), 0, 'in the background');
  page.hidden = false; go(page, 'visibilitychange'); assert.equal(to.size(), 1, 'back again');
  go(win, 'pagehide'); assert.equal(to.size(), 0, 'closed or loaded again');
  go(win, 'pageshow', { persisted: false }); assert.equal(to.size(), 0); go(win, 'pageshow', { persisted: true }); assert.equal(to.size(), 1, 'the back button');
  stop(); assert.equal(to.size(), 0);
});

test('a page that loads itself again leaves its note too', () => {
  const to = tab(), win = new EventTarget(), stop = keepNote(about(30), { to, page: place(), win, before: null }); let loads = 0; globalThis.location = { reload() { loads++; go(win, 'pagehide'); } };
  again(); stop(); const v = read(to); assert.deepEqual([loads, v.self, v.seconds, v.times], [1, true, 30, 1]); delete globalThis.location;
});

test('the note is read once, and anything else in its place is no note', () => {
  const to = tab(); assert.equal(read(to), null);
  to.setItem('ecm.visit', '{"at":1000,"seconds":5,"people":"x","photos":-3}');
  assert.deepEqual(read(to, 2000), { ago: 1000, seconds: 5, people: 0, photos: 0, mb: 0, times: 1, self: false }); assert.equal(read(to), null);
  for (const v of ['nonsense', 'null', '']) { to.setItem('ecm.visit', v); assert.equal(read(to), null); }
  assert.equal(read({ getItem() { throw new Error('not allowed'); } }), null);
});

test('ended again and again is counted, until it goes well for two minutes', () => {
  const to = tab(), one = (seconds, before) => { const stop = keepNote(about(seconds), { to, page: place(), win: new EventTarget(), before }), note = to.getItem('ecm.visit'); stop(); return read({ getItem: () => note, removeItem() {} }); };
  const first = one(20, null), second = one(20, first); assert.deepEqual([first.times, second.times], [1, 2]); assert.equal(one(130, second).times, 1);
});

test('what is given back is gone, and what is not ours to give stays', () => {
  const a = new Uint8ClampedArray(1000), b = new ArrayBuffer(64), { transfer } = ArrayBuffer.prototype;
  free(a); free(b); assert.equal(a.length + b.byteLength, 0); free(a); free(null); free(undefined);
  const wasm = new Uint8Array(new WebAssembly.Memory({ initial: 1 }).buffer); free(wasm); assert.equal(wasm.length, 65536);
  const c = { width: 5, height: 5 }; letGo(c); letGo(null); assert.deepEqual(c, { width: 0, height: 0 });
  try { delete ArrayBuffer.prototype.transfer; const old = new Uint8Array(1000); free(old); assert.equal(old.length, 0, 'older browsers'); } finally { Object.defineProperty(ArrayBuffer.prototype, 'transfer', { value: transfer, writable: true, configurable: true }); }
});
