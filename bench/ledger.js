// Put in front of the page's own scripts by bench/memory.mjs: what has the page asked the browser for, and not given back? `__ledger()` tells, in MB.
// A canvas or a picture that nobody uses any more counts until the garbage collector has found it: that is when its memory comes back.
(() => {
  const MB = 1048576, live = (set, size) => { let n = 0, sum = 0; for (const r of set) { const x = r.deref(); if (!x) { set.delete(r); continue; } const s = size(x); if (s) { n++; sum += s; } } return [n, +(sum / MB).toFixed(1)]; };
  const canvases = new Set(), bitmaps = new Set(), buffers = new Set(), memories = new Set(), closed = new WeakSet(), textures = new Map();
  const make = Document.prototype.createElement; Document.prototype.createElement = function (tag, ...a) { const e = make.call(this, tag, ...a); if (/^canvas$/i.test(tag)) canvases.add(new WeakRef(e)); return e; };
  if (self.OffscreenCanvas) self.OffscreenCanvas = new Proxy(OffscreenCanvas, { construct: (T, a, N) => { const c = Reflect.construct(T, a, N); canvases.add(new WeakRef(c)); return c; } });
  const cib = self.createImageBitmap; self.createImageBitmap = async (...a) => { const b = await cib(...a); bitmaps.add(new WeakRef(b)); return b; };
  const shut = ImageBitmap.prototype.close; ImageBitmap.prototype.close = function () { closed.add(this); return shut.call(this); };
  const bytes = (f, type) => ({ 0x8058: 4, 0x8229: 1, 0x822b: 2, 0x881a: 8, 0x8814: 16, 0x822e: 4, 0x822d: 2, 0x8230: 8, 0x822f: 4 }[f] ?? (f === 0x1908 ? (type === 0x1406 ? 16 : 4) : 4));
  for (const T of [self.WebGLRenderingContext, self.WebGL2RenderingContext]) { if (!T) continue; const P = T.prototype, at = new WeakMap(), of = (gl) => at.get(gl) ?? (at.set(gl, { unit: 0, on: {} }), at.get(gl));
    const wrap = (name, f) => { const was = P[name]; if (was) P[name] = function (...a) { f(this, a); return was.apply(this, a); }; };
    wrap('activeTexture', (gl, [u]) => { of(gl).unit = u; }); wrap('bindTexture', (gl, [target, t]) => { const s = of(gl); s.on[s.unit + ':' + target] = t; }); wrap('deleteTexture', (gl, [t]) => { textures.delete(t); });
    const put = (gl, target, n) => { const s = of(gl), t = s.on[s.unit + ':' + target]; if (t) textures.set(t, n); };
    wrap('texImage2D', (gl, a) => { if (a[1]) return; const src = a[5]; if (a.length > 6) put(gl, a[0], a[3] * a[4] * bytes(a[2], a[7])); else put(gl, a[0], (src.videoWidth || src.width) * (src.videoHeight || src.height) * bytes(a[2], a[4])); });
    wrap('texStorage2D', (gl, a) => put(gl, a[0], a[3] * a[4] * bytes(a[2]))); }
  if (self.GPUDevice) { const mk = GPUDevice.prototype.createBuffer; GPUDevice.prototype.createBuffer = function (d) { const b = mk.call(this, d); buffers.add(new WeakRef(b)); return b; }; const end = GPUBuffer.prototype.destroy; GPUBuffer.prototype.destroy = function () { closed.add(this); return end.call(this); }; }
  const M = WebAssembly.Memory; WebAssembly.Memory = new Proxy(M, { construct: (T, a, N) => { const m = Reflect.construct(T, a, N); memories.add(new WeakRef(m)); return m; } });
  const seen = (r) => { for (const v of Object.values((r.instance ?? r).exports ?? {})) if (v instanceof M) memories.add(new WeakRef(v)); return r; };
  for (const name of ['instantiate', 'instantiateStreaming']) { const was = WebAssembly[name]; if (was) WebAssembly[name] = (...a) => was.apply(WebAssembly, a).then(seen); }
  self.__ledger = () => ({ canvases: live(canvases, (c) => c.width * c.height * 4), bitmaps: live(bitmaps, (b) => !closed.has(b) && b.width * b.height * 4), textures: [textures.size, +([...textures.values()].reduce((a, b) => a + b, 0) / MB).toFixed(1)],
    gpuBuffers: live(buffers, (b) => !closed.has(b) && b.size), wasm: live(memories, (m) => m.buffer.byteLength), heap: +((performance.memory?.usedJSHeapSize ?? 0) / MB).toFixed(1) });
  // the sizes that there are most of: [how often, size]
  self.__sizes = () => { const n = {}; for (const r of canvases) { const c = r.deref(); if (c?.width) { const k = `canvas ${c.width}x${c.height}`; n[k] = (n[k] ?? 0) + 1; } } for (const r of bitmaps) { const b = r.deref(); if (b && !closed.has(b)) { const k = `bitmap ${b.width}x${b.height}`; n[k] = (n[k] ?? 0) + 1; } } for (const s of textures.values()) { const k = `texture ${(s / MB).toFixed(2)} MB`; n[k] = (n[k] ?? 0) + 1; } for (const r of memories) { const m = r.deref(); if (m) { const k = `wasm ${(m.buffer.byteLength / MB).toFixed(0)} MB`; n[k] = (n[k] ?? 0) + 1; } } return Object.entries(n).sort((a, b) => b[1] - a[1]); };
})();
