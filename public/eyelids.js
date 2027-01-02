// Close the eyes in a face photo on this device, with a small network (train/) instead of an image-edit API.
// The photo is never uploaded. WebGPU when the browser has it, otherwise WebAssembly on the CPU.
//
//   const net = await loadEyelids();
//   const { canvas, ms } = await net.close(photoCanvas, landmarks, judge);   // landmarks: 478 {x, y} in 0..1 of the photo
//
// A patch around each eye is cut out level and at a fixed scale, redrawn with the lid down, and laid back over the photo.
// The geometry must stay identical to train/eyes.py.
//
// The network doesn't close every eye at the first try: deep-set eyes under low brows, or harsh light, can leave one half
// open. So `judge(canvas)` says how closed each eye looks, [right, left] in 0..1 (or a promise of that), and where one isn't,
// the network gets the patch again cut a little differently. Each eye keeps its best try.
import { letGo } from './memory.js';
const SHUT = 0.6; // closed enough to stop trying
const TRIES = [{}, { zoom: 1.4 }, { zoom: 1.7, passes: 3 }, { zoom: 1.7, up: -0.08 }, { zoom: 1.5, passes: 2 }, { zoom: 1.7 }];
const PATIENCE = 2000; // ms, for slow devices: no new try after this
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
const SPAN = 0.55; // patch side / distance between the outer eye corners
export const EYES = [{ out: 33, in: 133, flip: 1 }, { out: 263, in: 362, flip: -1 }]; // the subject's right eye, left eye (mirrored)

function canvas(n) {
  const c = document.createElement('canvas'); c.width = c.height = n;
  return c;
}

// Canvas transform from photo pixels to patch pixels.
export function patchMatrix(lm, eye, w, h, n, zoom = 1, up = 0) {
  const p = (i) => [lm[i].x * w, lm[i].y * h];
  const a = p(33), b = p(263), dist = Math.hypot(b[0] - a[0], b[1] - a[1]);
  const ux = (b[0] - a[0]) / dist, uy = (b[1] - a[1]) / dist, s = n / (SPAN * zoom * dist), f = eye.flip * s;
  const o = p(eye.out), i = p(eye.in), cx = (o[0] + i[0]) / 2, cy = (o[1] + i[1]) / 2;
  return new DOMMatrix([ux * f, -uy * s, uy * f, ux * s, n / 2 - f * (ux * cx + uy * cy), n * (0.5 + up) - s * (-uy * cx + ux * cy)]);
}

// The network only changes the middle of the patch. Outside that, keep the photo's own (sharper) pixels.
function feather(n) {
  const a = new Uint8ClampedArray(n * n);
  for (let j = 0, k = 0; j < n; j++) for (let i = 0; i < n; i++, k++) {
    const x = ((i + 0.5) / n * 2 - 1) / 0.97, y = ((j + 0.5) / n * 2 - 1 + 0.04) / 0.86;
    const t = Math.max(0, Math.min(1, (1 - Math.hypot(x, y)) / 0.14));
    a[k] = 255 * t * t * (3 - 2 * t);
  }
  return a;
}

// How much of the network's picture to use at each pixel: all of it where it changed something, nothing where it
// just copied the photo. The photo is sharper than a patch, so this keeps eyebrows, hair and glasses crisp. The eye and
// lid always come from the network, or the crease of the open lid shines through.
function changed(x, y, o, n, border) {
  const plane = n * n, r = Math.max(2, Math.round(n / 32));
  let a = new Float32Array(plane), b = new Float32Array(plane);
  for (let i = 0; i < plane; i++) for (let c = 0; c < 3; c++) a[i] = Math.max(a[i], Math.abs(x[o + c * plane + i] - y[o + c * plane + i]));
  // widen, then soften: the changed area must be covered completely, with a gradual edge around it
  const pass = (step, stride, f) => {
    for (let l = 0; l < n; l++) for (let i = 0; i < n; i++) {
      let v = 0;
      for (let k = -r; k <= r; k++) v = f(v, a[l * stride + Math.max(0, Math.min(n - 1, i + k)) * step]);
      b[l * stride + i * step] = v;
    }
    [a, b] = [b, a];
  };
  const max = Math.max, mean = (v, w) => v + w / (2 * r + 1);
  pass(1, n, max); pass(n, 1, max);
  for (let i = 0; i < plane; i++) a[i] = Math.max(0, Math.min(1, (a[i] - 0.04) / 0.06));
  pass(1, n, mean); pass(n, 1, mean);
  return a.map((v, i) => {
    const px = (i % n + 0.5) / n * 2 - 1, py = (Math.floor(i / n) + 0.5) / n * 2 - 1 + 0.1;
    const lid = Math.max(0, Math.min(1, (1 - Math.hypot(px / 0.8, py / 0.5)) / 0.25));
    return Math.max(v, lid) * border[i];
  });
}

// The network's lids are smoother than grainy skin: it paints at 192 px, and noise can't be guessed. So they get the grain that is
// missing: noise as strong as in the rest of the face, with the same blots and as colorful. Only as much as is missing, in two sizes
// of blots, so clean photos stay as they are. It is made up, not copied from the skin: a copy of fine wrinkles looks like cracks in
// the lid.
const GRAIN = [0.6, 1.5, 4]; // the edges of the two sizes, in photo pixels
function blurred(v, w, h, s) {
  const r = Math.ceil(2.5 * s), k = Float32Array.from({ length: 2 * r + 1 }, (_, i) => Math.exp(-((i - r) ** 2) / (2 * s * s))), sum = k.reduce((a, b) => a + b);
  let a = v;
  for (const [n, m, step, stride] of [[w, h, 1, w], [h, w, w, 1]]) {
    const b = new Float32Array(v.length);
    for (let l = 0; l < m; l++) for (let i = 0; i < n; i++) {
      let t = 0;
      for (let j = -r; j <= r; j++) t += k[j + r] * a[l * stride + Math.max(0, Math.min(n - 1, i + j)) * step];
      b[l * stride + i * step] = t / sum;
    }
    a = b;
  }
  return a;
}
const light = (d, i) => 0.3 * d[i] + 0.59 * d[i + 1] + 0.11 * d[i + 2], PARTS = [light, (d, i) => d[i] - light(d, i), (d, i) => d[i + 2] - light(d, i)]; // brightness, red, blue
function bandsOf(data, w, h, part) {
  const v = new Float32Array(w * h); for (let i = 0; i < v.length; i++) v[i] = part(data, 4 * i);
  const b = GRAIN.map((s) => blurred(v, w, h, s)); return [0, 1].map((s) => b[s].map((x, i) => x - b[s + 1][i]));
}
// How much a band varies, but not because of a lash or a wrinkle: the median says nothing about the few large values. Measured in
// small squares, of which the calm ones count.
const TILE = 12;
function spread(v, where, n) {
  const tiles = new Map();
  for (const i of where) { const k = Math.floor(i / n / TILE) * 1000 + Math.floor((i % n) / TILE); let t = tiles.get(k); if (!t) tiles.set(k, t = []); t.push(Math.abs(v[i])); }
  const d = [...tiles.values()].filter((t) => t.length > TILE * TILE / 2).map((t) => t.sort((a, b) => a - b)[t.length >> 1]).sort((a, b) => a - b);
  return d.length ? 1.4826 * d[Math.floor(d.length * 0.3)] : null;
}
// The noise of the camera. It is the same everywhere in the face, while pores, wrinkles and stubble are not: so it is what is there
// in the calmest of these places: forehead, cheeks, below the eyes. [part][band]
function noiseOf(photo, lm, iod) {
  const W = photo.width, H = photo.height, c = document.createElement('canvas'), x = c.getContext('2d', { willReadFrequently: true }), at = (i, dy = 0) => [lm[i].x * W, lm[i].y * H + dy * iod];
  const w = c.width = Math.max(26, Math.round(0.36 * iod)), h = c.height = Math.max(26, Math.round(0.2 * iod)), all = Array.from({ length: w * h }, (_, i) => i).filter((i) => i % w > 3 && i % w < w - 4 && i >= 4 * w && i < (h - 4) * w); // not the edges
  let least = null;
  for (const [cx, cy] of [at(151), at(50), at(280), at(145, 0.27), at(374, 0.27)]) {
    if (cx < w / 2 || cy < h / 2 || cx > W - w / 2 || cy > H - h / 2) continue;
    x.drawImage(photo, Math.round(w / 2 - cx), Math.round(h / 2 - cy)); const { data } = x.getImageData(0, 0, w, h);
    let mean = 0; for (const i of all) mean += light(data, 4 * i) / all.length; if (mean > 235 || mean < 10) continue; // no noise where it is too bright or too dark for any
    const here = PARTS.map((part) => bandsOf(data, w, h, part).map((b) => spread(b, all, w) ?? 0));
    least = least ? least.map((p, i) => p.map((v, s) => Math.min(v, here[i][s]))) : here;
  }
  return least;
}
// Noise with blots of these two sizes, as strong as 1: for the brightness and for two colors. It can be laid next to itself.
const FIELD = 192;
let fields = null;
function noise() {
  if (fields) return fields;
  let seed = 7; const random = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return (seed + 0.5) / 4294967296; }, edge = 12, N = FIELD + 2 * edge;
  return fields = [0, 1, 2].map(() => {
    const white = Float32Array.from({ length: FIELD * FIELD }, () => Math.sqrt(-2 * Math.log(random())) * Math.cos(2 * Math.PI * random()));
    const wide = Float32Array.from({ length: N * N }, (_, i) => white[((Math.floor(i / N) - edge + FIELD) % FIELD) * FIELD + (i % N - edge + FIELD) % FIELD]), b = GRAIN.map((s) => blurred(wide, N, N, s));
    return [0, 1].map((s) => {
      const v = Float32Array.from({ length: FIELD * FIELD }, (_, i) => { const k = (Math.floor(i / FIELD) + edge) * N + i % FIELD + edge; return b[s][k] - b[s + 1][k]; });
      const e = Math.sqrt(v.reduce((a, x) => a + x * x, 0) / v.length); return v.map((x) => x / e);
    });
  });
}
export async function regrain(photo, out, lm, rest = null) {
  const W = photo.width, H = photo.height, ctx = out.getContext('2d', { willReadFrequently: true }), added = [];
  const iod = Math.hypot((lm[33].x - lm[263].x) * W, (lm[33].y - lm[263].y) * H), n = Math.round(SPAN * iod), h = Math.round(1.12 * n), up = 0.12;
  if (n < 24) return added;
  const camera = noiseOf(photo, lm, iod); await rest?.();
  if (!camera?.flat().some((v) => v > 0.05)) return added;
  const cut = (img) => { const c = document.createElement('canvas'); c.width = n; c.height = h; const x = c.getContext('2d', { willReadFrequently: true }); return (m) => { x.setTransform(m); x.imageSmoothingQuality = 'high'; x.drawImage(img, 0, 0); return x.getImageData(0, 0, n, h); }; };
  for (const eye of EYES) {
    // level patches, n px wide like the network's but at the photo's scale. `up` moves the eye up, so that they reach the cheek
    const m = patchMatrix(lm, eye, W, H, n, 1, -up), b = cut(out)(m), size = n * h;
    const lid = [], mask = new Float32Array(size);
    for (let j = 0, i = 0; j < h; j++) for (let k = 0; k < n; k++, i++) {
      const x = (k + 0.5) / n * 2 - 1, y = (j + 0.5) / n * 2 - 1 + 2 * up; // -1..1 in the network's patch
      const t = Math.max(0, Math.min(1, (1 - Math.hypot(x / 0.86, (y + 0.04) / 0.66)) / 0.3)); mask[i] = t * t * (3 - 2 * t);
      if ((x / 0.55) ** 2 + ((y + 0.05) / 0.5) ** 2 < 1 && y > -0.42 && y < 0.02) lid.push(i); // above the lashes
    }
    if (lid.length < 50) continue;
    const grain = new Float32Array(size * 3), note = [];
    for (let c = 0; c < 3; c++) {
      const has = bandsOf(b.data, n, h, PARTS[c]); await rest?.();
      for (let s = 0; s < 2; s++) {
        const want = camera[c][s], is = spread(has[s], lid, n) ?? 0, k = want > 0.05 ? Math.sqrt(Math.max(0, want * want - is * is)) : 0, field = noise()[c][s]; note.push(+want.toFixed(2), +is.toFixed(2));
        if (k) for (let i = 0; i < size; i++) if (mask[i]) grain[i * 3 + c] += k * mask[i] * field[(Math.floor(i / n) % FIELD) * FIELD + (i % n + (eye === EYES[0] ? 0 : 97)) % FIELD];
      }
    }
    for (let i = 0; i < size * 3; i += 3) { const y = grain[i], r = grain[i + 1], b = grain[i + 2]; grain[i] = y + r; grain[i + 1] = y - (0.3 * r + 0.11 * b) / 0.59; grain[i + 2] = y + b; }
    added.push(note);
    // add it in the picture itself: a box around the patch, each pixel looked up in it
    const back = m.inverse(), xs = [], ys = []; for (const [x, y] of [[0, 0], [n, 0], [0, h], [n, h]]) { const p = back.transformPoint(new DOMPoint(x, y)); xs.push(p.x); ys.push(p.y); }
    const bx = Math.max(0, Math.floor(Math.min(...xs))), by = Math.max(0, Math.floor(Math.min(...ys))), bw = Math.min(W, Math.ceil(Math.max(...xs))) - bx, bh = Math.min(H, Math.ceil(Math.max(...ys))) - by;
    if (bw < 1 || bh < 1) continue;
    const img = ctx.getImageData(bx, by, bw, bh), d = img.data;
    for (let j = 0; j < bh; j++) for (let k = 0; k < bw; k++) {
      const X = bx + k + 0.5, Y = by + j + 0.5, u = Math.floor(m.a * X + m.c * Y + m.e), v = Math.floor(m.b * X + m.d * Y + m.f);
      if (u < 0 || v < 0 || u >= n || v >= h) continue;
      const g = (v * n + u) * 3, o = (j * bw + k) * 4; for (let c = 0; c < 3; c++) d[o + c] += grain[g + c];
    }
    ctx.putImageData(img, bx, by);
  }
  return added;
}

// Two drawings of an eye, and what the network makes of them (train/export.py). A browser can get a shader wrong and not
// say so, so a backend has to give the right answer before it gets a photo.
export function drawing(n) {
  const x = new Float32Array(2 * 3 * n * n), plane = n * n;
  for (let e = 0, k = 0; e < 2; e++) for (let c = 0; c < 3; c++) for (let j = 0; j < n; j++) for (let i = 0; i < n; i++, k++) {
    const u = (i + 0.5) / n * 2 - 1, v = (j + 0.5) / n * 2 - 1, r = Math.hypot(u / 0.45, v / (e ? 0.16 : 0.22));
    x[k] = (Math.hypot(u, v) < 0.14 ? 0.1 : r < 1 ? 0.8 : 0.6 + 0.1 * v) * (1 - 0.15 * c) * (e ? 0.7 : 1);
  }
  return x;
}

// ONNX Runtime lets its memory grow to 4 GB, however small the network. Safari sets that much of its address space aside from
// the start, and keeps it for a while after the page is gone, so after a few reloads there is no room for another one ("Out of
// memory"). This network grows to 82 MB, whatever the photo and the number of tries. It still runs with a limit of 80, not
// with 72: then it doesn't start. A larger network needs a higher limit.
const PAGES = 128 * 16; // 128 MB
export function reserveLess() {
  const { Memory } = WebAssembly;
  WebAssembly.Memory = function (d) { return new Memory(d.shared && d.maximum > PAGES ? { ...d, maximum: PAGES } : d); };
  WebAssembly.Memory.prototype = Memory.prototype;
  return () => { WebAssembly.Memory = Memory; };
}

// Starting the network can fail for a reason that passes, like memory or the connection. `failed(why)` hears of each time.
// `why`: 'memory', 'download', 'wrong' (the answer to the drawings) or 'runtime' (anything else).
const WAIT = [200, 1000, 2500]; // ms before each new attempt
let copies = 0;
export async function loadEyelids({ url = '/models/eyelids.onnx', backend = null, failed = null } = {}) {
  const done = reserveLess(), kept = {};
  try {
    for (let again = 0; ; again++) {
      try { return await load(url, backend, kept); } catch (e) {
        failed?.(e.why ??= /memory/i.test(e.message) ? 'memory' : 'runtime');
        if (again === WAIT.length) throw e;
        console.warn(`eyelids: attempt ${again + 1} failed (${e.why})`, e);
        await new Promise((r) => setTimeout(r, WAIT[again]));
      }
    }
  } finally { done(); }
}

// The one for the CPU alone is half as large: 15 MB of code instead of 29. In Safari, where nothing else is used, starting it took up to 330 MB less.
export async function startRuntime(ep) {
  // Once its start has failed, ONNX Runtime refuses every other one. Under another address it is a new copy that doesn't know.
  const copy = copies++, ort = await import(`${ORT}ort.${ep === 'wasm' ? 'wasm' : 'webgpu'}.min.mjs${copy ? `?${copy}` : ''}`);
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = 1; // more would need cross-origin isolation headers
  ort.env.logLevel = 'error';
  return ort;
}
// `run(input)` returns the picture that the network makes of two eyes of n x n
export async function startNetwork(ort, bytes, ep) {
  const session = await ort.InferenceSession.create(bytes, { executionProviders: [ep] }), n = session.inputMetadata?.[0]?.shape?.[2] ?? 128;
  return { n, run: async (input) => {
    const r = await session.run({ open: new ort.Tensor('float32', input, [2, 3, n, n]) });
    const y = await r.closed.getData(); r.closed.dispose();
    return y;
  } };
}
// The same in a worker (eyelids-worker.js). Null if there can't be one here. When the network doesn't start in it, the worker is
// gone, and all of its memory with it. `take()` gets the model: it is handed over, not copied.
async function beside(take) {
  let worker, stop; const waiting = [];
  try { worker = new Worker(new URL('./eyelids-worker.js', import.meta.url), { type: 'module' }); } catch { return null; }
  const broken = new Promise((_, no) => { stop = no; }); broken.catch(() => {});
  worker.onerror = (e) => { e.preventDefault?.(); stop(Object.assign(new Error(e.message || 'the worker stopped'), { worker: true })); };
  worker.onmessage = ({ data }) => { const { yes, no } = waiting.shift(); if (data.error) no(Object.assign(new Error(data.error), { why: data.why })); else yes(data); };
  const ask = (what, over) => Promise.race([broken, new Promise((yes, no) => { waiting.push({ yes, no }); worker.postMessage(what, over); })]);
  try {
    const bytes = await take(), { n } = await ask({ bytes }, [bytes.buffer]);
    return { n, beside: true, end: () => worker.terminate(), run: async (input) => (await ask({ input })).y };
  } catch (e) { worker.terminate(); if (e.worker) { console.warn('eyelids: no worker', e); return null; } throw e; }
}

async function load(url, backend, kept) {
  const t0 = performance.now(), download = (work) => work.catch((e) => { throw Object.assign(e, { why: 'download' }); });
  const runtimes = {};
  // 14 MB that only the network itself needs. Whoever needs it again gets it from the browser's cache.
  let weight = 0;
  const model = () => download(fetch(url).then(async (r) => { if (!r.ok) throw new Error(`eyelid model: HTTP ${r.status}`); return new Uint8Array(await r.arrayBuffer()); }));
  const take = async () => { const bytes = kept.model ?? await model(); kept.model = null; weight = bytes.length; return bytes; };
  [kept.model, kept.answers] = await Promise.all([kept.model ?? model(), kept.answers ?? fetch(url.replace(/onnx$/, 'json')).then((r) => (r.ok ? r.json() : null)).catch(() => null)]);
  const { answers } = kept;
  // Some browsers offer WebGPU on an emulated GPU, which is far slower than the CPU. Skip those, and time the rest:
  // a slow GPU has to beat the CPU to be used.
  const gpu = await navigator.gpu?.requestAdapter().catch(() => null);
  const realGpu = gpu && !(gpu.info?.isFallbackAdapter ?? gpu.isFallbackAdapter) && !/swiftshader|llvmpipe/i.test(gpu.info?.architecture + gpu.info?.description);
  const tryOn = async (ep) => {
    // The CPU takes a third of a second on a phone, and the mirror would stand still for that long: do it beside the page.
    let own = ep === 'wasm' && globalThis.Worker ? await beside(take) : null;
    if (!own) own = await startNetwork(runtimes.webgpu ?? (runtimes[ep] ??= await download(startRuntime(ep))), await take(), ep); // the one for the GPU can do both
    const { n } = own, input = new Float32Array(2 * 3 * n * n), run = () => own.run(input);
    input.set(drawing(n));
    let y = await run(); // compiles the shaders, so the first photo isn't slow
    const start = performance.now(); y = await run();
    const ms = performance.now() - start, off = answers ? Math.max(...answers.at.map((i, k) => Math.abs(y[i] - answers.is[k]))) : 0;
    if (!(off < 0.03)) throw Object.assign(new Error(`wrong by ${off}`), { wrong: true }); // also when it is NaN
    return { ep, n, input, run, ms, off, beside: own.beside, end: own.end };
  };
  let net = null, error, gpuWrong = false;
  for (const ep of backend ? [backend] : [...(realGpu ? ['webgpu'] : []), 'wasm']) {
    if (net && net.ms < 500) break;
    try { const other = await tryOn(ep); if (!net || other.ms < net.ms) net = other; }
    catch (e) {
      // after the first one, the next only says that the runtime didn't start
      if (!error || e.wrong) error = e;
      gpuWrong ||= !!e.wrong && ep === 'webgpu'; console.warn(`eyelids: ${ep} unavailable`, e);
    }
  }
  if (!net) throw Object.assign(error, error.wrong && { why: 'wrong' });
  const { n, input } = net, plane = n * n; let { run, end } = net;
  const alpha = feather(n), patch = canvas(n), px = patch.getContext('2d', { willReadFrequently: true });
  const loadMs = performance.now() - t0;

  // One try at both eyes: for each, the finished patch and where it goes.
  async function draw(photo, lm, { zoom, up, passes = 1 }) {
    const w = photo.width, h = photo.height, mats = EYES.map((eye) => patchMatrix(lm, eye, w, h, n, zoom, up));
    // Canvas skips pixels when it shrinks an image a lot, so halve the photo first where needed.
    let src = photo, k = 1; const halves = [];
    while (Math.hypot(mats[0].a, mats[0].b) / k < 0.5 && k > 1 / 8) {
      const half = document.createElement('canvas'); half.width = src.width >> 1; half.height = src.height >> 1;
      const c = half.getContext('2d'); c.imageSmoothingQuality = 'high'; c.drawImage(src, 0, 0, half.width, half.height);
      halves.push(src = half); k /= 2;
    }
    mats.forEach((m, e) => {
      px.setTransform(m); px.imageSmoothingQuality = 'high'; px.drawImage(src, 0, 0, w, h); px.resetTransform();
      const d = px.getImageData(0, 0, n, n).data, o = e * 3 * plane;
      for (let i = 0; i < plane; i++) for (let c = 0; c < 3; c++) input[o + c * plane + i] = d[i * 4 + c] / 255;
    });
    halves.forEach(letGo);
    const before = input.slice(); let y;
    for (let p = 0; p < passes; p++) { if (p) for (let i = 0; i < y.length; i++) input[i] = Math.max(0, Math.min(1, y[i])); y = await run(); }
    return mats.map((m, e) => {
      const img = px.createImageData(n, n), o = e * 3 * plane, mix = changed(before, y, o, n, alpha);
      for (let i = 0; i < plane; i++) {
        for (let c = 0; c < 3; c++) img.data[i * 4 + c] = y[o + c * plane + i] * 255;
        img.data[i * 4 + 3] = mix[i];
      }
      return { img, back: m.inverse() };
    });
  }
  function lay(photo, eyes) {
    const out = document.createElement('canvas'); out.width = photo.width; out.height = photo.height;
    const ctx = out.getContext('2d'); ctx.drawImage(photo, 0, 0); ctx.imageSmoothingQuality = 'high';
    for (const { img, back } of eyes) { px.putImageData(img, 0, 0); ctx.setTransform(back); ctx.drawImage(patch, 0, 0); ctx.resetTransform(); }
    return out;
  }

  return {
    enough: SHUT, backend: net.ep, beside: !!net.beside, size: n, bytes: weight, loadMs, off: net.off, gpuWrong,
    // Nobody needs it for now: end the worker, and with it all of its memory, about 180 MB in Safari. The next photo starts another one.
    sleep() {
      if (!end) return;
      end(); end = null; run = async () => { const next = await beside(take); if (!next) throw new Error('no worker'); end = next.end; run = () => next.run(input); return run(); };
    },
    // For ?test=1: the last photo again on the other backend. Resolves to the largest difference in 0..1.
    async compare() {
      const other = await tryOn(net.ep === 'webgpu' ? 'wasm' : 'webgpu'), mine = await run();
      other.input.set(input);
      const its = await other.run(); let off = 0;
      for (let i = 0; i < its.length; i++) off = Math.max(off, Math.abs(its[i] - mine[i])) || (its[i] === its[i] ? off : 9);
      return off;
    },
    // Returns the finished picture, how closed each eye looks in it ([right, left], or null without a judge) and the tries it took.
    // `grain`: whether the lids get the grain of the skin around them. `rest`: waits a moment between the steps, for a page
    // that has something to draw meanwhile.
    async close(photo, lm, judge = null, grain = false, rest = null) {
      const start = performance.now(), best = [null, null]; let tries = 0, out;
      for (const how of TRIES) {
        const eyes = await draw(photo, lm, how); await rest?.(); letGo(out); out = lay(photo, eyes); tries++; await rest?.();
        const shut = await judge?.(out);
        if (!shut) { if (tries === 1) { if (grain) await regrain(photo, out, lm, rest); return { canvas: out, shut: null, tries, ms: performance.now() - start }; } continue; }
        eyes.forEach((eye, e) => { if (!(best[e]?.shut >= shut[e])) best[e] = { ...eye, shut: shut[e], at: tries }; });
        if (best.every((b) => b.shut >= SHUT) || performance.now() - start > PATIENCE) break;
      }
      await rest?.();
      if (!best.every((b) => b.at === tries)) { letGo(out); out = lay(photo, best); }
      if (grain) await regrain(photo, out, lm, rest);
      return { canvas: out, shut: best.map((b) => b.shut), tries, ms: performance.now() - start };
    },
  };
}
