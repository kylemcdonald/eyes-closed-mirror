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
function reserveLess() {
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

async function load(url, backend, kept) {
  const t0 = performance.now(), download = (work) => work.catch((e) => { throw Object.assign(e, { why: 'download' }); });
  // Once its start has failed, ONNX Runtime refuses every other one. Under another address it is a new copy that doesn't know.
  const copy = copies++, ort = await download(import(`${ORT}ort.webgpu.min.mjs${copy ? `?${copy}` : ''}`));
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = 1; // more would need cross-origin isolation headers
  ort.env.logLevel = 'error';
  const [bytes, answers] = kept.files ??= await download(Promise.all([
    fetch(url).then(async (r) => { if (!r.ok) throw new Error(`eyelid model: HTTP ${r.status}`); return new Uint8Array(await r.arrayBuffer()); }),
    fetch(url.replace(/onnx$/, 'json')).then((r) => (r.ok ? r.json() : null)).catch(() => null)]));
  // Some browsers offer WebGPU on an emulated GPU, which is far slower than the CPU. Skip those, and time the rest:
  // a slow GPU has to beat the CPU to be used.
  const gpu = await navigator.gpu?.requestAdapter().catch(() => null);
  const realGpu = gpu && !(gpu.info?.isFallbackAdapter ?? gpu.isFallbackAdapter) && !/swiftshader|llvmpipe/i.test(gpu.info?.architecture + gpu.info?.description);
  const tryOn = async (ep) => {
    const session = await ort.InferenceSession.create(bytes, { executionProviders: [ep] });
    const n = session.inputMetadata?.[0]?.shape?.[2] ?? 128, input = new Float32Array(2 * 3 * n * n);
    const run = async () => {
      const r = await session.run({ open: new ort.Tensor('float32', input, [2, 3, n, n]) });
      const y = await r.closed.getData(); r.closed.dispose();
      return y;
    };
    input.set(drawing(n));
    let y = await run(); // compiles the shaders, so the first photo isn't slow
    const start = performance.now(); y = await run();
    const ms = performance.now() - start, off = answers ? Math.max(...answers.at.map((i, k) => Math.abs(y[i] - answers.is[k]))) : 0;
    if (!(off < 0.03)) throw Object.assign(new Error(`wrong by ${off}`), { wrong: true }); // also when it is NaN
    return { ep, n, input, run, ms, off };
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
  const { n, input, run } = net, plane = n * n;
  const alpha = feather(n), patch = canvas(n), px = patch.getContext('2d', { willReadFrequently: true });
  const loadMs = performance.now() - t0;

  // One try at both eyes: for each, the finished patch and where it goes.
  async function draw(photo, lm, { zoom, up, passes = 1 }) {
    const w = photo.width, h = photo.height, mats = EYES.map((eye) => patchMatrix(lm, eye, w, h, n, zoom, up));
    // Canvas skips pixels when it shrinks an image a lot, so halve the photo first where needed.
    let src = photo, k = 1;
    while (Math.hypot(mats[0].a, mats[0].b) / k < 0.5 && k > 1 / 8) {
      const half = document.createElement('canvas'); half.width = src.width >> 1; half.height = src.height >> 1;
      const c = half.getContext('2d'); c.imageSmoothingQuality = 'high'; c.drawImage(src, 0, 0, half.width, half.height);
      src = half; k /= 2;
    }
    mats.forEach((m, e) => {
      px.setTransform(m); px.imageSmoothingQuality = 'high'; px.drawImage(src, 0, 0, w, h); px.resetTransform();
      const d = px.getImageData(0, 0, n, n).data, o = e * 3 * plane;
      for (let i = 0; i < plane; i++) for (let c = 0; c < 3; c++) input[o + c * plane + i] = d[i * 4 + c] / 255;
    });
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
    enough: SHUT, backend: net.ep, size: n, bytes: bytes.length, loadMs, off: net.off, gpuWrong,
    // For ?test=1: the last photo again on the other backend. Resolves to the largest difference in 0..1.
    async compare() {
      const other = await tryOn(net.ep === 'webgpu' ? 'wasm' : 'webgpu'), mine = await run();
      other.input.set(input);
      const its = await other.run(); let off = 0;
      for (let i = 0; i < its.length; i++) off = Math.max(off, Math.abs(its[i] - mine[i])) || (its[i] === its[i] ? off : 9);
      return off;
    },
    // Returns the finished picture, how closed each eye looks in it ([right, left], or null without a judge) and the tries it took.
    async close(photo, lm, judge = null) {
      const start = performance.now(), best = [null, null]; let tries = 0, out;
      for (const how of TRIES) {
        const eyes = await draw(photo, lm, how); out = lay(photo, eyes); tries++;
        const shut = await judge?.(out);
        if (!shut) { if (tries === 1) return { canvas: out, shut: null, tries, ms: performance.now() - start }; continue; }
        eyes.forEach((eye, e) => { if (!(best[e]?.shut >= shut[e])) best[e] = { ...eye, shut: shut[e], at: tries }; });
        if (best.every((b) => b.shut >= SHUT) || performance.now() - start > PATIENCE) break;
      }
      if (!best.every((b) => b.at === tries)) out = lay(photo, best);
      return { canvas: out, shut: best.map((b) => b.shut), tries, ms: performance.now() - start };
    },
  };
}
