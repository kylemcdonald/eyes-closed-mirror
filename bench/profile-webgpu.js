// The mirror's two models on WebGPU, through Google's LiteRT.js, which runs the same .tflite files MediaPipe does.
// Used by profile-browser.js. run() resolves without blocking the page while the GPU works.
const CDN = 'https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0';
let runtime;
async function compile(model) {
  const L = await (runtime ??= import(`${CDN}/+esm`).then(async (m) => { await m.loadLiteRt(`${CDN}/wasm/`); return m; }));
  return { L, model: await L.loadAndCompile(model, { accelerator: 'webgpu' }) };
}

// Input: a 256x256 ImageData. Output: every output tensor, copied to the CPU.
export async function gpuModel(bytes) {
  if (!navigator.gpu) throw new Error('this browser has no WebGPU');
  const { L, model } = await compile(bytes), input = new Float32Array(256 * 256 * 3);
  return async ({ data }) => {
    for (let i = 0, j = 0; i < input.length; j += 4) { input[i++] = data[j] / 255; input[i++] = data[j + 1] / 255; input[i++] = data[j + 2] / 255; }
    const x = new L.Tensor(input, [1, 256, 256, 3]), out = await model.run(x), read = [];
    for (const o of out) { const y = await o.moveTo('wasm'); read.push(y.toTypedArray().slice()); y.delete(); }
    x.delete();
    return read;
  };
}

// A .task file is a zip of uncompressed models.
export function unpack(task, name) {
  const v = new DataView(task.buffer, task.byteOffset, task.length), text = new TextDecoder();
  let end = task.length - 22; while (v.getUint32(end, true) !== 0x06054b50) end--;
  for (let i = 0, at = v.getUint32(end + 16, true); i < v.getUint16(end + 10, true); i++) {
    const n = v.getUint16(at + 28, true), size = v.getUint32(at + 24, true), local = v.getUint32(at + 42, true);
    if (text.decode(task.subarray(at + 46, at + 46 + n)) === name) { const from = local + 30 + v.getUint16(local + 26, true) + v.getUint16(local + 28, true); return task.slice(from, from + size); }
    at += 46 + n + v.getUint16(at + 30, true) + v.getUint16(at + 32, true);
  }
  throw new Error(`${name} not in the bundle`);
}

// LiteRT.js wants a fixed batch size: turn every [-1, ...] shape in the file into [1, ...].
export function fixBatch(model) {
  const v = new Int32Array(model.buffer.slice(0, model.length & ~3));
  for (let i = 0; i < v.length - 5; i++) if (v[i] >= 2 && v[i] <= 4 && v[i + 1] === -1 && Array.from({ length: v[i] - 1 }, (_, k) => v[i + 2 + k]).every((d) => d > 0 && d < 4096)) v[i + 1] = 1;
  const out = model.slice(); out.set(new Uint8Array(v.buffer)); return out;
}

// Alternate WebGL and WebGPU on the same crop, so heat and background load affect both alike.
export async function compare({ now, raf, segment, crop, maskOnGpu, faceTask }) {
  const image = crop.ctx.getImageData(0, 0, 256, 256), out = {};
  const med = (a) => { const s = a.slice(4).sort((p, q) => p - q); return +s[s.length >> 1].toFixed(1); };
  let probs; for (let i = 0; i < 4; i++) [probs] = await maskOnGpu(image);
  const A = [], B = [], C = [];
  for (let i = 0; i < 28; i++) {
    await raf(); let t = now(); segment(); A.push(now() - t);
    await raf(); t = now(); await maskOnGpu(image); B.push(now() - t);
  }
  Object.assign(out, { maskWebGL: med(A), maskWebGPU: med(B) });
  const masks = segment(true); let same = 0;
  for (let i = 0; i < 65536; i++) { let a = 0, b = 0; for (let k = 1; k < 6; k++) { if (probs[i * 6 + k] > probs[i * 6 + a]) a = k; if (masks[k][i] > masks[b][i]) b = k; } if (a === b) same++; }
  out.sameLabel = +(same / 65536).toFixed(3);
  // the landmark model alone: no detector, no blendshapes, no cropping
  try {
    const face = await gpuModel(fixBatch(unpack(faceTask, 'face_landmarks_detector.tflite')));
    for (let i = 0; i < 24; i++) { await raf(); const t = now(); await face(image); C.push(now() - t); }
    out.landmarksWebGPU = med(C);
  } catch (e) { out.landmarksWebGPU = `failed (${String(e?.message || e).slice(0, 120)})`; }
  return out;
}
