// The mirror's two models on WebGPU, through Google's LiteRT.js, which runs the same .tflite files MediaPipe does.
// Used by profile-browser.js. run() resolves without blocking the page while the GPU works.
const CDN = 'https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0';
let runtime;
async function compile(model, precision) {
  const L = await (runtime ??= import(`${CDN}/+esm`).then(async (m) => { await m.loadLiteRt(`${CDN}/wasm/`); return m; }));
  return { L, model: await L.loadAndCompile(model, { accelerator: 'webgpu', gpuOptions: { precision } }) };
}

// Input: a 256x256 ImageData. Output: every output tensor, copied to the CPU.
export async function gpuModel(bytes, precision = 'fp16') {
  if (!navigator.gpu) throw new Error('this browser has no WebGPU');
  const { L, model } = await compile(bytes, precision), input = new Float32Array(256 * 256 * 3);
  const run = async ({ data }) => {
    for (let i = 0, j = 0; i < input.length; j += 4) { input[i++] = data[j] / 255; input[i++] = data[j + 1] / 255; input[i++] = data[j + 2] / 255; }
    const x = new L.Tensor(input, [1, 256, 256, 3]), out = await model.run(x);
    const read = await Promise.all(out.map(async (o) => { const y = await o.moveTo('wasm'), a = y.toTypedArray().slice(); y.delete(); return a; }));
    x.delete();
    return read;
  };
  for (let i = 0; i < 3; i++) await run(new ImageData(256, 256)); // compile the shaders now
  return run;
}

// MediaPipe's landmark step on its own: the face, turned upright and cut out around where it last was, goes through the
// model, and the points are turned back. It can only follow a face, not find one. null = there is no face there.
// In half precision LiteRT.js 2.6 writes a shader for this model that Safari rejects (an array<vec4<f16>> in a uniform
// buffer), and then every result is garbage without an error. In full precision it matches MediaPipe.
const landmarkModel = (faceTask) => gpuModel(fixBatch(unpack(faceTask, 'face_landmarks_detector.tflite')), 'fp32');
export async function gpuLandmarks(faceTask) {
  const run = await landmarkModel(faceTask);
  const ctx = Object.assign(document.createElement('canvas'), { width: 256, height: 256 }).getContext('2d', { alpha: false, willReadFrequently: true });
  return async (frame, last) => {
    const W = frame.width, H = frame.height;
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const p of last) { x0 = Math.min(x0, p.x * W); x1 = Math.max(x1, p.x * W); y0 = Math.min(y0, p.y * H); y1 = Math.max(y1, p.y * H); }
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, k = 256 / (1.5 * Math.max(x1 - x0, y1 - y0)); // the margin the model was trained with
    const a = Math.atan2((last[263].y - last[33].y) * H, (last[263].x - last[33].x) * W), c = Math.cos(a), s = Math.sin(a);
    ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.fillStyle = '#000'; ctx.fillRect(0, 0, 256, 256);
    ctx.setTransform(k * c, -k * s, k * s, k * c, 128 - k * (c * cx + s * cy), 128 - k * (c * cy - s * cx));
    ctx.drawImage(frame, 0, 0);
    const out = await run(ctx.getImageData(0, 0, 256, 256)), points = out.find((o) => o.length === 1434), [face] = out.find((o) => o.length === 1);
    if (!(face > 0)) return null; // a logit
    return Array.from({ length: 478 }, (_, i) => {
      const x = (points[3 * i] - 128) / k, y = (points[3 * i + 1] - 128) / k;
      return { x: (cx + c * x - s * y) / W, y: (cy + s * x + c * y) / H, z: points[3 * i + 2] / k / W };
    });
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
    const face = await landmarkModel(faceTask);
    for (let i = 0; i < 24; i++) { await raf(); const t = now(); await face(image); C.push(now() - t); }
    out.landmarksWebGPU = med(C);
  } catch (e) { out.landmarksWebGPU = `failed (${String(e?.message || e).slice(0, 120)})`; }
  return out;
}
