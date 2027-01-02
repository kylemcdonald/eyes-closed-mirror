// The models that run on every camera frame, on WebGPU: the same .tflite files MediaPipe runs, through Google's
// LiteRT.js. The page stays free while the GPU works, and mirror.js holds the camera frame back until its answers are in.
// Where this can't load, or stops working, mirror.js goes back to MediaPipe (face.js).
import { drawing } from './eyelids.js';
import { free } from './memory.js';
import { OUTLINE, eyesOf } from './people.js';
import { MODEL, SEG_MODEL, SEG_BODY_SKIN, SEG_FACE_SKIN, SEG_CLOTHES, drawSquare } from './face.js';

const LITERT = 'https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0';
const N = 256; // both models look at 256x256 pictures
const TIMEOUT = 5, STARTUP = 40; // seconds. A frame that takes this long isn't coming. Compiling the shaders is slower

// What the mirror needs from the segmenter's six scores per pixel, one byte each: how much it is not face skin, then how
// much it is a hand or sleeve, and how much of that is cloth. MediaPipe takes the softmax on the CPU; here only these 3 of 24 bytes leave the GPU.
const PACK = `
@group(0) @binding(0) var<storage, read> score: array<f32>;
@group(0) @binding(1) var<storage, read_write> packed: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  var live: vec4f; var body: vec4f; var cloth: vec4f;
  for (var k = 0u; k < 4u; k++) {
    let at = (id.x * 4u + k) * 6u;
    var top = score[at]; var sum = 0.0; var e: array<f32, 6>;
    for (var c = 1u; c < 6u; c++) { top = max(top, score[at + c]); }
    for (var c = 0u; c < 6u; c++) { e[c] = exp(score[at + c] - top); sum += e[c]; }
    live[k] = 1.0 - e[${SEG_FACE_SKIN}] / sum;
    body[k] = (e[${SEG_BODY_SKIN}] + e[${SEG_CLOTHES}]) / sum;
    cloth[k] = e[${SEG_CLOTHES}] / sum;
  }
  packed[id.x] = pack4x8unorm(live);
  packed[${N * N / 4}u + id.x] = pack4x8unorm(body);
  packed[${N * N / 2}u + id.x] = pack4x8unorm(cloth);
}`;

const download = async (url) => {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
};
// The landmarks MediaPipe reads an expression from (kLandmarksSubsetIdxs in its face_blendshapes_graph.cc).
const EXPRESSIVE = [0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58, 61, 63, 65, 66, 67, 70,
  78, 80, 81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133, 136, 144, 145, 146, 148, 149, 150, 152, 153,
  154, 155, 157, 158, 159, 160, 161, 162, 163, 168, 172, 173, 176, 178, 181, 185, 191, 195, 197, 234, 246, 249, 251, 263,
  267, 269, 270, 276, 282, 283, 284, 285, 288, 291, 293, 295, 296, 297, 300, 308, 310, 311, 312, 314, 317, 318, 321, 323,
  324, 332, 334, 336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382, 384, 385, 386, 387, 388, 389,
  390, 397, 398, 400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477];

// `lids`: the address of the eyelid network, to close the eyes in every frame (?live=1, see live.js).
// `people`: how many can be followed at the same time. What the second one needs is made when they come.
export async function createGpuModels({ lids, people = 1 } = {}) {
  // A browser that has just started may have none yet, and one a moment later
  const adapter = async () => { for (const ms of [0, 250, 750]) { if (ms) await new Promise((r) => setTimeout(r, ms)); const a = await navigator.gpu.requestAdapter(); if (a) return a; } };
  if (!navigator.gpu || !await adapter()) throw new Error('no WebGPU');
  const [L, task, segmenter, eyelids, answers] = await Promise.all([
    import(`${LITERT}/+esm`).then(async (m) => { await m.loadLiteRt(`${LITERT}/wasm/`); return m; }),
    download(MODEL), lids ? null : download(SEG_MODEL), lids && download(lids), lids && fetch(`${lids}.json`).then((r) => r.json())]);
  const device = L.getWebGpuDevice();
  if (!device) throw new Error('no WebGPU device');

  // A shader the browser rejects, or a lost GPU, raises no error where the model is run: it answers with garbage, or
  // never. Turn all of that into a rejection.
  let fail;
  const failed = new Promise((_, reject) => { fail = reject; });
  failed.catch(() => {});
  device.addEventListener('uncapturederror', (e) => fail(new Error(`GPU error: ${e.error.message}`)));
  device.lost.then((info) => fail(new Error(`GPU lost: ${info.message || info.reason}`)));
  const guard = (work, seconds = TIMEOUT) => {
    let timer, left = seconds; // counted in ticks, so that a phone waking up doesn't find its time already over
    const late = new Promise((_, reject) => { timer = setInterval(() => { if (!--left) reject(new Error('the GPU did not answer')); }, 1000); });
    return Promise.race([work, failed, late]).finally(() => clearInterval(timer));
  };
  const close = () => { device.destroy(); try { L.unloadLiteRt(); } catch {} };
  try { return { ...await guard(prepare(L, device, task, segmenter, guard, eyelids, answers, people), STARTUP), close }; } catch (e) { close(); throw e; }
}

async function prepare(L, device, task, segmenter, guard, eyelids, answers, people) {
  const each = (make) => { const list = []; return (k) => (list[k] ??= make()); };
  const { MAP_READ, COPY_DST, COPY_SRC, STORAGE } = GPUBufferUsage;
  const buffer = (size, usage) => device.createBuffer({ size, usage });
  const compile = async (model, precision) => {
    const m = await L.loadAndCompile(model, { accelerator: 'webgpu', gpuOptions: { precision } });
    if (m.options.accelerator !== 'webgpu') throw new Error('model does not run on WebGPU'); // it falls back to the CPU
    return m;
  };
  // Half precision is quicker and gives the same mask. The landmark model has to run in full: in half precision LiteRT
  // 2.6 writes a uniform array<vec4<f16>> for it, which Safari rejects.
  const mesh = await compile(fixBatch(unzip(task, 'face_landmarks_detector.tflite')), 'fp32');
  const labels = segmenter && await compile(segmenter, 'fp16');
  let closer = eyelids && await compile(eyelids, 'fp16');

  // A 256x256 picture to draw on, and its way into a model, whose metadata says what black and white should be. The
  // buffers are made once and used for every frame.
  const pixels = new Float32Array(N * N * 3);
  function input(model, black, white) {
    const scale = (white - black) / 255;
    const ctx = Object.assign(document.createElement('canvas'), { width: N, height: N })
      .getContext('2d', { alpha: false, willReadFrequently: true });
    const memory = buffer(pixels.byteLength, STORAGE | COPY_DST | COPY_SRC);
    const tensor = new L.Tensor(memory, [1, N, N, 3], 'float32');
    return { ctx, run() { // resolves once the GPU has the work, not when it is done
      const { data } = ctx.getImageData(0, 0, N, N);
      for (let i = 0, j = 0; i < pixels.length; j += 4) for (let c = 0; c < 3; c++) pixels[i++] = black + scale * data[j + c];
      free(data);
      device.queue.writeBuffer(memory, 0, pixels);
      return model.run(tensor);
    } };
  }
  async function read(staging) {
    await staging.mapAsync(GPUMapMode.READ);
    const copy = staging.getMappedRange().slice(0);
    staging.unmap();
    return copy;
  }

  // Landmarks of the face that was at `last` a moment ago, in the same form as MediaPipe's, or null when it isn't there
  // any more. Like MediaPipe's video mode without its smoothing: the face is cut out around where it last was, turned
  // upright, so there is nothing to detect. It follows a face, it can't find one.
  const size = 478 * 3 * 4;
  const portraits = each(() => ({ ...input(mesh, 0, 1), answer: buffer(size + 4, MAP_READ | COPY_DST) }));
  const output = (values) => mesh.getOutputDetails().findIndex((d) => d.shape.at(-1) === values);
  const points = output(478 * 3), presence = output(1);
  // The square around a face in frame px, with MediaPipe's margin, and how far the head is tilted.
  function around(lm, W, H) {
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const p of lm) { x0 = Math.min(x0, p.x * W); x1 = Math.max(x1, p.x * W); y0 = Math.min(y0, p.y * H); y1 = Math.max(y1, p.y * H); }
    return { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, k: N / (1.5 * Math.max(x1 - x0, y1 - y0)),
      roll: Math.atan2((lm[263].y - lm[33].y) * H, (lm[263].x - lm[33].x) * W) };
  }
  // `cover`: a face in front of this one, painted over. Otherwise the model takes that one, or a mix of both.
  async function look(frame, { cx, cy, k, roll }, person = 0, cover = null) {
    const W = frame.width, H = frame.height, c = Math.cos(roll), s = Math.sin(roll), portrait = portraits(person), { ctx, answer } = portrait;
    ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.fillStyle = '#000'; ctx.fillRect(0, 0, N, N);
    ctx.setTransform(k * c, -k * s, k * s, k * c, N / 2 - k * (c * cx + s * cy), N / 2 - k * (c * cy - s * cx));
    ctx.drawImage(frame, 0, 0);
    if (cover) { ctx.fillStyle = '#777'; ctx.beginPath(); for (const i of OUTLINE) ctx.lineTo(cover[i].x * W, cover[i].y * H); ctx.fill(); }
    const out = await portrait.run(), encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(out[points].toGpuBuffer(), 0, answer, 0, size);
    encoder.copyBufferToBuffer(out[presence].toGpuBuffer(), 0, answer, size, 4);
    device.queue.submit([encoder.finish()]);
    for (const o of out) o.delete();
    const v = new Float32Array(await read(answer));
    if (!(v[478 * 3] > 0)) return null; // the score before its sigmoid: under 50% sure
    return Array.from({ length: 478 }, (_, i) => {
      const x = (v[3 * i] - N / 2) / k, y = (v[3 * i + 1] - N / 2) / k;
      return { x: (cx + c * x - s * y) / W, y: (cy + s * x + c * y) / H, z: v[3 * i + 2] / k / W };
    });
  }
  // The points are at their best when the face is in the middle of its square and upright. If it has moved since `last`,
  // cut it out again where it turned out to be: then a frame's landmarks don't depend on the frame before.
  async function face(frame, last, person, cover) {
    const W = frame.width, H = frame.height, a = around(last, W, H), first = await look(frame, a, person, cover);
    if (!first) return null;
    const b = around(first, W, H), moved = Math.hypot(b.cx - a.cx, b.cy - a.cy) * a.k / N;
    return moved < 0.01 && Math.abs(b.k / a.k - 1) < 0.03 && Math.abs(b.roll - a.roll) < 0.03 ? first : await look(frame, b, person, cover);
  }

  // MediaPipe's 52 expression scores, from the landmarks. A tiny model: the CPU is quicker than the trip to the GPU.
  const expressions = await L.loadAndCompile(unzip(task, 'face_blendshapes.tflite'), { accelerator: 'wasm' });
  async function shapes(lm, W, H) {
    const x = new L.Tensor(Float32Array.from(EXPRESSIVE.flatMap((i) => [lm[i].x * W, lm[i].y * H])), [1, EXPRESSIVE.length, 2]);
    const [o] = await expressions.run(x), scores = Array.from(o.toTypedArray());
    o.delete(); x.delete();
    return scores;
  }

  // Is somebody else in the picture? MediaPipe's face detector sees that in a small copy of it. On the CPU, where it takes 2 to 4 ms:
  // so nothing gets in the way of the models that run on every frame.
  const S = 128, finder = people > 1 ? await L.loadAndCompile(unzip(task, 'face_detector.tflite'), { accelerator: 'wasm' }).catch((e) => { console.warn('face detector', e); return null; }) : null;
  const small = finder && Object.assign(document.createElement('canvas'), { width: S, height: S }).getContext('2d', { alpha: false, willReadFrequently: true });
  async function find(frame) {
    const W = frame.width, H = frame.height, k = S / Math.max(W, H), dx = (S - k * W) / 2, dy = (S - k * H) / 2, x = new Float32Array(S * S * 3);
    small.fillStyle = '#000'; small.fillRect(0, 0, S, S); small.imageSmoothingQuality = 'medium'; small.drawImage(frame, dx, dy, k * W, k * H);
    const { data } = small.getImageData(0, 0, S, S); for (let i = 0, j = 0; i < x.length; j += 4) for (let c = 0; c < 3; c++) x[i++] = data[j + c] / 127.5 - 1;
    free(data);
    const input = new L.Tensor(x, [1, S, S, 3]), out = await finder.run(input), [boxes, scores] = [16, 1].map((n) => out[finder.getOutputDetails().findIndex((d) => d.shape.at(-1) === n)].toTypedArray().slice());
    input.delete(); for (const o of out) o.delete();
    return eyesOf(boxes, scores, S).map(({ x, y, d, score }) => ({ x: (x - dx) / k, y: (y - dy) / k, d: d / k, score }));
  }

  // Close both eyes in one frame. `mats`: frame px -> patch px for each eye (eyelids.js). Resolves to the patches as they
  // were and with the lid down, one eye above the other, RGBA.
  let lid = null;
  async function prepareLids() {
    const [B, n] = closer.getInputDetails()[0].shape, count = B * n * n;
    const ctx = Object.assign(document.createElement('canvas'), { width: n, height: B * n }).getContext('2d', { alpha: false, willReadFrequently: true });
    const floats = new Float32Array(count * 3), memory = buffer(floats.byteLength, STORAGE | COPY_DST | COPY_SRC);
    const code = `@group(0) @binding(0) var<storage, read> y: array<f32>; @group(0) @binding(1) var<storage, read_write> o: array<u32>;
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) { let i = id.x * 3u; o[id.x] = pack4x8unorm(vec4f(y[i], y[i + 1u], y[i + 2u], 1.0)); }`;
    const bytes = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
    lid = { n, count, ctx, floats, memory, tensor: new L.Tensor(memory, [B, n, n, 3], 'float32'), bytes, packed: buffer(count * 4, STORAGE | COPY_SRC), staging: buffer(count * 4, MAP_READ | COPY_DST) };
    // Two drawings of an eye have a known answer. The network wants the colors last.
    const x = drawing(n), plane = n * n, out = new Float32Array(count * 3);
    for (let e = 0; e < B; e++) for (let i = 0; i < plane; i++) for (let c = 0; c < 3; c++) out[(e * plane + i) * 3 + c] = x[(e * 3 + c) * plane + i];
    device.queue.writeBuffer(memory, 0, out);
    const [y] = await closer.run(lid.tensor), size = count * 12, copy = buffer(size, MAP_READ | COPY_DST), encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(y.toGpuBuffer(), 0, copy, 0, size); device.queue.submit([encoder.finish()]); y.delete();
    const got = new Float32Array(await read(copy)), off = Math.max(...answers.at.map((i, k) => Math.abs(got[i] - answers.is[k]))); copy.destroy();
    if (!(off < 0.03)) throw new Error(`the eyelid network is wrong by ${off} here`);
  }
  async function lids(frame, mats) {
    const { n, count, ctx, floats, memory, tensor, bytes, packed, staging } = lid;
    ctx.imageSmoothingQuality = 'high';
    mats.forEach((m, e) => {
      ctx.save(); ctx.beginPath(); ctx.rect(0, e * n, n, n); ctx.clip();
      ctx.setTransform(m.a, m.b, m.c, m.d, m.e, m.f + e * n); ctx.drawImage(frame, 0, 0); ctx.restore();
    });
    const { data } = ctx.getImageData(0, 0, n, 2 * n);
    for (let i = 0, j = 0; i < floats.length; j += 4) for (let c = 0; c < 3; c++) floats[i++] = data[j + c] / 255;
    device.queue.writeBuffer(memory, 0, floats);
    const [out] = await closer.run(tensor), encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
    pass.setPipeline(bytes);
    pass.setBindGroup(0, device.createBindGroup({ layout: bytes.getBindGroupLayout(0), entries: [out.toGpuBuffer(), packed].map((buffer, binding) => ({ binding, resource: { buffer } })) }));
    pass.dispatchWorkgroups(count / 64); pass.end();
    encoder.copyBufferToBuffer(packed, 0, staging, 0, count * 4);
    device.queue.submit([encoder.finish()]); out.delete();
    return { n, before: data, after: new Uint8Array(await read(staging)) };
  }
  // Half precision is off by less than one brightness step. If this device gets it wrong, it tries once more in full.
  if (closer) await prepareLids().catch(async (e) => {
    console.warn(e.message); closer = await compile(eyelids, 'fp32'); await prepareLids();
  });

  // Segment two square crops of one frame ({ x, y, s } in frame px). Resolves as soon as the GPU has the work; read()
  // `bytes`: where all of them are, for free() in memory.js. read()
  // waits for the crops with their `live` (not face skin), `body` (hand or sleeve) and `cloth` (that part of body), 0-255.
  const pack = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: PACK }), entryPoint: 'main' } });
  const half = N * N, pairs = labels && each(() => ({ crops: [0, 1].map(() => ({ ...input(labels, -1, 1), packed: buffer(3 * half, STORAGE | COPY_SRC) })), both: buffer(6 * half, MAP_READ | COPY_DST) }));
  async function masks(frame, rects, classes, person = 0) {
    const { crops, both } = pairs(person);
    const outs = await Promise.all(rects.map(({ x, y, s }, i) => {
      const { ctx } = crops[i];
      ctx.fillStyle = '#808080'; ctx.fillRect(0, 0, N, N);
      drawSquare(ctx, frame, x, y, s, N);
      return crops[i].run();
    }));
    const encoder = device.createCommandEncoder();
    outs.forEach(([o], i) => {
      const { packed } = crops[i], pass = encoder.beginComputePass();
      pass.setPipeline(pack);
      pass.setBindGroup(0, device.createBindGroup({ layout: pack.getBindGroupLayout(0),
        entries: [o.toGpuBuffer(), packed].map((buffer, binding) => ({ binding, resource: { buffer } })) }));
      pass.dispatchWorkgroups(half / 4 / 64);
      pass.end();
      encoder.copyBufferToBuffer(packed, 0, both, i * 3 * half, 3 * half);
    });
    device.queue.submit([encoder.finish()]);
    const all = classes && await Promise.all(outs.map(([o]) => allClasses(o))); // only the debug page looks at these
    for (const [o] of outs) o.delete();
    return { rects, read: async () => {
      const bytes = await read(both);
      return rects.map((r, i) => ({ ...r, bytes, canvas: crops[i].ctx.canvas, classes: all?.[i],
        live: new Uint8Array(bytes, i * 3 * half, half), body: new Uint8Array(bytes, (i * 3 + 1) * half, half), cloth: new Uint8Array(bytes, (i * 3 + 2) * half, half) }));
    } };
  }
  async function allClasses(o) {
    const t = await o.moveTo('wasm'), v = t.toTypedArray(), out = Array.from({ length: 6 }, () => new Float32Array(N * N));
    for (let i = 0; i < N * N; i++) {
      let sum = 0;
      for (let c = 0; c < 6; c++) sum += out[c][i] = Math.exp(v[6 * i + c]);
      for (let c = 0; c < 6; c++) out[c][i] /= sum;
    }
    t.delete();
    return out;
  }

  const turns = Array.from({ length: people }, () => Promise.resolve()); // the photo is measured with the same model as the live frames: one at a time
  // the first runs compile the shaders
  const blank = document.createElement('canvas'), square = { x: 0, y: 0, s: N };
  for (let i = 0; i < 2; i++) { await look(blank, { cx: 0, cy: 0, k: 1, roll: 0 }); if (labels) await (await masks(blank, [square, square])).read(); if (closer) await lids(blank, [new DOMMatrix(), new DOMMatrix()]); }
  return {
    face: (frame, last, person = 0, cover = null) => guard(turns[person] = turns[person].catch(() => {}).then(() => face(frame, last, person, cover))),
    shapes: (lm, W, H) => guard(shapes(lm, W, H)),
    find: finder && find, // all the faces in the picture: { x, y, d } like place() in people.js, in px
    lids: closer && ((frame, mats) => guard(lids(frame, mats))),
    masks: labels && ((frame, rects, classes, person) => guard(masks(frame, rects, classes, person)).then((m) => ({ rects, read: () => guard(m.read()) }))),
  };
}

// MediaPipe's .task file is a zip of uncompressed models.
function unzip(task, name) {
  const v = new DataView(task.buffer, task.byteOffset, task.length), text = new TextDecoder();
  let end = task.length - 22;
  while (v.getUint32(end, true) !== 0x06054b50) end--;
  for (let i = 0, at = v.getUint32(end + 16, true); i < v.getUint16(end + 10, true); i++) {
    const size = v.getUint32(at + 24, true), length = v.getUint16(at + 28, true), local = v.getUint32(at + 42, true);
    if (text.decode(task.subarray(at + 46, at + 46 + length)) === name) {
      const from = local + 30 + v.getUint16(local + 26, true) + v.getUint16(local + 28, true);
      return task.slice(from, from + size);
    }
    at += 46 + length + v.getUint16(at + 30, true) + v.getUint16(at + 32, true);
  }
  throw new Error(`${name} is not in the bundle`);
}

// The landmark model leaves its batch size open, which LiteRT.js doesn't take: turn every [-1, ...] shape into [1, ...].
function fixBatch(model) {
  const v = new Int32Array(model.buffer, 0, model.length >> 2);
  for (let i = 0; i < v.length - 5; i++) {
    if (v[i] >= 2 && v[i] <= 4 && v[i + 1] === -1 && v.subarray(i + 2, i + 1 + v[i]).every((d) => d > 0 && d < 4096)) v[i + 1] = 1;
  }
  return model;
}
