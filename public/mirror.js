// Eyes Closed Mirror
// 1. Track the live face with MediaPipe FaceLandmarker.
// 2. When a new face is steady with eyes open, crop it and send it to an image-edit model ("close the eyes").
// 3. Find landmarks in the returned image, triangulate the *stable* eye-region landmarks (not the lids).
// 4. Every frame: warp the closed-eye image onto the live face with that mesh, then blend it with the
//    FaceSubstitution clone trick: out = src + blur(live) - blur(src), with both blurs masked to the mesh.
// 5. Occlusion: a segmenter labels the face skin; the eyes are drawn only there, so anything in front stays on top.
// Startup: the first thing after BEGIN is the camera, then a photo, sent off for editing. The edit takes 5-9 s, and
// everything else (tracker, segmenter) starts while it is being made.
import { createLandmarker, createSegmenter, prefetchLandmarker, SEG_BODY_SKIN, SEG_FACE_SKIN, SEG_CLOTHES, STABLE, HEAD, WEIGHTS, eyesClosedScore, stableDrift, faceTriangles } from './face.js';
import Delaunator from 'https://cdn.jsdelivr.net/npm/delaunator@5.0.1/+esm';
import { EyeTemplate, FusedTracker, setWindow, setKeyEps } from './flow.js';
// phones: smaller optical-flow windows to keep per-frame tracking cheap
const phone = matchMedia('(pointer: coarse)').matches;
if (phone) setWindow(6);

const $ = (s) => document.querySelector(s);
const params = new URLSearchParams(location.search);
const debugOn = params.has('debug') && !['false', '0'].includes(params.get('debug')); // ?debug=true: see debug.js
let dbg = null;
const demo = params.get('demo'); // e.g. ?demo=synthetic-1 uses a test face instead of the camera
const settings = {
  model: params.get('model') || localStorage.getItem('ecm.model') || 'gpt-image-2.6-flare@low-816',
  view: params.get('view') || 'final', blur: 20, auto: !params.has('bench'), mirror: true,
  hud: params.get('ui') === '1', // settings + HUD hidden by default; double-tap or press H to show
  // Tracking. 'image' = MediaPipe IMAGE mode every frame (no internal smoothing, so no lag; noisy on its own).
  // 'video' = VIDEO mode (MediaPipe smooths landmarks internally, which lags fast motion).
  // flow = lock points to the image with Lucas-Kanade optical flow, detector only corrects drift.
  detector: params.get('detector') || 'image',
  flow: params.get('flow') !== '0',
  smooth: +(params.get('smooth') ?? 0),
  occlusion: params.get('occlusion') !== '0',
};
// The tracker's files download right away, but starting it blocks the page for a few hundred ms, and nothing may delay
// the photo. So it starts while the about card is up, or while the camera is still opening, and otherwise only once the
// photo has been sent.
let imageLM = null, videoLM = null, firstFrame = false, markSent;
const photoSent = new Promise((r) => { markSent = r; });
const trackerReady = (async () => {
  await prefetchLandmarker().catch(() => {}); // a real problem shows up again, with its message, just below
  if (firstFrame) await photoSent;
  const l = await createLandmarker('IMAGE');
  l.detect(Object.assign(document.createElement('canvas'), { width: 64, height: 64 })); // the first call compiles shaders
  return (imageLM = l);
})();
trackerReady.catch(() => {});

// ---------------------------------------------------------------- input source
// Every new camera frame is copied ONCE into `frameSource` (a canvas). Tracking, the face crop and the
// displayed texture all read that same snapshot, so the overlay is always drawn on the exact frame its
// landmarks came from. (Reading the <video> element separately for tracking and for display lets it advance
// to a newer frame in between, which makes the eyes trail the face.) The cost is that the displayed video
// is delayed by the tracking time, which the HUD reports.
let frameSource, frameCtx, video, W, H, demoImg;

// Webcams deliver dark frames for a moment after connecting while auto-exposure ramps up. No still is taken
// (early or normal capture) until the camera has delivered at least MIN_FRAMES frames AND its brightness has
// stopped ramping: mean luma within 3% of the value 5 frames earlier, 5 frames in a row. Capped at 2.5 s so a
// flickering room can't block capture forever.
const exposure = {
  MIN_FRAMES: 12, frames: 0, since: 0, luma: [], run: 0, settled: false, probe: null,
  reset() { Object.assign(this, { frames: 0, since: performance.now(), luma: [], run: 0, settled: false }); },
  observe() {
    if (this.settled) return;
    this.probe ??= Object.assign(document.createElement('canvas'), { width: 16, height: 9 }).getContext('2d', { willReadFrequently: true });
    this.probe.drawImage(frameSource, 0, 0, 16, 9);
    const d = this.probe.getImageData(0, 0, 16, 9).data; let m = 0;
    for (let i = 0; i < d.length; i += 4) m += d[i] + d[i + 1] + d[i + 2];
    m /= 16 * 9 * 3;
    this.frames++; this.luma.push(m);
    const ago = this.luma.at(-6);
    this.run = ago != null && m > 20 && Math.abs(m - ago) < 0.03 * ago ? this.run + 1 : 0;
    this.settled = (this.frames >= this.MIN_FRAMES && this.run >= 5) || performance.now() - this.since > 2500;
    if (this.settled) console.info(`camera exposure settled after ${this.frames} frames, ${Math.round(performance.now() - this.since)} ms`);
  },
};
let newVideoFrame = false, rvfcHandle = null;
async function setupSource() {
  frameSource = document.createElement('canvas');
  if (demo) {
    firstFrame = true;
    demoImg = new Image();
    demoImg.src = `/bench/faces/${demo}.jpg`;
    await demoImg.decode();
    W = 1280; H = 720;
    exposure.reset();
  } else {
    video = $('#video');
    await openCamera(localStorage.getItem('ecm.camera') || null);
  }
  frameSource.width = W; frameSource.height = H;
  frameCtx = frameSource.getContext('2d', { alpha: false, willReadFrequently: true }); // CPU-side, for optical flow
}

// Open a camera by deviceId (null = browser default). 1280x720 is plenty for tracking and keeps a Brio
// from delivering 4K frames we'd only downsample.
async function openCamera(deviceId) {
  video.srcObject?.getTracks().forEach((t) => t.stop());
  const size = { width: { ideal: 1280 }, height: { ideal: 720 } };
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: deviceId ? { ...size, deviceId: { exact: deviceId } } : { ...size, facingMode: 'user' }, audio: false,
    });
  } catch (e) {
    if (!deviceId) throw e;
    console.warn('saved camera unavailable, falling back to default', e);
    localStorage.removeItem('ecm.camera');
    stream = await navigator.mediaDevices.getUserMedia({ video: { ...size, facingMode: 'user' }, audio: false });
  }
  video.srcObject = stream;
  await video.play();
  exposure.reset(); firstFrame = true;
  W = video.videoWidth; H = video.videoHeight;
  if ('requestVideoFrameCallback' in video) {
    if (rvfcHandle != null) video.cancelVideoFrameCallback(rvfcHandle);
    const onFrame = () => { newVideoFrame = true; rvfcHandle = video.requestVideoFrameCallback(onFrame); };
    rvfcHandle = video.requestVideoFrameCallback(onFrame);
  }
  return stream.getVideoTracks()[0];
}

async function switchCamera(deviceId) {
  const oldW = W, oldH = H;
  const track = await openCamera(deviceId);
  localStorage.setItem('ecm.camera', track.getSettings().deviceId || deviceId);
  if (W !== oldW || H !== oldH) resizeTargets();
  resetFilters(); newVideoFrame = false; lastResult = null;
  await refreshCameraList();
}

// Device labels are only exposed after camera permission, so this runs after the first getUserMedia.
async function refreshCameraList() {
  const sel = $('#camera');
  if (demo) { sel.innerHTML = '<option>demo image</option>'; sel.disabled = true; return; }
  const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
  const current = video.srcObject?.getVideoTracks()[0]?.getSettings().deviceId;
  sel.innerHTML = cams.map((c, i) => `<option value="${c.deviceId}">${c.label || `Camera ${i + 1}`}</option>`).join('');
  if (current) sel.value = current;
}
// Returns true when a new frame was snapshotted into frameSource.
let lastVideoTime = -1;
function grabFrame(t) {
  if (demo) { drawDemo(t); exposure.observe(); return true; }
  // phones rotate: the stream switches between landscape and portrait sizes
  if (video.videoWidth && (video.videoWidth !== W || video.videoHeight !== H)) {
    W = video.videoWidth; H = video.videoHeight;
    resizeTargets(); resetFilters();
  }
  const fresh = 'requestVideoFrameCallback' in video ? newVideoFrame : video.currentTime !== lastVideoTime;
  if (!fresh) return false;
  newVideoFrame = false; lastVideoTime = video.currentTime;
  frameCtx.drawImage(video, 0, 0, W, H);
  exposure.observe();
  return true;
}
// Demo: the still test face drifts and turns slightly so the tracking + warp are actually exercised.
// motion=fast is a quick head shake: up to ~35 px/frame at 30 fps, +-7 deg roll, +-8% scale.
const fastMotion = params.get('motion') === 'fast';
function demoTransform(t) {
  const τ = t / 1000, TAU = 2 * Math.PI;
  if (fastMotion) return {
    cx: W / 2 + 140 * Math.sin(TAU * 0.7 * τ) + 40 * Math.sin(TAU * 1.9 * τ),
    cy: H / 2 + 50 * Math.sin(TAU * 0.9 * τ + 1),
    rot: 0.12 * Math.sin(TAU * 0.5 * τ),
    s: (H / demoImg.height) * (1 + 0.08 * Math.sin(TAU * 0.4 * τ)),
  };
  // motion=turn: the face is rendered as a 3D mesh (see demoMesh) that turns left/right and nods, while drifting
  if (params.get('motion') === 'turn') return {
    cx: W / 2 + 40 * Math.sin(TAU * 0.09 * τ), cy: H / 2 + 15 * Math.sin(TAU * 0.07 * τ),
    rot: 0.04 * Math.sin(TAU * 0.11 * τ), s: (H / demoImg.height) * (1 + 0.04 * Math.sin(TAU * 0.06 * τ)),
    yaw: +(params.get('turnyaw') ?? 0.35) * Math.sin(TAU * 0.13 * τ), pitch: 0.18 * Math.sin(TAU * 0.21 * τ + 1),
  };
  if (params.get('motion') === 'still') return { cx: W / 2, cy: H / 2, rot: 0.03, s: H / demoImg.height };
  return {
    cx: W / 2 + Math.sin(t * 0.0007) * 60, cy: H / 2 + Math.sin(t * 0.0011) * 20,
    rot: Math.sin(t * 0.0009) * 0.07, s: (H / demoImg.height) * (1 + Math.sin(t * 0.0005) * 0.06),
  };
}
// image px (+ depth) -> frame px under the demo transform (ground truth for the tracking benchmark).
// Rotation R = roll * yaw * pitch about a pivot behind the face; weak perspective. Without yaw/pitch this is the
// plain 2D similarity the flat demo uses.
function demoRot(T) {
  const cr = Math.cos(T.rot), sr = Math.sin(T.rot), cy = Math.cos(T.yaw || 0), sy = Math.sin(T.yaw || 0);
  const cp = Math.cos(T.pitch || 0), sp = Math.sin(T.pitch || 0);
  const Ry = [cy, 0, sy, 0, 1, 0, -sy, 0, cy], Rx = [1, 0, 0, 0, cp, -sp, 0, sp, cp], Rz = [cr, -sr, 0, sr, cr, 0, 0, 0, 1];
  const mul = (A, B) => Array.from({ length: 9 }, (_, k) => A[3 * (k / 3 | 0)] * B[k % 3] + A[3 * (k / 3 | 0) + 1] * B[3 + k % 3] + A[3 * (k / 3 | 0) + 2] * B[6 + k % 3]);
  return mul(Rz, mul(Ry, Rx));
}
function demoMap(T, x, y, z = 0, R = demoRot(T)) {
  const px = x - demoImg.width / 2, py = y - demoImg.height / 2, pz = z - (demoMesh?.pivotZ ?? 0);
  return [T.cx + T.s * (R[0] * px + R[1] * py + R[2] * pz), T.cy + T.s * (R[3] * px + R[4] * py + R[5] * pz), R[6] * px + R[7] * py + R[8] * pz];
}

// 3D demo face (&motion=turn): the test portrait's own landmarks (with the detector's depth) plus a background
// grid at the depth of the face outline, triangulated and texture-mapped, drawn with a small WebGL2 renderer.
let demoMesh = null;
function buildDemoMesh(lm) {
  const iw = demoImg.width, ih = demoImg.height;
  // &demoz=2: a face twice as deep as the detector thinks (its depth estimate is flatter than real faces)
  const zk = +(params.get('demoz') ?? 1), z0 = lm.reduce((a, p) => a + p.z, 0) / lm.length;
  const P = lm.map((p) => [p.x * iw, p.y * ih, (z0 + (p.z - z0) * zk) * iw]);
  const zBg = Math.max(...P.map((p) => p[2]));
  const iod = Math.hypot(P[33][0] - P[263][0], P[33][1] - P[263][1]);
  const grid = [], G = 18;
  for (let gy = 0; gy <= G; gy++) for (let gx = 0; gx <= G; gx++) {
    const x = gx / G * iw, y = gy / G * ih;
    if (Math.min(...P.map((p) => Math.hypot(p[0] - x, p[1] - y))) > 0.7 * iw / G) grid.push([x, y, zBg]);
  }
  const V = [...P, ...grid];
  const tri = new Delaunator(V.flatMap((v) => [v[0], v[1]])).triangles;
  const c = Object.assign(document.createElement('canvas'), { width: W, height: H });
  const g = c.getContext('webgl2', { preserveDrawingBuffer: true, premultipliedAlpha: false });
  const sh = (type, src) => { const o = g.createShader(type); g.shaderSource(o, src); g.compileShader(o); return o; };
  const prog = g.createProgram();
  g.attachShader(prog, sh(g.VERTEX_SHADER, `#version 300 es
in vec3 aP; in vec2 aUV; uniform vec2 uSize; out vec2 vUV;
void main() { vUV = aUV; gl_Position = vec4(aP.x / uSize.x * 2.0 - 1.0, 1.0 - aP.y / uSize.y * 2.0, clamp(aP.z / 8000.0, -1.0, 1.0), 1.0); }`));
  g.attachShader(prog, sh(g.FRAGMENT_SHADER, `#version 300 es
precision mediump float; in vec2 vUV; uniform sampler2D uTex; out vec4 o;
void main() { o = texture(uTex, vUV); }`));
  g.linkProgram(prog); g.useProgram(prog);
  const vao = g.createVertexArray(); g.bindVertexArray(vao);
  const pos = g.createBuffer(), uv = g.createBuffer(), idx = g.createBuffer();
  g.bindBuffer(g.ARRAY_BUFFER, uv); g.bufferData(g.ARRAY_BUFFER, new Float32Array(V.flatMap((v) => [v[0] / iw, v[1] / ih])), g.STATIC_DRAW);
  g.enableVertexAttribArray(g.getAttribLocation(prog, 'aUV')); g.vertexAttribPointer(g.getAttribLocation(prog, 'aUV'), 2, g.FLOAT, false, 0, 0);
  g.bindBuffer(g.ARRAY_BUFFER, pos); g.bufferData(g.ARRAY_BUFFER, V.length * 12, g.DYNAMIC_DRAW);
  g.enableVertexAttribArray(g.getAttribLocation(prog, 'aP')); g.vertexAttribPointer(g.getAttribLocation(prog, 'aP'), 3, g.FLOAT, false, 0, 0);
  g.bindBuffer(g.ELEMENT_ARRAY_BUFFER, idx); g.bufferData(g.ELEMENT_ARRAY_BUFFER, new Uint16Array(tri), g.STATIC_DRAW);
  const tex = g.createTexture(); g.bindTexture(g.TEXTURE_2D, tex);
  g.texImage2D(g.TEXTURE_2D, 0, g.RGBA, g.RGBA, g.UNSIGNED_BYTE, demoImg);
  g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MIN_FILTER, g.LINEAR); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_S, g.CLAMP_TO_EDGE); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_T, g.CLAMP_TO_EDGE);
  g.uniform2f(g.getUniformLocation(prog, 'uSize'), W, H);
  g.enable(g.DEPTH_TEST);
  // pivot well behind the face, roughly where the neck turns the head
  const zFace = P.reduce((a, p) => a + p[2], 0) / P.length;
  demoMesh = { V, n: tri.length, g, pos, buf: new Float32Array(V.length * 3), canvas: c, pivotZ: zFace + 1.6 * iod, zHand: Math.min(...P.map((p) => p[2])) - 0.15 * iod };
}
function drawDemoMesh(T) {
  const m = demoMesh, g = m.g, R = demoRot(T);
  m.V.forEach((v, i) => { const [x, y, z] = demoMap(T, v[0], v[1], v[2], R); m.buf[3 * i] = x; m.buf[3 * i + 1] = y; m.buf[3 * i + 2] = z * T.s; });
  g.viewport(0, 0, W, H); g.clearColor(0xdd / 255, 0xdd / 255, 0xdd / 255, 1); g.clear(g.COLOR_BUFFER_BIT | g.DEPTH_BUFFER_BIT);
  g.bindBuffer(g.ARRAY_BUFFER, m.pos); g.bufferSubData(g.ARRAY_BUFFER, 0, m.buf);
  g.drawElements(g.TRIANGLES, m.n, g.UNSIGNED_SHORT, 0);
  frameCtx.drawImage(m.canvas, 0, 0);
}
// Demo occluder (&hand=open|down|point): a real hand photo (bench/hands, cut out by bench/make-hands.py) that
// periodically rises over one eye, slides across to the other and drops away. It is drawn in face-image
// coordinates, so it moves with the head, and into handGT too: the ground truth for the occlusion benchmark.
let noiseSeed = 849;
const benchRandom = () => ((noiseSeed = Math.imul(noiseSeed, 1664525) + 1013904223) >>> 0) / 2 ** 32;
const demoHand = params.get('hand');
// &hand=half|most: the test person's own hand held flat over half their face (or more), one eye still visible. The
// cutouts are aligned with the test photos. It slides in, stays there trembling slightly, and leaves.
const demoCover = ['half', 'most'].includes(demoHand);
let handImg = null, handGT = null, demoEyes = null;
if (demoHand) { handImg = new Image(); handImg.src = `/bench/hands/${demoCover ? `cover-${demoHand}-${demo.at(-1)}` : ['down', 'point'].includes(demoHand) ? demoHand : 'open'}.png`; }
const HAND_KEYS = [ // [phase, x, y, rot]: offsets from the right eye in inter-ocular distances
  [0.00, 0.1, 2.6, 0.2], [0.14, 0.0, 0.55, 0.15], [0.32, 0.1, 0.6, 0.1], [0.50, 1.0, 0.7, -0.15],
  [0.66, 1.05, 0.65, -0.1], [0.80, 0.9, 2.6, -0.2], [1.00, 0.1, 2.6, 0.2],
];
function handPose(t) {
  const p = ((t / 1000) % 9) / 9; // 9 s cycle, the last stretch is hand-free
  let k = 0; while (HAND_KEYS[k + 1][0] < p) k++;
  const [p0, ...a] = HAND_KEYS[k], [p1, ...b] = HAND_KEYS[k + 1];
  const u = (p - p0) / (p1 - p0), e = u * u * (3 - 2 * u);
  return a.map((v, i) => v + (b[i] - v) * e);
}
function drawDemoHand(c, t) {
  if (!handImg?.complete || !demoEyes) return;
  if (demoCover) {
    const s = (t / 1000) % 12, ease = (u) => { u = Math.max(0, Math.min(1, u)); return u * u * (3 - 2 * u); };
    const away = 1 - ease((s - 1) / 0.7) + ease((s - 9.5) / 0.7), w = demoImg.width;
    if (away >= 1) return;
    c.translate(w * (-0.5 * away + 0.012 * Math.sin(s * 2.1) + 0.004 * Math.sin(s * 9)), w * (0.6 * away + 0.008 * Math.sin(s * 1.7)));
    c.drawImage(handImg, 0, 0, w, demoImg.height); return;
  }
  const [hx, hy, rot] = handPose(t), { r, iod } = demoEyes;
  const hh = 2.4 * iod, hw = hh * handImg.width / handImg.height;
  c.translate(r[0] + hx * iod, r[1] + hy * iod); c.rotate(rot);
  // point: one raised finger, which is off-centre in the cutout; bring the fingertip onto the eye
  if (demoHand === 'point') { c.drawImage(handTone ??= toneHand(), -hw * 0.72, -hh * 0.36, hw, hh); return; }
  c.drawImage(handImg, -hw / 2, -hh / 2, hw, hh);
}
// The pointing hand in the test face's own skin colour (from its cheek), the hard case: your own finger on your face.
let handTone = null;
function toneHand() {
  const c = Object.assign(document.createElement('canvas'), { width: handImg.width, height: handImg.height }), x = c.getContext('2d');
  const mean = (d) => { const m = [0, 0, 0]; let n = 0; for (let i = 0; i < d.length; i += 4) if (d[i + 3] > 200) { n++; for (let j = 0; j < 3; j++) m[j] += d[i + j]; } return m.map((v) => v / n); };
  const [px, py] = demoEyes.cheek; x.drawImage(demoImg, px - 8, py - 8, 16, 16, 0, 0, 16, 16);
  const skin = mean(x.getImageData(0, 0, 16, 16).data);
  x.clearRect(0, 0, c.width, c.height); x.drawImage(handImg, 0, 0);
  const img = x.getImageData(0, 0, c.width, c.height), hand = mean(img.data);
  for (let i = 0; i < img.data.length; i += 4) for (let j = 0; j < 3; j++) img.data[i + j] *= skin[j] / hand[j];
  x.putImageData(img, 0, 0); return c;
}
let noiseTiles = null;
function drawDemo(t) {
  const c = frameCtx, T = demoTransform(t);
  c.fillStyle = '#ddd'; c.fillRect(0, 0, W, H);
  const turn = demoMesh && T.yaw != null;
  const toFace = (ctx) => {
    if (turn) { // image plane at the hand's depth (in front of the nose), under the 3D rotation: exactly affine
      const R = demoRot(T), [e, f] = demoMap(T, 0, 0, demoMesh.zHand, R);
      ctx.transform(T.s * R[0], T.s * R[3], T.s * R[1], T.s * R[4], e, f);
      return;
    }
    ctx.translate(T.cx, T.cy); ctx.rotate(T.rot); ctx.scale(T.s, T.s);
    ctx.translate(-demoImg.width / 2, -demoImg.height / 2);
  };
  if (turn) { drawDemoMesh(T); c.save(); toFace(c); drawDemoHand(c, t); c.restore(); }
  else { c.save(); toFace(c); c.drawImage(demoImg, 0, 0); drawDemoHand(c, t); c.restore(); }
  if (demoHand && bench) {
    handGT ??= Object.assign(document.createElement('canvas'), { width: W, height: H });
    const g = handGT.getContext('2d', { willReadFrequently: true });
    g.clearRect(0, 0, W, H); g.save(); toFace(g); drawDemoHand(g, t); g.restore();
  }
  // Repeat the same noise sequence in different benchmark runs.
  const random = bench ? benchRandom : Math.random;
  if (!noiseTiles) noiseTiles = [0, 1, 2, 3].map(() => {
    const n = document.createElement('canvas'); n.width = 256; n.height = 256;
    const nc = n.getContext('2d'), d = nc.createImageData(256, 256);
    for (let i = 0; i < d.data.length; i += 4) { const v = random() * 255; d.data[i] = d.data[i + 1] = d.data[i + 2] = v; d.data[i + 3] = 255; }
    nc.putImageData(d, 0, 0); return n;
  });
  c.globalAlpha = 0.07;
  const tile = noiseTiles[Math.floor(random() * 4)], ox = random() * 256, oy = random() * 256;
  c.fillStyle = c.createPattern(tile, 'repeat');
  c.translate(-ox, -oy); c.fillRect(ox, oy, W, H); c.setTransform(1, 0, 0, 1, 0, 0);
  c.globalAlpha = 1;
  if (params.has('flicker')) { // auto-exposure-like global brightness wander
    const f = 0.1 * Math.sin(t / 1000 * 2 * Math.PI * 1.3) + 0.05 * Math.sin(t / 1000 * 2 * Math.PI * 4.1);
    c.fillStyle = f > 0 ? `rgba(255,255,255,${f})` : `rgba(0,0,0,${-f})`; c.fillRect(0, 0, W, H);
  }
}

// ---------------------------------------------------------------- WebGL2
const canvas = $('#out');
const gl = canvas.getContext('webgl2', { premultipliedAlpha: false, preserveDrawingBuffer: !!demo });
// phones drop WebGL contexts under memory pressure; everything here is cheap to rebuild, so just start over
canvas.addEventListener('webglcontextlost', (e) => e.preventDefault());
canvas.addEventListener('webglcontextrestored', () => location.reload());

// Occluder mask: 1 - face skin, from the segmenter's output for a square crop around the eye region, sampled through
// uOccRect (crop origin + size in normalized frame coords). Where it is 1 the live frame is kept, and neither image
// is sampled for the clone blur. The edge sits below 0.5 because a finger over the face is often labelled only
// halfheartedly, and an eye showing through a finger looks far worse than a slightly wide edge.
const OCC_GLSL = `
uniform sampler2D uOcc; uniform vec4 uOccRect; uniform float uOccOn; uniform vec2 uOccEdge;
float occAt(vec2 uv) {
  vec2 q = (uv - uOccRect.xy) / uOccRect.zw;
  if (uOccOn < 0.5 || q.x < 0.0 || q.y < 0.0 || q.x > 1.0 || q.y > 1.0) return 0.0;
  return smoothstep(uOccEdge.x, uOccEdge.y, texture(uOcc, q).r);
}`;

const VS_QUAD = `#version 300 es
in vec2 aPos; out vec2 vUv; uniform int uScreen; uniform bool uMirror;
void main() {
  vUv = aPos * 0.5 + 0.5;
  if (uScreen == 1) { vUv.y = 1.0 - vUv.y; if (uMirror) vUv.x = 1.0 - vUv.x; }
  gl_Position = vec4(aPos, 0.0, 1.0);
}`;
// Mesh: positions are live landmarks, texcoords are landmarks in the generated image.
const VS_WARP = `#version 300 es
in vec2 aPos; in vec2 aTex; in float aW; out vec2 vTex; out float vW; out vec2 vPos;
void main() { vTex = aTex; vW = aW; vPos = aPos; gl_Position = vec4(aPos * 2.0 - 1.0, 0.0, 1.0); }`;
// Self-occlusion: the whole live face mesh, depth-tested, writes which part of the face is frontmost at each pixel (its
// position in the generated image, and in blue whether it is the nose). Where that is the nose and a clearly different part from the band's own (the nose, in front of the
// far eye when the head turns), the band is hidden there. (Comparing depths instead leaves holes: the band's flat
// triangles dip in and out of the curved face, near the eye corners and the nose.)
const VS_OCC = `#version 300 es
in vec3 aPos; in vec3 aTex; out vec3 vTex; void main() { vTex = aTex; gl_Position = vec4(aPos.xy * 2.0 - 1.0, clamp(aPos.z * 0.5, -1.0, 1.0), 1.0); }`;
const FS_OCC = `#version 300 es
precision highp float; in vec3 vTex; out vec4 o; void main() { o = vec4(vTex, 1.0); }`;
// Keep the mesh feather and clone sampling mask independent. Never sample
// the live iris for the colour correction, even when the detector blinks.
// Each eye is an ellipse in pixel space oriented along its tracked corners.
const FS_WARP = `#version 300 es
precision highp float; in vec2 vTex; in vec2 vPos; in float vW;
uniform sampler2D uSrc, uFront; uniform float uIod; uniform vec4 uLeft, uRight;
layout(location = 0) out vec4 o;
layout(location = 1) out float skin;
float eyeRadiusSquared(vec4 eye) {
  vec2 p = gl_FragCoord.xy - eye.xy;
  vec2 q = vec2(dot(p, eye.zw), dot(p, vec2(-eye.w, eye.z))) / vec2(0.61, 0.28);
  return dot(q, q);
}
void main() {
  vec4 f = texture(uFront, vPos);
  float nose = uIod > 0.0 ? smoothstep(0.35, 0.65, f.b) * smoothstep(0.16, 0.24, distance(f.xy, vTex) / uIod) * f.a : 0.0;
  // Fade the edit into the live brow and cheek even where the mesh
  // compresses the outer strip to a few pixels.
  float radius2 = min(eyeRadiusSquared(uLeft), eyeRadiusSquared(uRight));
  float feather = min(vW, 1.0 - smoothstep(0.85, 2.7, radius2));
  o = vec4(texture(uSrc, vTex).rgb, (0.5 + 0.5 * feather) * (1.0 - nose));
  skin = (1.0 - nose) * smoothstep(0.8, 1.2, radius2);
}`;
// Separable normalized convolution. Both images use exactly the same
// weights and hand mask. Write them together to share those texture reads.
const FS_BLUR = `#version 300 es
precision highp float; in vec2 vUv;
layout(location = 0) out vec4 src;
layout(location = 1) out vec4 dst;
uniform sampler2D uSrc, uDst, uSkin; uniform vec2 uStep; uniform int uPass;
${OCC_GLSL}
void main() {
  vec3 sumSrc = vec3(0.0), sumDst = vec3(0.0);
  float wsum = 0.0, norm = 0.0;
  for (int i = -12; i <= 12; i++) {
    float g = exp(-float(i * i) / (2.0 * 6.0 * 6.0));
    vec2 uv = vUv + float(i) * uStep;
    vec4 s = texture(uSrc, uv);
    // Pass 0 excludes the iris, hair and hand. Pass 1 reuses its weights.
    float m = uPass == 0 ? texture(uSkin, uv).r * (1.0 - occAt(uv)) : s.a;
    sumSrc += s.rgb * m * g;
    sumDst += texture(uDst, uv).rgb * m * g;
    wsum += m * g; norm += g;
  }
  src = wsum > 1e-4 ? vec4(sumSrc / wsum, wsum / norm) : vec4(0.0);
  dst = wsum > 1e-4 ? vec4(sumDst / wsum, wsum / norm) : vec4(0.0);
}`;
const FS_COMP = `#version 300 es
precision highp float; in vec2 vUv; out vec4 o;
uniform sampler2D uCam, uWarp, uSkin, uSrcBlur, uDstBlur; uniform float uAmount; uniform int uView;
${OCC_GLSL}
void main() {
  vec3 cam = texture(uCam, vUv).rgb;
  vec4 w = texture(uWarp, vUv);
  if (uView == 0 && (w.a <= 0.5 || uAmount == 0.0)) { o = vec4(cam, 1.0); return; }
  float covered = step(0.5, w.a);
  float weight = clamp(2.0 * w.a - 1.0, 0.0, 1.0);
  float occ = occAt(vUv);
  weight = smoothstep(0.0, 1.0, weight) * (1.0 - occ);
  vec4 sb = texture(uSrcBlur, vUv), db = texture(uDstBlur, vUv);
  // Ease out the correction when there is almost no skin left to sample.
  // An additive offset alone leaves blown highlights from the reference
  // and crushes dark lashes when a hand casts a shadow. Scale detail
  // with local illumination when darkening, without amplifying noise.
  vec3 gain = min(vec3(1.0), (db.rgb + 0.04) / (sb.rgb + 0.04));
  vec3 relit = db.rgb + (w.rgb - sb.rgb) * gain;
  vec3 offset = (relit - w.rgb) * smoothstep(0.0, 0.035, min(sb.a, db.a));
  vec3 cloned = clamp(w.rgb + offset, 0.0, 1.0);
  if (uView == 1) { o = vec4(mix(cam, w.rgb, covered), 1.0); return; }           // raw warp, no blending
  if (uView == 2) {                                                               // mask: pink = blend weight, cyan = eye hole
    vec3 c = mix(cam * 0.3, vec3(1.0, 0.2, 0.4), weight * 0.8 + covered * 0.2);
    o = vec4(covered > 0.0 && texture(uSkin, vUv).r < 0.5 ? vec3(0.2, 0.9, 1.0) : c, 1.0); return; }
  if (uView == 3) { o = vec4(mix(cam, w.rgb, weight * uAmount), 1.0); return; } // feather only, no clone
  if (uView == 4) {                                                               // occluder: green = kept live
    vec3 c = mix(cam * 0.45, vec3(1.0, 0.2, 0.4), covered * 0.35);
    o = vec4(mix(c, vec3(0.2, 1.0, 0.4), occ * 0.75), 1.0); return; }
  // single layers, for the debug page
  if (uView == 5) { o = vec4(sb.a > 0.01 ? sb.rgb : vec3(0.0), 1.0); return; }  // blur(closed eyes)
  if (uView == 6) { o = vec4(db.a > 0.01 ? db.rgb : vec3(0.0), 1.0); return; }  // blur(live)
  if (uView == 7) { o = vec4(vec3(0.5) + offset * 2.0, 1.0); return; }          // colour correction, x2 around grey
  if (uView == 8) { o = vec4(covered > 0.0 ? cloned : vec3(0.0), 1.0); return; } // corrected eyes, before masking
  if (uView == 9) { o = vec4(vec3(weight * uAmount), 1.0); return; }            // final opacity
  if (uView == 10) { o = vec4(cam, 1.0); return; }
  if (uView == 11) { o = vec4(w.rgb * covered, 1.0); return; }                  // warped closed eyes alone
  o = vec4(mix(cam, cloned, weight * uAmount), 1.0);
}`;

function compile(vs, fs) {
  const p = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(p, s);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  const u = {};
  const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < n; i++) { const name = gl.getActiveUniform(p, i).name; u[name] = gl.getUniformLocation(p, name); }
  return { p, u, a: (name) => gl.getAttribLocation(p, name) };
}
function texture(w, h) {
  const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  if (w) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  return t;
}
function fbo(w, h, withDepth = false) {
  const tex = texture(w, h), fb = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  let rb = null;
  if (withDepth) {
    rb = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, rb);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, w, h);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, rb);
  }
  return { tex, fb, w, h, rb };
}

function pairedTarget(w, h, mask = false) {
  const target = fbo(w, h);
  target.second = texture();
  gl.texImage2D(gl.TEXTURE_2D, 0, mask ? gl.R8 : gl.RGBA, w, h, 0, mask ? gl.RED : gl.RGBA, gl.UNSIGNED_BYTE, null);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, target.second, 0);
  gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
  return target;
}

const holeData = [new Float32Array(4), new Float32Array(4)];
let occVao, occPosBuf, occTexBuf, occIdxBuf, occCount = 0, frontFbo;
let P, quadVao, warpVao, warpPosBuf, warpTexBuf, warpIdxBuf, warpCount = 0;
let camTex, srcTex, warpFbo, blurA, blurB, occTex;
function setupGL() {
  P = { warp: compile(VS_WARP, FS_WARP), blur: compile(VS_QUAD, FS_BLUR), comp: compile(VS_QUAD, FS_COMP), occ: compile(VS_OCC, FS_OCC) };
  quadVao = gl.createVertexArray(); gl.bindVertexArray(quadVao);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  for (const prog of [P.blur, P.comp]) { const l = prog.a('aPos'); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, 2, gl.FLOAT, false, 0, 0); }

  warpVao = gl.createVertexArray(); gl.bindVertexArray(warpVao);
  const attr = (name, size, data) => {
    const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
    const l = P.warp.a(name); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, size, gl.FLOAT, false, 0, 0); return b;
  };
  warpPosBuf = attr('aPos', 2, new Float32Array(STABLE.length * 2));
  warpTexBuf = attr('aTex', 2, new Float32Array(STABLE.length * 2));
  attr('aW', 1, new Float32Array(WEIGHTS));
  warpIdxBuf = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, warpIdxBuf);
  occVao = gl.createVertexArray(); gl.bindVertexArray(occVao);
  occPosBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, occPosBuf); gl.bufferData(gl.ARRAY_BUFFER, depth.xyz, gl.DYNAMIC_DRAW);
  { const l = P.occ.a('aPos'); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, 3, gl.FLOAT, false, 0, 0); }
  occTexBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, occTexBuf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(468 * 3), gl.DYNAMIC_DRAW);
  { const l = P.occ.a('aTex'); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, 3, gl.FLOAT, false, 0, 0); }
  occIdxBuf = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, occIdxBuf);
  gl.bindVertexArray(null);

  camTex = texture(); srcTex = texture();
  occTex = texture();
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, OCC_N, OCC_N, 0, gl.RED, gl.UNSIGNED_BYTE, null);
  resizeTargets();
}

// (Re)allocate everything sized to the camera; called again when switching to a camera with another resolution.
function resizeTargets() {
  for (const f of [warpFbo, frontFbo, blurA, blurB]) if (f) {
    gl.deleteFramebuffer(f.fb); gl.deleteTexture(f.tex);
    if (f.second) gl.deleteTexture(f.second);
    if (f.rb) gl.deleteRenderbuffer(f.rb);
  }
  canvas.width = W; canvas.height = H;
  overlay.width = W; overlay.height = H;
  if (frameSource) { frameSource.width = W; frameSource.height = H; }
  gl.bindTexture(gl.TEXTURE_2D, camTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, W, H, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  warpFbo = pairedTarget(W, H, true);
  const bw = W >> 1, bh = H >> 1; // low frequencies only: half resolution is plenty
  frontFbo = fbo(bw, bh, true);
  blurA = pairedTarget(bw, bh); blurB = pairedTarget(bw, bh);
}

function bindTex(unit, tex, prog, name) { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, tex); gl.uniform1i(prog.u[name], unit); }
function bindOcc(unit, prog) {
  bindTex(unit, occTex, prog, 'uOcc');
  gl.uniform4fv(prog.u.uOccRect, occ.rect); gl.uniform1f(prog.u.uOccOn, occ.on ? 1 : 0);
  gl.uniform2f(prog.u.uOccEdge, occ.lo, Math.max(occ.hi, occ.lo + 0.01));
}
function maskedBlur(pts) {
  const p = P.blur, { w, h } = blurA;
  // Only the eye mesh contributes samples. Include the kernel radius
  // and bilinear fringe, and clear outside it to avoid stale pixels.
  let x0 = 1, x1 = 0, y0 = 1, y1 = 0;
  for (let i = 0; i < pts.length; i += 2) {
    x0 = Math.min(x0, pts[i]); x1 = Math.max(x1, pts[i]);
    y0 = Math.min(y0, pts[i + 1]); y1 = Math.max(y1, pts[i + 1]);
  }
  const pad = Math.ceil(settings.blur) + 2; // half resolution
  const left = Math.floor(x0 * w) - pad, bottom = Math.floor(y0 * h) - pad;
  gl.scissor(left, bottom, Math.ceil(x1 * w) + pad - left, Math.ceil(y1 * h) + pad - bottom);
  gl.viewport(0, 0, w, h);
  gl.useProgram(p.p); gl.bindVertexArray(quadVao);
  bindTex(2, warpFbo.second, p, 'uSkin'); bindOcc(3, p);
  const stepPx = settings.blur / 6;
  for (let pass = 0; pass < 2; pass++) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, pass ? blurB.fb : blurA.fb);
    gl.clear(gl.COLOR_BUFFER_BIT);
    bindTex(0, pass ? blurA.tex : warpFbo.tex, p, 'uSrc');
    bindTex(1, pass ? blurA.second : camTex, p, 'uDst');
    gl.uniform2f(p.u.uStep, pass ? 0 : stepPx / W, pass ? stepPx / H : 0);
    gl.uniform1i(p.u.uPass, pass);
    gl.enable(gl.SCISSOR_TEST);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.disable(gl.SCISSOR_TEST);
  }
}

const VIEWS = ['final', 'warp', 'mask', 'feather', 'mesh', 'occlusion'];
const SHADER_VIEW = { final: 0, warp: 1, mask: 2, feather: 3, mesh: 0, occlusion: 4 };
// Reuse the rendered corners so the colour correction stays registered
// with the actual lid through a blink, a roll, or a change of tracker.
function updateHoles(pts) {
  EYE_POINTS.forEach(([a, b], side) => {
    const x = pts[2 * a] * W, y = pts[2 * a + 1] * H;
    const dx = pts[2 * b] * W - x, dy = pts[2 * b + 1] * H - y;
    const sign = side ? -1 : 1, scale = sign / Math.max(1, dx * dx + dy * dy);
    // Move a little towards the brow to include the upper lid crease.
    holeData[side].set([x + dx / 2 + 0.05 * dy * sign, y + dy / 2 - 0.05 * dx * sign, dx * scale, dy * scale]);
  });
}

function render(livePts, freshFrame) {
  if (freshFrame) {
    gl.bindTexture(gl.TEXTURE_2D, camTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, frameSource);
  }

  const active = livePts && warpCount && state.amount * state.sure > 0;
  const selfOcc = active && depth.on && depth.tri && depth.iod > 0 && !depth.off;
  if (selfOcc) {
    gl.bindVertexArray(occVao);
    if (!occCount) { gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, occIdxBuf); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, depth.tri, gl.STATIC_DRAW); occCount = depth.tri.length; }
    gl.bindFramebuffer(gl.FRAMEBUFFER, frontFbo.fb); gl.viewport(0, 0, frontFbo.w, frontFbo.h);
    gl.clearColor(0, 0, 0, 0); gl.clearDepth(1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS); gl.useProgram(P.occ.p);
    gl.bindBuffer(gl.ARRAY_BUFFER, occPosBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, depth.xyz);
    gl.drawElements(gl.TRIANGLES, occCount, gl.UNSIGNED_SHORT, 0);
    gl.disable(gl.DEPTH_TEST);
  }
  gl.bindFramebuffer(gl.FRAMEBUFFER, warpFbo.fb); gl.viewport(0, 0, W, H);
  gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
  if (active) {
    gl.useProgram(P.warp.p); gl.bindVertexArray(warpVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, warpPosBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, livePts);
    bindTex(0, srcTex, P.warp, 'uSrc'); bindTex(1, frontFbo.tex, P.warp, 'uFront'); gl.uniform1f(P.warp.u.uIod, selfOcc ? depth.iod : 0);
    updateHoles(livePts);
    gl.uniform4fv(P.warp.u.uRight, holeData[0]); gl.uniform4fv(P.warp.u.uLeft, holeData[1]);
    gl.drawElements(gl.TRIANGLES, warpCount, gl.UNSIGNED_SHORT, 0);
    maskedBlur(livePts);
  }

  composite(SHADER_VIEW[settings.view] ?? 0, active);
  return active;
}
// Final pass, to the canvas: the finished picture, or one of the layers it is made of (see uView in FS_COMP).
function composite(view, active) {
  const p = P.comp; gl.useProgram(p.p); gl.bindVertexArray(quadVao);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, W, H);
  gl.uniform1i(p.u.uScreen, 1); gl.uniform1i(p.u.uMirror, settings.mirror ? 1 : 0);
  bindTex(0, camTex, p, 'uCam'); bindTex(1, warpFbo.tex, p, 'uWarp');
  bindTex(2, blurB.tex, p, 'uSrcBlur'); bindTex(3, blurB.second, p, 'uDstBlur'); bindOcc(4, p);
  bindTex(5, warpFbo.second, p, 'uSkin');
  gl.uniform1f(p.u.uAmount, active ? state.amount * state.sure : 0);
  gl.uniform1i(p.u.uView, view);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}

// ---------------------------------------------------------------- occlusion (anything in front of the eyes)
// Each tracked frame, two square crops around the eye band are segmented at the model's native 256x256, and a pixel
// counts as covered when either says so. The wide crop (3.2x the band's width) shows the model the whole hand and
// arm, without which it calls a finger face skin, above all when it is blurred by motion. The tight one (1.6x) keeps
// the detail: ~2-3 camera px per mask px. On photos of a finger over an eye with blur, motion and dim light, the tight
// crop alone finds 70% of the finger, the wide one 77%, both together 83%. They take turns, one per frame (~11 ms each
// on a desktop GPU), so each is at most a frame old: the cost of one crop, and nearly the result of two.
const OCC_N = 256;
const OCC_BOTH = params.get('occboth') === '1'; // both crops every frame, for comparison
const occ = {
  seg: null, loading: false, on: false, rect: new Float32Array([0, 0, 1, 1]), frac: 0, ms: 0, last: 0, tick: 0,
  tight: +(params.get('occcrop') ?? 1.6), wide: +(params.get('occwide') ?? 3.2), // crop sizes; wide 0 = off
  lo: 0.25, hi: 0.6, // where the mask's edge sits (smoothstep on 1 - face skin)
  layers: {},        // tight / wide: the last segmentation of each crop
  buf: new Uint8Array(OCC_N * OCC_N),  // hand or sleeve: steers the tracker and holds off captures
  mask: new Uint8Array(OCC_N * OCC_N), // everything but face skin: where the live frame is kept
};
async function loadOcclusion() {
  if (occ.seg || occ.loading || !settings.occlusion) return;
  occ.loading = true;
  try { occ.seg = await createSegmenter(); } catch (e) { console.warn('occlusion segmenter unavailable', e); }
  occ.loading = false;
}
// Segment the square (x, y, s) in frame px. Its result keeps its own rect, so it stays registered when reused later.
function segmentCrop(name, x, y, s) {
  const L = (occ.layers[name] ??= {
    canvas: Object.assign(document.createElement('canvas'), { width: OCC_N, height: OCC_N }),
    live: new Float32Array(OCC_N * OCC_N), body: new Float32Array(OCC_N * OCC_N),
  });
  L.ctx ??= L.canvas.getContext('2d', { alpha: false });
  L.ctx.fillStyle = '#808080'; L.ctx.fillRect(0, 0, OCC_N, OCC_N);
  L.ctx.drawImage(frameSource, x, y, s, s, 0, 0, OCC_N, OCC_N);
  const r = occ.seg.segment(L.canvas), get = (c) => r.confidenceMasks[c].getAsFloat32Array();
  const body = get(SEG_BODY_SKIN), clothes = get(SEG_CLOTHES), face = get(SEG_FACE_SKIN);
  for (let i = 0; i < L.live.length; i++) { L.body[i] = Math.min(1, body[i] + clothes[i]); L.live[i] = Math.max(0, Math.min(1, 1 - face[i])); }
  if (debugOn) L.classes = r.confidenceMasks.map((c) => c.getAsFloat32Array().slice());
  r.close?.();
  Object.assign(L, { x, y, s });
}
// out = max over the crops, on the tight crop's grid (x, y, s)
const resampleRow = { i: new Int32Array(OCC_N), f: new Float32Array(OCC_N) };
function mergeLayers(x, y, s) {
  occ.buf.fill(0); occ.mask.fill(0);
  for (const name of ['tight', 'wide']) {
    const L = occ.layers[name];
    if (!L || !occ[name]) continue;
    if (!L.dx && !L.dy && L.x === x && L.y === y && L.s === s) {
      for (let i = 0; i < occ.buf.length; i++) { occ.buf[i] = Math.max(occ.buf[i], L.body[i] * 255); occ.mask[i] = Math.max(occ.mask[i], L.live[i] * 255); }
      continue;
    }
    const { live, body } = L;
    const k = s / L.s, { i: xi, f: xf } = resampleRow, max = OCC_N - 1.001;
    for (let u = 0; u < OCC_N; u++) { const v = Math.max(0, Math.min(max, (x - L.x - L.dx) / L.s * OCC_N + (u + 0.5) * k - 0.5)); xi[u] = v; xf[u] = v - xi[u]; }
    for (let j = 0, o = 0; j < OCC_N; j++) {
      const v = Math.max(0, Math.min(max, (y - L.y - L.dy) / L.s * OCC_N + (j + 0.5) * k - 0.5)), r = (v | 0) * OCC_N, fy = v - (v | 0);
      for (let u = 0; u < OCC_N; u++, o++) {
        const a = r + xi[u], fx = xf[u], w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
        const m = (live[a] * w00 + live[a + 1] * w10 + live[a + OCC_N] * w01 + live[a + OCC_N + 1] * w11) * 255;
        const b = (body[a] * w00 + body[a + 1] * w10 + body[a + OCC_N] * w01 + body[a + OCC_N + 1] * w11) * 255;
        if (m > occ.mask[o]) occ.mask[o] = m;
        if (b > occ.buf[o]) occ.buf[o] = b;
      }
    }
  }
}
const eyeTemplates = [new EyeTemplate(), new EyeTemplate()];
const EYE_POINTS = [0, 1].map((side) => {
  const n = STABLE.length, half = side ? [263, 362, 359, 339, 254, 253, 252, 256, 341, 463, 446, 261, 448, 449, 450, 451, 452, 453, 464, 413, 441, 442, 443, 444, 445, 342]
    : [33, 133, 130, 110, 24, 23, 22, 26, 112, 243, 226, 31, 228, 229, 230, 231, 232, 233, 244, 189, 221, 222, 223, 224, 225, 113];
  return half.map((j) => STABLE.indexOf(j)).filter((i) => i >= 0 && i < n);
});
function updateOcclusion(pts, both = OCC_BOTH) {
  if (!settings.occlusion || !occ.seg || !pts) {
    occ.on = false; occ.layers = {};
    for (const eye of eyeTemplates) eye.reset();
    return;
  }
  let x0 = 1, y0 = 1, x1 = 0, y1 = 0;
  for (let i = 0; i < pts.length; i += 2) {
    x0 = Math.min(x0, pts[i]); x1 = Math.max(x1, pts[i]); y0 = Math.min(y0, pts[i + 1]); y1 = Math.max(y1, pts[i + 1]);
  }
  const band = Math.max((x1 - x0) * W, (y1 - y0) * H), cx = (x0 + x1) / 2 * W, cy = (y0 + y1) / 2 * H;
  const s = band * occ.tight, x = cx - s / 2, y = cy - s / 2;
  const t0 = performance.now();
  occ.tick++;
  const turn = both || !occ.wide || !occ.layers.tight || !occ.layers.wide ? 'both' : occ.tick % 2 ? 'tight' : 'wide';
  if (turn !== 'wide') segmentCrop('tight', x, y, s);
  if (occ.wide && turn !== 'tight') {
    // slid back inside the frame where it fits, so the model sees picture instead of padding
    const w = band * occ.wide, fit = (c, size) => (w > size ? (size - w) / 2 : Math.max(0, Math.min(size - w, c - w / 2)));
    segmentCrop('wide', fit(cx, W), fit(cy, H), w);
  }
  // the crop from the previous frame moves along with the head (and with a hand held to the face)
  for (const n in occ.layers) { const L = occ.layers[n]; if (n === turn || turn === 'both') { L.cx = cx; L.cy = cy; } L.dx = cx - L.cx; L.dy = cy - L.cy; }
  mergeLayers(x, y, s);
  // share of the eye band's bounding box that is covered (gates captures, extends the face-lost grace)
  const toM = (v, c0) => Math.max(0, Math.min(OCC_N - 1, Math.round((v - c0) / s * OCC_N)));
  const bx0 = toM(x0 * W, x), bx1 = toM(x1 * W, x), by0 = toM(y0 * H, y), by1 = toM(y1 * H, y);
  let n = 0, tot = 0;
  for (let j = by0; j <= by1; j += 2) for (let i = bx0; i <= bx1; i += 2) { tot++; if (occ.buf[j * OCC_N + i] > 127) n++; }
  if (tracker.pyr) EYE_POINTS.forEach(([a, b], side) => {
    eyeTemplates[side].refine(tracker.pyr, pts[2 * a] * W, pts[2 * a + 1] * H, pts[2 * b] * W, pts[2 * b + 1] * H,
      occ.mask, occ.buf, x, y, s / OCC_N, OCC_N, !tracker.rigid || tracker.rigidOk);
  });
  occ.last = performance.now() - t0; occ.ms += (occ.last - occ.ms) * 0.1;
  gl.bindTexture(gl.TEXTURE_2D, occTex);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, OCC_N, OCC_N, gl.RED, gl.UNSIGNED_BYTE, occ.mask);
  occ.rect.set([x / W, y / H, s / W, s / H]);
  occ.frac = tot ? n / tot : 0;
  occ.on = true;
}

// ---------------------------------------------------------------- smoothing (One Euro filter, in pixels)
// Any smoothing trades jitter for lag. settings.smooth = 0 passes landmarks through untouched; the default is
// light: ~2.6 Hz cutoff at rest (kills sub-pixel jitter) that opens up quickly with speed, so a moving head
// is followed with almost no lag.
class OneEuro {
  constructor() { Object.assign(this, { x: null, dx: 0, t: 0, dCutoff: 1 }); }
  filter(x, t, s = settings.smooth) {
    if (this.x == null || s <= 0) { this.x = x; this.t = t; this.dx = 0; return x; }
    const minCutoff = 0.4 / s, beta = 0.1 * (1 - s) + 0.004;
    const dt = Math.max(1e-3, (t - this.t) / 1000); this.t = t;
    const a = (c) => 1 / (1 + 1 / (2 * Math.PI * c * dt));
    const dx = (x - this.x) / dt; this.dx += a(this.dCutoff) * (dx - this.dx);
    this.x += a(minCutoff + beta * Math.abs(this.dx)) * (x - this.x);
    return this.x;
  }
}
const filters = STABLE.map(() => [new OneEuro(), new OneEuro()]);
const livePts = new Float32Array(STABLE.length * 2);
// Only the eye band and head anchors are tracked. Project the rest of the
// mesh as well so the nose can occlude a turned face.
const TRACK = [...STABLE, ...HEAD];
const REF = [...TRACK, ...Array.from({ length: 468 }, (_, i) => i).filter((i) => !TRACK.includes(i))];
const REF_POS = new Int32Array(468); for (let i = 0; i < 468; i++) REF_POS[i] = REF.indexOf(i);
const detPx = new Float32Array(TRACK.length * 2);
const ref3d = { xy: new Float32Array(REF.length * 2), z: new Float32Array(REF.length) };
const tracker = new FusedTracker(TRACK.length, STABLE.length, REF.length);
if (params.get('rigid') === '0') tracker.rigidOn = false;
if (params.get('rigid') === '2d') tracker.head.planar = true;
if (params.has('keyeps')) setKeyEps(+params.get('keyeps'));
if (params.has('maxrms')) tracker.maxRms = +params.get('maxrms');
if (params.has('maxres')) tracker.maxRes = +params.get('maxres');
if (params.get('warpkey') === '0') tracker.warpKey = false;
if (params.has('reanchor')) tracker.reanchorPx = +params.get('reanchor');
if (params.has('refresh')) tracker.refreshAngle = +params.get('refresh');
if (params.has('refreshrms')) tracker.refreshRms = +params.get('refreshrms');
// Smoothing while tracking rigidly: each frame's keyframe match is independent, so the pose shimmers a little.
// An alpha-beta (constant velocity) filter: no lag on steady motion, unlike a plain low-pass.
// Adaptive: residuals well above the noise level (real acceleration) pass straight through, so a head shake
// isn't trailed.
const GH_A = +(params.get('gha') ?? 0.35), GH_B = +(params.get('ghb') ?? 0.05), GH_SIGMA = +(params.get('ghs') ?? 3);
const ghX = new Float32Array(STABLE.length * 2), ghV = new Float32Array(STABLE.length * 2);
const OCC_DILATE = +(params.get('occdil') ?? 0);
const FORCE_RIGID = params.get('forcerigid') === '1'; // benchmark: rigid tracking even with nothing in front
if (params.has('alpha')) tracker.alpha = +params.get('alpha');
if (params.has('fmode')) tracker.mode = params.get('fmode');
if (params.has('hw')) setWindow(+params.get('hw'));
if (params.has('sigma')) tracker.sigmaFrac = +params.get('sigma');
// Detected landmarks -> optical-flow-fused points -> optional One Euro -> normalized mesh positions.
function trackLive(lm, t) {
  if (lm) {
    TRACK.forEach((idx, i) => { detPx[i * 2] = lm[idx].x * W; detPx[i * 2 + 1] = lm[idx].y * H; });
    REF.forEach((idx, i) => { ref3d.xy[i * 2] = lm[idx].x * W; ref3d.xy[i * 2 + 1] = lm[idx].y * H; ref3d.z[i] = lm[idx].z * W; });
  }
  // points under the last occluder mask don't steer the optical flow (their flow would follow the hand)
  tracker.ignore.fill(0);
  let covered = 0;
  if (occ.on && tracker.pts) {
    const [rx, ry, rw, rh] = occ.rect;
    // a point also counts as covered when the hand is within OCC_DILATE px: its LK window sees the hand's
    // edge, and the mask is a frame old while the hand moves
    const d = OCC_DILATE / (rw * W) * OCC_N, ring = d > 0 ? [[0, 0], ...[0, 1, 2, 3, 4, 5, 6, 7].map((k) => [Math.cos(k * Math.PI / 4) * d, Math.sin(k * Math.PI / 4) * d])] : [[0, 0]];
    for (let i = 0; i < TRACK.length; i++) {
      const u = (tracker.pts[2 * i] / W - rx) / rw * OCC_N, v = (tracker.pts[2 * i + 1] / H - ry) / rh * OCC_N;
      let hit = 0;
      for (const [ox, oy] of ring) {
        const x = Math.floor(u + ox), y = Math.floor(v + oy);
        if (x >= 0 && y >= 0 && x < OCC_N && y < OCC_N && occ.buf[y * OCC_N + x] > 100) { hit = 1; break; }
      }
      covered += tracker.ignore[i] = hit;
    }
  }
  // anything in front of the face: place the eye band from the rigid head pose (see FusedTracker)
  // (also when the detector finds no face: whatever the reason, the patches may well still match)
  tracker.wantRigid = FORCE_RIGID || !lm || (occ.on && (covered > 0 || occ.frac > 0.02));
  const px = tracker.update(frameCtx, W, H, lm ? detPx : null, settings.flow);
  if (!px) { depth.on = false; return null; }
  for (let i = 0; i < STABLE.length; i++) {
    if (tracker.rigid && GH_A < 1) {
      const k = 2 * i, rx = px[k] - (ghX[k] + ghV[k]), ry = px[k + 1] - (ghX[k + 1] + ghV[k + 1]);
      const e = Math.hypot(rx, ry) / GH_SIGMA, a = GH_A + (1 - GH_A) * (1 - Math.exp(-0.5 * e * e));
      for (const [j, r] of [[k, rx], [k + 1, ry]]) { const pred = ghX[j] + ghV[j]; ghX[j] = pred + a * r; ghV[j] += GH_B * r; }
    } else {
      for (let k = 2 * i; k < 2 * i + 2; k++) { ghV[k] = tracker.age ? px[k] - ghX[k] : 0; ghX[k] = px[k]; }
    }
    livePts[i * 2] = filters[i][0].filter(ghX[i * 2], t) / W;
    livePts[i * 2 + 1] = filters[i][1].filter(ghX[i * 2 + 1], t) / H;
  }
  updateDepth(lm);
  return livePts;
}

// Live 3D of the whole face mesh, for self-occlusion: from the detector (its depth is per landmark, like x and y),
// or from the head pose while tracking rigidly. The 2D output points are filtered/fused, so the mesh is shifted to
// agree with them on the eye band. iod: eye distance in the generated image, where the mesh's texcoords live (0 = no
// landmarks found there, so no self-occlusion).
const depth = {
  on: false, off: params.get('selfocc') === '0', iod: 0, tri: null,
  xyz: new Float32Array(468 * 3), src: new Float32Array(468 * 3),
};
faceTriangles().then((t) => { depth.tri = t; }, (e) => console.warn('face mesh unavailable', e));
function updateDepth(lm) {
  const pose = tracker.rigid && tracker.head.valid, S = depth.src;
  depth.on = false;
  if (!pose && !lm) return;
  for (let j = 0; j < 468; j++) {
    if (pose) { const r = REF_POS[j]; S[3 * j] = tracker.refPts[2 * r]; S[3 * j + 1] = tracker.refPts[2 * r + 1]; S[3 * j + 2] = tracker.head.depth(r) / W; }
    else { S[3 * j] = lm[j].x * W; S[3 * j + 1] = lm[j].y * H; S[3 * j + 2] = lm[j].z; }
  }
  let ox = 0, oy = 0;
  for (let i = 0; i < STABLE.length; i++) {
    const j = STABLE[i]; ox += livePts[2 * i] * W - S[3 * j]; oy += livePts[2 * i + 1] * H - S[3 * j + 1];
  }
  ox /= STABLE.length; oy /= STABLE.length;
  for (let j = 0; j < 468; j++) {
    depth.xyz[3 * j] = (S[3 * j] + ox) / W; depth.xyz[3 * j + 1] = (S[3 * j + 1] + oy) / H; depth.xyz[3 * j + 2] = S[3 * j + 2];
  }
  depth.on = true;
}
const resetFilters = () => {
  filters.forEach((f) => { f[0].x = null; f[1].x = null; });
  lastPts = null;
  for (const eye of eyeTemplates) eye.reset();
  tracker.reset();
};

// ---------------------------------------------------------------- capture + generation state machine
const state = {
  phase: 'loading', // loading | idle | watching | generating | ready | error
  amount: 0, target: 0, steadySince: 0, lastSeen: 0, genId: 0, last: null, message: '', thumb: null,
  revealed: false, // false while the feed is frosted (startup)
  lockedAt: -1e9, // last time the head lock was confident
  sure: 1, // 0..1, fades the eyes out when the face has been gone for a while, and back in
  occludedAt: -1e9, // last time a hand covered the eye band
};

function faceMetrics(lm) {
  const iod = Math.hypot((lm[33].x - lm[263].x) * W, (lm[33].y - lm[263].y) * H);
  const midX = (lm[33].x + lm[263].x) / 2;
  const yaw = ((lm[1].x - midX) * W) / iod; // nose tip offset from eye midpoint
  return { iod, yaw };
}

// Square crop (frame px) around a face: 1.8x the landmark bbox.
function faceCrop(lm) {
  let x0 = 1, y0 = 1, x1 = 0, y1 = 0;
  for (const p of lm) { x0 = Math.min(x0, p.x); y0 = Math.min(y0, p.y); x1 = Math.max(x1, p.x); y1 = Math.max(y1, p.y); }
  const size = Math.max((x1 - x0) * W, (y1 - y0) * H) * 1.8;
  const cx = ((x0 + x1) / 2) * W, cy = ((y0 + y1) / 2) * H;
  return { x: cx - size / 2, y: cy - size / 2, s: size };
}
function cropCanvas(src, crop) {
  const N = 1024, c = document.createElement('canvas'); c.width = c.height = N;
  const ctx = c.getContext('2d'); ctx.fillStyle = '#808080'; ctx.fillRect(0, 0, N, N);
  ctx.drawImage(src, crop.x, crop.y, crop.s, crop.s, 0, 0, N, N);
  return c;
}
const cropPts = (lm, crop) => STABLE.map((i) => [(lm[i].x * W - crop.x) / crop.s, (lm[i].y * H - crop.y) / crop.s]);

// POST the crop to the edit endpoint. Demo mode answers with the cached benchmark output for the test face
// instead (no API call), after &lat=ms of simulated latency.
// Loading bar: the page starts out dark, and is uncovered from left to right in the time an edit usually takes. When
// another model takes over it keeps its place and covers the rest at the new pace.
const EDIT_MS = { 'gpt-image-2.6-flare@low-816': 4800, 'mai-image-2.7-flash': 9100 };
const bar = {
  el: $('#bar'), at: 0,
  run(from, to, ms) { // from, to: the part still dark
    this.anim?.cancel();
    this.anim = this.el.animate([{ transform: `scaleX(${from})` }, { transform: `scaleX(${to})` }], { duration: Math.max(1, ms), fill: 'forwards' });
  },
  start(model) { this.at = performance.now(); this.run(1, 0, EDIT_MS[model] ?? 6000); },
  dark() { return new DOMMatrix(getComputedStyle(this.el).transform).a; },
  retime(model) { this.run(this.dark(), 0, EDIT_MS[model] ?? 6000); },
  reset() { this.run(this.dark(), 1, 400); }, // the photo came to nothing: dark again until the next one
};
async function requestEdit(cropC, signal, kind = 'capture') {
  if (debugOn) state.sent = { canvas: cropC, kind, at: performance.now() };
  bar.start(settings.model);
  console.info(`photo taken ${Math.round(performance.now() - begunAt)} ms after ${demo ? 'start' : 'BEGIN'}`);
  if (demo && params.get('gen') !== 'api') {
    markSent();
    await new Promise((r) => setTimeout(r, +(params.get('lat') ?? 0)));
    const r = await fetch(`/bench/out/mai-image-2.7-flash/${demo}-0.jpg`, { signal });
    if (!r.ok) throw new Error('no cached output; run the benchmark or use &gen=api');
    return { blob: await r.blob(), apiMs: null };
  }
  const jpeg = await new Promise((res) => cropC.toBlob(res, 'image/jpeg', 0.9));
  const req = fetch(`/api/edit?model=${encodeURIComponent(settings.model)}&kind=${kind}`, { method: 'POST', body: jpeg, signal });
  markSent();
  const r = await req;
  if (!r.ok) {
    const err = new Error((await r.json().catch(() => ({}))).error || r.statusText);
    err.retryAfter = Number(r.headers.get('Retry-After')) || 0;
    throw err;
  }
  const model = r.headers.get('X-Model') || settings.model;
  if (model !== settings.model) bar.retime(model); // rate limited: a slower model has taken over, its picture is on the way
  return { blob: await r.blob(), apiMs: Number(r.headers.get('X-Api-Ms')) || null, model };
}
// The cached demo output is an edit of the whole test image, so its reference points come from that image.
function demoCapturePts() {
  const lm0 = imageLM.detect(demoImg).faceLandmarks[0];
  return STABLE.map((i) => [lm0[i].x, lm0[i].y]);
}

function failed(id, e) {
  if (id !== state.genId || e.name === 'AbortError') return;
  // back off: 4 s, 8 s, 16 s … up to 2 min, or longer if the server asks (Retry-After)
  state.failures = (state.failures || 0) + 1;
  const wait = Math.max(Math.min(4000 * 2 ** (state.failures - 1), 120000), (e.retryAfter || 0) * 1000);
  bar.reset();
  state.phase = 'error'; state.message = `edit failed: ${e.message} (retrying in ${Math.round(wait / 1000)} s)`; console.error(e);
  state.retryAt = performance.now() + wait; // also holds off auto-capture for the next person
  setTimeout(() => { if (state.phase === 'error') state.phase = 'idle'; }, wait);
}

async function capture(result) {
  const lm = result.faceLandmarks[0];
  const id = ++state.genId;
  const crop = faceCrop(lm);
  const c = cropCanvas(frameSource, crop);
  const capturePts = demo ? null : cropPts(lm, crop);
  state.phase = 'generating'; state.message = `sending to ${settings.model}…`;
  const t0 = performance.now();
  try {
    const { blob, apiMs, model } = await requestEdit(c);
    if (id !== state.genId) return; // person left while we were waiting
    await applyEdit(blob, capturePts || demoCapturePts(), t0, apiMs, model);
  } catch (e) { failed(id, e); }
}

// Speculative first capture, sent before the tracker has loaded (the edit takes ~5 s, the tracker 1-3 s, so
// doing them in parallel removes the tracker load from the wait). Without landmarks the crop is a guess: the
// browser's FaceDetector where it exists (Chrome on Android/macOS), else the centre of the frame, where a face
// looking into a mirror usually is. When the tracker arrives it checks the face really was inside that crop;
// if not, the result is dropped and the normal capture takes over.
async function earlyCapture() {
  if (bench || !settings.auto || params.get('early') === '0') return markSent();
  const t0 = performance.now();
  while (!exposure.settled) { // wait for real, properly exposed frames (see `exposure`)
    await new Promise(requestAnimationFrame);
    if (imageLM) return; // the tracker is up: the normal path takes the photo on the same frame, better framed
  }
  if (imageLM || state.phase !== 'loading') return;

  let crop = null;
  if ('FaceDetector' in window) {
    try {
      const faces = await new window.FaceDetector({ fastMode: true, maxDetectedFaces: 1 }).detect(frameSource);
      if (!faces.length) return markSent(); // nobody there yet; don't spend an edit
      const b = faces[0].boundingBox, size = Math.max(b.width, b.height) * 2.3;
      crop = { x: b.x + b.width / 2 - size / 2, y: b.y + b.height * 0.45 - size / 2, s: size };
    } catch { /* not supported on this platform */ }
  }
  if (!crop) { const size = 0.85 * Math.min(W, H); crop = { x: (W - size) / 2, y: (H - size) / 2 - 0.04 * H, s: size }; }
  const frame = Object.assign(document.createElement('canvas'), { width: W, height: H });
  frame.getContext('2d').drawImage(frameSource, 0, 0);
  const id = ++state.genId, ac = new AbortController();
  state.phase = 'generating'; state.message = 'early capture…';
  const tSend = performance.now();
  const edit = requestEdit(cropCanvas(frame, crop), ac.signal, 'early');
  edit.catch(() => {});
  try {
    await trackerReady;
    // was there a usable face inside the guessed crop?
    // Needed: the eye band (with a margin) inside the crop, and a face big enough to keep eyelid detail.
    const lm = imageLM.detect(frame).faceLandmarks?.[0];
    let inside = false;
    if (lm) {
      const xs = STABLE.map((i) => lm[i].x * W), ys = STABLE.map((i) => lm[i].y * H);
      const bx0 = Math.min(...xs), bx1 = Math.max(...xs), by0 = Math.min(...ys), by1 = Math.max(...ys);
      const m = 0.2 * (bx1 - bx0);
      inside = bx0 - m >= crop.x && bx1 + m <= crop.x + crop.s && by0 - m >= crop.y && by1 + m <= crop.y + crop.s &&
        bx1 - bx0 > 0.22 * crop.s;
    }
    if (!inside) {
      console.info('early capture discarded:', lm ? 'face not inside the guessed crop' : 'no face');
      ac.abort(); bar.reset();
      if (id === state.genId) state.phase = 'idle';
      return;
    }
    const capturePts = demo ? demoCapturePts() : cropPts(lm, crop);
    const { blob, apiMs, model } = await edit;
    if (id !== state.genId) return;
    await applyEdit(blob, capturePts, tSend, apiMs, model);
    console.info(`early capture applied ${Math.round(performance.now() - t0)} ms after the camera opened`);
  } catch (e) { failed(id, e); }
}

// Install a generated image: landmarks in it, mesh, texture.
async function applyEdit(blob, capturePts, t0, apiMs, model = settings.model) {
  state.failures = 0;
  const bmp = await createImageBitmap(blob);
  const det = imageLM.detect(bmp);
  const genLm = det.faceLandmarks?.[0];
  // Prefer landmarks found in the generated image; fall back to the capture landmarks (same framing).
  const srcPts = genLm ? STABLE.map((i) => [genLm[i].x, genLm[i].y]) : capturePts;
  const closed = eyesClosedScore(det);
  let drift = null;
  if (genLm) {
    const fake = []; STABLE.forEach((idx, i) => { fake[idx] = { x: capturePts[i][0], y: capturePts[i][1] }; });
    const g = []; STABLE.forEach((idx) => { g[idx] = genLm[idx]; });
    drift = stableDrift(fake, g);
  }

  gl.bindTexture(gl.TEXTURE_2D, srcTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
  gl.bindBuffer(gl.ARRAY_BUFFER, warpTexBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, new Float32Array(srcPts.flat()));
  depth.iod = genLm ? Math.hypot(genLm[33].x - genLm[263].x, genLm[33].y - genLm[263].y) : 0;
  if (genLm) {
    // nose: within 0.19 eye distances of the line from the bridge (168) to the tip (1), i.e. inside the inner eye corners
    const a = genLm[168], b = genLm[1], dx = b.x - a.x, dy = b.y - a.y, len = Math.hypot(dx, dy);
    const nose = (p) => +(Math.abs((p.x - a.x) * dy - (p.y - a.y) * dx) / len < 0.19 * depth.iod && (p.x - a.x) * dx + (p.y - a.y) * dy > -0.1 * len * len);
    gl.bindBuffer(gl.ARRAY_BUFFER, occTexBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, new Float32Array(genLm.slice(0, 468).flatMap((p) => [p.x, p.y, nose(p)])));
  }
  const tri = new Delaunator(srcPts.flat()).triangles;
  gl.bindVertexArray(warpVao); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, warpIdxBuf);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(tri), gl.STATIC_DRAW); gl.bindVertexArray(null);
  warpCount = tri.length; state.triangles = Array.from(tri);

  const total = Math.round(performance.now() - t0);
  if (debugOn) state.got = { bmp, srcPts, capturePts, genLm, bytes: blob.size, type: blob.type, at: performance.now() };
  state.last = { model, total, apiMs, closed, drift, detected: !!genLm };
  if (state.thumb) URL.revokeObjectURL(state.thumb);
  state.thumb = URL.createObjectURL(blob);
  $('#thumb').src = state.thumb;
  state.phase = 'ready'; state.target = 1; state.message = '';
  if (!state.revealed) state.amount = 1; // still frosted: open straight onto closed eyes, no fade
}

function reset() {
  state.genId++; state.target = 0; state.phase = 'idle'; state.steadySince = 0; resetFilters();
}

// &detdrop=1 (demo): the detector loses the face 60% of the time while a hand is in front, in bursts, as it does on a
// real half-covered face.
// test: the detector drops out in bursts once something covers the face (1), or is there for 0.15 s of every second (fast)
const detDrop = demo && params.get('detdrop');
const dropped = (t) => detDrop === 'fast' ? t % 1000 > 150 : detDrop && tracker.rigid && Math.floor(t / 33) % 35 < 21;
const HOLD_MS = +(params.get('hold') ?? 1500);
function update(result, t) {
  let lm = result?.faceLandmarks?.[0];
  if (dropped(t)) lm = null;
  if (lm) state.lastSeen = t;
  // As long as the head lock's patches keep matching, the head is right there, detected or not.
  if (tracker.rigid && tracker.rigidOk) state.lockedAt = t;
  // A hand over the face often makes the detector lose it. If the eye band was covered just before, keep this
  // person's generated image for longer instead of paying for a new one when the hand comes down.
  const grace = state.occludedAt > state.lastSeen - 1500 ? 10000 : 2000;
  const gone = t - Math.max(state.lastSeen, state.lockedAt) > grace;
  if (gone && state.phase !== 'idle' && state.phase !== 'loading') reset();
  if (!lm) {
    state.steadySince = 0;
    // No face in this frame, but it was there a moment ago, so it still is: the eyes stay on. The head lock follows it
    // (or holds still), and without one, optical flow bridges the first 0.3 s (0.7 s with a hand in view; it drifts
    // after that) and then the eyes stay where they are. Every sighting starts the clock again, so a detector that
    // flickers can't make the eyes flicker. Only after HOLD_MS with no sign of the face do they fade out.
    const since = t - Math.max(state.lastSeen, state.lockedAt);
    state.unsure = since > HOLD_MS;
    if (tracker.pts && since < HOLD_MS + 300) {
      const bridge = state.occludedAt > state.lastSeen - 500 ? 700 : 300;
      if (tracker.rigid || (tracker.rigidOn && tracker.reference) || t - state.lastSeen < bridge) return trackLive(null, t);
      tracker.pyr = null; // start over from the detector when it's back
      return livePts;
    }
    tracker.reset();
    state.sure = 0; // fade back in when the face returns
    return null;
  }
  state.unsure = false;

  if (state.phase === 'idle' || state.phase === 'watching') {
    const { iod, yaw } = faceMetrics(lm);
    const blink = eyesClosedScore(result) ?? 0;
    const covered = occ.on && occ.frac > 0.05;
    // The first photo is taken at once, of whoever is there: they are waiting, still looking at a frosted picture, and
    // the edit closes the eyes and removes hands whatever they are doing. Later ones wait for a good moment.
    const first = !state.revealed;
    const good = iod > 40 && (first ? Math.abs(yaw) < 0.35 : Math.abs(yaw) < 0.18 && blink < 0.45 && !covered);
    const hold = first ? 0 : 700;
    if (!settings.auto) state.phase = 'idle';
    else if (!good) {
      state.phase = 'watching'; state.steadySince = 0;
      state.message = covered ? 'hands down' : blink >= 0.45 ? 'eyes open please' : 'look at the mirror';
    } else {
      state.phase = 'watching'; state.message = 'hold still';
      if (!state.steadySince) state.steadySince = t;
      if (t - state.steadySince >= hold && exposure.settled && performance.now() >= (state.retryAt || 0)) capture(result);
    }
  }
  return trackLive(lm, t);
}

// Debug: what self-occlusion removes from the band in the current frame. Renders the band with and without it and
// returns the frame with removed pixels in red, plus pixel counts.
function selfOccDiff() {
  const read = () => { const b = new Uint8Array(W * H * 4); gl.bindFramebuffer(gl.FRAMEBUFFER, warpFbo.fb); gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, b); return b; };
  const was = depth.off;
  depth.off = true; render(livePts, false); const a = read();
  depth.off = false; render(livePts, false); const b = read();
  depth.off = was;
  const c = Object.assign(document.createElement('canvas'), { width: W, height: H }), x = c.getContext('2d');
  x.drawImage(frameSource, 0, 0); const img = x.getImageData(0, 0, W, H);
  let band = 0, removed = 0, wRemoved = 0;
  const wt = (al) => Math.min(1, Math.max(0, (al / 255 - 0.5) * 2));
  for (let y = 0; y < H; y++) for (let i = 0; i < W; i++) {
    const k = (y * W + i) * 4, o = k; // the warp target is stored top-down (image y -> GL row)
    if (a[k + 3] >= 128) band++;
    if (a[k + 3] >= 128 && b[k + 3] < 128) { removed++; wRemoved += wt(a[k + 3]); img.data[o] = 255; img.data[o + 1] = 0; img.data[o + 2] = 0; }
    else if (a[k + 3] >= 128) { img.data[o] = img.data[o] * 0.6 + 100; img.data[o + 1] *= 0.6; img.data[o + 2] = img.data[o + 2] * 0.6 + 100; }
  }
  x.putImageData(img, 0, 0);
  return { band, removed, wRemoved: Math.round(wRemoved), url: c.toDataURL('image/png') };
}

// Frosted until the first eyes-closed frame is on screen, or until it's clear none is coming soon
// (nobody in view, an error, auto-capture off, or 15 s).
let cameraAt = 0, begunAt = 0;
function maybeReveal(active, t) {
  if (state.revealed || !imageLM) return;
  const now = performance.now();
  const nobody = now - trackerAt > 1500 && t - state.lastSeen > 1500;
  if ((state.phase === 'ready' && active) || state.phase === 'error' || nobody || !settings.auto || bench || now - Math.max(cameraAt, bar.at) > 15000) {
    state.revealed = true;
    document.body.classList.remove('loading');
    console.info(`revealed ${Math.round(now - cameraAt)} ms after the camera opened (${state.phase === 'ready' ? 'eyes closed' : state.phase})`);
  }
}
let trackerAt = 0;

// ---------------------------------------------------------------- HUD + mesh overlay
const overlay = $('#overlay'), octx = overlay.getContext('2d');
let meshDrawn = false;
function drawOverlay(pts) {
  if (!meshDrawn && settings.view !== 'mesh') return;
  meshDrawn = settings.view === 'mesh' && !!pts;
  octx.clearRect(0, 0, overlay.width, overlay.height);
  if (settings.view !== 'mesh' || !pts) return;
  const tx = (x) => (settings.mirror ? 1 - x : x) * W;
  octx.lineWidth = 1;
  if (state.triangles) {
    octx.strokeStyle = 'rgba(80,255,180,0.7)'; octx.beginPath();
    for (let i = 0; i < state.triangles.length; i += 3) {
      const [a, b, c] = state.triangles.slice(i, i + 3);
      octx.moveTo(tx(pts[a * 2]), pts[a * 2 + 1] * H); octx.lineTo(tx(pts[b * 2]), pts[b * 2 + 1] * H);
      octx.lineTo(tx(pts[c * 2]), pts[c * 2 + 1] * H); octx.closePath();
    }
    octx.stroke();
  }
  STABLE.forEach((_, i) => {
    octx.fillStyle = WEIGHTS[i] ? '#ff3d7f' : '#3db8ff';
    octx.fillRect(tx(pts[i * 2]) - 2, pts[i * 2 + 1] * H - 2, 4, 4);
  });
}
function drawHud(fps) {
  const hud = $('#hud');
  hud.hidden = !settings.hud;
  $('#thumb').hidden = !(settings.hud && state.thumb && settings.view !== 'final');
  if (!settings.hud) return;
  const l = state.last;
  hud.innerHTML = `<b>${state.phase}</b>${state.message ? ' · ' + state.message : ''}<br>` +
    (l ? `${l.model} · ${(l.total / 1000).toFixed(1)}s round trip${l.apiMs ? ` (${(l.apiMs / 1000).toFixed(1)}s API)` : ''}` +
      ` · eyes-closed ${l.closed == null ? '?' : l.closed.toFixed(2)} · drift ${l.drift == null ? 'n/a' : (l.drift * 100).toFixed(1) + '% IOD'}<br>` : '') +
    `${fps.toFixed(0)} fps · tracking ${trackMs.toFixed(0)} ms/frame (display delayed by this)` +
    (settings.flow && tracker.stats.lkMs != null ? ` · optical flow ${tracker.stats.lkMs.toFixed(1)} ms` : '') +
    (occ.seg ? ` · occlusion ${occ.ms.toFixed(1)} ms${occ.on ? `, ${(occ.frac * 100).toFixed(0)}% covered` : ''}` : settings.occlusion ? ' · occlusion loading' : '') +
    (tracker.rigid ? `<br><b>head lock</b> · ${tracker.stats.inliers ?? 0} points agree, ${(tracker.stats.rms ?? 0).toFixed(1)} px rms` +
      `${state.unsure ? ' · <b>unsure: overlay hidden</b>' : tracker.rigidOk ? '' : ' · detector fallback'}` : '') +
    ` · view: ${settings.view}`;
}

// ---------------------------------------------------------------- UI
// About this work: the credits card behind the ? button. Closes on Escape, the x, or a tap outside the text.
function showAbout(show) {
  $('#about').hidden = !show;
  if (show) $('#about .close').focus(); else $('#info').focus({ preventScroll: true });
}
$('#info').onclick = () => showAbout(true);
$('#about .close').onclick = () => showAbout(false);
$('#about').onclick = (e) => { if (!e.target.closest('.card') && !document.body.classList.contains('intro')) showAbout(false); };
function toggleUI(show = !settings.hud) { if (debugOn) return; settings.hud = show; $('#panel').hidden = !show; }
// double-tap anywhere (touch or mouse) toggles the settings
let lastTap = 0;
function onTap(e) {
  if (e.target.closest('#panel, #info, #about')) return;
  const now = performance.now();
  if (now - lastTap < 350) { toggleUI(); lastTap = 0; } else lastTap = now;
}
// keep a phone/tablet mirror from dimming and locking
let wakeLock = null;
async function keepAwake() {
  try { if (!wakeLock && document.visibilityState === 'visible') { wakeLock = await navigator.wakeLock?.request('screen'); wakeLock?.addEventListener('release', () => { wakeLock = null; }); } } catch {}
}
async function setupUI() {
  toggleUI(settings.hud);
  addEventListener('pointerup', onTap);
  keepAwake();
  document.addEventListener('visibilitychange', keepAwake);
  const sel = $('#model');
  try {
    const { models } = await (await fetch('/api/models')).json();
    sel.innerHTML = models.map((m) => `<option value="${m.id}">${m.label}</option>`).join('');
    if (!models.find((m) => m.id === settings.model) && models[0]) settings.model = models[0].id;
  } catch { sel.innerHTML = `<option>${settings.model}</option>`; }
  sel.value = settings.model;
  sel.onchange = () => { settings.model = sel.value; localStorage.setItem('ecm.model', sel.value); };
  $('#view').onchange = (e) => { settings.view = e.target.value; };
  $('#blur').oninput = (e) => { settings.blur = +e.target.value; };
  $('#smooth').oninput = (e) => { settings.smooth = +e.target.value; };
  $('#smooth').value = settings.smooth;
  $('#tracking').value = settings.flow ? 'flow' : settings.detector;
  $('#tracking').onchange = (e) => {
    const v = e.target.value;
    settings.flow = v === 'flow'; settings.detector = v === 'video' ? 'video' : 'image';
    if (v === 'video' && !videoLM) createLandmarker('VIDEO').then((l) => { videoLM = l; }); // loaded on demand only
    resetFilters();
  };
  await refreshCameraList();
  $('#camera').onchange = async (e) => {
    try { await switchCamera(e.target.value); } catch (err) { state.message = `camera error: ${err.message}`; console.error(err); }
  };
  if (!demo) navigator.mediaDevices.addEventListener('devicechange', refreshCameraList);
  $('#auto').onchange = (e) => { settings.auto = e.target.checked; };
  $('#occlusion').checked = settings.occlusion;
  $('#occlusion').onchange = (e) => { settings.occlusion = e.target.checked; if (settings.occlusion) loadOcclusion(); };
  $('#mirror').onchange = (e) => { settings.mirror = e.target.checked; };
  $('#capture').onclick = () => { if (lastResult?.faceLandmarks?.length) capture(lastResult); };
  $('#reset').onclick = reset;
  addEventListener('keydown', (e) => {
    if (!$('#about').hidden) { if (e.key === 'Escape') showAbout(false); return; }
    if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
    if (e.key === ' ') { e.preventDefault(); $('#capture').click(); }
    else if (e.key === 'r') reset();
    else if (e.key === 'h') toggleUI();
    else if (e.key === 'd') { settings.view = VIEWS[(VIEWS.indexOf(settings.view) + 1) % VIEWS.length]; $('#view').value = settings.view; }
    else if (e.key === 'f') document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
  });
}

// ---------------------------------------------------------------- main loop
// ---------------------------------------------------------------- tracking benchmark (?demo=..&bench=300&motion=fast)
// Steps the demo one simulated 30 fps frame per loop and compares tracked points with the known ground truth.
//   lag:    error projected on velocity, in frames (1.0 = drawn where the face was one frame ago)
//   wobble: RMS / p99 of the frame-to-frame change of the error, px (how much the overlay slides on the face)
//   err:    RMS error after removing each point's constant offset, px
const bench = demo && params.has('bench') ? { k: 0, warm: 20, N: +params.get('bench') || 300, L0: null, prevTruth: null, sets: {} } : null;
function benchStep(lm, t) {
  if (dropped(t)) lm = null;
  const T = demoTransform(t);
  const truth = new Float32Array(STABLE.length * 2);
  const R = demoRot(T);
  STABLE.forEach((idx, i) => { const [x, y] = demoMap(T, bench.L0[i][0], bench.L0[i][1], bench.L0[i][2], R); truth[2 * i] = x; truth[2 * i + 1] = y; });
  const est = {
    detector: lm ? STABLE.flatMap((idx) => [lm[idx].x * W, lm[idx].y * H]) : null,
    output: (lm || tracker.pts) && state.sure > 0 ? Array.from(livePts, (v, i) => v * (i % 2 ? H : W)) : null,
  };
  if (bench.prevTruth && bench.k >= bench.warm) {
    for (const [name, e] of Object.entries(est)) {
      const S = (bench.sets[name] ??= { ev: 0, vv: 0, frames: [], prevE: null, d: [] });
      if (!e) { S.prevE = null; continue; }
      const err = new Float32Array(truth.length);
      for (let i = 0; i < truth.length; i++) {
        err[i] = e[i] - truth[i];
        const v = truth[i] - bench.prevTruth[i];
        S.ev += err[i] * v; S.vv += v * v;
      }
      if (S.prevE) for (let i = 0; i < truth.length; i += 2) S.d.push(Math.hypot(err[i] - S.prevE[i], err[i + 1] - S.prevE[i + 1]));
      if (name === 'output') { let m = 0; for (let i = 0; i < truth.length; i += 2) m += Math.hypot(err[i], err[i + 1]); (bench.timeline ??= []).push([bench.k, +(m / (truth.length / 2)).toFixed(1), lm ? 1 : 0, +(occ.frac || 0).toFixed(2),
        tracker.rigid ? 1 : 0, tracker.stats.inliers ?? 0, +(tracker.stats.rms ?? 0).toFixed(2), tracker.ignore.reduce((x, y) => x + y, 0),
        lm ? +(STABLE.reduce((acc, idx, i) => acc + Math.hypot(lm[idx].x * W - truth[2 * i], lm[idx].y * H - truth[2 * i + 1]), 0) / STABLE.length).toFixed(1) : -1]); }
      S.prevE = err; S.frames.push(err);
    }
  }
  // how closed the uncovered eye looks: opacity of the drawn lid where that eye really is (flicker = it changing)
  if (demoCover && bench.k >= bench.warm) {
    const [ex, ey] = demoMap(T, ...[0, 1, 2].map((j) => (bench.Leye[0][j] + bench.Leye[1][j]) / 2), R);
    let m = 0, n = 0;
    for (let dy = -6; dy <= 6; dy += 3) for (let dx = -18; dx <= 18; dx += 6) {
      const u = ((ex + dx) / W - occ.rect[0]) / occ.rect[2] * OCC_N | 0, v = ((ey + dy) / H - occ.rect[1]) / occ.rect[3] * OCC_N | 0;
      const e = Math.max(0, Math.min(1, ((occ.mask[v * OCC_N + u] ?? 0) / 255 - occ.lo) / (occ.hi - occ.lo))); m += occ.on ? e : 0; n++;
    }
    const shown = est.output ? state.amount * state.sure : 0;
    (bench.lid ??= []).push([+(shown * (1 - m / n)).toFixed(2), +shown.toFixed(2), +(m / n).toFixed(2), lm ? 1 : 0, tracker.rigid ? 1 : 0, tracker.rigidOk ? 1 : 0, state.unsure ? 1 : 0, tracker.stats.inliers ?? 0, est.output ? bench.timeline.at(-1)?.[1] ?? -1 : -1,
      ...EYE_POINTS.slice(1).flatMap((e) => [e.filter((i) => tracker.visible[i] > 0).length, e.filter((i) => tracker.visible[i] < 0).length])]);
  }
  bench.prevTruth = truth;
  if (++bench.k === bench.warm + bench.N) {
    const O = bench.occ;
    const out = { occlusion: O && { iou: +(O.tp / (O.tp + O.fp + O.fn)).toFixed(3), recall: +(O.tp / (O.tp + O.fn)).toFixed(3),
      precision: +(O.tp / (O.tp + O.fp)).toFixed(3),
      byThreshold: Object.fromEntries(Object.entries(O.th).map(([k, [tp, fp, fn]]) => [k, { iou: +(tp / (tp + fp + fn)).toFixed(3), recall: +(tp / (tp + fn)).toFixed(3), precision: +(tp / (tp + fp)).toFixed(3) }])),
      framesCovered: O.covered, frames: O.frames, segMs: +occ.ms.toFixed(1) }, tstats: tracker.stats, motion: params.get('motion') || 'slow', detector: settings.detector, flow: settings.flow, smooth: settings.smooth, frames: bench.N, trackMs: +trackMs.toFixed(1) };
    for (const [name, S] of Object.entries(bench.sets)) {
      const n = truth.length, mean = new Float64Array(n);
      for (const f of S.frames) for (let i = 0; i < n; i++) mean[i] += f[i] / S.frames.length;
      let se = 0, cnt = 0;
      for (const f of S.frames) for (let i = 0; i < n; i += 2) { se += (f[i] - mean[i]) ** 2 + (f[i + 1] - mean[i + 1]) ** 2; cnt++; }
      const d = S.d.sort((a, b) => a - b);
      out[name] = {
        lag: +(-S.ev / S.vv).toFixed(3),
        wobbleRms: +Math.sqrt(d.reduce((a, b) => a + b * b, 0) / d.length).toFixed(3),
        wobbleP99: d.length ? +d[Math.floor(d.length * 0.99)].toFixed(3) : null,
        errRms: +Math.sqrt(se / cnt).toFixed(3),
        missed: bench.N - S.frames.length,
      };
    }
    out.timeline = bench.timeline; out.lid = bench.lid;
    window.__bench = out; console.log('BENCH', JSON.stringify(out));
  }
}

let lastResult = null, lastPts = null, lastT = performance.now(), fps = 0, trackMs = 0, trackLast = 0;
// A display refresh without a new camera frame usually needs no GPU
// work. Still repaint fades, a newly arrived edit and controls immediately.
const displayed = {};
function loop(t) {
  if (bench) {
    if (window.__bench) return; // done
    t = bench.k * 1000 / 30;     // deterministic simulated 30 fps, independent of how fast the page runs
  }
  // The display often refreshes twice per camera frame. Reuse the *fused*
  // result, including a valid head lock during a detector dropout.
  let pts = lastPts;
  const fresh = dbg?.paused && !dbg.takeStep() ? false : grabFrame(t);
  if (fresh) {
    const t0 = performance.now();
    // synchronous: landmarks belong to exactly this snapshot
    lastResult = settings.detector === 'video' && videoLM ? videoLM.detectForVideo(frameSource, t) : imageLM?.detect(frameSource);
    lastPts = pts = imageLM ? update(lastResult, t) : null;
    trackLast = performance.now() - t0; trackMs += (trackLast - trackMs) * 0.1;

    // segment only while something is (or is about to be) drawn over the eyes
    updateOcclusion(warpCount || state.phase === 'watching' || state.phase === 'generating' ? pts : null);
    if (pts && lastResult?.faceLandmarks?.length && !dropped(t) && (!occ.on || occ.frac < 0.01)
        && (!tracker.wantRigid || FORCE_RIGID)) tracker.remember(ref3d);
    if (occ.on && occ.frac > 0.1) state.occludedAt = t;
    if (bench?.L0) {
      if (demoHand && bench.k >= bench.warm) benchOcclusion(pts);
      benchStep(lastResult?.faceLandmarks?.[0], t);
    }
  }
  else if (dbg?.retune()) updateOcclusion(pts, true); // paused: re-segment the frozen frame with the new settings
  // fade in/out
  const dt = (t - lastT) / 1000; lastT = t;
  fps += (1 / Math.max(dt, 1e-3) - fps) * 0.05;
  state.amount += Math.sign(state.target - state.amount) * Math.min(Math.abs(state.target - state.amount), dt / 0.8);
  state.sure = Math.max(0, Math.min(1, state.sure + (state.unsure ? -dt / 0.2 : dt / 0.3)));
  if (state.amount === 0 && state.target === 0 && state.phase === 'idle') warpCount = 0;
  const mix = state.amount * state.sure;
  const redraw = fresh || debugOn || displayed.pts !== pts || displayed.mix !== mix || displayed.edit !== state.thumb ||
    displayed.view !== settings.view || displayed.mirror !== settings.mirror || displayed.blur !== settings.blur;
  if (redraw) {
    displayed.active = render(pts, fresh);
    displayed.pts = pts; displayed.mix = mix; displayed.edit = state.thumb;
    displayed.view = settings.view; displayed.mirror = settings.mirror; displayed.blur = settings.blur;
  }
  const active = displayed.active;
  maybeReveal(active, t);
  if (dbg) dbg.frame({ pts, fresh, active, t, redraw });
  else { drawOverlay(pts); drawHud(fps); }
  requestAnimationFrame(loop);
}

// Occlusion benchmark (&hand=open&bench=N): the drawn mask (everything but face skin) vs the hand, inside
// the eye band. Recall is the number to watch (what's missing is an eye showing through the hand); hair and glasses in
// the band rightly count as occluders but lower the precision and IoU.
function benchOcclusion(pts) {
  if (!handGT || !pts || !occ.on) return;
  const B = (bench.occ ??= { tp: 0, fp: 0, fn: 0, frames: 0, covered: 0, th: { 50: [0, 0, 0], 100: [0, 0, 0], 140: [0, 0, 0], 180: [0, 0, 0] } });
  let x0 = 1, y0 = 1, x1 = 0, y1 = 0;
  for (let i = 0; i < pts.length; i += 2) { x0 = Math.min(x0, pts[i]); x1 = Math.max(x1, pts[i]); y0 = Math.min(y0, pts[i + 1]); y1 = Math.max(y1, pts[i + 1]); }
  const [rx, ry, rw, rh] = occ.rect;
  const gx = Math.floor(x0 * W), gy = Math.floor(y0 * H), gw = Math.ceil((x1 - x0) * W), gh = Math.ceil((y1 - y0) * H);
  const gt = handGT.getContext('2d').getImageData(gx, gy, gw, gh).data;
  let any = false;
  for (let y = 0; y < gh; y += 2) for (let x = 0; x < gw; x += 2) {
    const u = ((gx + x) / W - rx) / rw, v = ((gy + y) / H - ry) / rh;
    const val = u >= 0 && v >= 0 && u < 1 && v < 1 ? occ.mask[Math.floor(v * OCC_N) * OCC_N + Math.floor(u * OCC_N)] : 0;
    const p = val > 100;
    const g = gt[(y * gw + x) * 4 + 3] > 127;
    for (const [th, c] of Object.entries(B.th)) { const q = val > th; if (q && g) c[0]++; else if (q) c[1]++; else if (g) c[2]++; }
    if (g) any = true;
    if (p && g) B.tp++; else if (p) B.fp++; else if (g) B.fn++;
  }
  B.frames++; if (any) B.covered++;
}

function showError(msg) {
  document.body.classList.remove('loading');
  $('#error').hidden = false; $('#error').textContent = msg;
}

(async function main() {
  try {
    let source = null;
    W = 1280; H = 720;            // until the camera says otherwise
    if (await window.asked) setupGL(); // the about card is up: get everything ready behind it
    await window.begun;           // camera already allowed, or BEGIN pressed on the about card (see index.html)
    begunAt = performance.now();
    if (P) source = setupSource();
    if (!source) { source = setupSource(); setupGL(); } // the graphics are set up while the camera opens
    await source;
    if (canvas.width !== W || canvas.height !== H) resizeTargets();
    cameraAt = performance.now();
    if (debugOn) {
      const { createDebug } = await import('./debug.js');
      dbg = createDebug({
        gl, canvas, overlay, settings, state, tracker, occ, depth, exposure, params, demo, phone, video, OCC_N,
        STABLE, HEAD, TRACK, WEIGHTS, detPx, livePts, holeData, composite, faceMetrics, faceCrop, eyesClosedScore, reset,
        capture: () => $('#capture').click(),
        live: () => ({ W, H, fps, trackMs, trackLast, lastResult, frameSource, warpCount }),
      });
    }
    if (!bench) requestAnimationFrame(loop);  // the camera is on screen (frosted) from here
    setupUI().catch((e) => console.error('ui', e));
    earlyCapture();
    await trackerReady;
    trackerAt = performance.now();
    if (state.phase === 'loading') state.phase = 'idle';
    // 16 MB; fetched while the first edit is being made, so the mask is usually there when the mirror opens
    if (!bench) photoSent.then(loadOcclusion);
    console.info(`tracker ready ${Math.round(trackerAt - cameraAt)} ms after the camera opened`);
    if (demo) {
      const r = imageLM.detect(demoImg).faceLandmarks[0];
      const P = (i) => [r[i].x * demoImg.width, r[i].y * demoImg.height, r[i].z * demoImg.width];
      if (params.get('motion') === 'turn') buildDemoMesh(r);
      demoEyes = { r: [(P(33)[0] + P(133)[0]) / 2, (P(33)[1] + P(133)[1]) / 2], iod: Math.hypot(P(33)[0] - P(263)[0], P(33)[1] - P(263)[1]), cheek: P(50) };
      if (bench) {
        bench.L0 = STABLE.map((i) => P(i)); bench.Leye = [P(263), P(362)];
        if (demoHand) await handImg.decode();
        if (demoHand || params.has('cap')) {
          await Promise.all([capture({ faceLandmarks: [r] }), loadOcclusion()]);
        }
        lastT = 0;
        requestAnimationFrame(loop);
      }
    }
    window.__ecm = { state, settings, tracker, occ, depth, selfOccDiff }; // for debugging / automated screenshots
  } catch (e) {
    console.error(e);
    showError(e.name === 'NotAllowedError' ? 'This mirror needs your camera. Allow camera access and reload.'
      : e.name === 'NotFoundError' ? 'No camera found.' : `Something went wrong: ${e.message}`);
  }
})();
