// Eyes Closed Mirror
// 1. Find the live face with MediaPipe FaceLandmarker, then follow it with the same model on WebGPU (see gpu.js).
// 2. Wait for a forward-facing head with both eyes in view, then close the eyes in one photo, on this device
//    (eyelids.js), or with ?api=true through an image-edit API.
// 3. Find landmarks in the returned image, triangulate the *stable* eye-region landmarks (not the lids).
// 4. Every frame: warp the closed-eye image onto the live face with that mesh, then blend it with the
//    FaceSubstitution clone trick: out = src + blur(live) - blur(src), with both blurs masked to the mesh.
// 5. Occlusion: a segmenter labels the face skin; the eyes are drawn only there, so anything in front stays on top.
// A camera frame is drawn once everything about it is known, from that same frame. It may be late, but never out of step.
import { createLandmarker, createSegmenter, drawSquare, cutFault, capturePose, captureHint, SEG_BODY_SKIN, SEG_FACE_SKIN, SEG_CLOTHES, STABLE, HEAD, WEIGHTS, eyesClosedScore, eyesShut, stableDrift, faceTriangles, bridgePlane, faceNormal, projectLids, EYE_BANDS } from './face.js';
import { createGpuModels } from './gpu.js';
import Delaunator from 'https://cdn.jsdelivr.net/npm/delaunator@5.0.1/+esm';
import { createLive } from './live.js';
import { Progress, TIMES, PAUSE, course, countDownloads } from './progress.js';
import { NoseEdge } from './nose.js';
import { eyeFrame, LiveBrows, photoBrows } from './brows.js';
import { LightWatch, lightOf } from './light.js';
import { Crowd, Company, alike, apart, facing, looks, place, mark, tooLarge, turned } from './people.js';
import { free, letGo } from './memory.js';
import { last as lastVisit, keepNote, again } from './visit.js';
import { veils, disagree, overlap, prints, trust, brightness, EyeCheck, POSE } from './clear.js';
import { PhotoGuard, MUCH, HAND, handShare, sharpness, HOLD } from './photo.js';
import { EyeTemplate, FusedTracker, setWindow, setKeyEps, buildPyramid, registerEdit } from './flow.js';
// phones: smaller optical-flow windows to keep per-frame tracking cheap
const phone = matchMedia('(pointer: coarse)').matches;
if (phone) setWindow(6);

const $ = (s) => document.querySelector(s);
const params = new URLSearchParams(location.search);
const debugOn = params.has('debug') && !['false', '0'].includes(params.get('debug')); // ?debug=true: see debug.js
let dbg = null;
let trace = null, nextCapture = 'initial';
const demo = params.get('demo'); // e.g. ?demo=synthetic-1 uses a test face instead of the camera
// Mark the whole run, including automatic retries and manual captures. This
// works even when the browser strips the query string from the referrer.
const testing = demo || debugOn || params.has('bench') || navigator.webdriver ||
  (params.has('test') && !['false', '0'].includes(params.get('test')));
const captureKind = testing ? 'testing' : 'user-submitted';
// Without ?api=true the page says that no image leaves the device (index.html), so nothing else may turn the API on: no
// saved choice, no other parameter, no failure of the network.
const API = document.body.classList.contains('api');
if (!API) document.body.classList.add('keeps-images'); // shows that sentence
const settings = {
  model: !API ? 'local' : params.get('model') || localStorage.getItem('ecm.model') || 'gpt-image-2.6-flare@low-816',
  view: params.get('view') || 'final', blur: 20, auto: !params.has('bench'), mirror: true,
  hud: params.get('ui') === '1', // settings + HUD hidden by default; double-tap the bottom right corner or press H to show
  pip: false, // the live camera in the top left corner; double-tap there to show
  // Tracking. 'image' = MediaPipe IMAGE mode every frame (no internal smoothing, so no lag; noisy on its own).
  // 'video' = VIDEO mode (MediaPipe smooths landmarks internally, which lags fast motion).
  // flow = lock points to the image with Lucas-Kanade optical flow, detector only corrects drift.
  detector: params.get('detector') || 'image',
  flow: params.get('flow') !== '0',
  smooth: +(params.get('smooth') ?? 0),
  occlusion: params.get('occlusion') !== '0',
  gpu: params.get('gpu') !== '0', // both per-frame models on WebGPU, where that works; ?gpu=0 = all MediaPipe
};
// ?live=1, an experiment: the eyelid network on every frame, without photo, tracker, mesh and hand mask (live.js).
const LIVE = params.get('live') === '1' && !API && settings.gpu;
const LOOK = params.has('test') && params.has('look') && !LIVE; // look.js: every step of the eyes, on this device
let live = null;
// Closed eyes for two people (people.js), as soon as somebody else is there and if this device has the time for it. `two`: right now.
// As long as one person is alone, nothing is different for them. ?people=1: never for two, ?people=2: always, however slow it is.
const PAIRS = params.get('people') !== '1' && !API && !LIVE && !params.has('bench') && !debugOn;
const company = new Company(PAIRS && params.get('people') === '2');
let two = company.two;
// The browser ended the last visit in this tab, most likely because it took too much memory: take less this time. The network that closes the eyes is
// put away after every photo, which costs about half a second for the next one.
const SPARE = !!lastVisit || params.get('spare') === '1';
const WATCHED = debugOn || params.has('stages') || LOOK; // something looks at the pictures of a photo afterwards
let photos = 0, sleeping = null;
// Safari closes the eyes on the CPU: it is one photo, and on an iPhone the live version left an eye open, which may have been
// its GPU (that runs the other two models at the same time). ?test=1 compares the two there and reports the difference.
const SAFARI = navigator.vendor.startsWith('Apple');
const EDIT_MS = { 'gpt-image-2.6-flare@low-816': 4800, 'mai-image-2.7-flash': 9100 };
const progress = new Progress({ network: !API && !LIVE && (SAFARI ? 'cpu' : true), photo: API ? EDIT_MS[settings.model] ?? 6000 : TIMES.photo });
countDownloads(progress);
// Start the tracker while the intro is visible or the camera is opening.
// A detector result from the actual snapshot is required before capture.
let imageLM = null, videoLM = null;
const trackerReady = (async () => {
  const l = await createLandmarker('IMAGE', PAIRS ? 3 : 1);
  l.detect(Object.assign(document.createElement('canvas'), { width: 64, height: 64 })); // the first call compiles shaders
  return (imageLM = l);
})();
trackerReady.catch(() => {});

// MediaPipe finds the face. After that the two models that run on every frame, landmarks and segmenter, run on WebGPU,
// which is quicker and leaves the page free meanwhile. Without WebGPU, MediaPipe does it all.
let gpu = null; // see gpu.js. `gpu.trusted` once it has agreed with MediaPipe on a live frame
async function loadModels() {
  if (shared.loading) return;
  shared.loading = true;
  if (settings.gpu && !gpu) {
    try { gpu = Object.assign(await createGpuModels(LIVE ? { lids: '/models/eyelids.tflite' } : PAIRS ? { people: 2 } : {}), { trusted: false, tries: 0 }); } catch (e) {
      settings.gpu = false; console.info(`models on MediaPipe: ${e.message}`);
    }
  }
  if (!gpu && !shared.seg && settings.occlusion) {
    try { shared.seg = await createSegmenter(); } catch (e) { trace?.note('segmenter-error'); console.warn('occlusion segmenter unavailable', e); }
  }
  shared.loading = false; shared.none = !gpu && !shared.seg;
}
let drops = 0;
function dropGpu(e) {
  console.warn('WebGPU stopped, back to MediaPipe', e);
  trace?.note('webgpu-error');
  if (!gpu.trusted || ++drops > 3) settings.gpu = false; // otherwise it did work here: start it again
  gpu.close(); gpu = null;
  loadModels();
}
// Landmarks for the picture in frameSource, in MediaPipe's form.
async function findFace(t) {
  const last = lastResult?.faceLandmarks?.[0], video = settings.detector === 'video' && videoLM;
  if (gpu?.trusted && last && !video) {
    const own = await gpu.face(frameSource, last), lm = own && believable(own) ? own : null;
    // whether the eyes are open only matters for the next photo
    const asked = debugOn || (state.revealed && (state.phase === 'idle' || state.phase === 'watching'));
    const scores = lm && asked ? await gpu.shapes(lm, W, H) : [];
    if (lm) return { faceLandmarks: [lm], faceBlendshapes: [{ categories: scores.map((score, i) => ({ categoryName: gpu.names[i], score })) }] };
  }
  // Lost, but flow knows where it is: the face model can go on from there, long before the detector finds such a big face again.
  if (gpu?.trusted && !last && !video && tracker.pts && tracker.rigid && tracker.rigidOk) {
    const lm = await gpu.face(frameSource, whereItIs());
    if (lm && nearby(lm, tracker.adrift ? 0.2 : 0.15)) return { faceLandmarks: [lm], faceBlendshapes: [{ categories: [] }] };
  }
  const result = video ? videoLM.detectForVideo(frameSource, t) : imageLM?.detect(frameSource), lm = result?.faceLandmarks?.[0];
  if (!gpu || !lm || video) return result;
  const own = await gpu.face(frameSource, lm);
  if (!gpu.trusted && await agrees(lm, own)) {
    gpu.trusted = true; gpu.names = result.faceBlendshapes[0].categories.map((c) => c.categoryName);
    trace?.note('webgpu'); console.info(`models on WebGPU after ${gpu.tries} frame${gpu.tries > 1 ? 's' : ''}`);
  }
  if (gpu.trusted && !believable(own ?? lm)) return { faceLandmarks: [] };
  return gpu.trusted && own ? { ...result, faceLandmarks: [own] } : result;
}
// All landmarks where the head lock has them, and whether the eyes of a face found there are where they were a frame ago.
const whereItIs = () => Array.from({ length: 468 }, (_, i) => ({ x: tracker.refPts[2 * REF_POS[i]] / W, y: tracker.refPts[2 * REF_POS[i] + 1] / H, z: 0 }));
const corner = (i) => { const k = 2 * REF_POS[i]; return [tracker.pts[k], tracker.pts[k + 1]]; }; // 33 and 263, the outer corners, are among the tracked points
function nearby(lm, far) {
  const a = corner(33), b = corner(263), d = Math.hypot(a[0] - b[0], a[1] - b[1]);
  return [[33, a], [263, b]].every(([i, [x, y]]) => Math.hypot(lm[i].x * W - x, lm[i].y * H - y) < far * d);
}
// With an eye outside the picture the face model squeezes the whole face into the part that can be seen. Flow knows better, as long as it has the face.
function believable(lm) {
  if (!tracker.pts || !tracker.pyr || lastT - state.lastSeen > 5000 || (tracker.rigid && (!tracker.rigidOk || tracker.adrift)) || ![33, 263].some((i) => { const [x, y] = corner(i); return x < 0 || y < 0 || x > W || y > H; })) return true;
  return nearby(lm, 0.15);
}
// A browser can get a shader wrong and not say so. WebGPU takes over once it puts the landmarks where MediaPipe does, and
// finds skin on that face, or a hand in front of it, and something else around it.
async function agrees(lm, own) {
  if (++gpu.tries > 60) throw new Error('its results differ from MediaPipe');
  if (!own || stableDrift(lm, own) > 0.05) return false;
  if (LIVE) return true;
  const [tight, wide] = await (await gpu.masks(frameSource, eyeBand(bandOf(lm)).crops)).read();
  let skin = 0, hand = 0;
  for (const i of [1, 4, 5, 50, 280, 151]) { // nose, cheeks, forehead
    const u = Math.floor((lm[i].x * W - tight.x) / tight.s * OCC_N), v = Math.floor((lm[i].y * H - tight.y) / tight.s * OCC_N), at = v * OCC_N + u;
    if (tight.live[at] < 128) skin++; else if (tight.body[at] > 128) hand++;
  }
  return skin > 0 && skin + hand > 2 && (!wide || [0, OCC_N - 1, OCC_N * (OCC_N - 1), OCC_N * OCC_N - 1].some((i) => wide.live[i] > 128 && (skin > 2 || wide.body[i] < 128)));
}
// Landmarks in a still, from the model that follows the live face: each has its own habits, and they should cancel out.
async function measure(image, lm) {
  try { return (lm && gpu?.trusted && await gpu.face(image, lm)) || lm; } catch { return lm; }
}

// ---------------------------------------------------------------- input source
// Every new camera frame is copied ONCE into `frameSource` (a canvas). Tracking, the face crop and the
// displayed texture all read that same snapshot, so the overlay is always drawn on the exact frame its
// landmarks came from. (Reading the <video> element separately for tracking and for display lets it advance
// to a newer frame in between, which makes the eyes trail the face.) The cost is that the displayed video
// is delayed by the tracking time, which the HUD reports.
let frameSource, frameCtx, video, W, H, demoImg;
const SIZE = demo && params.has('tall') ? [720, 1280] : [1280, 720]; // of the picture of a test person. &tall: as from a phone

// Webcams deliver dark frames for a moment after connecting while auto-exposure ramps up. No still is taken
// until the camera has delivered at least MIN_FRAMES frames AND its brightness has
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
    demoImg = new Image();
    demoImg.src = `/bench/faces/${demo}.jpg`;
    await demoImg.decode();
    if (params.has('demo2')) demoPair = await (await import('/bench/pair.js')).createPair(demoImg, params, () => imageLM);
    [W, H] = SIZE;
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
  exposure.reset();
  W = video.videoWidth; H = video.videoHeight;
  if ('requestVideoFrameCallback' in video) {
    if (rvfcHandle != null) video.cancelVideoFrameCallback(rvfcHandle);
    const onFrame = () => { newVideoFrame = true; rvfcHandle = video.requestVideoFrameCallback(onFrame); };
    rvfcHandle = video.requestVideoFrameCallback(onFrame);
  }
  return stream.getVideoTracks()[0];
}

async function switchCamera(deviceId) {
  await idle(); // the last frame of the old camera
  busy = true;
  try {
    const oldW = W, oldH = H;
    const track = await openCamera(deviceId);
    localStorage.setItem('ecm.camera', track.getSettings().deviceId || deviceId);
    if (W !== oldW || H !== oldH) resizeTargets();
    resetFilters(); newVideoFrame = false; lastResult = null;
  } finally { busy = false; }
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
  if (demo) { if (!bench && params.has('fps') && t - demoAt < 1000 / BENCH_FPS - 3) return false; demoAt = t; newVideoFrame = false; if (demoPair) demoPair.draw(frameCtx, t, W, H); else drawDemo(t); exposure.observe(); return true; }
  // phones rotate: the stream switches between landscape and portrait sizes
  if (video.videoWidth && (video.videoWidth !== W || video.videoHeight !== H)) {
    W = video.videoWidth; H = video.videoHeight;
    trace?.note('resize', { width: W, height: H });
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
// motion=jump: the camera is swung from one place to the next and stops, the way a phone in the hand does. The whole picture
// moves. &jump: how far, in distances between the eyes; &swing: ms it takes; &shutter: ms each row is exposed; &readout: ms from
// the first row to the last; &fps: camera frames a second. All of it known exactly, so the error is too.
const num = (name, or) => +(params.get(name) ?? or);
const JUMP = params.get('motion') === 'jump' && { far: num('jump', 0.8), swing: num('swing', 180), shutter: num('shutter', 16), readout: num('readout', 15), rest: num('rest', 700), eyes: num('eyes', 200) };
// motion=near: the face comes so close that no model finds it any more, moves sideways there, and goes back, again and again. &near: the
// distance between the eyes then, in widths of the picture; &come, &stay, &rest: ms; &aside: how far it moves, and
// &soft: how blurred it is, in % of the distance between the eyes: a camera in a phone can't focus that close
const NEAR = params.get('motion') === 'near' && { near: num('near', 0.8), far: num('far', 0.16), come: num('come', 700), stay: num('stay', 2500), rest: num('rest', 1500), aside: num('aside', 0.3), soft: num('soft', 0) };
function nearAt(t) {
  const { near, far, come, stay, rest, aside } = NEAR, all = 2 * come + stay + rest, k = Math.floor(t / all), u = t - k * all, ease = (v) => { v = Math.max(0, Math.min(1, v)); return v * v * (3 - 2 * v); };
  const e = ease((u - rest) / come) - ease((u - rest - come - stay) / come), d = W * far * (near / far) ** e, s = d / (demoEyes?.iod ?? 300), a = Math.max(0, Math.min(1, (u - rest - come) / stay)) * Math.PI * 4;
  const rot = 0.03 + 0.06 * e * Math.sin(a / 2), x = W / 2 + (k % 2 ? -1 : 1) * e * aside * d * Math.sin(a), y = H * (0.45 + 0.03 * e * Math.sin(a * 0.75)), [mx, my] = demoEyes ? demoEyes.mid.map((v, i) => v - (i ? demoImg.height : demoImg.width) / 2) : [0, 0];
  return { cx: x - s * (Math.cos(rot) * mx - Math.sin(rot) * my), cy: y - s * (Math.sin(rot) * mx + Math.cos(rot) * my), rot, s, k, since: u - rest, d };
}
const BENCH_FPS = num('fps', 30);
function jumpAt(t) {
  const place = (k) => { // where the camera rests after the k-th swing: anywhere, but `far` from the last place and on the screen
    if (k <= 0) return [0, 0, 0];
    const at = (JUMP.places ??= [[0, 0, 0]]);
    while (at.length <= k) {
      const [x, y] = at.at(-1), r = Math.sin(at.length * 127.1) * 43758.5453, u = r - Math.floor(r); let a = u * 2 * Math.PI, to;
      const d = JUMP.far * JUMP.eyes, ok = ([p, q]) => Math.abs(p) < W / 2 - JUMP.eyes && Math.abs(q) < H / 2 - JUMP.eyes * 0.9;
      for (let i = 0; i < 24; i++, a += Math.PI / 12) if (ok(to = [x + d * Math.cos(a), y + d * Math.sin(a)])) break;
      at.push([...to, (u - 0.5) * 0.3]);
    }
    return at[k];
  };
  const k = Math.floor(t / JUMP.rest), u = Math.max(0, Math.min(1, (t - k * JUMP.rest) / JUMP.swing)), e = u * u * (3 - 2 * u), a = place(k - 1), b = place(k);
  const s = JUMP.eyes / (demoEyes?.iod ?? 300);
  return { cx: W / 2 + a[0] + (b[0] - a[0]) * e, cy: H / 2 + a[1] + (b[1] - a[1]) * e, rot: a[2] + (b[2] - a[2]) * e, s, k, since: t - k * JUMP.rest };
}
// Each row of a frame is exposed a little later than the one above it, and for a while: the middle row around the time t.
function drawJump(c, t) {
  const strips = JUMP.readout ? 24 : 1, times = Math.max(1, Math.round(JUMP.shutter / 2)), layer = (JUMP.layer ??= document.createElement('canvas'));
  if (layer.width !== W || layer.height !== H) { layer.width = W; layer.height = H; }
  const x = layer.getContext('2d');
  for (let n = 0; n < strips; n++) {
    x.setTransform(1, 0, 0, 1, 0, 0); x.save(); x.beginPath(); x.rect(0, Math.floor(n * H / strips), W, Math.ceil(H / strips)); x.clip();
    for (let i = 0; i < times; i++) {
      const T = demoTransform(t + JUMP.readout * ((n + 0.5) / strips - 0.5) + JUMP.shutter * ((i + 0.5) / times - 0.5));
      x.globalAlpha = 1 / (i + 1); x.setTransform(1, 0, 0, 1, 0, 0); x.fillStyle = '#ddd'; x.fillRect(0, 0, W, H);
      x.translate(T.cx, T.cy); x.rotate(T.rot); x.scale(T.s, T.s); x.drawImage(demoImg, -demoImg.width / 2, -demoImg.height / 2);
    }
    x.restore();
  }
  c.drawImage(layer, 0, 0);
}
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
  if (JUMP) return jumpAt(t);
  if (NEAR) return nearAt(t);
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
// &hand=most&leave=4&to=down: the hand is there from the start, and after 3 s it is pulled away within 4 s. `to`: down, up, side
const LEAVE = params.has('leave') && { ms: 1000 * params.get('leave'), to: { down: [0.1, 1.1], up: [-0.1, -1.1], side: [-1, 0.15] }[params.get('to') ?? 'down'], from: null };
function drawDemoHand(c, t) {
  if (!handImg?.complete || !demoEyes) return;
  if (LEAVE) {
    LEAVE.from ??= t; const gone = Math.max(0, (t - LEAVE.from - 3000) / LEAVE.ms), w = demoImg.width; if (gone > 1) return;
    c.translate(w * (LEAVE.to[0] * gone + 0.004 * Math.sin(t / 110)), w * (LEAVE.to[1] * gone + 0.004 * Math.sin(t / 170)));
    if (demoCover) c.drawImage(handImg, 0, 0, w, demoImg.height);
    else { const h = 2.4 * demoEyes.iod, v = h * handImg.width / handImg.height; c.drawImage(handImg, demoEyes.r[0] + 0.35 * demoEyes.iod - v / 2, demoEyes.r[1] - 0.45 * h, v, h); }
    return;
  }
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
// &light=FILE&at=6&within=0.3&back=12: from 6 s on the test person is in other light, for 0.3 s both are mixed, and from 12 s it is
// the old light again. FILE: the same picture in other light, in bench/faces. For bench/light.mjs
const demoLight = params.has('light') && { img: Object.assign(new Image(), { src: `/bench/faces/${params.get('light')}` }), at: 1000 * params.get('at'), within: 1000 * (params.get('within') ?? 0.3), back: 1000 * (params.get('back') ?? 1e6) };
function drawDemoLight(c, t) {
  if (!demoLight || !demoLight.img.naturalWidth) return;
  const u = (at) => Math.max(0, Math.min(1, (t - at) / demoLight.within)), k = u(demoLight.at) - u(demoLight.back);
  if (k > 0) { c.globalAlpha = k; c.drawImage(demoLight.img, 0, 0, demoImg.width, demoImg.height); c.globalAlpha = 1; }
}
// &demo=A&demo2=B&scene=cross: two test people at once (bench/pair.js, only on the development server)
let demoPair = null, demoAt = 0;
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
  if (JUMP) drawJump(c, t);
  else if (turn) { drawDemoMesh(T); c.save(); toFace(c); drawDemoHand(c, t); c.restore(); }
  else { c.save(); toFace(c); if (NEAR?.soft) c.filter = `blur(${(NEAR.soft / 100 * W * NEAR.near * ((T.d / W - NEAR.far) / (NEAR.near - NEAR.far))).toFixed(1)}px)`; c.drawImage(demoImg, 0, 0); c.filter = 'none'; drawDemoLight(c, t); drawDemoHand(c, t); c.restore(); }
  if (demoHand && (bench || LEAVE)) {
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
// The last pass fills the whole canvas: smooth edges and depth would only be 28 MB for nothing
const gl = canvas.getContext('webgl2', { premultipliedAlpha: false, preserveDrawingBuffer: !!demo, antialias: false, depth: false });
// phones drop WebGL contexts under memory pressure; everything here is cheap to rebuild, so just start over
canvas.addEventListener('webglcontextlost', (e) => e.preventDefault());
canvas.addEventListener('webglcontextrestored', again);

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
in vec2 aPos; in vec2 aTex; in float aW; out vec2 vTex; out float vW;
void main() { vTex = aTex; vW = aW; gl_Position = vec4(aPos * 2.0 - 1.0, 0.0, 1.0); }`;
// Keep the mesh feather and clone sampling mask independent. Never sample
// the live iris for the colour correction, even when the detector blinks.
// Each eye is an ellipse in pixel space oriented along its tracked corners.
const FS_WARP = `#version 300 es
precision highp float; in vec2 vTex; in float vW;
uniform sampler2D uSrc; uniform vec4 uLeft, uRight, uNose, uArc, uPhotoLeft, uPhotoRight; uniform float uTurn;
uniform vec2 uAspect;
// Where the brows begin (brows.js), for the left and the right eye: here, in the photo, and where the eyes are in the photo
uniform vec4 uBrowLeft, uBrowRight, uHairLeft, uHairRight, uFrameLeft, uFrameRight; uniform vec2 uSize, uLift;
float edgeAt(vec3 c, float u) { u = clamp(u, -0.8, 0.8); return c.x + u * (c.y + u * c.z); }
vec2 inEye(vec2 p, vec4 eye, float aspect) { p -= eye.xy; return vec2(dot(p, eye.zw), dot(p, vec2(eye.w, -eye.z)) * aspect); } // u, h
layout(location = 0) out vec4 o;
layout(location = 1) out float skin;
float eyeRadiusSquared(vec4 eye, float aspect) {
  vec2 p = gl_FragCoord.xy - eye.xy;
  vec2 q = vec2(dot(p, eye.zw), dot(p, vec2(-eye.w, eye.z)) * aspect) / vec2(0.61, 0.28);
  return dot(q, q);
}
void main() {
  float left = eyeRadiusSquared(uLeft, uAspect.y), right = eyeRadiusSquared(uRight, uAspect.x);
  // The nose covers the far eye up to an arc along it (nose.js). Positive distance points away from the nose.
  float visible = 1.0;
  vec2 from = vTex;
  if ((uTurn > 0.0 && left < right) || (uTurn < 0.0 && right < left)) {
    float s = dot(gl_FragCoord.xy, vec2(-uNose.y, uNose.x) * sign(uTurn)) - uArc.x;
    float d = dot(gl_FragCoord.xy, uNose.xy) - uNose.z - uArc.y - s * (uArc.z + s * uArc.w);
    d /= length(vec2(1.0, uArc.z + 2.0 * s * uArc.w));
    visible = mix(1.0, smoothstep(-uNose.w, uNose.w, d + 0.5 * uNose.w), abs(uTurn));
    // The mesh is flatter than a face, so some of the photo's nose comes out beyond the edge of the real one. Continue
    // the skin next to the inner corner instead.
    vec4 photo = left < right ? uPhotoLeft : uPhotoRight;
    from -= photo.zw / dot(photo.zw, photo.zw) * abs(uTurn) * max(0.0, dot(vTex - photo.xy, photo.zw) - 0.62);
  }
  // No eyebrow from the photo: above its edge, continue the skin below it.
  vec4 eye = left < right ? uLeft : uRight, frame = left < right ? uFrameLeft : uFrameRight, hair = left < right ? uHairLeft : uHairRight;
  vec2 at = inEye(from * uSize, frame, hair.w); float made = max(0.0, at.y - edgeAt(hair.xyz, at.x));
  from += vec2(-frame.w, frame.z) / dot(frame.zw, frame.zw) * (made + min(0.35 * made, 0.08)) / hair.w / uSize;
  // And the one in the camera picture stays as it is: be gone before it begins.
  at = inEye(gl_FragCoord.xy, eye, left < right ? uAspect.y : uAspect.x); vec4 brow = left < right ? uBrowLeft : uBrowRight;
  float edge = edgeAt(brow.xyz, at.x), free = 1.0 - smoothstep(edge - brow.w, edge, at.y);
  // Fade the edit into the live brow and cheek even where the mesh
  // compresses the outer strip to a few pixels.
  float radius2 = min(left, right);
  float feather = min(vW, 1.0 - smoothstep(0.85, 2.7, radius2));
  // End the fade sooner on the nose-facing side of each inner corner.
  float medial = left < right ? dot(uLeft.xy - gl_FragCoord.xy, uLeft.zw)
                             : dot(gl_FragCoord.xy - uRight.xy, uRight.zw);
  feather = min(min(feather, free), 1.0 - smoothstep(0.48, 0.76, medial));
  o = vec4(texture(uSrc, from).rgb, visible > 0.0 ? 0.5 + 0.5 * feather * visible : 0.0);
  // Brightness and color are compared on skin only, and less where the photo's was made up.
  skin = visible * smoothstep(0.8, 1.2, radius2) * (1.0 - smoothstep(edge - 0.08, edge - 0.02, at.y + (left < right ? uLift.y : uLift.x))) * (1.0 - 0.9 * smoothstep(0.0, 0.1, made));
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
  // When it gets brighter, only what is clearly darker than the skin follows: lashes would turn grey otherwise.
  vec3 most = 1.0 + 0.4 * smoothstep(0.05, 0.15, sb.rgb - w.rgb);
  vec3 gain = min(most, (db.rgb + 0.04) / (sb.rgb + 0.04));
  // A brighter, less saturated skin sample also indicates veiling glare.
  // Compress the contrast of the lashes along with the surrounding face.
  float lift = dot(db.rgb - sb.rgb, vec3(0.299, 0.587, 0.114));
  float chroma = length(sb.rg - sb.gb);
  float veil = smoothstep(0.03, 0.21, lift)
    * clamp((chroma - length(db.rg - db.gb)) / max(chroma, 0.065), 0.0, 1.0);
  vec3 relit = db.rgb + (w.rgb - sb.rgb) * gain * (1.0 - 0.5 * veil);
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
function fbo(w, h) {
  const tex = texture(w, h), fb = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  return { tex, fb, w, h };
}

function pairedTarget(w, h, mask = false) {
  const target = fbo(w, h);
  target.second = texture();
  gl.texImage2D(gl.TEXTURE_2D, 0, mask ? gl.R8 : gl.RGBA, w, h, 0, mask ? gl.RED : gl.RGBA, gl.UNSIGNED_BYTE, null);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, target.second, 0);
  gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
  return target;
}

let holeData = [new Float32Array(4), new Float32Array(4)];
// A photo with closed eyes: its texture, the mesh on it, the middle of each eye and towards the inner corner (0.5 there), which
// way the face looks in it, and the light it was taken in (light.js).
let lids = null;
let fading = null; // the one it replaces, as long as that takes: { from, since, k }
const FADE = 350;  // ms
let earlier = []; // photos of the same visitor in other light: whoever turns back to the window gets the old one back
function forget(photo) { if (photo && !photo.saved) gl.deleteTexture(photo.tex); }
// Whoever leaves and comes back gets their own closed eyes again at once, without a new photo. Like everything about a face this is only kept in
// this page, and for a minute.
let album = []; // { photo, light, looks, looked, at }
// `same`: none of 4,095 pairs of different people is this much alike. The same person is when they look the same way as before, with the same expression; otherwise
// they wait for a new photo like everybody else. `lead`: more than anybody else here
const ALBUM = { people: SPARE ? 1 : 3, ms: 60000, same: 0.95, lead: 0.1 };
function drop(a) { a.photo.saved = false; forget(a.photo); return false; }
function putAway() { // the closed eyes of whoever was here
  if (!PAIRS || state.phase !== 'ready' || state.makeshift || !lids?.light || !state.looks) return;
  album = album.filter((a) => alike(a.looks, state.looks) < ALBUM.same || drop(a)); while (album.length >= ALBUM.people) drop(album.shift());
  album.push({ photo: lids, light: lids.light, looks: state.looks, looked: state.looked, at: performance.now() }); lids.saved = true; lids = null; warpCount = 0;
}
// Is this somebody who was here a moment ago? Two pictures in a row have to say so.
function recall(lm, t) {
  album = album.filter((a) => t - a.at < ALBUM.ms || drop(a)); if (!album.length || t < state.askAt) return false;
  state.askAt = t + 50; const way = facing(lm, W, H), now = looks(frameSource, lm, W, H), other = two && crowd.slots[1 - me].looks;
  const like = album.map((a) => (turned(way, a.looked) < 0.5 ? alike(now, a.looks) : 0)), v = Math.max(...like), a = album[like.indexOf(v)], next = Math.max(0, ...like.filter((_, i) => album[i] !== a), other ? alike(now, other) : 0);
  const sure = v >= ALBUM.same && v > next + ALBUM.lead, twice = sure && state.guess === a; state.guess = sure ? a : null; if (!twice) return false;
  album.splice(album.indexOf(a), 1); a.photo.saved = false; a.photo.light = a.light; setLids(a.photo); light.back(a.light, t); state.guess = null; guard.reset();
  Object.assign(state, { phase: 'ready', target: 1, message: '', looks: a.looks, looked: a.looked, makeshift: true, hurry: true }); // a new photo replaces it, in case it is somebody else after all
  if (two) crowd.met(me, a.looks);
  return true;
}
function setLids(photo) {
  if (earlier.includes(photo)) earlier.splice(earlier.indexOf(photo), 1);
  if (fading) { retire(fading.from); fading = null; }
  if (lids && warpCount && state.amount * state.sure > 0 && !bench) fading = { from: lids, since: null, k: 0 }; else retire(lids);
  lids = photo; eyeCheck.reset(); warpCount = photo.tri.length; state.triangles = Array.from(photo.tri);
}
// `light` is null if it must not come back: it has a hand in it, or it is of the visitor before.
function retire(photo) {
  if (photo?.light) { earlier.push(photo); if (earlier.length > (SPARE ? 1 : 2)) forget(earlier.shift()); } else forget(photo);
}
const eyeAspect = new Float32Array(2);
let P, quadVao, warpVao, warpPosBuf, warpTexBuf, warpIdxBuf, warpCount = 0;
let camTex, warpFbo, blurA, blurB, occTex;
function setupGL() {
  P = { warp: compile(VS_WARP, FS_WARP), blur: compile(VS_QUAD, FS_BLUR), comp: compile(VS_QUAD, FS_COMP) };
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
  gl.bindVertexArray(null);

  camTex = texture();
  occTex = texture();
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, OCC_N, OCC_N, 0, gl.RED, gl.UNSIGNED_BYTE, null);
  resizeTargets();
}

// (Re)allocate everything sized to the camera; called again when switching to a camera with another resolution.
function resizeTargets() {
  for (const f of [warpFbo, blurA, blurB]) if (f) {
    gl.deleteFramebuffer(f.fb); gl.deleteTexture(f.tex);
    if (f.second) gl.deleteTexture(f.second);
  }
  canvas.width = W; canvas.height = H;
  overlay.width = W; overlay.height = H;
  if (frameSource) { frameSource.width = W; frameSource.height = H; }
  gl.bindTexture(gl.TEXTURE_2D, camTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, W, H, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  warpFbo = pairedTarget(W, H, true);
  const bw = W >> 1, bh = H >> 1; // low frequencies only: half resolution is plenty
  blurA = pairedTarget(bw, bh); blurB = pairedTarget(bw, bh);
}

function bindTex(unit, tex, prog, name) { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, tex); gl.uniform1i(prog.u[name], unit); }
function bindOcc(unit, prog) {
  bindTex(unit, occTex, prog, 'uOcc');
  gl.uniform4fv(prog.u.uOccRect, occ.rect); gl.uniform1f(prog.u.uOccOn, occ.on && !occ.off ? 1 : 0); // off: see look.js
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
function updateHoles(pts, brows) {
  EYE_BANDS.forEach((_, side) => {
    // A head turn foreshortens the corner span but leaves the vertical
    // aperture largely intact. Use the 3D span for the vertical feather.
    // The middle is a little towards the brow to include the upper lid crease.
    const eye = eyeFrame(pts, side, W, H, depth.eyeZ[side], holeData[side]);
    eyeAspect[side] = eye.aspect; depth.brows.at(pts, side, W, H, eye, brows[side]);
  });
}

// `over`: only around these eyes, on top of what is there already
function render(livePts, freshFrame, over) {
  if (freshFrame) {
    gl.bindTexture(gl.TEXTURE_2D, camTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, frameSource);
  }
  if (live && gpu) return live.draw(camTex, W, H, settings.mirror, settings.view === 'final' ? 1 : 0);

  const active = livePts && warpCount && state.amount * state.sure > 0, view = SHADER_VIEW[settings.view] ?? 0;
  if (over && !active) return active;
  around = over ? livePts : null;
  // From one photo to the next: the finished picture with the old one, and over it the finished picture with the new one.
  // Both cover the same place, so the open eyes never show through in between.
  if (active && fading) {
    drawLids(fading.from, projectedBefore, active); composite(view, active);
  }
  drawLids(lids, livePts, active);
  if (active && fading) { gl.enable(gl.BLEND); gl.blendColor(0, 0, 0, fading.k); gl.blendFunc(gl.CONSTANT_ALPHA, gl.ONE_MINUS_CONSTANT_ALPHA); }
  composite(view, active);
  gl.disable(gl.BLEND); around = null;
  return active;
}
let around = null;
let loaded = null; // the photo whose mesh is in the buffers
function drawLids(photo, livePts, active) {
  gl.bindFramebuffer(gl.FRAMEBUFFER, warpFbo.fb); gl.viewport(0, 0, W, H);
  gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
  if (active) {
    gl.useProgram(P.warp.p); gl.bindVertexArray(warpVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, warpPosBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, livePts);
    if (loaded !== photo) {
      gl.bindBuffer(gl.ARRAY_BUFFER, warpTexBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, photo.pts);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, photo.tri, gl.DYNAMIC_DRAW); loaded = photo;
    }
    bindTex(0, photo.tex, P.warp, 'uSrc');
    updateHoles(livePts, photo.brows);
    gl.uniform2fv(P.warp.u.uAspect, eyeAspect);
    gl.uniform4fv(P.warp.u.uBrowRight, depth.brows.edge[0]); gl.uniform4fv(P.warp.u.uBrowLeft, depth.brows.edge[1]); gl.uniform2fv(P.warp.u.uSize, photo.size); gl.uniform2fv(P.warp.u.uLift, depth.brows.lift);
    photo.brows.forEach((v, side) => { const n = side ? 'Left' : 'Right'; gl.uniform4f(P.warp.u['uHair' + n], ...v.edge, v.aspect); gl.uniform4fv(P.warp.u['uFrame' + n], v.frame); });
    gl.uniform4fv(P.warp.u.uNose, depth.across); gl.uniform4fv(P.warp.u.uArc, depth.along);
    gl.uniform1f(P.warp.u.uTurn, depth.off ? 0 : depth.turn);
    gl.uniform4fv(P.warp.u.uRight, holeData[0]); gl.uniform4fv(P.warp.u.uLeft, holeData[1]);
    gl.uniform4fv(P.warp.u.uPhotoRight, photo.eyes[0]); gl.uniform4fv(P.warp.u.uPhotoLeft, photo.eyes[1]);
    // Delaunator emits clockwise triangles in the offscreen coordinate
    // system. Reject the back of the mesh as it turns past the silhouette.
    gl.enable(gl.CULL_FACE);
    gl.frontFace(gl.CW);
    gl.drawElements(gl.TRIANGLES, photo.tri.length, gl.UNSIGNED_SHORT, 0);
    gl.disable(gl.CULL_FACE);
    gl.frontFace(gl.CCW);
    maskedBlur(livePts);
  }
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
  if (around) {
    let x0 = 1, x1 = 0, y0 = 1, y1 = 0; for (let i = 0; i < around.length; i += 2) { x0 = Math.min(x0, around[i]); x1 = Math.max(x1, around[i]); y0 = Math.min(y0, around[i + 1]); y1 = Math.max(y1, around[i + 1]); }
    if (settings.mirror) [x0, x1] = [1 - x1, 1 - x0];
    const l = Math.floor(x0 * W) - 2, b = Math.floor((1 - y1) * H) - 2;
    gl.enable(gl.SCISSOR_TEST); gl.scissor(l, b, Math.ceil(x1 * W) + 2 - l, Math.ceil((1 - y0) * H) + 2 - b);
  }
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  if (around) gl.disable(gl.SCISSOR_TEST);
}

// ---------------------------------------------------------------- occlusion (anything in front of the eyes)
// Each tracked frame, two square crops around the eye band are segmented at the model's native 256x256, and a pixel
// counts as hand or sleeve when either says so. The wide crop (3.2x the band's width) shows the model the whole hand and
// arm, without which it calls a finger face skin, above all when it is blurred by motion. The tight one (1.6x) keeps
// the detail: ~2-3 camera px per mask px. On photos of a finger over an eye with blur, motion and dim light, the tight
// crop alone finds 70% of the finger, the wide one 77%, both together 83%. Both are of the frame being drawn: taking turns
// saves time, but then half of the evidence is about where the hand was.
const OCC_N = 256;
let occ = {
  seg: null, // MediaPipe's segmenter, when WebGPU isn't doing it
  get ready() { return !!(gpu?.trusted || this.seg); },
  loading: false, none: false, on: false, rect: new Float32Array([0, 0, 1, 1]), frac: 0, ms: 0, last: 0,
  tight: +(params.get('occcrop') ?? 1.6), wide: +(params.get('occwide') ?? 3.2), // crop sizes; wide 0 = off
  lo: 0.25, hi: 0.6, // where the mask's edge sits (smoothstep on 1 - face skin)
  layers: {},        // tight / wide: the segmentation of each crop
  buf: new Uint8Array(OCC_N * OCC_N),  // hand or sleeve: steers the tracker and holds off captures
  cloth: new Uint8Array(OCC_N * OCC_N), // not 0 where that is more cloth than skin
  mask: new Uint8Array(OCC_N * OCC_N), // everything but face skin: where the live frame is kept
};
const shared = occ; // with the models
// The part of the picture the mesh covers, and the squares around it to segment ({ x, y, s } in frame px).
const bandOf = (lm) => STABLE.flatMap((i) => [lm[i].x, lm[i].y]);
function eyeBand(pts) {
  let x0 = 1, y0 = 1, x1 = 0, y1 = 0;
  for (let i = 0; i < pts.length; i += 2) {
    x0 = Math.min(x0, pts[i]); x1 = Math.max(x1, pts[i]); y0 = Math.min(y0, pts[i + 1]); y1 = Math.max(y1, pts[i + 1]);
  }
  const size = Math.max((x1 - x0) * W, (y1 - y0) * H), cx = (x0 + x1) / 2 * W, cy = (y0 + y1) / 2 * H;
  const s = size * occ.tight, crops = [{ x: cx - s / 2, y: cy - s / 2, s }];
  if (occ.wide) {
    // slid back inside the frame where it fits, so the model sees picture instead of padding
    const w = size * occ.wide, fit = (c, limit) => (w > limit ? (limit - w) / 2 : Math.max(0, Math.min(limit - w, c - w / 2)));
    crops.push({ x: fit(cx, W), y: fit(cy, H), s: w });
  }
  return { x0, y0, x1, y1, crops };
}
// Segment the picture in frameSource around these points. `early`: crops the GPU was given before the points were final.
// They do unless the points ended up somewhere else.
async function segment(pts, early) {
  const who = me;
  const { crops } = eyeBand(pts);
  if (!gpu?.trusted) return occ.seg ? crops.map((c, i) => segmentCrop(c, i)) : null;
  const [a] = early?.rects ?? [], [b] = crops;
  const fits = a && Math.hypot(a.x - b.x + (a.s - b.s) / 2, a.y - b.y + (a.s - b.s) / 2) < 0.1 * b.s && Math.abs(a.s / b.s - 1) < 0.2;
  return (fits ? early : await gpu.masks(frameSource, crops, debugOn, who)).read();
}
// One crop with MediaPipe, in the same form as gpu.js: 0-255 for not face skin (live) and for hand or sleeve (body).
const cropLayers = [];
function segmentCrop({ x, y, s }, i, frame = frameSource) {
  const L = (cropLayers[i] ??= {
    canvas: Object.assign(document.createElement('canvas'), { width: OCC_N, height: OCC_N }),
    live: new Uint8Array(OCC_N * OCC_N), body: new Uint8Array(OCC_N * OCC_N), cloth: new Uint8Array(OCC_N * OCC_N),
  });
  L.ctx ??= L.canvas.getContext('2d', { alpha: false });
  L.ctx.fillStyle = '#808080'; L.ctx.fillRect(0, 0, OCC_N, OCC_N);
  drawSquare(L.ctx, frame, x, y, s, OCC_N);
  const r = occ.seg.segment(L.canvas), get = (c) => r.confidenceMasks[c].getAsFloat32Array();
  const body = get(SEG_BODY_SKIN), clothes = get(SEG_CLOTHES), face = get(SEG_FACE_SKIN);
  for (let i = 0; i < L.live.length; i++) { L.body[i] = 255 * Math.min(1, body[i] + clothes[i]); L.cloth[i] = 255 * clothes[i]; L.live[i] = 255 * Math.max(0, Math.min(1, 1 - face[i])); }
  if (debugOn) L.classes = r.confidenceMasks.map((c) => c.getAsFloat32Array().slice());
  r.close?.(); for (const v of [body, clothes, face]) free(v);
  return Object.assign(L, { x, y, s });
}
// Fuse both crops on the tight grid. Keep the stronger hand prediction.
const resampleRow = { i: new Int32Array(OCC_N), f: new Float32Array(OCC_N) };
// `band` [x0, y0, x1, y1] in px: the middle of the face.
function mergeLayers({ tight, wide }, band) {
  occ.buf.set(tight.body); occ.mask.set(tight.live);
  if (!wide) { for (let o = 0; o < occ.cloth.length; o++) occ.cloth[o] = 2 * tight.cloth[o] > tight.body[o] ? 255 : 0; return; }
  const [ka, kb] = trust([tight, wide], OCC_N, band, tracker.pyr ? brightness(tracker.pyr, band) : 255);
  const { live, body, cloth } = wide, { i: xi, f: xf } = resampleRow, k = tight.s / wide.s, max = OCC_N - 1.001;
  const at = (from, to, u) => Math.max(0, Math.min(max, (from - to) / wide.s * OCC_N + (u + 0.5) * k - 0.5));
  for (let u = 0; u < OCC_N; u++) { const v = at(tight.x, wide.x, u); xi[u] = v; xf[u] = v - xi[u]; }
  for (let j = 0, o = 0; j < OCC_N; j++) {
    const v = at(tight.y, wide.y, j), r = (v | 0) * OCC_N, fy = v - (v | 0);
    for (let u = 0; u < OCC_N; u++, o++) {
      const a = r + xi[u], fx = xf[u], w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
      const m = live[a] * w00 + live[a + 1] * w10 + live[a + OCC_N] * w01 + live[a + OCC_N + 1] * w11;
      const b = body[a] * w00 + body[a + 1] * w10 + body[a + OCC_N] * w01 + body[a + OCC_N + 1] * w11;
      // Hair-like shadows often affect only one crop. Require agreement
      // for those, keeping either crop's evidence of a finger or sleeve.
      // Give ambiguous hand boundaries a soft safety margin. Keep the
      // original probabilities in buf for pose fitting and capture.
      occ.mask[o] = Math.min(255, Math.max(1.4 * Math.max(occ.buf[o], b), ka * occ.mask[o] + kb * m));
      const c = cloth[a] * w00 + cloth[a + 1] * w10 + cloth[a + OCC_N] * w01 + cloth[a + OCC_N + 1] * w11, most = Math.max(tight.cloth[o], c);
      occ.cloth[o] = most > Math.max(tight.body[o] - tight.cloth[o], b - c) ? 255 : 0; // more cloth than skin
      if (b > occ.buf[o]) occ.buf[o] = b;
    }
  }
}
let eyeTemplates = [new EyeTemplate(), new EyeTemplate()];
// `layers`: the crops of this frame, or null when there is no mask to be had.
function updateOcclusion(pts, layers) {
  if (!pts || !layers) {
    occ.on = false; occ.layers = {};
    for (const eye of eyeTemplates) eye.reset();
    return;
  }
  // After a large relock the per-pixel history describes another part of
  // the image. Keep the learned eyes.
  if (tracker.rigid && tracker.source === 'detector' && tracker.farDet >= 2) for (const eye of eyeTemplates) eye.previous = false;
  const { x0, y0, x1, y1 } = eyeBand(pts), [{ x, y, s }] = layers;
  if (!WATCHED && occ.layers.tight?.bytes !== layers[0].bytes) free(occ.layers.tight?.bytes);
  occ.layers = { tight: layers[0], wide: layers[1] };
  mergeLayers(occ.layers, [x0 * W, y0 * H, x1 * W, y1 * H]);
  const other = two && crowd.before(me); // the face of somebody in front of this one is no place for these eyes
  if (other) { for (const m of [occ.mask, occ.buf]) mark(m, OCC_N, other, W, H, x, y, s); mark(occ.cloth, OCC_N, other, W, H, x, y, s, 0); }
  // share of the eye band's bounding box that is covered (gates captures, extends the face-lost grace)
  const toM = (v, c0) => Math.max(0, Math.min(OCC_N - 1, Math.round((v - c0) / s * OCC_N)));
  const bx0 = toM(x0 * W, x), bx1 = toM(x1 * W, x), by0 = toM(y0 * H, y), by1 = toM(y1 * H, y);
  let n = 0, tot = 0;
  for (let j = by0; j <= by1; j += 2) for (let i = bx0; i <= bx1; i += 2) { tot++; if (occ.buf[j * OCC_N + i] > 127) n++; }
  if (tracker.pyr) EYE_BANDS.forEach(([a, b], side) => {
    eyeTemplates[side].refine(tracker.pyr, pts[2 * a] * W, pts[2 * a + 1] * H, pts[2 * b] * W, pts[2 * b + 1] * H,
      occ.mask, occ.buf, x, y, s / OCC_N, OCC_N, !tracker.rigid || tracker.rigidOk,
      tracker.rigid && tracker.source === 'holding' && tracker.coast > 3);
  });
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
let filters = STABLE.map(() => [new OneEuro(), new OneEuro()]);
let livePts = new Float32Array(STABLE.length * 2);
let projected = new Float32Array(livePts.length), projectedBefore = new Float32Array(livePts.length); // for the photo, and for the one before
// Only the eye band and head anchors are tracked. Project the rest of the
// mesh as well so the nose can occlude a turned face.
const TRACK = [...STABLE, ...HEAD];
const REF = [...TRACK, ...Array.from({ length: 468 }, (_, i) => i).filter((i) => !TRACK.includes(i))];
const REF_POS = new Int32Array(468); for (let i = 0; i < 468; i++) REF_POS[i] = REF.indexOf(i);
const detPx = new Float32Array(TRACK.length * 2);
let ref3d = { xy: new Float32Array(REF.length * 2), z: new Float32Array(REF.length) };
let tracker = new FusedTracker(TRACK.length, STABLE.length, REF.length);
tracker.eyes = eyeTemplates;
if (params.get('rigid') === '0') tracker.rigidOn = false;
if (params.get('rigid') === '2d') tracker.head.planar = true;
if (params.has('keyeps')) setKeyEps(+params.get('keyeps'));
if (params.has('maxrms')) tracker.maxRms = +params.get('maxrms');
if (params.has('search')) tracker.search = +params.get('search');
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
let ghX = new Float32Array(STABLE.length * 2), ghV = new Float32Array(STABLE.length * 2);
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
  tracker.eyeCover = occ.on ? occ.frac : 0;
  tracker.covers = occ.on && occ.frac > 0 ? (x, y) => { const d = 0.04 * OCC_N, u = (x / W - occ.rect[0]) / occ.rect[2] * OCC_N, v = (y / H - occ.rect[1]) / occ.rect[3] * OCC_N; return [[-d, 0], [d, 0], [0, -d], [0, d]].some(([a, b]) => { const i = Math.floor(u + a), j = Math.floor(v + b); return i >= 0 && j >= 0 && i < OCC_N && j < OCC_N && occ.buf[j * OCC_N + i] > 100; }); } : null;
  const px = tracker.update(frameCtx, W, H, lm ? detPx : null, settings.flow);
  if (!px) { depth.turn = 0; return null; }
  for (let i = 0; i < STABLE.length; i++) {
    if (tracker.rigid && (tracker.source === 'detector' || tracker.source === 'eye')) {
      // A fresh pose after a dropout tells us nothing about its velocity.
      for (let k = 2 * i; k < 2 * i + 2; k++) { ghX[k] = px[k]; ghV[k] = 0; }
    } else if (tracker.rigid && GH_A < 1) {
      const k = 2 * i, rx = px[k] - (ghX[k] + ghV[k]), ry = px[k + 1] - (ghX[k + 1] + ghV[k + 1]);
      const e = Math.hypot(rx, ry) / GH_SIGMA, a = GH_A + (1 - GH_A) * (1 - Math.exp(-0.5 * e * e));
      for (const [j, r] of [[k, rx], [k + 1, ry]]) { const pred = ghX[j] + ghV[j]; ghX[j] = pred + a * r; ghV[j] += GH_B * r; }
    } else {
      for (let k = 2 * i; k < 2 * i + 2; k++) { ghV[k] = tracker.age && tracker.stats.alpha !== 1 ? px[k] - ghX[k] : 0; ghX[k] = px[k]; }
    }
    livePts[i * 2] = filters[i][0].filter(ghX[i * 2], t) / W;
    livePts[i * 2 + 1] = filters[i][1].filter(ghX[i * 2 + 1], t) / H;
  }
  updateDepth(t);
  if (lm) depth.brows.lids(lm, W, H);
  const v = tracker.pyr, g = v?.levels[0], [c0, c1] = EYE_BANDS[0], d = 0.04 * Math.hypot((livePts[2 * c0] - livePts[2 * c1]) * W, (livePts[2 * c0 + 1] - livePts[2 * c1 + 1]) * H);
  const at = (x, y) => { const i = Math.floor((x / W - occ.rect[0]) / occ.rect[2] * OCC_N), j = Math.floor((y / H - occ.rect[1]) / occ.rect[3] * OCC_N); return i >= 0 && j >= 0 && i < OCC_N && j < OCC_N && occ.buf[j * OCC_N + i] > 100; };
  depth.brows.look(g && lids ? { data: g.data, w: g.w, h: g.h, x0: v.x0, y0: v.y0, covered: occ.on && occ.frac > 0 ? (x, y) => at(x - d, y) || at(x + d, y) || at(x, y - d) || at(x, y + d) : null } : null, lm, livePts, W, H, depth.eyeZ, t);
  return livePts;
}

// The fitted eye band already includes the ridge. Use its filtered position
// so the silhouette stays registered through detector dropouts and hand motion.
// Estimate bridge width and head turn from the same 3D pose as the eyes.
let depth = { off: params.get('selfocc') === '0', turn: 0, bridge: new Float32Array(4), across: new Float32Array(4), along: new Float32Array(4), eyeZ: new Float32Array(2), brows: new LiveBrows(), tri: null };
if (debugOn) faceTriangles().then((t) => { depth.tri = t; }, (e) => console.warn('face mesh unavailable', e));
const NO_NORMAL = [0, 0];
let nose = new NoseEdge();
const RIDGE = REF_POS[168];
const BRIDGE_R = REF_POS[193], BRIDGE_L = REF_POS[417];
function updateDepth(t) {
  // Without a detection or a head lock, ref3d retains the last measured
  // depth while the ridge itself continues to move with optical flow.
  const pose = tracker.rigid && tracker.head.valid;
  const z = i => pose ? tracker.head.depth(i) : ref3d.z[i];
  EYE_BANDS.forEach(([a, b], side) => { depth.eyeZ[side] = z(a) - z(b); });
  const points = pose ? tracker.refPts : ref3d.xy;
  const width = Math.hypot(points[2 * BRIDGE_R] - points[2 * BRIDGE_L],
    points[2 * BRIDGE_R + 1] - points[2 * BRIDGE_L + 1], z(BRIDGE_R) - z(BRIDGE_L));
  const r = REF_POS[33], l = REF_POS[263], a = REF_POS[10], b = REF_POS[152];
  const dz = z(l) - z(r);
  // A hand can compress the detector's corners too. Keep its independent
  // occlusion mask in charge whenever it covers the eye band.
  const observed = pose && (!occ.on || occ.frac < 0.02) ? ref3d.xy : null;
  const dx = (livePts[2 * l] - livePts[2 * r]) * W;
  const dy = (livePts[2 * l + 1] - livePts[2 * r + 1]) * H;
  // Consecutive-frame flow can follow one cheek very well while missing
  // rotation on the other side. On a turn behind a hand, reserve more
  // space for the bridge until the pose has an absolute constraint again.
  const span = Math.hypot(dx, dy, dz);
  const anchored = !pose || tracker.source === 'keyframe' || tracker.source === 'first keyframe' ||
    (state.lastSeen === t && (tracker.source === 'detector' || (!tracker.farDet && tracker.eyeCover < 0.1)));
  if (anchored || depth.anchor == null) depth.anchor = t;
  const drift = Math.min(1, Math.max(0, (t - depth.anchor - 80) / 260));
  const recentHand = Math.min(1, Math.max(0, (1000 - (t - state.occludedAt)) / 500));
  depth.turn = bridgePlane(depth, livePts, W, H, dz, width, t, observed, t - state.lastSeen, drift * recentHand);
  findNose(dz, span, t, !!observed || !pose);
  const normal = faceNormal(dx, dy, dz, points[2 * b] - points[2 * a],
    points[2 * b + 1] - points[2 * a + 1], z(b) - z(a));
  projectLids(projected, livePts, W, H, span, dz, normal, lids?.normal ?? NO_NORMAL);
  if (fading) projectLids(projectedBefore, livePts, W, H, span, dz, normal, fading.from.normal);
}
// The head's geometry says roughly where the nose ends in front of the far eye. The picture says it exactly.
function findNose(dz, unit, t, clear) {
  const yaw = Math.abs(dz) / Math.max(1, unit), side = Math.sign(dz);
  if (depth.off || !(yaw > 0.1) || !(depth.bridge[0] || depth.bridge[1])) { nose.reset(); return; }
  const [nx, ny, off] = depth.bridge, far = EYE_BANDS[side > 0 ? 1 : 0];
  // the ridge at the height of the far eye
  const x = livePts[2 * RIDGE] * W, y = livePts[2 * RIDGE + 1] * H, rx = -ny * side, ry = nx * side;
  const down = ((livePts[2 * far[0]] + livePts[2 * far[1]]) * W / 2 - x) * rx + ((livePts[2 * far[0] + 1] + livePts[2 * far[1] + 1]) * H / 2 - y) * ry;
  const place = { ox: x + rx * down, oy: y + ry * down, nx, ny, side, unit, t, guess: (off - nx * x - ny * y) / unit, blind: !clear || !tracker.seen };
  const { rgba, w, h, x0, y0 } = tracker.seen ?? {};
  nose.update(rgba, w, h, x0, y0, place);
  nose.uniforms(depth.across, depth.along, place);
  // A clearly visible edge counts from the first few degrees.
  const early = Math.max(0, Math.min(1, (yaw - 0.12) / 0.14)) * Math.min(1, nose.sure / 0.4);
  depth.turn = side * Math.max(Math.abs(depth.turn), early * early * (3 - 2 * early));
}
const resetFilters = () => {
  filters.forEach((f) => { f[0].x = null; f[1].x = null; });
  lastPts = null; depth.time = depth.anchor = undefined; depth.brows.reset(); nose.reset();
  for (const eye of eyeTemplates) eye.reset();
  tracker.reset();
};

// ---------------------------------------------------------------- capture + generation state machine
let state = {
  phase: 'loading', // loading | idle | watching | generating | ready | error
  amount: 0, target: 0, lastSeen: 0, genId: 0, last: null, message: '', thumb: null,
  revealed: false, // false while the feed is frosted (startup)
  lockedAt: -1e9, // last time the head lock was confident
  sure: 1, // 0..1, fades the eyes out when the face has been gone for a while, and back in
  occludedAt: -1e9, // last time a hand covered the eye band
  closeAt: -1e9, // last time the face was right in front of the camera
  help: '', // what a visitor can do when closing the eyes keeps failing
  askAt: 0, guess: null, // recall()
  takes: 0, best: null, // photos taken because an eye stayed open, and the best one so far
};

function faceMetrics(lm) {
  return capturePose(lm, W, H, canvas.clientWidth || W, canvas.clientHeight || H);
}

// The best frame for the photo so far, and the landmarks in it (photo.js)
let kept = { canvas: document.createElement('canvas'), result: null };
const keepFrame = () => {
  const c = kept.canvas; if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
  kept.ctx ??= c.getContext('2d', { alpha: false, willReadFrequently: true }); kept.ctx.drawImage(frameSource, 0, 0);
  kept.result = kept.now; kept.veil = state.veil;
  if (LEAVE && handGT) { kept.gt ??= document.createElement('canvas'); kept.gt.width = W; kept.gt.height = H; kept.gt.getContext('2d').drawImage(handGT, 0, 0); }
  if (demoPair) { kept.of = demoPair.nearest(kept.now.faceLandmarks[0], W, H); kept.taken = demoPair.taken(kept.now.faceLandmarks[0], W, H); }
};
let guard = new PhotoGuard(keepFrame);

let light = new LightWatch(), eyeCheck = new EyeCheck();

const guide = $('#guide');
function guideCapture(message) {
  if (me) return; // hints are for the first one
  message ||= state.help;
  if (guide.textContent !== message) guide.textContent = message;
  bar.wait(!!message);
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
  drawSquare(ctx, src, crop.x, crop.y, crop.s, N);
  return c;
}
// Where the face is in the photo itself, whatever happened on the way from the camera frame. `lm`: where it should be.
// `state.moved`: how far apart the two are, in distances between the eyes.
// `state.flaw`: what is wrong with the worse eye: the two disagree about it, or another face is in front of it. 1 is the most there may be.
function photoLandmarks(photo, lm) {
  const [own, ...others] = nearest(imageLM.detect(photo), lm).faceLandmarks ?? [], off = own ? stableDrift(lm, own) : null;
  state.moved = off; state.flaw = own && off < 0.5 ? Math.max(...disagree(lm, own), ...overlap(own, others)) : 9;
  return off != null && off < 0.5 ? own : lm; // further away it is somebody else
}
// There may be somebody else in the photo: put the face that is where `lm` is first.
function nearest(result, lm) {
  if (!PAIRS || !lm || !(result?.faceLandmarks?.length > 1)) return result;
  const far = result.faceLandmarks.map((f) => stableDrift(lm, f)), k = far.indexOf(Math.min(...far)), first = (v) => v && [v[k], ...v.filter((_, i) => i !== k)];
  return { ...result, faceLandmarks: first(result.faceLandmarks), faceBlendshapes: first(result.faceBlendshapes) };
}
const cropLandmarks = (lm, crop) => lm.map((p) => ({ x: (p.x * W - crop.x) / crop.s, y: (p.y * H - crop.y) / crop.s, z: p.z * W / crop.s }));

// The loading bar: the dark part of the page shrinks as the time runs out that progress.js expects. It is animated on the
// compositor, so it moves on while the page is busy starting the models. With every bit of news it takes a new course from
// where it is.
const bar = {
  el: $('#bar'), on: false,
  // `steer(dark)`: [ms from now, how much of the dark part is gone by then], for the part of the page that is still dark.
  // Only at a frame is it known where the bar is, and it goes on from that very moment. Otherwise it would lose a little
  // time with every change of course, or twitch back after the page was busy.
  play(steer) {
    cancelAnimationFrame(this.next);
    this.next = requestAnimationFrame(() => {
      const dark = this.anim ? new DOMMatrix(getComputedStyle(this.el).transform).a : 1;
      const steps = steer(dark), duration = steps.at(-1)[0];
      const frames = steps.map(([ms, progress]) => ({ offset: ms / duration, transform: `scaleX(${dark * (1 - progress)})` }));
      this.anim?.cancel();
      this.anim = this.el.animate(frames, { duration, fill: 'forwards' });
      this.anim.startTime = document.timeline.currentTime;
    });
  },
  // It starts with the first picture of the camera. Before that the page is black, and so is the bar.
  start() {
    if (bench || state.revealed) return;
    this.on = true; this.follow();
    const timer = setInterval(() => { if (this.on && progress.downloading) this.follow(); else clearInterval(timer); }, 250);
  },
  follow() { if (this.on) this.play(() => (this.waiting && photoWorks && !progress.downloading ? PAUSE : course(...progress.remaining(performance.now())))); },
  // It is up to the visitor now, and nobody knows for how long. Once everything is loaded the bar all but stops, instead of
  // arriving with nothing to show for it.
  wait(on) {
    if (this.waiting === on) return;
    this.waiting = on; if (!on && state.phase !== 'generating') progress.step('face', performance.now());
    this.follow();
  },
  step(name) { if (two && me) return; progress.step(name, performance.now()); this.follow(); },
  ready(name) { progress.ready(name, performance.now()); this.follow(); },
  finish() { if (this.on) this.play((dark) => [[0, 0], [150 + 300 * dark, 1]]); this.on = false; },
};
// Close the eyes with a small network in this browser (eyelids.js). The photo isn't sent anywhere.
let eyelids = null;
// Why it didn't start, each time: goes to the log with the next photo, because the log isn't there yet when the page opens.
const trouble = [];
const loadEyelids = () => (eyelids ??= import('./eyelids.js').then((m) => m.loadEyelids({ backend: SAFARI ? 'wasm' : null, failed: (why) => trouble.push(why) }))
  .then((net) => { startedOver(false); return net; }, (e) => { eyelids = null; if (startedOver(true)) throw e; reportTrouble(); again(); return new Promise(() => {}); }));
// Several attempts have failed: load the page again, but only once. Returns whether that has been done already.
function startedOver(now) {
  try {
    const before = sessionStorage.getItem('ecm.again');
    if (!now) sessionStorage.removeItem('ecm.again'); else if (!before) sessionStorage.setItem('ecm.again', '1');
    return !!before;
  } catch { return true; } // no storage: it might go on forever
}
function reportTrouble(ticket) {
  if (trouble.length) trace?.note('eyelids-failed', { why: trouble.at(-1), tries: trouble.length }, ticket);
  if (trace) trouble.length = 0;
}
let photoWorks = API || LIVE; // before the network is here, a photo would only lie around: keep looking for a better one
if (!photoWorks) loadEyelids().catch(() => {}).then(() => { photoWorks = true; bar.ready('network'); }); // a failure is reported at the first photo
let closing = Promise.resolve(); // the network takes one photo at a time
async function localEdit(cropC, cropLm, ticket, rest) {
  const who = me, net = await loadEyelids().finally(() => reportTrouble(ticket)); use(who);
  if (PAIRS) { const before = closing; let done; closing = new Promise((r) => { done = r; }); await before; use(who); return closeEyes(net, cropC, cropLm, ticket, rest, who).finally(done); }
  return closeEyes(net, cropC, cropLm, ticket, rest, who);
}
async function closeEyes(net, cropC, cropLm, ticket, rest, who) {
  bar.step('photo');
  let first = true;
  const { canvas: closed, shut, tries, ms } = await net.close(cropC, cropLm, async (c) => {
    const eyes = eyesShut(nearest(imageLM.detect(c), cropLm)); use(who);
    if (first && eyes?.some((v) => v < net.enough)) { // the next tries leave no time for the bar, so let it take its new course now
      bar.step('again');
      await new Promise((r) => { requestAnimationFrame(() => setTimeout(r)); setTimeout(r, 100); });
    }
    first = false;
    return eyes;
  }, params.get('grain') !== '0', rest).catch((e) => { eyelids = null; trouble.push('run'); reportTrouble(ticket); throw e; }); // it starts afresh for the next photo
  use(who);
  const [right, left] = (shut ?? [0, 0]).map((v) => Math.round(v * 100));
  if (params.has('stages') || LOOK) state.stages = { photo: cropC, lm: cropLm, edit: closed, shut, tries, ms, backend: net.backend }; // bench/stages.js, look.js
  console.info(`eyes closed on this device in ${Math.round(ms)} ms (${net.backend}), ${tries} tries: right ${right}%, left ${left}%`);
  trace?.note('eyelids', { gpu: net.backend === 'webgpu', wrong: net.gpuWrong, off: Math.round(net.off * 1000), tries, took: Math.round(ms), right, left,
    drift: state.moved == null ? undefined : Math.round(state.moved * 1000) }, ticket);
  if (SAFARI && params.has('test') && !demo) setTimeout(async () => {
    const off = await net.compare().catch((e) => { console.warn('eyelids on the GPU', e); return e.wrong ? 8 : 9; });
    trace?.note('eyelids', { gpu: true, off: Math.round(off * 1000) }, ticket);
    trace?.note('look', { part: 'cut', off: Math.round(cutFault() * 1000) }, ticket);
  }, 4000);
  const blob = await new Promise((res) => closed.toBlob(res, 'image/jpeg', 0.95)); if (!WATCHED) letGo(closed);
  return { blob, apiMs: Math.round(ms), model: 'local', shut: shut && Math.min(...shut) };
}

async function requestEdit(cropC, id, ticket, cropLm, rest) {
  if (debugOn) state.sent = { canvas: cropC, kind: captureKind, at: performance.now() };
  bar.step('taken');
  console.info(`photo taken ${Math.round(performance.now() - begunAt)} ms after ${demo ? 'start' : 'BEGIN'}`);
  if (!API) return localEdit(cropC, cropLm, ticket, rest);
  bar.step('photo');
  if (demo && params.get('gen') !== 'api') {
    await new Promise((r) => setTimeout(r, +(params.get('lat') ?? 0)));
    const r = await fetch(`/bench/out/mai-image-2.7-flash/${demo}-0.jpg`);
    if (!r.ok) throw new Error('no cached output; run the benchmark or use &gen=api');
    return { blob: await r.blob(), apiMs: null };
  }
  const jpeg = await new Promise((res) => cropC.toBlob(res, 'image/jpeg', 0.9));
  if (id !== state.genId) return;
  if (ticket) ticket.stage = 'request';
  const headers = ticket ? { 'X-Mirror-Trace': ticket.tag } : {};
  const r = await fetch(`/api/edit?model=${encodeURIComponent(settings.model)}&kind=${captureKind}`, { method: 'POST', body: jpeg, headers });
  if (ticket) {
    ticket.edit = r.headers.get('X-Edit-Id') || undefined;
    trace.note('response', { status: r.status }, ticket);
  }
  if (!r.ok) {
    const err = new Error((await r.json().catch(() => ({}))).error || r.statusText);
    err.retryAfter = Number(r.headers.get('Retry-After')) || 0;
    throw err;
  }
  const model = r.headers.get('X-Model') || settings.model;
  if (id === state.genId && model !== settings.model) { progress.photo = EDIT_MS[model] ?? 6000; bar.step('photo'); } // rate limited: a slower model has taken over, its picture is on the way
  if (ticket) ticket.stage = 'body';
  const blob = await r.blob();
  trace?.note('body', { bytes: blob.size }, ticket);
  return { blob, apiMs: Number(r.headers.get('X-Api-Ms')) || null, model };
}
function failed(id, e) {
  if (id !== state.genId || e.name === 'AbortError') return;
  nextCapture = 'retry';
  // back off: 4 s, 8 s, 16 s … up to 2 min, or longer if the server asks (Retry-After). On this device a new photo costs
  // nothing: 0.5 s, 1 s, 2 s … up to 30 s
  state.failures = (state.failures || 0) + 1;
  const wait = Math.max(API ? Math.min(4000 * 2 ** (state.failures - 1), 120000) : Math.min(500 * 2 ** (state.failures - 1), 30000), (e.retryAfter || 0) * 1000);
  if (!API && state.failures > 1) state.help = 'please reload the page';
  state.phase = 'error'; state.message = `edit failed: ${e.message} (retrying in ${Math.round(wait / 1000)} s)`; console.error(e);
  state.retryAt = performance.now() + wait; // also holds off auto-capture for the next person
  const own = state; setTimeout(() => { if (own.phase === 'error') own.phase = 'idle'; }, wait); // by then it may be the turn of somebody else
}

async function capture(result, cause = 'manual', frame = frameSource) {
  const who = me;
  const lm = result?.faceLandmarks?.[0];
  if (!imageLM || !lm || state.phase === 'generating') return;
  // The manual shutter also requires a valid pose, the automatic one has seen to that. Benchmarks install an
  // existing edit directly from the untransformed demo portrait.
  if (!bench && cause === 'manual' && captureHint(faceMetrics(lm))) return;
  guideCapture('');
  const id = ++state.genId;
  const ticket = trace?.begin(cause, W, H);
  const crop = faceCrop(lm);
  const c = cropCanvas(frame, crop); guard.reset();
  // The cached demo output is an edit of the whole test image, so it is compared with that image.
  const keep = cause === 'better' || cause === 'light'; // the closed eyes on the screen stay there until there is something better
  const rest = keep || (two && people.some((p, k) => k !== who && p.state.phase === 'ready')) ? () => new Promise((r) => requestAnimationFrame(() => setTimeout(r))) : null; // and the mirror goes on meanwhile
  const photo = demo && API ? { image: demoImg, lm: imageLM.detect(demoImg).faceLandmarks[0] } : { image: c, lm: photoLandmarks(c, cropLandmarks(lm, crop)), light: API || bench ? null : lightOf(frame, lm, W, H), veil: kept.veil };
  if (!API && !bench) Object.assign(photo, { flaw: state.flaw, prints: prints(c, photo.lm, c.width, c.height), way: facing(lm, W, H) });
  if (!API && !bench && state.flaw > 1) { // the next one will be better. Somebody without closed eyes doesn't wait for that forever
    trace?.note('discarded', { drift: Math.round(1000 * (state.moved ?? 9)) }, ticket);
    state.flawed++;
    if (keep && !state.hurry) { letGo(c); stay(cause, Math.min(5000, 200 * 1.6 ** state.flawed)); return; }
    // These may be the eyes of somebody else (hurry): worse than a flaw, so two tries have to do
    if (keep && state.flawed < 2) { letGo(c); stay(cause, 50); return; }
    if (!keep && state.flawed < 4) { letGo(c); state.phase = 'idle'; return; }
    state.makeshift = true;
  }
  state.flawed = 0; state.hurry = false;
  state.phase = 'generating'; state.message = API ? `sending to ${settings.model}…` : 'closing the eyes on this device…';
  const t0 = performance.now(), of = kept.of, taken = kept.taken;
  if (PAIRS) { state.looks = looks(frame, lm, W, H); state.looked = facing(lm, W, H); if (two) crowd.met(who, state.looks); }
  flying[who]++; let used = null;
  try {
    await rest?.(); use(who);
    const edit = await requestEdit(c, id, ticket, photo.lm, rest); use(who);
    if (id !== state.genId) { trace?.note('discarded', {}, ticket); return; }
    // An eye that stays open in one photo often closes in the next. Take up to three before showing the best of them.
    let take = { edit, photo };
    if (keep && !(edit.shut >= 0.45)) { stay(cause, 4000); return; }
    if (edit.shut != null && !bench) {
      if (state.best?.edit.shut > edit.shut) take = state.best;
      if (take.edit.shut < 0.45 && ++state.takes < 3 && settings.auto) {
        state.best = take; state.phase = 'idle'; nextCapture = 'retry'; bar.step('face'); return;
      }
      state.best = null; state.takes = 0;
    }
    used = take.photo.image;
    await applyEdit(take.edit.blob, take.photo, t0, take.edit.apiMs, take.edit.model, ticket, rest, id); use(who);
    if (demoPair && lids) Object.assign(lids, { of, taken: taken && { ...taken, cause, flaw: +lids.flaw?.toFixed(2), veil: +lids.veil?.toFixed(2) }, id });
  } catch (e) { use(who); trace?.error(e, ticket); if (keep && id === state.genId) { console.error(e); stay(cause, 10000); } else failed(id, e); } finally {
    flying[who]--; photos++;
    if (!WATCHED) for (const image of [c, used]) if (image !== state.best?.photo.image && image !== demoImg) letGo(image);
    if (SPARE && flying[0] + flying[1] === 0) { clearTimeout(sleeping); sleeping = setTimeout(() => { if (flying[0] + flying[1] === 0) eyelids?.then((net) => net.sleep()).catch(() => {}); }, 4000); }
  }
}
// The new photo was no use. Go on with the one before, and try again later.
function stay(cause, ms) {
  state.phase = 'ready'; state.makeshift = state.wasMakeshift; state.retryAt = performance.now() + ms; light.pause(ms, performance.now());
}

function editPyramid(image) {
  const size = 384;
  const c = Object.assign(document.createElement('canvas'), { width: size, height: size });
  const ctx = c.getContext('2d', { alpha: false });
  ctx.drawImage(image, 0, 0, size, size);
  const { data } = ctx.getImageData(0, 0, size, size), pyramid = buildPyramid(data, size, size, 0, 0); free(data); letGo(c);
  return pyramid;
}

// Install a generated image: landmarks in it, mesh, texture. `photo`: what it was made from, and the landmarks in that.
async function applyEdit(blob, photo, t0, apiMs, model = settings.model, ticket, rest = null, id = state.genId) {
  const who = me;
  state.failures = 0; state.help = '';
  if (ticket) ticket.stage = 'decode';
  const bmp = await createImageBitmap(blob);
  if (ticket) ticket.stage = 'landmarks';
  await rest?.();
  const det = nearest(imageLM.detect(bmp), photo.lm);
  await rest?.();
  const genLm = await measure(bmp, det.faceLandmarks?.[0]), photoLm = await measure(photo.image, photo.lm); use(who);
  const capturePts = STABLE.map((i) => [photoLm[i].x, photoLm[i].y]);
  let normal = NO_NORMAL;
  let srcPts = genLm ? STABLE.map((i) => [genLm[i].x, genLm[i].y]) : capturePts;
  const closed = eyesClosedScore(det);
  let drift = null;
  if (genLm) {
    const a = genLm[33], b = genLm[263], top = genLm[10], chin = genLm[152];
    normal = faceNormal(b.x - a.x, b.y - a.y, b.z - a.z, chin.x - top.x, chin.y - top.y, chin.z - top.z);
    const fake = []; STABLE.forEach((idx, i) => { fake[idx] = { x: capturePts[i][0], y: capturePts[i][1] }; });
    const g = []; STABLE.forEach((idx) => { g[idx] = genLm[idx]; });
    drift = stableDrift(fake, g);
    // A mild edit should preserve the skin surrounding the eyes. Keep
    // some local landmark influence for small changes in expression.
    if (drift < 0.08) {
      const corners = EYE_BANDS.map(([i]) => capturePts[i]);
      const before = editPyramid(photo.image); await rest?.();
      const map = registerEdit(before, editPyramid(bmp), corners); await rest?.();
      if (map) {
        const aligned = capturePts.map(map);
        const span = Math.hypot(corners[0][0] - corners[1][0], corners[0][1] - corners[1][1]);
        if (aligned.every(([x, y], i) => Math.hypot(x - srcPts[i][0], y - srcPts[i][1]) < 0.12 * span)) {
          srcPts = aligned.map((p, i) => p.map((v, j) => 0.75 * v + 0.25 * srcPts[i][j]));
        }
      }
    }
  }

  use(who);
  if (id !== state.genId) { bmp.close(); return; } // somebody else by now
  if (ticket) ticket.stage = 'texture';
  const tex = texture();
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
  const eyes = EYE_BANDS.map(([a, b]) => {
    const [x, y] = srcPts[a], dx = srcPts[b][0] - x, dy = srcPts[b][1] - y, k = 1 / Math.max(1e-9, dx * dx + dy * dy);
    return new Float32Array([x + dx / 2, y + dy / 2, dx * k, dy * k]);
  });
  const brows = photoBrows(bmp, bmp.width, bmp.height, srcPts.flat(), [[33, 133], [263, 362]].map(([a, b]) => (genLm ? (genLm[a].z - genLm[b].z) * bmp.width : 0)));
  if (lids && (state.wasMakeshift || state.doubt)) lids.light = null;
  state.doubt = photo.veil > DOUBT; state.doubtful = performance.now();
  setLids({ brows, size: [bmp.width, bmp.height], tex, veil: photo.veil, flaw: photo.flaw, prints: photo.prints, way: photo.way, pts: new Float32Array(srcPts.flat()), tri: new Uint16Array(new Delaunator(srcPts.flat()).triangles), eyes, normal, light: photo.light });
  if (photo.light) light.took(photo.light, performance.now());

  const total = Math.round(performance.now() - t0);
  if (!debugOn) bmp.close(); else state.got = { bmp, srcPts, capturePts, genLm, bytes: blob.size, type: blob.type, at: performance.now() };
  state.last = { model, total, apiMs, closed, drift, detected: !!genLm };
  if (state.thumb) URL.revokeObjectURL(state.thumb);
  state.thumb = URL.createObjectURL(blob);
  $('#thumb').src = state.thumb;
  state.phase = 'ready'; state.target = 1; state.message = '';
  if (!state.revealed) state.amount = 1; // still frosted: open straight onto closed eyes, no fade
  trace?.installed({ detected: !!genLm, closed: closed == null ? undefined : Math.round(closed * 100),
    drift: drift == null ? undefined : Math.round(drift * 1000), gl: gl.getError() });
}

function reset(reason) {
  nextCapture = reason === 'face-return' ? reason : 'reset';
  trace?.note('reset', { cause: nextCapture });
  if (state.phase === 'generating' || state.phase === 'ready') bar.step('face');
  if (reason === 'face-return') putAway();
  state.genId++; state.target = 0; state.phase = 'idle'; guard.reset(); state.takes = 0; state.best = null; state.makeshift = state.unchecked = state.hurry = state.doubt = false; state.flawed = 0; resetFilters();
  light.reset(); while (earlier.length) forget(earlier.pop());
  for (const old of [lids, fading?.from]) if (old) old.light = null;
  state.looks = null; if (two) crowd.forget(me);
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
  const adrift = tracker.rigid && tracker.adrift && (tracker.close || (!(occ.on && occ.frac > 0.02) && t - state.occludedAt > 500)); // it moves on without them, and no hand is in the way
  if (tracker.rigid && tracker.rigidOk && !adrift) state.lockedAt = t;
  // A hand over the face often makes the detector lose it. If the eye band was covered just before, keep this
  // person's generated image for longer instead of paying for a new one when the hand comes down.
  // The same when it was right in front of the camera: nobody else has come in between.
  if (tracker.pts && tracker.nearby()) state.closeAt = t;
  const grace = Math.max(state.occludedAt, state.closeAt) > state.lastSeen - 1500 ? 10000 : 2000;
  const gone = t - Math.max(state.lastSeen, state.lockedAt) > grace;
  if (gone && state.phase !== 'idle' && state.phase !== 'loading') reset('face-return');
  if (!lm) {
    if (!state.revealed && settings.auto && (state.phase === 'idle' || state.phase === 'watching')) {
      if (t - state.lastSeen > 200) guideCapture(captureHint(null));
    }
    // No face in this frame, but it was there a moment ago, so it still is: the eyes stay on. The head lock follows it
    // (or holds still), and without one, optical flow bridges the first 0.3 s (0.7 s with a hand in view; it drifts
    // after that) and then the eyes stay where they are. Every sighting starts the clock again, so a detector that
    // flickers can't make the eyes flicker. Only after HOLD_MS with no sign of the face do they fade out.
    // With nothing in front of the face, holding still only means that it moves on without them: then they go at once.
    const since = t - Math.max(state.lastSeen, state.lockedAt), hold = adrift ? Math.min(HOLD_MS, 120) : HOLD_MS;
    if (!state.unsure && since > hold && state.phase === 'ready') trace?.note('tracking-lost');
    state.unsure = since > hold;
    // Fading the overlay and forgetting the reference have different
    // lifetimes. While hands remain in view keep matching the clean face,
    // so that the first frame back cannot become a reference full of fingers.
    const hidden = tracker.rigid && occ.on && occ.frac > 0.1 && !gone;
    if (tracker.pts && (since < HOLD_MS + 300 || hidden)) {
      if (!tracker.reference && !(occ.on && occ.frac > 0.02)) tracker.remember(ref3d, true); // lost before there was a good moment for it
      const bridge = state.occludedAt > state.lastSeen - 500 ? 700 : 300;
      if (tracker.rigid || (tracker.rigidOn && tracker.reference) || t - state.lastSeen < bridge) return trackLive(null, t);
      tracker.pyr = null; // start over from the detector when it's back
      return livePts;
    }
    tracker.reset();
    state.sure = 0; // fade back in when the face returns
    return null;
  }
  if (state.unsure && state.phase === 'ready') trace?.note('tracking-back');
  state.unsure = false;

  return trackLive(lm, t);
}

// Is this frame good enough for the photo, or is there a better one? After the hand mask, which belongs to the same frame.
// For bench/hand-photo.mjs: how much of the photo that was really used is hand, from the drawing itself
function notePhoto() {
  const d = kept.gt?.getContext('2d').getImageData(0, 0, W, H).data, mask = new Uint8Array(W * W); if (d) for (let i = 0; i < W * H; i++) mask[i] = d[4 * i + 3];
  const lm = kept.result.faceLandmarks[0], s = document.createElement('canvas'), k = Math.hypot((lm[33].x - lm[263].x) * W, (lm[33].y - lm[263].y) * H) * 2; s.width = 480; s.height = 240;
  s.getContext('2d').drawImage(kept.canvas, (lm[33].x + lm[263].x) / 2 * W - k / 2, (lm[33].y + lm[263].y) / 2 * H - k / 4, k, k / 2, 0, 0, 480, 240);
  (window.__photos ??= []).push({ share: handShare(mask, W, [0, 0, 1, W / H], lm, W, H), ms: Math.round(performance.now() - begunAt), makeshift: state.makeshift, unchecked: state.unchecked, jpg: s.toDataURL('image/jpeg', 0.9) });
}
// A photo from before the hand mask was there: look for a hand in it now, and if there is one, for a better photo.
async function checkPhoto() {
  if (!state.unchecked || state.phase !== 'ready' || !occ.ready) return;
  state.unchecked = false; const lm = kept.result.faceLandmarks[0], crops = eyeBand(bandOf(lm)).crops;
  const who = me, [{ live, body, cloth, x, y, s }] = gpu?.trusted ? await (await gpu.masks(kept.canvas, crops, false, who)).read() : [segmentCrop(crops[0], 0, kept.canvas)];
  const rect = [x / W, y / H, s / W, s / H], veil = Math.max(...veils(live, OCC_N, rect, lm, W, H)); use(who); if (lids) lids.veil = veil; state.doubt = veil > DOUBT; state.doubtful = performance.now();
  if (handShare(body, OCC_N, rect, lm, W, H, cloth) > HAND || veil > 1) state.makeshift = true;
}
// How much there is in front of the worse eye in this frame, 1 is the most there may be (clear.js)
const DOUBT = 0.5, DOUBTFUL = 15000; // with more than this, another photo as soon as there is clearly less, for so many ms
function veilOf(lm) {
  const other = two && crowd.front !== me ? crowd.slots[1 - me].lm : null;
  return Math.max(0, ...(occ.on ? veils(occ.mask, OCC_N, occ.rect, lm, W, H) : []), ...(other ? overlap(lm, [other], W, H) : []));
}
// Something was in front of an eye in the photo after all: another one.
function checkEyes(result, lm, t) {
  const free = occ.on && handShare(occ.buf, OCC_N, occ.rect, lm, W, H, occ.cloth) <= HAND && veilOf(lm) <= 1;
  if (!free || turned(facing(lm, W, H), lids.way) > POSE || (eyesClosedScore(result) ?? 0) > 0.3) return;
  if (eyeCheck.look(prints(frameSource, lm, W, H), lids.prints, t)) { state.makeshift = state.doubt = true; state.doubtful = t; guard.reset(); eyeCheck.reset(); }
}
let hands = { left: 1500, seen: 0 }; // ms with a face that a photo still waits for the hand mask to start
function considerPhoto(result, t) {
  const lm = !dropped(t) && result?.faceLandmarks?.[0];
  // There are closed eyes already: another photo only if this one has a hand in it, or the light has changed
  if (lm && state.phase === 'ready' && lids?.prints && !state.makeshift && eyeCheck.due(t)) checkEyes(result, lm, t);
  if (state.doubt && performance.now() - state.doubtful > DOUBTFUL) state.doubt = false;
  const again = state.phase === 'ready' && !API && !bench && (state.makeshift || state.doubt || light.wanted || light.due(t));
  if (!lm || (state.phase !== 'idle' && state.phase !== 'watching' && !again)) return;
  if (!settings.auto) { state.phase = 'idle'; return; }
  // The hand mask starts at about the time of the first photo. Give it a moment, but don't make anybody wait for it. That is a
  // moment with a face: behind a hand there is one now and then, and it takes a few frames with one to start. Once it runs, it
  // is only missing in the first frame with a face.
  if (photoWorks && exposure.settled && !occ.ready && t - hands.seen < 500) hands.left -= t - hands.seen;
  hands.seen = t;
  const coming = settings.occlusion && !occ.on && !occ.none && (occ.ready || hands.left > 0);
  const first = !state.revealed, hand = occ.on ? handShare(occ.buf, OCC_N, occ.rect, lm, W, H, occ.cloth) : coming ? null : 0, blink = eyesClosedScore(result) ?? 0;
  if (again && light.due(t)) {
    if (hand > HAND || hand === null) state.handAt = t;
    const was = light.wanted;
    if (!(t - state.handAt < 300) && faceMetrics(lm).facing) {
      const start = performance.now(), wanted = light.look(lightOf(frameSource, lm, W, H), t); light.spent(performance.now() - start);
      if (wanted && !was) guard.reset(); // nothing from before the change
      const old = !state.makeshift && light.better(earlier, t);
      if (old) { setLids(old); light.back(old.light, t); }
    }
  }
  if (again && !state.makeshift && !state.doubt && !light.wanted) return;
  if (!again && !(hand > HAND) && recall(lm, t)) return;
  if (!again) state.phase = 'watching';
  kept.now = result; state.hand = hand; state.veil = veilOf(lm);
  const { hint, take } = guard.look({ lm, w: W, h: H, viewW: canvas.clientWidth || W, viewH: canvas.clientHeight || H, pose: faceMetrics(lm), t,
    sharp: () => sharpness(frameSource, lm, W, H), hand, must: again,
    // Glasses that always reflect are no reason to keep the old light. And if there was a little in front of an eye, then only a photo with clearly less is better.
    veil: state.veil / (light.wanted ? Math.max(1, 1.15 * (lids?.veil ?? 0)) : again && !state.makeshift ? 0.8 * lids.veil : again && state.hurry ? MUCH : 1),
    hold: !again || light.wanted || state.hurry || state.doubt ? HOLD.first : HOLD.later, // somebody without closed eyes is waiting for them
    blocked: !first && !again && blink >= 0.45 ? 'eyes open please' : '' });
  if (!exposure.settled && !exposure.run) guard.best = null; // the light in this frame is still changing
  state.message = hint || 'hold still';
  if (first) guideCapture(hint);
  if (take && guard.best && photoWorks && exposure.settled && performance.now() >= (state.retryAt || 0)) { state.wasMakeshift = state.makeshift; state.makeshift = guard.best.covered || kept.veil > 1; state.unchecked = !occ.on && !occ.none && settings.occlusion; if (LEAVE) notePhoto(lm); capture(kept.result, !again ? nextCapture : state.wasMakeshift || !light.wanted ? 'better' : 'light', kept.canvas); }
}

// Debug: what self-occlusion removes from the band in the current frame. Renders the band with and without it and
// returns the frame with removed pixels in red, plus pixel counts.
function selfOccDiff() {
  const read = () => { const b = new Uint8Array(W * H * 4); gl.bindFramebuffer(gl.FRAMEBUFFER, warpFbo.fb); gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, b); return b; };
  const was = depth.off;
  depth.off = true; render(projected, false); const a = read();
  depth.off = false; render(projected, false); const b = read();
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

// A visitor may spend as long as they need getting into position.
let cameraAt = 0, begunAt = 0;
function maybeReveal(active) {
  if (state.revealed || !imageLM) return;
  // Without closed eyes this is only a camera. If they fail here, the feed stays frosted and the next photo follows soon.
  if ((state.phase === 'ready' && active && !waitForOther()) || (state.phase === 'error' && API) || !settings.auto || bench) {
    guideCapture('');
    bar.finish();
    state.revealed = true;
    document.body.classList.remove('loading');
    trace?.note('reveal', { active: !!active });
    if (!bench) loadModels(); // unless they are here already
    console.info(`revealed ${Math.round(performance.now() - cameraAt)} ms after the camera opened (${state.phase === 'ready' ? 'eyes closed' : state.phase})`);
  }
}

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
// The camera as it came, in the corner. Drawn together with the mirror and from the same snapshot, so that both always
// show the same moment; the <video> itself would run ahead of the mirror. At exactly half the size, plain smoothing averages
// every four pixels, which is as good as the slow kind.
const pip = $('#pip'), pipCtx = pip.getContext('2d', { alpha: false });
function drawPip() {
  const k = Math.max(W, H) > 640 ? 0.5 : 1, w = Math.round(W * k), h = Math.round(H * k);
  if (pip.width !== w || pip.height !== h) { pip.width = w; pip.height = h; }
  pipCtx.setTransform(settings.mirror ? -1 : 1, 0, 0, 1, settings.mirror ? w : 0, 0);
  pipCtx.drawImage(frameSource, 0, 0, w, h);
  pip.hidden = false;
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
    `${fps.toFixed(0)} fps · ${behind.toFixed(0)} ms behind the camera · models on ${gpu?.trusted ? 'WebGPU' : 'MediaPipe'} · tracking ${trackMs.toFixed(0)} ms` +
    (settings.flow && tracker.stats.lkMs != null ? ` · optical flow ${tracker.stats.lkMs.toFixed(1)} ms` : '') +
    (occ.ready ? ` · occlusion ${occ.ms.toFixed(1)} ms${occ.on ? `, ${(occ.frac * 100).toFixed(0)}% covered` : ''}` : settings.occlusion ? ' · occlusion loading' : '') +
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
function togglePip() { if (debugOn) return; settings.pip = !settings.pip; if (!settings.pip) pip.hidden = true; } // paint() shows it
// Double-tap (touch or mouse) near a corner: bottom right toggles the settings, top left the live camera.
let lastTap = {};
function onTap(e) {
  if (e.target.closest('#panel, #info, #about')) return;
  const { clientWidth: w, clientHeight: h } = document.documentElement, near = Math.max(120, Math.min(w, h) / 4);
  const toggle = e.target === pip || (e.clientX < near && e.clientY < near) ? togglePip
    : e.clientX > w - near && e.clientY > h - near ? toggleUI : null;
  const twice = toggle && toggle === lastTap.toggle && e.timeStamp - lastTap.at < 350;
  lastTap = twice ? {} : { toggle, at: e.timeStamp };
  if (twice) toggle();
}
// An iPhone zooms in on whatever is under a double tap (the picture that just appeared, the settings), whatever the
// viewport and touch-action say. Only cancelling the second tap stops it. Not on controls: there both taps should count.
let lifted = -1000, second = false;
if (!debugOn) {
  addEventListener('touchstart', (e) => { second = e.timeStamp - lifted < 500; }, { passive: true });
  addEventListener('touchend', (e) => {
    lifted = e.timeStamp;
    if (second && e.cancelable && !e.target.closest('button, select, input, label, a')) e.preventDefault();
  }, { passive: false });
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
    const { models } = API ? await (await fetch('/api/models')).json() : { models: [{ id: 'local', label: 'on this device' }] };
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
  $('#occlusion').onchange = (e) => { settings.occlusion = e.target.checked; if (settings.occlusion) loadModels(); };
  $('#mirror').onchange = (e) => { settings.mirror = e.target.checked; };
  $('#capture').onclick = async () => {
    await idle(); // so that the landmarks are of the picture that is sent
    if (lastResult?.faceLandmarks?.length) capture(lastResult);
  };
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
  STABLE.forEach((idx, i) => {
    let [x, y] = demoMap(T, bench.L0[i][0], bench.L0[i][1], bench.L0[i][2], R);
    if (JUMP) for (let k = 0; k < 4; k++) [x, y] = demoMap(demoTransform(t + JUMP.readout * (y / H - 0.5)), ...bench.L0[i]); // when its row was exposed
    truth[2 * i] = x; truth[2 * i + 1] = y;
  });
  const est = {
    detector: lm ? STABLE.flatMap((idx) => [lm[idx].x * W, lm[idx].y * H]) : null,
    output: (lm || tracker.pts) && state.sure > 0 ? Array.from(livePts, (v, i) => v * (i % 2 ? H : W)) : null,
  };
  if (NEAR && bench.k >= bench.warm) (bench.near ??= []).push({ k: T.k, since: Math.round(T.since), d: T.d, on: state.sure, found: !!lm, source: tracker.rigid ? tracker.source : lm ? 'flow' : 'none', s: tracker.head.s, inl: tracker.stats.inliers ?? 0,
    eyes: EYE_BANDS.map(([a, b]) => { const m = (v, w = 1, h = 1) => [(v[2 * a] + v[2 * b]) / 2 * w, (v[2 * a + 1] + v[2 * b + 1]) / 2 * h], [x, y] = m(truth), p = est.output && m(est.output); return { in: x > 0 && y > 0 && x < W && y < H, off: p ? Math.hypot(p[0] - x, p[1] - y) / T.d : null }; }) });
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
      if (name === 'output') { let m = 0; for (let i = 0; i < truth.length; i += 2) m += Math.hypot(err[i], err[i + 1]); if (JUMP) (bench.jumps ??= []).push({ k: T.k, since: Math.round(T.since), err: m / (truth.length / 2), moved: Math.hypot(truth[0] - bench.prevTruth[0], truth[1] - bench.prevTruth[1]), rigid: tracker.rigid, source: tracker.source, alpha: tracker.stats.alpha, med: tracker.stats.med, on: state.sure, hand: occ.on ? occ.frac : 0, found: lm ? STABLE.reduce((a, idx, i) => a + Math.hypot(lm[idx].x * W - truth[2 * i], lm[idx].y * H - truth[2 * i + 1]), 0) / STABLE.length : null });
        (bench.timeline ??= []).push([bench.k, +(m / (truth.length / 2)).toFixed(1), lm ? 1 : 0, +(occ.frac || 0).toFixed(2),
        tracker.rigid ? 1 : 0, tracker.stats.inliers ?? 0, +(tracker.stats.rms ?? 0).toFixed(2), tracker.ignore.reduce((x, y) => x + y, 0),
        lm ? +(STABLE.reduce((acc, idx, i) => acc + Math.hypot(lm[idx].x * W - truth[2 * i], lm[idx].y * H - truth[2 * i + 1]), 0) / STABLE.length).toFixed(1) : -1]); }
      S.prevE = err; S.frames.push(err);
    }
  }
  // how closed the uncovered eye looks: opacity of the drawn lid where that eye really is (flicker = it changing)
  if (demoHand && bench.k >= bench.warm) {
    const [ex, ey] = demoMap(T, ...[0, 1, 2].map((j) => (bench.Leye[0][j] + bench.Leye[1][j]) / 2), R);
    const under = (ex, ey) => { // how much of an eye here is behind something
      let m = 0, n = 0;
      for (let dy = -6; dy <= 6; dy += 3) for (let dx = -18; dx <= 18; dx += 6) {
        const u = ((ex + dx) / W - occ.rect[0]) / occ.rect[2] * OCC_N | 0, v = ((ey + dy) / H - occ.rect[1]) / occ.rect[3] * OCC_N | 0;
        const e = Math.max(0, Math.min(1, ((occ.mask[v * OCC_N + u] ?? 0) / 255 - occ.lo) / (occ.hi - occ.lo))); m += occ.on ? e : 0; n++;
      }
      return m / n;
    }, m = under(ex, ey), n = 1;
    const drawn = est.output ? EYE_BANDS.map(([a, b]) => 1 - under((est.output[2 * a] + est.output[2 * b]) / 2, (est.output[2 * a + 1] + est.output[2 * b + 1]) / 2)) : [0]; // how much of the drawn lids shows
    const shown = est.output ? state.amount * state.sure : 0;
    (bench.lid ??= []).push([+(shown * (1 - m / n)).toFixed(2), +shown.toFixed(2), +(m / n).toFixed(2), lm ? 1 : 0, tracker.rigid ? 1 : 0, tracker.rigidOk ? 1 : 0, state.unsure ? 1 : 0, tracker.stats.inliers ?? 0, est.output ? bench.timeline.at(-1)?.[1] ?? -1 : -1,
      ...EYE_BANDS.slice(1).flatMap((e) => [e.filter((i) => tracker.visible[i] > 0).length, e.filter((i) => tracker.visible[i] < 0).length]), +(shown * Math.max(...drawn)).toFixed(2)]);
  }
  // Both eyes, judged by the hand that is really there and not by the mask: how much of the eye it covers, how much of the lid shows
  // at that place, and how far away the lid is drawn (px). An eye that is free while no lid shows there looks open.
  if (demoHand && handGT && bench.k >= bench.warm) {
    const g = handGT.getContext('2d'), show = est.output ? state.amount * state.sure : 0;
    (bench.eyes ??= []).push(EYE_BANDS.map(([a, b]) => {
      const x = (truth[2 * a] + truth[2 * b]) / 2, y = (truth[2 * a + 1] + truth[2 * b + 1]) / 2; let hand = 0, seen = 0, n = 0;
      for (let dy = -6; dy <= 6; dy += 3) for (let dx = -18; dx <= 18; dx += 6) {
        const u = ((x + dx) / W - occ.rect[0]) / occ.rect[2] * OCC_N | 0, v = ((y + dy) / H - occ.rect[1]) / occ.rect[3] * OCC_N | 0;
        const cut = occ.on ? Math.max(0, Math.min(1, ((occ.mask[v * OCC_N + u] ?? 0) / 255 - occ.lo) / (occ.hi - occ.lo))) : 0, there = g.getImageData(x + dx, y + dy, 1, 1).data[3] / 255;
        hand += there; if (there < 0.5) { seen += 1 - cut; n++; }
      }
      const off = est.output ? Math.hypot((est.output[2 * a] + est.output[2 * b]) / 2 - x, (est.output[2 * a + 1] + est.output[2 * b + 1]) / 2 - y) : -1;
      return [+(hand / 35).toFixed(2), +(n ? show * seen / n : 0).toFixed(2), +off.toFixed(1)];
    }));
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
    out.jumps = bench.jumps; out.near = bench.near; out.timeline = bench.timeline; out.lid = bench.lid; out.eyes = bench.eyes;
    window.__bench = out; console.log('BENCH', JSON.stringify(out));
  }
}

let lastResult = null, lastPts = null, lastT = performance.now(), trackMs = 0, trackLast = 0;
let fps = 0, freshAt = 0, gap = 0; // new camera frames shown per second
let behind = 0; // ms from copying a camera frame to drawing it

// Everything there is to know about the picture in frameSource. This waits for the GPU twice, and nothing is drawn in the
// meantime: the eyes and the hand mask belong to the frame they are drawn on, never to the one before.
async function see(t) {
  const t0 = performance.now();
  lastResult = await findFace(t);
  if (LIVE && gpu?.trusted) {
    live ??= createLive(gl, compile, texture);
    await live.see(gpu, frameSource, dropped(t) ? null : lastResult?.faceLandmarks?.[0] ?? null, t);
    if (live.ready && state.phase !== 'ready') { state.phase = 'ready'; state.target = state.amount = 1; state.message = '';
      setTimeout(() => trace?.note('eyelids', { gpu: true, took: Math.round(live.ms), frames: Math.round(fps), right: Math.round(trackMs), left: Math.round(behind) }), 6000); // how fast it is here
    }
    trackLast = performance.now() - t0; trackMs += (trackLast - trackMs) * 0.1;
    return;
  }
  if (LIVE && settings.gpu) return; // until the network is there. Without WebGPU, go on with a photo
  // segment only while something is (or is about to be) drawn over the eyes
  const wanted = settings.occlusion && (warpCount || state.phase === 'watching' || state.phase === 'generating');
  const lm = lastResult?.faceLandmarks?.[0], near = lm ? bandOf(lm) : lastPts;
  // the GPU can start on the masks while the points are tracked
  const early = wanted && near && gpu?.trusted ? await gpu.masks(frameSource, eyeBand(near).crops, debugOn) : null;
  const pts = lastPts = imageLM ? update(lastResult, t) : null;
  const t1 = performance.now();
  trackLast = t1 - t0; trackMs += (trackLast - trackMs) * 0.1;

  updateOcclusion(pts, wanted && pts ? await segment(pts, early) : null);
  if (occ.on) { occ.last = performance.now() - t1; occ.ms += (occ.last - occ.ms) * 0.1; }
  if (imageLM) { await checkPhoto(); considerPhoto(lastResult, t); }
  if (pts && lm && !dropped(t) && (!occ.on || occ.frac < 0.01) && (!tracker.wantRigid || FORCE_RIGID)) tracker.remember(ref3d);
  if (occ.on && occ.frac > 0.1) state.occludedAt = t;
  if (bench?.L0) {
    if (demoHand && bench.k >= bench.warm) benchOcclusion(pts);
    benchStep(lm, t);
  }
}

// The display often refreshes twice per camera frame. Without a new one it usually needs no GPU work, reusing the
// *fused* result, including a valid head lock during a detector dropout. Still repaint fades, a newly arrived edit and
// controls immediately.
const displayed = {};
function advance(t, dt) {
  state.amount += Math.sign(state.target - state.amount) * Math.min(Math.abs(state.target - state.amount), dt / (state.target > state.amount ? 0.4 : 0.8));
  state.sure = Math.max(0, Math.min(1, state.sure + (state.unsure ? -dt / 0.2 : dt / 0.3)));
  if (state.amount === 0 && state.target === 0 && state.phase === 'idle') warpCount = 0;
  if (fading) {
    fading.since ??= t; const k = Math.min(1, (t - fading.since) / FADE); fading.k = k * k * (3 - 2 * k);
    if (k === 1 || !warpCount) { retire(fading.from); fading = null; }
  }
}
function paint(t, fresh) {
  const pts = lastPts;
  // fade in/out
  const dt = (t - lastT) / 1000; lastT = t;
  if (fresh) {
    if (freshAt) gap += (Math.min(1000, t - freshAt) - gap) * (gap ? 0.05 : 1);
    freshAt = t; fps = gap ? 1000 / gap : 0;
  }
  advance(t, dt);
  const mix = state.amount * state.sure;
  const redraw = fresh || debugOn || fading || displayed.pts !== pts || displayed.mix !== mix || displayed.edit !== state.thumb ||
    displayed.view !== settings.view || displayed.mirror !== settings.mirror || displayed.blur !== settings.blur || displayed.pip !== settings.pip;
  if (redraw) {
    displayed.active = render(pts && projected, fresh);
    if (settings.pip) drawPip();
    displayed.pts = pts; displayed.mix = mix; displayed.edit = state.thumb;
    displayed.view = settings.view; displayed.mirror = settings.mirror; displayed.blur = settings.blur; displayed.pip = settings.pip;
  }
  const active = displayed.active;
  demoPair?.check(active ? [{ k: me, of: lids?.of, taken: lids?.taken, id: lids?.id, pts: projected, mix }] : [], W, H, t);
  maybeReveal(active);
  if (redraw) trace?.frame(t, active, !!lastResult?.faceLandmarks?.length, gl, frameCtx, holeData, settings, occ);
  if (dbg) dbg.frame({ pts: pts && projected, fresh, active, t, redraw });
  else { drawOverlay(pts); drawHud(fps); }
}

// ---------------------------------------------------------------- two people
// All of the above is about one person: me. The things that belong to somebody are put away and the ones of the other person taken
// out. Whatever waits for something has to do that again afterwards.
let me = 0;
const people = [], crowd = new Crowd(), flying = [0, 0]; // flying: photos of each that are with the network
const mine = () => ({ holeData, lids, fading, earlier, warpCount, occTex, occ, eyeTemplates, filters, livePts, projected, projectedBefore, ref3d, tracker, ghX, ghV, depth, nose, state, kept, guard, light, eyeCheck, hands, lastResult, lastPts });
function use(k) {
  if (k === me) return;
  people[me] = mine(); me = k;
  ({ holeData, lids, fading, earlier, warpCount, occTex, occ, eyeTemplates, filters, livePts, projected, projectedBefore, ref3d, tracker, ghX, ghV, depth, nose, state, kept, guard, light, eyeCheck, hands, lastResult, lastPts } = people[k]);
}
function secondPerson() {
  const f = (n) => new Float32Array(n), n = STABLE.length * 2, templates = [new EyeTemplate(), new EyeTemplate()], t = new FusedTracker(TRACK.length, STABLE.length, REF.length); t.eyes = templates;
  const tex = texture(); gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, OCC_N, OCC_N, 0, gl.RED, gl.UNSIGNED_BYTE, null);
  const mask = Object.assign(Object.create(shared), { on: false, rect: f(4), frac: 0, ms: 0, last: 0, layers: {}, buf: new Uint8Array(OCC_N * OCC_N), cloth: new Uint8Array(OCC_N * OCC_N), mask: new Uint8Array(OCC_N * OCC_N) });
  const s = { ...state, phase: 'idle', amount: 0, target: 0, genId: 0, last: null, thumb: null, looks: null, best: null, takes: 0, failures: 0, retryAt: 0, makeshift: false, wasMakeshift: false, doubt: false, flawed: 0, unchecked: false, unsure: false, occludedAt: -1e9, closeAt: -1e9, askAt: 0, guess: null, lastSeen: -1e9, lockedAt: -1e9 };
  Object.defineProperty(s, 'revealed', { get: () => first.revealed, set: (v) => { first.revealed = v; } }); const first = state;
  people[0] = mine();
  people[1] = { holeData: [f(4), f(4)], lids: null, fading: null, earlier: [], warpCount: 0, occTex: tex, occ: mask, eyeTemplates: templates, filters: STABLE.map(() => [new OneEuro(), new OneEuro()]), livePts: f(n), projected: f(n), projectedBefore: f(n),
    ref3d: { xy: f(REF.length * 2), z: f(REF.length) }, tracker: t, ghX: f(n), ghV: f(n), depth: { ...depth, turn: 0, bridge: f(4), across: f(4), along: f(4), eyeZ: f(2), brows: new LiveBrows() }, nose: new NoseEdge(), state: s, kept: { canvas: document.createElement('canvas'), result: null },
    guard: new PhotoGuard(keepFrame), light: new LightWatch(), eyeCheck: new EyeCheck(), hands: { left: 1500, seen: 0 }, lastResult: null, lastPts: null };
}
let pairReady = 0, crowded = [{}, {}], host = 0; // host: who was here first
// After every camera picture, once it is on the screen: is the mirror for one or for two? It took `ms`.
async function lookAround(t, ms) {
  const settled = gpu ? gpu.trusted : !settings.gpu && !shared.loading; // before that, the time says nothing
  if (settled && lastResult) company.frame(ms, t, flying[0] + flying[1] > 0);
  if (two) {
    if (!people.length) return;
    const here = [0, 1].filter((k) => crowd.slots[k].lm); if (here.length === 1) host = here[0];
    const over = company.over && [0, 1].every((k) => { use(k); return k === host || (state.amount === 0 && !flying[k]); }); use(0);
    if (over || (company.there(here.length, t) && !company.over)) endTwo(t);
    return;
  }
  const lm = lastResult?.faceLandmarks?.[0], mine = lm && place(lm, W, H); if (company.follow(mine, t)) guard.reset(); if (!lm) return;
  if (!gpu && company.known && !company.room && lastResult.faceLandmarks.length > 1) { // too slow for two: then don't look for them either
    if (!lookAround.off) { lookAround.off = true; await imageLM.setOptions({ numFaces: 1 }); }
    return;
  }
  if (!company.due(t)) return;
  const start = performance.now(); let other = 0;
  if (company.wanted(t) && (!gpu || gpu.find)) {
    const faces = gpu ? await gpu.find(frameSource) : lastResult.faceLandmarks.map((l) => ({ ...place(l, W, H), score: 9 }));
    // Large enough for a photo, with both eyes in the picture, and not this very face or one right behind it
    const best = faces.filter((f) => f.d > 44 && apart(f, mine) > 0.95 && f.x > 0.7 * f.d && f.x < W - 0.7 * f.d && f.y > 0.3 * f.d && f.y < H - 0.3 * f.d)[0];
    if (best) other = best.score > 2 ? 2 : 1;
  }
  let odd = 0;
  // Only a face without a hand in front of it, that is all in the picture and looks the same way as in the photo, can be compared with it
  if (occ.on && occ.frac > 0.01) state.handAt = t;
  if (state.looks && lastResult.faceLandmarks[0] === lm && !(t - state.handAt < 500)) {
    company.turn = tracker.nearby() || tooLarge(lm, W, H) ? 9 : turned(facing(lm, W, H), state.looked);
    if (company.turn < 0.35) {
      const now = looks(frameSource, lm, W, H), like = alike(now, state.looks); odd = company.stranger(like, t);
      if (!other && company.learns(like)) state.looks = state.looks.map((v, i) => 0.9 * v + 0.1 * now[i]); // keep up with how this person looks
    } else odd = company.unseen(t);
  }
  if (company.looked(other, t, performance.now() - start)) beginTwo(lm, t);
  else if (odd === 1 && state.phase === 'ready') { company.alarms[1]++; state.makeshift = state.hurry = true; guard.reset(); } // perhaps the eyes of the one before: a new photo, faded in
  else if (odd === 2) { company.alarms[2]++; reset('face-return'); state.sure = state.amount = 0; warpCount = 0; if (fading) { retire(fading.from); fading = null; } } // not the eyes of the one before
}
function beginTwo(lm, t) {
  if (!people.length) secondPerson();
  two = true; host = me; crowded = [{}, {}]; crowded[me] = { lm };
  crowd.begin(me, { lm, known: state.looks, now: state.looks && looks(frameSource, lm, W, H), suspect: company.suspect }, W, H, t);
  use(0);
}
// Back to one: whoever is still here, or was here first. What belongs to the other one is cleared away.
function endTwo(t) {
  const here = [0, 1].filter((k) => crowd.slots[k].lm), stays = here.length === 1 ? here[0] : host, gone = 1 - stays;
  if (flying[gone]) return; // their photo is still with the network, and would find the wrong person here
  use(stays); if (!here.length && state.phase !== 'idle' && state.phase !== 'watching') return; // nobody is here, and there are closed eyes: they wait for their owner
  const cause = nextCapture;
  use(gone); reset('face-return'); state.sure = state.amount = 0; warpCount = 0; lastResult = lastPts = null; tracker.reset();
  if (fading) { retire(fading.from); fading = null; }
  use(stays); nextCapture = cause;
  if (!crowd.certain(stays)) { reset('face-return'); state.sure = state.amount = 0; warpCount = 0; if (fading) { retire(fading.from); fading = null; } } // it wasn't clear yet whether these are their eyes
  else if (state.looks && crowd.slots[stays].looks) state.looks = crowd.slots[stays].looks;
  crowd.forget(0); crowd.forget(1);
  two = false; company.alone(t);
}
// The mirror opens once both have closed eyes, but the first one doesn't wait for long.
function waitForOther() {
  if (!two) return false;
  pairReady ||= performance.now();
  return performance.now() - pairReady < 3000 && people.some((p, k) => k !== me && crowded[k].lm && p.state.phase !== 'ready');
}
// see() for two: first both faces at the same time, then who is who, then the rest for each.
async function seeBoth(t) {
  if (!people.length) secondPerson();
  const t0 = performance.now(), both = [0, 1];
  let faces = [null, null], found = null, back = []; const scores = new Map();
  if (gpu?.trusted) { // as in findFace(): where somebody's face was, or where flow has it, unless the other one is near
    const S = crowd.slots, from = S.map(({ lm, behind, place: p }, k) => { use(k); const o = S[1 - k]; return lm ?? (p && !behind && !(o.lm && apart(p, o.place) < 2) && tracker.pts && tracker.rigid && tracker.rigidOk ? whereItIs() : null); });
    faces = await Promise.all(from.map((lm, k) => (lm ? gpu.face(frameSource, lm, k, crowd.before(k)) : null)));
    faces = faces.map((lm, k) => { use(k); return lm && (S[k].lm ? believable(lm) : nearby(lm, tracker.adrift ? 0.2 : 0.15)) ? lm : null; }); use(0);
    back = faces.filter((lm, k) => lm && !S[k].lm); faces = faces.map((lm, k) => (S[k].lm ? lm : null)); // somebody else may be there by now: for the crowd it is a face like any other it has found
  }
  const all = !gpu?.trusted || crowd.search(t) ? imageLM?.detect(frameSource) : null;
  if (all) {
    found = all.faceLandmarks; found.forEach((lm, i) => scores.set(lm, all.faceBlendshapes?.[i]?.categories ?? []));
    if (gpu?.trusted) { // the same model for every frame, as for one person
      found = (await Promise.all(crowd.unseen(found, faces, W, H).map(async ({ lm, cover }, i) => { const own = await gpu.face(frameSource, lm, i, cover); if (own) scores.set(own, scores.get(lm)); return own; }))).filter(Boolean);
    } else {
      if (gpu && found[0]) { use(0); if (await agrees(found[0], await gpu.face(frameSource, found[0]))) { gpu.trusted = true; gpu.names = all.faceBlendshapes[0].categories.map((c) => c.categoryName); trace?.note('webgpu'); } }
      const px = (lm) => place(lm, W, H), left = new Set(found); // each goes on with the face nearest to where theirs was
      faces = crowd.slots.map(({ lm }) => { if (!lm) return null; const a = px(lm), [d, f] = [...left].map((v) => { const b = px(v); return [Math.hypot(a.x - b.x, a.y - b.y) / a.d, v]; }).sort((p, q) => p[0] - q[0])[0] ?? [9]; if (!(d < 0.7)) return null; left.delete(f); return f; });
    }
  }
  if (back.length) found = [...back, ...(found ?? []).filter((lm) => !back.some((b) => apart(place(lm, W, H), place(b, W, H)) < 0.3))];
  crowded = crowd.look(faces, found, (lm) => looks(frameSource, lm, W, H), W, H, t);
  const masks = [null, null];
  for (const k of both) {
    use(k); const { lm, fresh, moved } = crowded[k];
    if (fresh) { reset('face-return'); state.sure = state.amount = 0; warpCount = 0; if (fading) { retire(fading.from); fading = null; } Object.assign(crowd.slots[k], { lm, at: t, place: lm && place(lm, W, H) }); }
    if (moved) { resetFilters(); guard.reset(); } // the best photo so far may be one of somebody else
    if (lm && gpu?.trusted && !scores.has(lm) && state.revealed && (state.phase === 'idle' || state.phase === 'watching')) scores.set(lm, (await gpu.shapes(lm, W, H)).map((score, i) => ({ categoryName: gpu.names[i], score })));
    use(k); lastResult = lm ? { faceLandmarks: [lm], faceBlendshapes: [{ categories: scores.get(lm) ?? [] }] } : { faceLandmarks: [] };
    const wanted = settings.occlusion && (warpCount || state.phase === 'watching' || state.phase === 'generating'), near = lm ? bandOf(lm) : lastPts;
    masks[k] = { wanted, early: wanted && near && gpu?.trusted ? await gpu.masks(frameSource, eyeBand(near).crops, false, k) : null };
  }
  for (const k of both) {
    use(k); const { lm, hide } = crowded[k], { wanted, early } = masks[k];
    const pts = lastPts = imageLM ? update(lastResult, t) : null;
    const layers = wanted && pts ? await segment(pts, early) : early && (await early.read(), null); use(k);
    updateOcclusion(pts, layers);
    if (!imageLM) continue;
    await checkPhoto(); use(k);
    if (company.over && k !== host) { state.target = 0; continue; } // too slow for two: these eyes open again, slowly
    if (crowded[k].doubt && state.phase === 'ready') { state.makeshift = state.hurry = true; guard.reset(); }
    if (!hide) considerPhoto(lastResult, t); // it waits for the answer to who it is
    if (pts && lm && !hide && (!occ.on || occ.frac < 0.01) && (!tracker.wantRigid || FORCE_RIGID)) tracker.remember(ref3d);
    if (occ.on && occ.frac > 0.1) state.occludedAt = t;
  }
  use(0); trackLast = performance.now() - t0; trackMs += (trackLast - trackMs) * 0.1;
}
const backToFront = () => (crowd.front ? [0, 1] : [1, 0]);
function drawPeople(order = backToFront(), fresh = false) {
  const active = order.filter((k, i) => { use(k); return render(lastPts && projected, fresh && !i, i > 0); });
  use(0); return active;
}
// paint() for two: the picture with the closed eyes of one, and over it, only around their eyes, that with those of the other.
function paintBoth(t, fresh) {
  const dt = (t - lastT) / 1000; lastT = t;
  if (fresh) { if (freshAt) gap += (Math.min(1000, t - freshAt) - gap) * (gap ? 0.05 : 1); freshAt = t; fps = gap ? 1000 / gap : 0; }
  if (!people.length) { render(null, fresh); return; }
  const order = backToFront();
  for (const k of order) { use(k); advance(t, dt); if (crowded[k].hide) state.sure = 0; }
  const shown = drawPeople(order, fresh);
  for (const k of order) { use(k); maybeReveal(shown.includes(k)); }
  use(0); demoPair?.check(shown.map((k) => { use(k); return { k, of: lids.of, taken: lids.taken, id: lids.id, pts: projected, mix: state.amount * state.sure }; }), W, H, t); use(0);
}

let busy = false, waiting = 0; // a camera frame is with the models: the screen keeps the last finished one
// For whoever needs the moment between two frames, when lastResult and frameSource belong together. A device that can't
// keep up with its camera goes from one frame straight to the next, so ask for it.
async function idle() {
  waiting++;
  while (busy) await new Promise(requestAnimationFrame);
  waiting--;
}
async function loop(t) {
  requestAnimationFrame(loop);
  if (busy || waiting) return;
  busy = true;
  try {
    let fresh;
    do {
      const from = performance.now();
      if (bench) {
        if (window.__bench) return; // done
        t = bench.k * 1000 / BENCH_FPS; // deterministic simulated 30 fps, independent of how fast the page runs
      } else t = Math.max(t, lastT);
      fresh = !(dbg?.paused && !dbg.takeStep()) && grabFrame(t);
      if (fresh) await (two ? seeBoth(t) : see(t));
      else if (dbg?.retune()) updateOcclusion(lastPts, lastPts && await segment(lastPts)); // paused: re-segment the frozen frame with the new settings
      if (two) paintBoth(t, fresh); else paint(t, fresh);
      const at = t; t = performance.now();
      if (fresh) { behind += (t - from - behind) * 0.1; if (PAIRS) await lookAround(at, t - from); }
    } while (fresh && newVideoFrame && !waiting); // the next one is here already: don't leave the GPU idle until the screen refreshes
  } catch (e) {
    if (!gpu) throw e;
    dropGpu(e);
    newVideoFrame = true; lastVideoTime = -1; // this frame is half done: don't draw anything before a whole one
  } finally { busy = false; }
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

// For the log and for the next page (visit.js). `mb`: what the page knows it has: photos, canvases and textures. Chrome also tells how large its own heap is.
function aboutNow() {
  const shown = people.length ? people.map((p, k) => (k === me ? mine() : p)) : [mine()], all = new Set(shown.flatMap((p) => [p.lids, p.fading?.from, ...p.earlier]).concat(album.map((a) => a.photo)).filter(Boolean));
  const bytes = [...all].reduce((n, p) => n + 4 * p.size[0] * p.size[1], 0) + W * H * (4 * (4 + shown.length) + 5 + 4) + shown.length * 3 * OCC_N * OCC_N, heap = performance.memory?.usedJSHeapSize;
  return { seconds: Math.round((performance.now() - begunAt) / 1000), people: two ? 2 : 1, photos, mb: Math.round(bytes / 1048576), spare: SPARE, ...(heap && { heap: Math.round(heap / 1048576) }) };
}

function showError(msg) {
  document.body.classList.remove('loading');
  $('#error').hidden = false; $('#error').textContent = msg;
}

(async function main() {
  try {
    let source = null;
    [W, H] = SIZE;                // until the camera says otherwise
    if (await window.asked) setupGL(); // the about card is up: get everything ready behind it
    await window.begun;           // camera already allowed, or BEGIN pressed on the about card (see index.html)
    if (!demo && !location.pathname.startsWith('/measure')) import('./diagnostics.js').then(({ startTrace }) => {
      trace = startTrace(state, canvas, phone, lastVisit, aboutNow);
    }).catch(() => {}); // Optional. Camera startup must work if logging is unavailable.
    begunAt = performance.now(); if (!bench) keepNote(aboutNow);
    if (P) source = setupSource();
    if (!source) { source = setupSource(); setupGL(); } // the graphics are set up while the camera opens
    await source;
    if (canvas.width !== W || canvas.height !== H) resizeTargets();
    cameraAt = performance.now();
    trace?.note('camera', { width: W, height: H });
    if (debugOn) {
      const { createDebug } = await import('./debug.js');
      dbg = createDebug({
        gl, canvas, overlay, settings, state, tracker, occ, depth, exposure, params, demo, phone, video, OCC_N,
        STABLE, HEAD, TRACK, WEIGHTS, detPx, livePts: projected, holeData, eyeAspect, composite, faceMetrics, faceCrop, eyesClosedScore, reset,
        capture: () => $('#capture').click(),
        live: () => ({ W, H, fps, trackMs, trackLast, lastResult, frameSource, warpCount, models: gpu?.trusted ? 'WebGPU' : 'MediaPipe' }),
      });
    }
    const inside = { state, settings, tracker, occ, depth, STABLE, composite, idle, note: (...a) => trace?.note(...a),
      now: () => ({ W, H, gl, canvas, frameSource, lastResult, displayed, pts: lastPts && projected, models: gpu?.trusted ? 'WebGPU' : 'MediaPipe' }) };
    if (params.has('stages')) import('/bench/stages.js').then((m) => m.createStages(inside)).catch(() => {}); // only on the development server
    if (LOOK) import('./look.js').then((m) => m.createLook(inside)).catch((e) => console.error('look', e));
    if (!bench) requestAnimationFrame(loop);  // the camera is on screen (frosted) from here
    progress.step('face', cameraAt); bar.start();
    setupUI().catch((e) => console.error('ui', e));
    await trackerReady;
    const trackerAt = performance.now();
    if (state.phase === 'loading') state.phase = 'idle';
    trace?.note('tracker');
    bar.ready('tracker');
    // The first picture doesn't need these. They would only hold up the network while that is on its way, and the reveal
    // once a photo is waiting for it: then they are loaded after that.
    if (!bench) progress.here.then(() => { if (state.phase !== 'generating' || state.revealed) loadModels(); });
    else if (settings.gpu || demoHand || params.has('cap')) await loadModels();
    console.info(`tracker ready ${Math.round(trackerAt - cameraAt)} ms after the camera opened`);
    if (demo) {
      let r = imageLM.detect(demoImg).faceLandmarks[0];
      if (bench && gpu) r = await gpu.face(demoImg, r); // the truth, from the model under test
      const P = (i) => [r[i].x * demoImg.width, r[i].y * demoImg.height, r[i].z * demoImg.width];
      if (params.get('motion') === 'turn') buildDemoMesh(r);
      demoEyes = { mid: [(P(33)[0] + P(263)[0]) / 2, (P(33)[1] + P(263)[1]) / 2], r: [(P(33)[0] + P(133)[0]) / 2, (P(33)[1] + P(133)[1]) / 2], iod: Math.hypot(P(33)[0] - P(263)[0], P(33)[1] - P(263)[1]), cheek: P(50) };
      if (bench) {
        bench.L0 = STABLE.map((i) => P(i)); bench.Leye = [P(263), P(362)];
        if (demoHand) await handImg.decode();
        if (demoHand || params.has('cap')) {
          await capture({ faceLandmarks: [r] });
        }
        lastT = 0;
        requestAnimationFrame(loop);
      }
    }
    window.__ecm = { state, settings, tracker, guard, light, eyeCheck, earlier, demoLight, occ, depth, selfOccDiff, get lids() { return lids; }, get fading() { return fading; }, get live() { return live; }, frame: () => frameSource, get people() { return people.length ? (people[me] = mine(), people) : []; }, crowd, company, get two() { return two; }, get pair() { return demoPair; }, drawPeople, get speed() { return { fps, trackMs, behind }; }, get gpu() { return gpu; } }; // for debugging / automated screenshots
  } catch (e) {
    trace?.error(e);
    console.error(e);
    showError(e.name === 'NotAllowedError' ? 'This mirror needs your camera. Allow camera access and reload.'
      : e.name === 'NotFoundError' ? 'No camera found.' : `Something went wrong: ${e.message}`);
  }
})();
