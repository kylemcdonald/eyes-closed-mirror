// Shared MediaPipe helpers + landmark sets for the eye-region swap.
export const MP_VERSION = '0.10.14';
const MP = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`;
export const MODEL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

// One WASM fileset shared by every task (the ~9 MB wasm is downloaded and compiled once).
let filesetPromise = null;
function vision() {
  return (filesetPromise ??= (async () => {
    const mod = await import(`${MP}/vision_bundle.mjs`);
    return { mod, fileset: await mod.FilesetResolver.forVisionTasks(`${MP}/wasm`) };
  })());
}
async function withDelegate(make) {
  try { return await make('GPU'); } catch (e) { console.warn('GPU delegate failed, using CPU', e); return await make('CPU'); }
}

export async function createLandmarker(runningMode = 'IMAGE', numFaces = 1) {
  const { mod, fileset } = await vision();
  return withDelegate((delegate) => mod.FaceLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: MODEL, delegate },
    runningMode, numFaces, outputFaceBlendshapes: true,
    minFaceDetectionConfidence: 0.5, minFacePresenceConfidence: 0.5, minTrackingConfidence: 0.5,
  }));
}

// MediaPipe's canonical face mesh as triangles (it ships only the edge list; every triangle is a 3-clique of it).
export async function faceTriangles() {
  const { mod } = await vision();
  const nb = Array.from({ length: 478 }, () => new Set());
  for (const { start, end } of mod.FaceLandmarker.FACE_LANDMARKS_TESSELATION) { nb[start].add(end); nb[end].add(start); }
  const tri = [];
  for (let a = 0; a < nb.length; a++) for (const b of nb[a]) if (b > a) for (const c of nb[b]) if (c > b && nb[a].has(c)) tri.push(a, b, c);
  return new Uint16Array(tri);
}

// Occlusion: the multiclass selfie segmenter labels every pixel as background / hair / body-skin / face-skin /
// clothes / other. The eyes are only drawn on face-skin, so whatever else is there (hand, hair, glasses frames, an
// object) stays in front. "Body-skin + clothes" (a hand or sleeve) additionally tells the tracker what is covered.
// (bench/occlusion.html compares this with a hand-landmarker polygon: IoU 0.82 vs 0.41, no false positives.)
export const SEG_BODY_SKIN = 2, SEG_FACE_SKIN = 3, SEG_CLOTHES = 4;
export const SEG_MODEL = 'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite';
export async function createSegmenter() {
  const { mod, fileset } = await vision();
  return withDelegate((delegate) => mod.ImageSegmenter.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: SEG_MODEL, delegate },
    runningMode: 'IMAGE', outputConfidenceMasks: true, outputCategoryMask: false,
  }));
}

// Landmarks that DON'T move when the eyelids close. The eyelid contour itself (and the upper-lid crease)
// is deliberately excluded, so triangles span across the eye and the closed lid in the source image is
// carried over rigidly instead of being stretched to match the open lid in the live frame.
// CORE vertices get blend weight 1, OUTER vertices weight 0: the blend fades out between them.
const R = {
  corners: [33, 133],
  ring2lower: [130, 110, 24, 23, 22, 26, 112, 243],
  ring3: [226, 31, 228, 229, 230, 231, 232, 233, 244, 189, 221, 222, 223, 224, 225, 113],
  browLower: [46, 53, 52, 65, 55],
  browUpper: [70, 63, 105, 66, 107],
  ring4: [143, 111, 117, 118, 119, 120, 121, 128, 245],
};
const L = {
  corners: [263, 362],
  ring2lower: [359, 339, 254, 253, 252, 256, 341, 463],
  ring3: [446, 261, 448, 449, 450, 451, 452, 453, 464, 413, 441, 442, 443, 444, 445, 342],
  browLower: [276, 283, 282, 295, 285],
  browUpper: [300, 293, 334, 296, 336],
  ring4: [372, 340, 346, 347, 348, 349, 350, 357, 465],
};
export const CORE = [...R.corners, ...R.ring2lower, ...R.ring3, ...R.browLower,
  ...L.corners, ...L.ring2lower, ...L.ring3, ...L.browLower, 168, 6];
export const OUTER = [...R.browUpper, ...R.ring4, ...L.browUpper, ...L.ring4, 9, 197, 139, 368];
export const STABLE = [...CORE, ...OUTER];
export const BROWS = [R.browLower, L.browLower];
export const EYE_BANDS = [R, L].map(({ corners, ring2lower, ring3 }) =>
  [...corners, ...ring2lower, ...ring3].map(i => STABLE.indexOf(i)));
export const WEIGHTS = STABLE.map((_, i) => (i < CORE.length ? 1 : 0));

// Extra patches for fitting head pose when a hand covers the eye band.
// Lower cheeks and parts of the jaw can still be visible below a palm.
// Their appearance can change during speech or a turn, so require texture
// agreement and a fit consistent with the other patches. Avoid the lips.
export const HEAD = [
  10, 151, 108, 337, 67, 297, 109, 338, 69, 299, 104, 333, 103, 332, // forehead
  1, 4, 5, 195, 45, 275, 48, 278, 64, 294, 129, 358, 98, 327,       // nose
  116, 345, 123, 352, 50, 280, 101, 330, 36, 266,                   // cheekbones
  68, 298, 71, 301, 156, 383, 35, 265, 227, 447,                   // temples
  // Widely separated patches below a palm over both eyes. Stay off the lips.
  147, 376, 187, 411, 205, 425, 207, 427, 192, 416, 212, 432, 2, 97, 326,
  137, 366, 177, 401, 93, 323, 132, 361, 58, 288, 172, 397, 150, 379, 149, 378, 169, 394,
].filter((i) => !STABLE.includes(i));

export const EYE_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246];
export const EYE_L = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466];

// Test the entire lid contours against the visible camera rectangle, including
// the crop from object-fit: cover. A partial face can still have a full set
// of predicted landmarks, even for an eye outside the sensor.
export function capturePose(lm, w, h, viewW = w, viewH = h) {
  const a = lm[33], b = lm[263];
  const dx = (b.x - a.x) * w, dy = (b.y - a.y) * h;
  const iod = Math.hypot(dx, dy);
  const scale = Math.max(viewW / w, viewH / h);
  const margin = Math.max(2, 0.05 * iod);
  const xLimit = (w - viewW / scale) / 2 + margin;
  const yLimit = (h - viewH / scale) / 2 + margin;
  const inside = i => {
    const x = lm[i].x * w, y = lm[i].y * h;
    return x >= xLimit && x <= w - xLimit && y >= yLimit && y <= h - yLimit;
  };
  const framed = EYE_R.every(inside) && EYE_L.every(inside);
  // Measure across the eye line so rolling the head doesn't masquerade as
  // turning it. Depth catches turns where the model foreshortens the nose.
  const nx = (lm[1].x - (a.x + b.x) / 2) * w, ny = (lm[1].y - (a.y + b.y) / 2) * h;
  const yaw = (nx * dx + ny * dy) / (iod * iod);
  const faceHeight = Math.hypot((lm[152].x - lm[10].x) * w, (lm[152].y - lm[10].y) * h);
  // 1 = as far as the head may turn or nod for a photo
  const turn = Math.max(Math.abs(yaw) / 0.16, Math.abs(b.z - a.z) * w / (0.28 * iod), Math.abs(lm[152].z - lm[10].z) * w / (0.4 * faceHeight));
  return { iod, yaw, framed, turn, facing: turn < 1 };
}

export function captureHint(pose) {
  if (!pose?.framed) return 'Center your face';
  if (!pose.facing) return 'Face the camera';
  if (pose.iod <= 40) return 'Move closer';
  return '';
}

// Draw a square of a picture onto all of an N x N canvas. The square may stick out of the picture, as around a face close to
// the camera. Only ask for pixels that exist: Safari has a history of placing the rest wrong
// (https://bugs.webkit.org/show_bug.cgi?id=116991), and a photo that shifts leaves its landmarks behind.
export function drawSquare(ctx, img, x, y, s, N) {
  const k = N / s, x0 = Math.max(0, x), y0 = Math.max(0, y), w = Math.min(img.width, x + s) - x0, h = Math.min(img.height, y + s) - y0;
  if (w > 0 && h > 0) ctx.drawImage(img, x0, y0, w, h, (x0 - x) * k, (y0 - y) * k, w * k, h * k);
}
// For ?test=1: how far this browser moves a picture when the square does stick out, as a share of the square. 0 = it doesn't.
export function cutFault() {
  const c = document.createElement('canvas'), o = document.createElement('canvas'), x = c.getContext('2d', { alpha: false, willReadFrequently: true }), y = o.getContext('2d');
  c.width = 720; c.height = 1280; o.width = o.height = 256; x.fillStyle = '#fff'; x.fillRect(340, 580, 80, 80);
  y.fillRect(0, 0, 256, 256); y.drawImage(c, -120, 140, 960, 960, 0, 0, 256, 256);
  const d = y.getImageData(0, 0, 256, 256).data; let u = 0, v = 0, n = 0;
  for (let i = 0; i < 65536; i++) if (d[i * 4] > 128) { u += i % 256 + 0.5; v += (i >> 8) + 0.5; n++; }
  return n ? Math.hypot(u / n / 256 - 500 / 960, v / n / 256 - 480 / 960) : 9;
}

export function blendshape(result, name) {
  const cats = result?.faceBlendshapes?.[0]?.categories;
  return cats?.find((c) => c.categoryName === name)?.score ?? null;
}
export const eyesClosedScore = (r) => {
  const a = blendshape(r, 'eyeBlinkLeft'), b = blendshape(r, 'eyeBlinkRight');
  return a == null ? null : (a + b) / 2;
};

// The same for each eye, [the subject's right, left], or null without a face.
export const eyesShut = (r) => {
  const right = blendshape(r, 'eyeBlinkRight'), left = blendshape(r, 'eyeBlinkLeft');
  return right == null ? null : [right, left];
};

// Mean displacement of the stable landmarks between two detections, in units of inter-ocular distance.
// Small = the edit preserved the face geometry, so it can be mapped back onto the original capture.
export function stableDrift(a, b) {
  const iod = Math.hypot(a[33].x - a[263].x, a[33].y - a[263].y);
  let s = 0;
  for (const i of STABLE) s += Math.hypot(a[i].x - b[i].x, a[i].y - b[i].y);
  return s / STABLE.length / iod;
}

// Project the face normal onto the image. MediaPipe z increases away from
// the camera. Cross the forehead-to-chin vector with the eye line so a
// roll doesn't turn yaw correction into a horizontal slide.
export function faceNormal(rx, ry, rz, dx, dy, dz) {
  const x = dy * rz - dz * ry, y = dz * rx - dx * rz, z = dx * ry - dy * rx;
  const norm = Math.hypot(x, y, z);
  return norm > 1e-8 ? [x / norm, y / norm] : [0, 0];
}

// The lid stands forward of the chord between the corners. Approximate it
// as a shallow cap, with the largest visible displacement on the nearer eye.
// Use the person's own eye separation for scale. Taper towards the socket
// and keep the nose and brow fixed. Tracking always uses the original points.
export function projectLids(out, pts, w, h, span, dz, normal, reference) {
  out.set(pts);
  const dx = (normal[0] - reference[0]) / w, dy = (normal[1] - reference[1]) / h;
  const yaw = dz / Math.max(span, 1);
  EYE_BANDS.forEach((indices, side) => {
    const height = span * (0.043 + (side ? -1 : 1) * 0.011 * yaw);
    for (let j = 0; j < indices.length; j++) {
      const k = indices[j] * 2;
      const rise = height * (j < R.corners.length ? 1 : j < R.corners.length + R.ring2lower.length ? 0.85 : 0.6);
      out[k] += dx * rise;
      out[k + 1] += dy * rise;
    }
  });
}

// Project a rounded nose bridge in camera pixels. The face mesh often puts
// the hidden eye corner on the visible side of the nose, so a depth test of
// its triangles cannot recover this silhouette. 168 to 197 runs down the
// ridge, 193 and 417 span its width. Use 3D distances to undo foreshortening.
const OUTER_R = STABLE.indexOf(33) * 2, OUTER_L = STABLE.indexOf(263) * 2;
const ROOT = STABLE.indexOf(168) * 2, RIDGE = STABLE.indexOf(197) * 2;
const INNER_R = STABLE.indexOf(133) * 2, INNER_L = STABLE.indexOf(362) * 2;
export function bridgePlane(depth, pts, w, h, dz, width, t, observed, missingMs = 0, drift = 0) {
  const out = depth.bridge;
  const iod = Math.hypot((pts[OUTER_L] - pts[OUTER_R]) * w, (pts[OUTER_L + 1] - pts[OUTER_R + 1]) * h, dz);
  const x = pts[ROOT] * w, y = pts[ROOT + 1] * h;
  const dx = pts[RIDGE] * w - x, dy = pts[RIDGE + 1] * h - y;
  const length = Math.hypot(dx, dy);
  if (!(iod > 1 && length > 0.04 * iod)) return 0;
  const side = Math.sign(dz);
  const nx = side * dy / length, ny = -side * dx / length;
  // Width relative to head size is stable even while turning. Smooth just
  // this ratio, never the edge position, so quick motion is not delayed.
  const ratio = Math.max(0.055, Math.min(0.095, 0.45 * width / iod));
  const dt = t - depth.time;
  depth.time = t;
  if (!(dt >= 0 && dt < 300)) depth.radius = ratio;
  else depth.radius += (ratio - depth.radius) * dt / (150 + dt);
  // The distance from the far eye to the contour is sensitive to small
  // changes of pose when switching between tracked patches and landmarks.
  // Damp these changes in eye coordinates so translation has no lag.
  const a = side > 0 ? OUTER_L : OUTER_R, b = side > 0 ? INNER_L : INNER_R;
  const cx = (pts[a] + pts[b]) * w / 2, cy = (pts[a + 1] + pts[b + 1]) * h / 2;
  // 168 is on the *front* of the ridge. For a round cross section, its
  // projection already moves radius * sin(yaw) towards the silhouette.
  // Leave a small margin for the flat top of the bridge and depth noise.
  const remaining = depth.radius * (1 - 0.85 * Math.abs(dz) / iod);
  // A rigid fit keeps projecting the full eye after part of it disappears.
  // Let a persistently narrower detection clip the hidden part at the nose.
  // If detection then stops, widen the margin only where the two disagreed.
  let hidden = 0;
  if (observed) {
    const full = Math.hypot((pts[a] - pts[b]) * w, (pts[a + 1] - pts[b + 1]) * h);
    const seen = Math.hypot(observed[a] - observed[b], observed[a + 1] - observed[b + 1]);
    const uncertainty = Math.max(0, Math.min(1, missingMs / 180));
    // With a detection, correct the distance from the centre to the
    // inner corner (half the span). Reserve more room during a dropout.
    hidden = Math.max(0, Math.min(full * 0.75, (full - seen) * (0.5 + 1.5 * uncertainty))) / iod;
  }
  // Release promptly as the eye comes back into view.
  const lag = hidden < depth.hidden ? 20 : 75;
  const follow = side === depth.side && dt >= 0 && dt < 150 ? dt / (lag + dt) : 1;
  depth.hidden = follow * hidden + (1 - follow) * (depth.hidden || 0);
  const gap = (nx * (cx - x) + ny * (cy - y)) / iod - remaining - depth.hidden;
  const keep = side === depth.side && dt >= 0 && dt < 150 ? 40 / (40 + dt) : 0;
  depth.gap = gap + (keep ? keep * Math.max(-0.02, Math.min(0.02, depth.gap - gap)) : 0);
  depth.side = side;
  out[0] = nx; out[1] = ny;
  out[2] = nx * cx + ny * cy - depth.gap * iod;
  out[3] = Math.max(1.5, 0.035 * iod);
  // Blend in gradually between slight and moderate yaw. Positive means
  // the subject's left eye (right in the unmirrored image) is farther away.
  const yaw = Math.abs(dz) / iod;
  const blend = Math.max(0, Math.min(1, (yaw - 0.2) / 0.3));
  const turn = blend * blend * (3 - 2 * blend);
  // Reserve more room for an uncertain, partly observed turn. At a full
  // profile the projection already compresses the far eye against the nose.
  const profile = Math.min(1, Math.max(0, (yaw - 0.55) / 0.2));
  out[2] += iod * 0.15 * drift * turn * (1 - profile);
  return side * turn;
}
