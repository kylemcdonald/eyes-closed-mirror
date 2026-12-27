// Shared MediaPipe helpers + landmark sets for the eye-region swap.
export const MP_VERSION = '0.10.14';
const MP = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`;
const MODEL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

// One WASM fileset shared by every task (the ~9 MB wasm is downloaded and compiled once).
let filesetPromise = null;
function vision() {
  return (filesetPromise ??= (async () => {
    const mod = await import(`${MP}/vision_bundle.mjs`);
    return { mod, fileset: await mod.FilesetResolver.forVisionTasks(`${MP}/wasm`) };
  })());
}
// Download everything the landmarker needs into the browser's cache, without starting any of it.
export async function prefetchLandmarker() {
  const wasm = ['vision_wasm_internal.js', 'vision_wasm_internal.wasm'].map((f) => `${MP}/wasm/${f}`);
  await Promise.all([`${MP}/vision_bundle.mjs`, ...wasm, MODEL].map(async (u) => (await fetch(u)).arrayBuffer()));
}
async function withDelegate(make) {
  try { return await make('GPU'); } catch (e) { console.warn('GPU delegate failed, using CPU', e); return await make('CPU'); }
}

export async function createLandmarker(runningMode = 'IMAGE') {
  const { mod, fileset } = await vision();
  return withDelegate((delegate) => mod.FaceLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: MODEL, delegate },
    runningMode, numFaces: 1, outputFaceBlendshapes: true,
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
const SEG_MODEL = 'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite';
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

export function blendshape(result, name) {
  const cats = result?.faceBlendshapes?.[0]?.categories;
  return cats?.find((c) => c.categoryName === name)?.score ?? null;
}
export const eyesClosedScore = (r) => {
  const a = blendshape(r, 'eyeBlinkLeft'), b = blendshape(r, 'eyeBlinkRight');
  return a == null ? null : (a + b) / 2;
};

// Mean displacement of the stable landmarks between two detections, in units of inter-ocular distance.
// Small = the edit preserved the face geometry, so it can be mapped back onto the original capture.
export function stableDrift(a, b) {
  const iod = Math.hypot(a[33].x - a[263].x, a[33].y - a[263].y);
  let s = 0;
  for (const i of STABLE) s += Math.hypot(a[i].x - b[i].x, a[i].y - b[i].y);
  return s / STABLE.length / iod;
}
