// One of the mirror's models in its own thread, with its own WebGL context, for profile-browser.js. A classic worker,
// because MediaPipe loads its wasm with importScripts.
//   task 'mask': 256x256 crop -> one 8-bit RGBA image: r = face, g = hand or sleeve
//   task 'face': crop around the face -> x, y, z of every landmark (0..1 in the crop), or null
let run;
async function init({ task, delegate, mp, model }) {
  const mod = await import(`${mp}/vision_bundle.mjs`), files = await mod.FilesetResolver.forVisionTasks(`${mp}/wasm`);
  const canvas = new OffscreenCanvas(256, 256), shared = { canvas, baseOptions: { modelAssetBuffer: model, delegate }, runningMode: 'IMAGE' };
  if (task === 'mask') {
    importScripts('/bench/profile-pack.js');
    const seg = await mod.ImageSegmenter.createFromOptions(files, { ...shared, outputConfidenceMasks: true, outputCategoryMask: false });
    const pack = packer(canvas.getContext('webgl2'));
    run = (image) => { let mask; seg.segment(image, (r) => { mask = pack(r.confidenceMasks, 256).slice(); }); return mask; };
  } else {
    const face = await mod.FaceLandmarker.createFromOptions(files, { ...shared, outputFaceBlendshapes: false, numFaces: 1 });
    run = (image) => { const lm = face.detect(image).faceLandmarks[0]; return lm ? Float32Array.from(lm.flatMap((p) => [p.x, p.y, p.z])) : null; };
  }
  run(new ImageData(256, 256)); // compile the shaders now
}
onmessage = async ({ data }) => {
  try {
    if (data.init) { await init(data); return postMessage({ ready: true }); }
    const t = performance.now(), out = run(data.image);
    postMessage({ out, ms: performance.now() - t }, out ? [out.buffer] : []);
  } catch (e) { postMessage({ error: String(e?.stack || e) }); }
};
