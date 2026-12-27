// Appended to mirror.js by profile.mjs, so it runs inside that module and sees its variables. The mirror starts and
// runs as it always does. Once the eyes are on screen this times every stage of its real loop, then stops the loop and
// tries other ways of doing the slow stages on one saved frame, then runs the loop again to see what heat does.
import { MP_VERSION } from './face.js';
{
  const now = () => performance.now();
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const raf = () => new Promise((r) => requestAnimationFrame(r));
  const post = (kind, body) => fetch('/profile/' + kind, { method: 'POST', body }).catch(() => {});
  // Half of this runs with the phone lying untouched, long enough for it to lock itself. Safari grants this after a tap.
  const awake = () => navigator.wakeLock?.request('screen').catch((e) => post('log', `the screen may lock: ${e.message}`));
  addEventListener('click', awake, { capture: true, once: true });
  const box = Object.assign(document.createElement('pre'), { style: `position:fixed;left:0;right:0;bottom:0;z-index:50;margin:0;padding:12px 14px calc(12px + env(safe-area-inset-bottom));
    background:rgba(0,0,0,.78);color:#fff;font:12px/1.35 ui-monospace,Menlo,monospace;white-space:pre-wrap;max-height:72vh;overflow:auto;-webkit-user-select:text;user-select:text` });
  document.body.append(box);
  const say = (s) => { box.textContent = s; post('log', s); };
  addEventListener('error', (e) => post('log', `error: ${e.message} ${e.filename}:${e.lineno}`));
  addEventListener('unhandledrejection', (e) => post('log', `rejected: ${e.reason?.stack || e.reason}`));

  // ---------------------------------------------------------------- spans: nested wall-clock time per stage
  const rec = { on: false, halt: false, cur: null, stack: [], rows: [], fresh: false };
  const span = (name, f) => function (...args) {
    if (!rec.cur) return f.apply(this, args);
    const key = rec.stack.length ? rec.stack.at(-1) + '>' + name : name;
    rec.stack.push(key);
    const t = now();
    try { return f.apply(this, args); }
    finally { rec.cur[key] = (rec.cur[key] || 0) + now() - t; rec.stack.pop(); }
  };
  const wrap = (o, k, name) => { o[k] = span(name, o[k]); };
  // The mirror calls its own functions by name, so replacing the names is enough.
  // Safari only queues canvas drawing, so whatever reads the frame first pays for the copy. Wait for it here instead.
  const copyFrame = grabFrame, readPixel = CanvasRenderingContext2D.prototype.getImageData;
  const grab = span(demo ? 'synthetic camera (not in the app)' : 'camera frame to canvas', (t) => copyFrame(t) && !!readPixel.call(frameCtx, 0, 0, 1, 1));
  grabFrame = (t) => (rec.fresh = grab(t));
  update = span('track', update);
  updateOcclusion = span('hand mask', updateOcclusion);
  segmentCrop = span('segmenter crop', segmentCrop);
  mergeLayers = span('merge crops (js)', mergeLayers);
  render = span('render', render);
  wrap(tracker, 'update', 'optical flow');
  for (const eye of eyeTemplates) wrap(eye, 'refine', 'eye templates (js)');
  wrap(CanvasRenderingContext2D.prototype, 'drawImage', 'drawImage');
  wrap(CanvasRenderingContext2D.prototype, 'getImageData', 'getImageData');
  gl.texSubImage2D = span('texture upload', gl.texSubImage2D);
  trackerReady.then((l) => wrap(l, 'detect', 'face landmarks'));
  const load = loadOcclusion;
  loadOcclusion = async () => { await load(); if (occ.seg && !occ.seg.timed) { occ.seg.timed = true; wrap(occ.seg, 'segment', 'segment() call'); } };
  const MP = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`;
  const mp = import(`${MP}/vision_bundle.mjs`);
  mp.then((m) => wrap(m.MPMask.prototype, 'getAsFloat32Array', 'mask readback'));

  const loop0 = loop;
  let last = null;
  loop = (t) => {
    if (rec.halt) return; // the trials have the page to themselves
    const start = now();
    if (last) { last.gap = start - last.end; last = null; }
    rec.cur = rec.on ? {} : null; rec.fresh = false;
    loop0(t);
    const row = rec.cur; rec.cur = null; rec.stack.length = 0;
    if (!row) return;
    if (rec.fresh && row['track>optical flow']) { // timed by the tracker itself
      row['track>optical flow>read + pyramid (js)'] = tracker.stats.readMs; row['track>optical flow>match patches (js)'] = tracker.stats.lkMs;
    }
    // Rendering is queued, not finished, when loop() returns. Outside the trials this is left as is, so its GPU time
    // shows up in the next frame's first wait, just as it does for a visitor.
    last = { start, end: now(), fresh: rec.fresh, face: !!lastResult?.faceLandmarks?.length, active: !!displayed.active, stages: row };
    rec.rows.push(last);
  };

  const stats = (a) => { const s = a.slice().sort((p, q) => p - q); return { mean: s.reduce((p, q) => p + q, 0) / s.length, median: s[s.length >> 1], p90: s[Math.floor(s.length * 0.9)] }; };
  async function collect(seconds, camFrames) {
    rec.rows = []; last = null; rec.on = true;
    const from = now();
    while (now() - from < seconds * 1000 && rec.rows.filter((r) => r.fresh).length < camFrames) await sleep(100);
    rec.on = false; await raf();
    const rows = rec.rows.filter((r) => r.gap != null), fresh = rows.filter((r) => r.fresh), used = fresh.filter((r) => r.face && r.active);
    if (!used.length) return { fps: 0, frames: fresh.length, detected: 0, work: 0, idle: 0, stages: {} };
    const keys = [...new Set(used.flatMap((r) => Object.keys(r.stages)))];
    // parents before children, siblings in the order they first ran
    const order = (k) => k.split('>').map((_, i, a) => String(keys.indexOf(a.slice(0, i + 1).join('>'))).padStart(3, '0')).join('>');
    const span = (rows.at(-1).end + rows.at(-1).gap - rows[0].start) / 1000;
    const busy = rows.reduce((a, r) => a + r.end - r.start, 0), idle = rows.reduce((a, r) => a + r.gap, 0);
    return {
      fps: fresh.length / span, loops: rows.length / span, frames: fresh.length, detected: used.length,
      work: stats(used.map((r) => r.end - r.start)).mean, busy: busy / fresh.length, idle: idle / fresh.length,
      stages: Object.fromEntries(keys.sort((a, b) => (order(a) < order(b) ? -1 : 1)).map((k) => [k, stats(used.map((r) => r.stages[k] || 0))])),
      timeline: fresh.map((r) => [Math.round(r.start - rows[0].start), +(r.end - r.start).toFixed(1)]),
    };
  }

  // ---------------------------------------------------------------- which WebGL calls block
  // In Safari WebGL runs in another process, so each call that returns a value is a round trip.
  async function traceGL(frames) {
    const proto = WebGL2RenderingContext.prototype, saved = {}, calls = {};
    for (const k of Object.getOwnPropertyNames(proto)) {
      const d = Object.getOwnPropertyDescriptor(proto, k);
      if (typeof d.value !== 'function') continue;
      saved[k] = d.value;
      proto[k] = function (...a) {
        const t = now(), r = d.value.apply(this, a), e = now() - t;
        if (rec.cur) { const c = ((calls[this === gl ? 'mirror' : rec.stack.some((s) => s.endsWith('face landmarks')) ? 'face landmarks' : 'segmenter'] ??= {})[k] ??= { n: 0, ms: 0 }); c.n++; c.ms += e; }
        return r;
      };
    }
    const got = await collect(12, frames);
    Object.assign(proto, saved);
    for (const t of Object.values(calls)) for (const c of Object.values(t)) { c.n /= got.frames; c.ms /= got.frames; }
    return calls;
  }

  // ---------------------------------------------------------------- trials
  const trials = [];
  const packReady = new Promise((ok, no) => document.head.append(Object.assign(document.createElement('script'), { src: '/bench/profile-pack.js', onload: ok, onerror: no })));
  const px = new Uint8Array(4);
  const finish = (g) => g.readPixels(0, 0, 1, 1, g.RGBA, g.UNSIGNED_BYTE, px); // waits for whatever was last drawn to the bound target
  async function trial(group, name, f, { n = 24, warm = 4, note } = {}) {
    const ms = [];
    try {
      for (let i = 0; i < warm + n; i++) { await raf(); const t = now(); const r = f(i); if (r?.then) await r; if (i >= warm) ms.push(now() - t); }
      trials.push({ group, name, ...stats(ms), note: typeof note === 'function' ? note() : note });
    } catch (e) { trials.push({ group, name, error: String(e?.message || e).slice(0, 160) }); }
    const t = trials.at(-1);
    say(`Trying alternatives… you can put the phone down.\n${t.group}: ${t.name} ${t.error ? 'failed: ' + t.error : t.median.toFixed(1) + ' ms'}`);
  }
  const once = (f) => { let v; return () => (v ??= f()); };
  const bytes = async (u) => new Uint8Array(await (await fetch(u)).arrayBuffer());
  const files = once(async () => (await mp).FilesetResolver.forVisionTasks(`${MP}/wasm`));
  const faceModel = once(() => bytes('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'));
  const segModel = once(() => bytes('https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite'));
  const landmarker = async (runningMode, outputFaceBlendshapes, delegate = 'GPU') => (await mp).FaceLandmarker.createFromOptions(await files(),
    { baseOptions: { modelAssetBuffer: (await faceModel()).slice(), delegate }, runningMode, outputFaceBlendshapes, numFaces: 1 });
  const surface = (w, h, cpu) => { const c = Object.assign(document.createElement('canvas'), { width: w, height: h }); c.ctx = c.getContext('2d', { alpha: false, willReadFrequently: cpu }); return c; };
  const only = params.get('only')?.split(',');
  const want = (g) => !only || only.includes(g);

  // The tight crop of the last frame and the mirror's own way of masking it, for profile-webgpu.js
  const cropped = () => {
    const crop = surface(256, 256, true); crop.ctx.drawImage(occ.layers.tight.canvas, 0, 0);
    return { crop, segment(all) { const r = occ.seg.segment(crop), m = (all ? [0, 1, 2, 3, 4, 5] : [SEG_BODY_SKIN, SEG_CLOTHES, SEG_FACE_SKIN]).map((k) => r.confidenceMasks[k].getAsFloat32Array().slice()); r.close(); return m; } };
  };
  const sanity = {}; // [background, hair, body skin, face skin, clothes, other] on the cheeks and forehead
  async function runTrials() {
    const lm = imageLM.detect(frameSource).faceLandmarks[0];
    if (!lm) throw new Error('no face in the saved frame');
    const still = surface(W, H, true); still.ctx.drawImage(frameSource, 0, 0);
    const xs = lm.map((p) => p.x * W), ys = lm.map((p) => p.y * H), x0 = Math.min(...xs), y0 = Math.min(...ys), x1 = Math.max(...xs), y1 = Math.max(...ys);
    const face = Math.max(x1 - x0, y1 - y0);
    // what the tracker reads back each frame
    const roi = [Math.max(0, x0 - 64 - face / 4) | 0, Math.max(0, y0 - 64 - face / 4) | 0]; roi.push(Math.min(W - roi[0], face * 1.5 + 128) | 0, Math.min(H - roi[1], face * 1.5 + 128) | 0);

    if (want('copy')) {
      let v = video;
      if (demo) {
        v = Object.assign(document.createElement('video'), { src: '/profile/face.mp4', muted: true, loop: true, playsInline: true });
        v.style.cssText = 'position:fixed;left:0;top:0;width:2px;height:2px;opacity:0'; document.body.append(v); await v.play();
      }
      const w = v.videoWidth, h = v.videoHeight, cpu = surface(w, h, true), gpu = surface(w, h, false), half = surface(w >> 1, h >> 1, true);
      const tex = texture(), to = fbo(4, 4);
      // draw from the texture, then read the result: only that waits for the upload
      const settle = () => { gl.useProgram(P.comp.p); gl.bindVertexArray(quadVao); gl.bindFramebuffer(gl.FRAMEBUFFER, to.fb); gl.viewport(0, 0, 4, 4); for (const n of ['uWarp', 'uSrcBlur', 'uDstBlur', 'uOcc', 'uSkin']) bindTex(1, warpFbo.tex, P.comp, n); bindTex(0, tex, P.comp, 'uCam'); gl.uniform1i(P.comp.u.uView, 10); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); finish(gl); gl.bindFramebuffer(gl.FRAMEBUFFER, null); };
      await trial('copy', `video to a CPU canvas, ${w}x${h} (now)`, () => { cpu.ctx.drawImage(v, 0, 0); cpu.ctx.getImageData(0, 0, 1, 1); });
      await trial('copy', `video to a CPU canvas, ${w >> 1}x${h >> 1}`, () => { half.ctx.drawImage(v, 0, 0, w >> 1, h >> 1); half.ctx.getImageData(0, 0, 1, 1); });
      await trial('copy', 'video to a GPU canvas + read the tracker\'s region', () => { gpu.ctx.drawImage(v, 0, 0); gpu.ctx.getImageData(...roi); });
      await trial('copy', 'CPU canvas: read the tracker\'s region (now)', () => { still.ctx.getImageData(...roi); }, { note: `${roi[2]}x${roi[3]}` });
      await trial('copy', 'CPU canvas to a texture (now)', () => { gl.bindTexture(gl.TEXTURE_2D, tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, cpu); settle(); });
      await trial('copy', 'video straight to a texture', () => { gl.bindTexture(gl.TEXTURE_2D, tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, v); settle(); });
      if (globalThis.VideoFrame) {
        let format, buf;
        await trial('copy', 'VideoFrame: brightness plane of the tracker\'s region', async () => {
          const f = new VideoFrame(v, { timestamp: Math.round(now() * 1000) }); format = f.format;
          const even = (k) => k & ~1, rect = { x: even(roi[0]), y: even(roi[1]), width: even(Math.min(roi[2], f.codedWidth - roi[0])), height: even(Math.min(roi[3], f.codedHeight - roi[1])) };
          buf ??= new Uint8Array(f.allocationSize({ rect })); await f.copyTo(buf, { rect }); f.close();
        }, { note: () => `format ${format}` });
      }
      gl.deleteTexture(tex); if (demo) { v.pause(); v.remove(); }
    }

    const { ImageSegmenter } = await mp, fileset = await files();

    if (want('face')) {
      const half = surface(W >> 1, H >> 1, true); half.ctx.drawImage(still, 0, 0, W >> 1, H >> 1);
      const crop = surface(320, 320, true), k = faceCrop(lm); crop.ctx.drawImage(still, k.x, k.y, k.s, k.s, 0, 0, 320, 320);
      await trial('face', 'as now: IMAGE mode, blendshapes, full frame', () => imageLM.detect(still));
      await trial('face', 'as now, half-size frame', () => imageLM.detect(half));
      await trial('face', 'as now, 320 px face crop', () => imageLM.detect(crop));
      let ts = 1;
      for (const [name, args, inputs] of [
        ['IMAGE, no blendshapes', ['IMAGE', false], { 'face crop': crop }],
        ['VIDEO (skips the detector), no blendshapes', ['VIDEO', false], { 'full frame': still, 'face crop': crop }],
        ['IMAGE on the CPU, blendshapes', ['IMAGE', true, 'CPU'], { 'full frame': still, 'face crop': crop }],
        ['VIDEO on the CPU, no blendshapes', ['VIDEO', false, 'CPU'], { 'face crop': crop }],
      ]) {
        let l; try { l = await landmarker(...args); } catch (e) { trials.push({ group: 'face', name, error: String(e.message || e).slice(0, 160) }); continue; }
        for (const [what, c] of Object.entries(inputs)) {
          let found = 0;
          await trial('face', `${name}, ${what}`, () => { const r = args[0] === 'VIDEO' ? l.detectForVideo(c, (ts += 33)) : l.detect(c); found += r.faceLandmarks.length; }, { note: () => (found ? undefined : 'NO FACE FOUND') });
        }
        l.close();
      }
    }

    if (want('mask')) {
      const model = await segModel();
      const band = 1.6 * face * 0.95, input = surface(256, 256, false), inputCPU = surface(256, 256, true);
      const crop = (c) => c.ctx.drawImage(still, (x0 + x1 - band) / 2, y0 + face * 0.3 - band / 2, band, band, 0, 0, 256, 256);
      crop(input); crop(inputCPU);
      await trial('mask', 'as now: crop, segment, read 3 masks', () => { crop(input); const r = occ.seg.segment(input); for (const c of [SEG_BODY_SKIN, SEG_CLOTHES, SEG_FACE_SKIN]) r.confidenceMasks[c].getAsFloat32Array(); r.close(); });
      const cheeks = (r) => [0, 1, 2, 3, 4, 5].map((k) => { const m = r.confidenceMasks[k].getAsFloat32Array(); let a = 0;
        for (const p of [50, 280, 151]) { const u = (lm[p].x * W - (x0 + x1 - band) / 2) / band * 256 | 0, v = (lm[p].y * H - (y0 + face * 0.3 - band / 2)) / band * 256 | 0; a += m[v * 256 + u] / 3; } return +a.toFixed(2); });
      const make = async (delegate, extra = {}) => { const canvas = document.createElement('canvas'); return { canvas, s: await ImageSegmenter.createFromOptions(fileset, { canvas, baseOptions: { modelAssetBuffer: model.slice(), delegate }, runningMode: 'IMAGE', outputConfidenceMasks: true, outputCategoryMask: false, ...extra }) }; };
      const { canvas: c, s } = await make('GPU'), g = c.getContext('webgl2');
      await packReady; const pack = packer(g);
      s.segment(inputCPU, (r) => { sanity.gpu = cheeks(r); });
      await trial('mask', 'model only (wait for it, read 1 pixel)', () => { s.segment(inputCPU, (r) => pack(r.confidenceMasks, 1)); });
      await trial('mask', 'model + 3 masks, no copies', () => { s.segment(inputCPU, (r) => { for (const k of [SEG_BODY_SKIN, SEG_CLOTHES, SEG_FACE_SKIN]) r.confidenceMasks[k].getAsFloat32Array(); }); });
      await trial('mask', 'model + 3 masks packed into one 8-bit image', () => { s.segment(inputCPU, (r) => pack(r.confidenceMasks, 256)); });
      s.close();
      let cpu; try { cpu = await make('CPU'); } catch (e) { trials.push({ group: 'mask', name: 'CPU', error: String(e.message || e).slice(0, 160) }); }
      if (cpu) { cpu.s.segment(inputCPU, (r) => { sanity.cpu = cheeks(r); }); await trial('mask', 'model on the CPU + 3 masks', () => { cpu.s.segment(inputCPU, (r) => { for (const k of [SEG_BODY_SKIN, SEG_CLOTHES, SEG_FACE_SKIN]) r.confidenceMasks[k].getAsFloat32Array(); }); }, { n: 8, warm: 2 }); cpu.s.close(); }
    }

    if (want('render')) {
      const pts = projected.slice();
      await trial('render', 'as now: upload the frame, warp, blur, blend', () => { render(pts, true); finish(gl); });
      await trial('render', 'without the upload', () => { render(pts, false); finish(gl); });
      await trial('render', 'show the camera only, no eyes', () => { render(null, false); finish(gl); });
    }
  }

  // ---------------------------------------------------------------- the real loop with parts swapped
  async function startWorker(task, model, delegate = 'GPU') {
    const w = new Worker('/bench/profile-worker.js'); let take;
    w.onmessage = ({ data }) => take(data); w.onerror = (e) => take({ error: e.message });
    const ask = async (message, move = []) => {
      const r = await new Promise((ok) => { take = ok; w.postMessage(message, move); });
      if (r.error) throw new Error(`${task} worker, ${delegate}: ${r.error}`);
      return r;
    };
    await ask({ init: true, task, delegate, mp: MP, model });
    return { ask: (image) => ask({ image }, [image.data.buffer]), stop: () => w.terminate() };
  }
  async function runVariants(report, seconds) {
    const as = { imageLM, segmentCrop, mergeLayers, grabFrame, upload: gl.texSubImage2D };
    say('Loading other versions. You can rest your arm for a few seconds…');
    // whatever this browser can't run is left out, and the reason reported
    const failed = (report.failed = []), attempt = (p) => p.catch((e) => { failed.push(String(e?.message || e).slice(0, 300)); return null; });
    const cpuLM = await attempt(landmarker('IMAGE', true, 'CPU'));
    const maskWorker = await attempt(segModel().then((m) => startWorker('mask', m.slice())));
    const faceWorker = await attempt(faceModel().then((m) => startWorker('face', m.slice())));
    const faceWorkerCPU = await attempt(faceModel().then((m) => startWorker('face', m.slice(), 'CPU')));
    const maskOnGpu = await attempt(import('/bench/profile-webgpu.js').then(async ({ gpuModel }) => gpuModel((await segModel()).slice())));

    // Each crop keeps the head position it was taken at, and mergeLayers slides it to where the head is now, which is
    // what the mirror already does with the crop from the frame before.
    let sent = '', busy = false, count = 0;
    const place = {}, input = surface(256, 256, true), masks = [], faces = []; // [age on arrival, time in the model]
    const middle = () => { let a = 1, b = 0, c = 1, d = 0; for (let i = 0; i < livePts.length; i += 2) { a = Math.min(a, livePts[i]); b = Math.max(b, livePts[i]); c = Math.min(c, livePts[i + 1]); d = Math.max(d, livePts[i + 1]); } return { cx: (a + b) / 2 * W, cy: (c + d) / 2 * H }; };
    const slide = (x, y, s) => { for (const [n, m] of Object.entries(place)) if (occ.layers[n]) Object.assign(occ.layers[n], m, { dx: x + s / 2 - m.cx, dy: y + s / 2 - m.cy }); as.mergeLayers(x, y, s); };
    const sparse = (every) => (name, x, y, s) => { if (occ.layers[name] && (++count < every || name === sent)) return; count = 0; sent = name; as.segmentCrop(name, x, y, s); place[name] = { x, y, s, ...middle() }; };
    const later = (mask) => span('send crop', (name, x, y, s) => { // crop now, use the mask when it comes
      if (busy || name === sent) return;
      input.ctx.fillStyle = '#808080'; input.ctx.fillRect(0, 0, 256, 256); input.ctx.drawImage(frameSource, x, y, s, s, 0, 0, 256, 256);
      const where = { x, y, s, ...middle() }, at = now();
      busy = true; sent = name;
      mask(input.ctx.getImageData(0, 0, 256, 256)).then(({ ms, put }) => {
        const L = occ.layers[name]; if (L) { put(L.live, L.body); place[name] = where; masks.push([now() - at, ms]); }
      }).catch((e) => failed.push(`mask: ${e?.message || e}`)).finally(() => { busy = false; });
    });
    const inWorker = async (image) => {
      const { out, ms } = await maskWorker.ask(image);
      return { ms, put(live, body) { for (let i = 0, k = 0; i < live.length; i++, k += 4) { live[i] = 1 - out[k] / 255; body[i] = out[k + 1] / 255; } } };
    };
    const onWebGPU = async (image) => {
      const t = now(), [p] = await maskOnGpu(image);
      return { ms: now() - t, put(live, body) { for (let i = 0, k = 0; i < live.length; i++, k += 6) { live[i] = 1 - p[k + SEG_FACE_SKIN]; body[i] = Math.min(1, p[k + SEG_BODY_SKIN] + p[k + SEG_CLOTHES]); } } };
    };
    // The same camera frame for tracking and for the screen, without going through the CPU canvas for the screen
    let snap = null;
    const direct = () => {
      grabFrame = (t) => {
        if (!newVideoFrame) return as.grabFrame(t);
        const f = new VideoFrame(video, { timestamp: Math.round(t * 1000) }), draw = frameCtx.drawImage;
        snap?.close(); snap = f;
        frameCtx.drawImage = (_, ...a) => draw.call(frameCtx, f, ...a);
        try { return as.grabFrame(t); } finally { delete frameCtx.drawImage; }
      };
      gl.texSubImage2D = (...a) => as.upload.apply(gl, a.at(-1) === frameSource && snap ? [...a.slice(0, -1), snap] : a);
    };
    // Look for the face in a 320 px crop around where it last was, not in the whole frame. The model sees 256 px either
    // way. (Shrinking the whole frame instead costs more than it saves: Safari scales CPU canvases in software.)
    const near = surface(320, 320, true);
    const aroundFace = (lm) => { let last = null; return { detect: span('face landmarks', (c) => {
      const r0 = c === frameSource && last ? null : lm.detect(c);
      if (r0) { last = r0.faceLandmarks[0]; return r0; }
      const { x, y, s } = faceCrop(last);
      near.ctx.fillStyle = '#808080'; near.ctx.fillRect(0, 0, 320, 320); near.ctx.drawImage(c, x, y, s, s, 0, 0, 320, 320);
      const r = lm.detect(near); last = r.faceLandmarks[0];
      for (const p of last || []) { p.x = (x + p.x * s) / W; p.y = (y + p.y * s) / H; p.z *= s / W; }
      return r;
    }) }; };
    // Neither model on this thread: landmarks and mask both arrive when they are ready (see profile-late.js)
    const { lateLandmarks } = await import('/bench/profile-late.js');
    let late = null;
    const background = (worker) => {
      late = lateLandmarks({ tracker, track: TRACK, faceCrop, detectNow: (c) => as.imageLM.detect(c), send: async (image) => {
        const at = now(), { out, ms } = await worker.ask(image).catch((e) => { failed.push(String(e?.message || e)); return {}; });
        faces.push([now() - at, ms]); return out ?? null;
      } });
      imageLM = { detect: span('face landmarks', late.detect) };
      segmentCrop = later(inWorker); mergeLayers = slide;
    };
    const all = [
      ['landmarks from a face crop', true, () => { imageLM = aroundFace(as.imageLM); }],
      ['landmarks on the CPU, face crop', cpuLM, () => { imageLM = aroundFace(cpuLM); }],
      ['hand mask every 3rd frame', true, () => { segmentCrop = sparse(3); mergeLayers = slide; }],
      ['hand mask in a worker', maskWorker, () => { segmentCrop = later(inWorker); mergeLayers = slide; }],
      ['hand mask on WebGPU', maskOnGpu, () => { segmentCrop = later(onWebGPU); mergeLayers = slide; }],
      ['both models in workers', maskWorker && faceWorker, () => background(faceWorker)],
      ['both models in workers, landmarks on the CPU', maskWorker && faceWorkerCPU, () => background(faceWorkerCPU)],
      ['both models in workers + camera straight to the screen', maskWorker && faceWorker && !demo && globalThis.VideoFrame, () => { background(faceWorker); direct(); }],
    ].filter(([, possible]) => possible);
    for (const [i, [name, , swap]] of all.entries()) {
      say(`Keep holding the phone up… ${i + 1} of ${all.length}: ${name}`);
      for (const n in occ.layers) { const { x, y, s, cx, cy } = occ.layers[n]; place[n] = { x, y, s, cx, cy }; }
      swap();
      await sleep(800); masks.length = faces.length = 0;
      const p = report.phases[name] = await collect(seconds, 1e9);
      const rate = (a) => (a.length ? { perSecond: a.length / seconds, ms: stats(a.map((v) => v[1])).median, age: stats(a.map((v) => v[0])).median } : undefined);
      p.mask = rate(masks); p.landmarks = rate(faces);
      late?.stop(); late = null;
      ({ imageLM, segmentCrop, mergeLayers, grabFrame } = as); gl.texSubImage2D = as.upload; snap?.close(); snap = null;
      while (busy) await sleep(20); // let the last mask arrive before timing the next version
      post('partial', JSON.stringify(report));
      await sleep(300);
    }
    for (const w of [maskWorker, faceWorker, faceWorkerCPU]) w?.stop();
    cpuLM?.close();
    return maskOnGpu;
  }

  // ---------------------------------------------------------------- without a camera, frame the test face like a selfie
  if (demo && (phone || params.has('portrait'))) {
    const setup = setupSource, move = demoTransform;
    setupSource = async () => { await setup(); W = frameSource.width = 720; H = frameSource.height = 1280; };
    demoTransform = (t) => { const T = move(t); T.s *= 0.9 * demoImg.height / H; return T; };
  }

  // ---------------------------------------------------------------- the "edit" is the photo itself
  if (!demo) requestEdit = async (photo) => {
    await sleep(300);
    return { blob: await new Promise((r) => photo.toBlob(r, 'image/jpeg', 0.9)), apiMs: null, model: 'unedited' };
  };

  (async () => {
    while (!(state.phase === 'ready' && state.revealed && occ.seg && state.amount === 1)) await sleep(100);
    const ua = navigator.userAgent, device = /iPhone/.test(ua) ? 'iPhone' : /iPad/.test(ua) ? 'iPad' : /Android/.test(ua) ? 'Android' : /Chrome/.test(ua) ? 'Chrome' : 'Safari';
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const r = { id: new Date().toISOString().replace(/[:.]/g, '-'), device, agent: ua, camera: !demo, width: W, height: H, touch: phone, screen: [screen.width, screen.height, devicePixelRatio], isolated: crossOriginIsolated, gpu: !!navigator.gpu,
      renderer: gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER), settings: demo ? null : (({ frameRate, width, height }) => ({ frameRate, width, height }))(video.srcObject.getVideoTracks()[0].getSettings()), phases: {} };
    { let a = now(), b, step = Infinity; for (let i = 0; i < 200; i++) { while ((b = now()) === a); step = Math.min(step, b - a); a = b; if (step < 0.01) break; } r.timerUs = step * 1000; }
    const S = +(params.get('seconds') ?? 8);
    if (phone) awake();
    say('Hold the phone as you normally would, for a little over a minute…');
    await sleep(1500);
    r.phases['the mirror as it is'] = await collect(S, 1e9);
    r.gl = await traceGL(40);
    post('partial', JSON.stringify(r));
    let maskOnGpu = null;
    if (params.get('variants') !== '0') try { maskOnGpu = await runVariants(r, +(params.get('each') ?? 3)); } catch (e) { post('log', 'variants stopped: ' + (e.stack || e)); }
    say('Trying alternatives… you can put the phone down.');
    rec.halt = true; await sleep(300);
    { const t = []; for (let i = 0; i < 60; i++) t.push(await new Promise((k) => requestAnimationFrame(k))); r.refresh = 1000 / stats(t.slice(1).map((v, i) => v - t[i])).median; } // 30 means Low Power Mode
    if (!demo) { const from = video.getVideoPlaybackQuality?.().totalVideoFrames, t = now(); await sleep(2000); const to = video.getVideoPlaybackQuality?.().totalVideoFrames; if (to > from) r.cameraFps = (to - from) / (now() - t) * 1000; }
    if (params.get('trials') !== '0') try { await runTrials(); } catch (e) { post('log', 'trials stopped: ' + (e.stack || e)); }
    r.trials = trials; r.sanity = sanity;
    if (maskOnGpu) try { say('Comparing WebGL with WebGPU…'); r.webgpu = await (await import('/bench/profile-webgpu.js')).compare({ now, raf, ...cropped(), maskOnGpu, faceTask: await faceModel() }); } catch (e) { r.webgpu = { error: String(e?.message || e) }; }
    rec.halt = false; requestAnimationFrame(loop);
    if (params.get('tail') !== '0') { say('Last part: hold the phone up again for a few seconds.'); await sleep(2500); r.phases['again, after a minute of load'] = await collect(6, 1e9); }
    await post('result', JSON.stringify(r));
    const a = Object.values(r.phases)[0];
    box.textContent = `Done, results sent. Thank you.\n\n${a.fps.toFixed(1)} fps, ${a.work.toFixed(0)} ms per camera frame\n` +
      Object.entries(a.stages).filter(([k]) => !k.includes('>')).map(([k, s]) => `${s.mean.toFixed(1).padStart(6)} ms  ${k}`).join('\n') +
      '\n\n' + trials.map((t) => `${t.error ? 'failed' : t.median.toFixed(1).padStart(6) + ' ms'}  ${t.name}`).join('\n');
  })();
}
