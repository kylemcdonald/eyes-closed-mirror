// Appended to mirror.js by profile.mjs, so it runs inside that module and sees its variables. The mirror starts and runs
// as it always does. Once the eyes are on screen this times every stage of its loop, then the same loop with the models
// on MediaPipe. It also checks two things on this very device: that no frame is drawn with results from another frame, and
// that both ways of running the models give the same answers.
{
  const now = () => performance.now();
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const raf = () => new Promise((r) => requestAnimationFrame(r));
  const post = (kind, body) => fetch('/profile/' + kind, { method: 'POST', body }).catch(() => {});
  // The phone may lie untouched long enough to lock itself. Safari grants this after a tap.
  const awake = () => navigator.wakeLock?.request('screen').catch((e) => post('log', `the screen may lock: ${e.message}`));
  addEventListener('click', awake, { capture: true, once: true });
  const box = Object.assign(document.createElement('pre'), { style: `position:fixed;left:0;right:0;bottom:0;z-index:50;margin:0;padding:12px 14px calc(12px + env(safe-area-inset-bottom));
    background:rgba(0,0,0,.78);color:#fff;font:12px/1.35 ui-monospace,Menlo,monospace;white-space:pre-wrap;max-height:72vh;overflow:auto;-webkit-user-select:text;user-select:text` });
  document.body.append(box);
  const say = (s) => { box.textContent = s; post('log', s); };
  addEventListener('error', (e) => post('log', `error: ${e.message} ${e.filename}:${e.lineno}`));
  addEventListener('unhandledrejection', (e) => post('log', `rejected: ${e.reason?.stack || e.reason}`));
  for (const k of ['warn', 'info']) { // what the mirror says about its models
    const own = console[k];
    console[k] = (...a) => { own.apply(console, a); if (/WebGPU|models on|segmenter/.test(a[0])) post('log', a.map((v) => v?.message ?? v).join(' ')); };
  }

  // ---------------------------------------------------------------- spans: wall-clock time per stage
  // The loop does one thing after another, also while it waits for the GPU, so stages can simply be nested.
  const rec = { on: false, halt: false, cur: null, stack: [], rows: [], start: 0, looks: 0 };
  const span = (name, f) => function (...args) {
    const row = rec.cur;
    if (!row) return f.apply(this, args);
    const key = [...rec.stack, name].join('>'), t = now();
    rec.stack.push(name);
    const end = () => { row[key] = (row[key] || 0) + now() - t; rec.stack.pop(); };
    let r;
    try { r = f.apply(this, args); } catch (e) { end(); throw e; }
    if (r?.then) return r.then((v) => { end(); return v; }, (e) => { end(); throw e; });
    end();
    return r;
  };
  const wrap = (o, k, name) => { o[k] = span(name, o[k]); };

  // Note which camera frame a result was made from.
  let frame = 0;
  const dated = (f) => (...a) => { const of = frame, r = f(...a), mark = (v) => v && Object.assign(v, { of }); return r?.then ? r.then(mark) : mark(r); };

  // The mirror calls its own functions by name, so replacing the names is enough. Safari only queues canvas drawing, so
  // whatever reads the frame first pays for the copy. Wait for it here instead.
  const copyFrame = grabFrame, readPixel = CanvasRenderingContext2D.prototype.getImageData;
  const copy = span(demo ? 'synthetic camera (not in the app)' : 'camera frame to canvas', (t) => copyFrame(t) && !!readPixel.call(frameCtx, 0, 0, 1, 1));
  grabFrame = (t) => {
    if (rec.halt) return false; // the comparison has the page to itself
    rec.cur = rec.on ? {} : null; rec.stack = []; rec.start = now(); rec.looks = 0;
    const fresh = copy(t);
    if (fresh) frame++; else rec.cur = null;
    return fresh;
  };
  const draw = paint;
  paint = (t, fresh) => {
    draw(t, fresh);
    const late = [lastResult, ...Object.values(occ.layers)].some((v) => v && v.of !== frame);
    if (fresh && rec.cur) rec.rows.push({ start: rec.start, end: now(), face: !!lastResult?.faceLandmarks?.length, active: !!displayed.active, looks: rec.looks, late, stages: rec.cur });
    rec.cur = null;
  };
  update = span('track the points', update);
  updateOcclusion = span('merge the mask', updateOcclusion);
  render = span('draw', render);
  segmentCrop = dated(span('hand mask (MediaPipe)', segmentCrop));
  findFace = dated(findFace);
  trackerReady.then((l) => wrap(l, 'detect', 'landmarks (MediaPipe)'));
  // Drawing to a small canvas and reading it back is how a face or a hand is cut out for a model.
  for (const k of ['drawImage', 'getImageData']) wrap(CanvasRenderingContext2D.prototype, k, 'cut out');
  if (globalThis.GPUBuffer) {
    const wait = span('wait for the GPU', GPUBuffer.prototype.mapAsync);
    GPUBuffer.prototype.mapAsync = function (...a) { if (rec.stack.at(-1) === 'landmarks (WebGPU)') rec.looks++; return wait.apply(this, a); };
  }
  const load = loadModels;
  loadModels = async () => {
    await load();
    if (!gpu || gpu.timed) return;
    gpu.timed = true;
    wrap(gpu, 'face', 'landmarks (WebGPU)');
    const send = span('hand mask: cut out and send', gpu.masks);
    gpu.masks = async (...a) => {
      const of = frame, m = await send(...a), read = span('hand mask: wait for the rest', m.read);
      return { rects: m.rects, read: async () => (await read()).map((layer) => Object.assign(layer, { of })) };
    };
  };

  const stats = (a) => { const s = a.slice().sort((p, q) => p - q); return { mean: s.reduce((p, q) => p + q, 0) / s.length, median: s[s.length >> 1], p90: s[Math.floor(s.length * 0.9)] }; };
  let cameraFrames = 0;
  async function collect(seconds) {
    if (!demo && 'requestVideoFrameCallback' in video && !cameraFrames) { const count = () => { cameraFrames++; video.requestVideoFrameCallback(count); }; count(); }
    rec.rows = []; rec.on = true;
    const seen = cameraFrames, from = now();
    await sleep(seconds * 1000);
    rec.on = false;
    const camera = (cameraFrames - seen) / (now() - from) * 1000;
    await idle();
    const rows = rec.rows, used = rows.filter((r) => r.face && r.active);
    if (used.length < 2) return { fps: 0, frames: rows.length, detected: 0, behind: 0, stages: {} };
    const keys = [...new Set(used.flatMap((r) => Object.keys(r.stages)))];
    // parents before children, siblings in the order they first ran
    const order = (k) => k.split('>').map((_, i, a) => String(keys.indexOf(a.slice(0, i + 1).join('>'))).padStart(3, '0')).join('>');
    const waits = (r) => Object.entries(r.stages).reduce((t, [k, v]) => t + (k.endsWith('wait for the GPU') ? v : 0), 0);
    return {
      fps: (rows.length - 1) / (rows.at(-1).start - rows[0].start) * 1000, camera: camera || undefined, frames: rows.length, detected: used.length,
      behind: stats(used.map((r) => r.end - r.start)).mean, waiting: stats(used.map(waits)).mean,
      looks: stats(used.map((r) => r.looks)).mean, late: used.filter((r) => r.late).length,
      stages: Object.fromEntries(keys.sort((a, b) => (order(a) < order(b) ? -1 : 1)).map((k) => [k, stats(used.map((r) => r.stages[k] || 0))])),
      timeline: rows.map((r) => [Math.round(r.start - rows[0].start), +(r.end - r.start).toFixed(1)]),
    };
  }

  // ---------------------------------------------------------------- the same loop with the models on MediaPipe
  // turns: one hand crop per frame, the other one kept from the frame before, as the mirror did until it got WebGPU
  async function onMediaPipe(turns, f) {
    const as = { gpu, segment };
    await idle();
    gpu = null;
    if (turns) {
      const kept = [];
      let turn = 0;
      segment = async (pts) => {
        const { crops } = eyeBand(pts), one = turn++ % 2;
        crops.forEach((c, i) => { if (i === one || !kept[i]) kept[i] = segmentCrop(c, i); });
        return kept;
      };
    }
    await sleep(700);
    try { return await f(); } finally { await idle(); ({ gpu, segment } = as); }
  }

  // ---------------------------------------------------------------- both on the last frame: do they agree?
  async function compare() {
    const lm = imageLM.detect(frameSource).faceLandmarks[0];
    if (!lm) return { error: 'no face in the last frame' };
    const { crops } = eyeBand(bandOf(lm)), iod = Math.hypot((lm[33].x - lm[263].x) * W, (lm[33].y - lm[263].y) * H);
    const own = await gpu.face(frameSource, lm), a = await (await gpu.masks(frameSource, crops)).read(), b = crops.map((c, i) => segmentCrop(c, i));
    const same = (l, m) => l.live.reduce((n, v, k) => n + (v > 127 === m.live[k] > 127 && l.body[k] > 127 === m.body[k] > 127), 0) / l.live.length;
    return { landmarks: own && STABLE.reduce((t, i) => t + Math.hypot((own[i].x - lm[i].x) * W, (own[i].y - lm[i].y) * H), 0) / STABLE.length / iod, masks: a.map((l, i) => same(l, b[i])) };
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
    while (!(state.phase === 'ready' && state.revealed && occ.ready && state.amount === 1)) await sleep(100);
    const ua = navigator.userAgent, device = /iPhone/.test(ua) ? 'iPhone' : /iPad/.test(ua) ? 'iPad' : /Android/.test(ua) ? 'Android' : /Chrome/.test(ua) ? 'Chrome' : 'Safari';
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const r = { id: new Date().toISOString().replace(/[:.]/g, '-'), device, agent: ua, camera: !demo, width: W, height: H, touch: phone, screen: [screen.width, screen.height, devicePixelRatio], isolated: crossOriginIsolated,
      models: gpu?.trusted ? 'WebGPU' : 'MediaPipe', renderer: gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER), phases: {} };
    { let a = now(), b, step = Infinity; for (let i = 0; i < 200; i++) { while ((b = now()) === a); step = Math.min(step, b - a); a = b; if (step < 0.01) break; } r.timerUs = step * 1000; }
    if (phone) awake();
    const S = +(params.get('seconds') ?? 8), run = async (name, seconds) => { r.phases[name] = await collect(seconds); post('partial', JSON.stringify(r)); };
    const parts = gpu ? 4 : 1, hold = (i, what) => say(`${i} of ${parts}: ${what}\nHold the phone as you normally would.`);
    hold(1, `the new mirror, models on ${r.models}`);
    await sleep(1000);
    await run(`the new mirror (${r.models})`, S);
    if (gpu) {
      hold(2, 'the mirror as it was before');
      occ.seg ??= await createSegmenter();
      await onMediaPipe(true, () => run('as it was (MediaPipe, hand crops taking turns)', S * 0.75));
      hold(3, 'without WebGPU');
      await onMediaPipe(false, () => run('the new mirror without WebGPU', S * 0.75));
      hold(4, 'the new mirror again');
      await sleep(700);
      await run('the new mirror, again', S * 0.75);
    }
    say('You can put the phone down.');
    rec.halt = true; await idle();
    { const t = []; for (let i = 0; i < 40; i++) t.push(await raf()); r.refresh = 1000 / stats(t.slice(1).map((v, i) => v - t[i])).median; } // 30 means Low Power Mode
    if (gpu) r.compared = await compare().catch((e) => ({ error: String(e?.message || e) }));
    rec.halt = false;
    await post('result', JSON.stringify(r));
    box.textContent = 'Done, results sent. Thank you.\n\n' + Object.entries(r.phases).map(([k, p]) => `${k}\n  ${p.fps.toFixed(1)} fps, ${p.behind.toFixed(0)} ms behind the camera, ${p.late} of ${p.detected} frames out of step`).join('\n');
  })();
}
