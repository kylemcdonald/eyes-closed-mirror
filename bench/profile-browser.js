// Appended to mirror.js by profile.mjs, so it runs inside that module and sees its variables. The mirror starts and runs
// as it always does. Once the eyes are on screen this times every stage of its loop, then the same loop with the models
// on MediaPipe. It also checks two things on this very device: that no frame is drawn with results from another frame, and
// that both ways of running the models give the same answers.
// With &people=2, and on the page /measure of the site, it is another measurement: the mirror for one person, for two, and how long the network takes to close the
// eyes. The second person is a made-up face next to the real one, so nobody else has to be there.
{
  const now = () => performance.now();
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const raf = () => new Promise((r) => requestAnimationFrame(r));
  const site = typeof MEASURE_TO === 'string'; // the live page: only timings are sent, and nothing else is kept (lib/measure.js)
  const post = (kind, body) => (site ? kind !== 'log' && fetch(MEASURE_TO, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...JSON.parse(body), done: kind === 'result' }, (k, v) => (k === 'timeline' ? undefined : v)) })
    : fetch('/profile/' + kind, { method: 'POST', body }))?.catch?.(() => {});
  // The phone may lie untouched long enough to lock itself. Safari grants this after a tap.
  const awake = () => navigator.wakeLock?.request('screen').catch((e) => post('log', `the screen may lock: ${e.message}`));
  addEventListener('click', awake, { capture: true, once: true });
  const box = Object.assign(document.createElement('pre'), { style: `position:fixed;left:0;right:0;bottom:0;z-index:50;margin:0;padding:12px 14px calc(12px + env(safe-area-inset-bottom));
    background:rgba(0,0,0,.78);color:#fff;font:12px/1.35 ui-monospace,Menlo,monospace;white-space:pre-wrap;max-height:72vh;overflow:auto;-webkit-user-select:text;user-select:text` });
  document.body.append(box);
  const say = (s) => { box.textContent = s; post('log', s); };
  addEventListener('error', (e) => post('log', `error: ${e.message} ${e.filename}:${e.lineno}`));
  addEventListener('unhandledrejection', (e) => post('log', `rejected: ${e.reason?.stack || e.reason}`));
  const closed = []; // each time the network has closed the eyes: how long it took
  for (const k of ['warn', 'info']) { // what the mirror says about its models
    const own = console[k];
    console[k] = (...a) => { own.apply(console, a); const c = /^eyes closed on this device in (\d+) ms \((\w+)\), (\d+) tries/.exec(a[0]); if (c) closed.push({ at: now(), ms: +c[1], on: c[2], tries: +c[3] }); if (/WebGPU|models on|segmenter/.test(a[0])) post('log', a.map((v) => v?.message ?? v).join(' ')); };
  }

  // ---------------------------------------------------------------- spans: wall-clock time per stage
  // The loop does one thing after another, also while it waits for the GPU, so stages can simply be nested.
  const PAIR = site || params.get('people') === '2';
  // The mirror is for one until this measurement says otherwise, and doesn't decide anything by itself
  if (PAIR) { Object.assign(company, { always: false, two: false, until: Infinity }); two = false; }
  const rec = { on: false, halt: false, cur: null, stack: [], rows: [], start: 0, looks: 0 };
  const span = (name, f) => function (...args) {
    const row = rec.cur;
    if (!row) return f.apply(this, args);
    if (PAIR && two) return together(row, name, () => f.apply(this, args));
    const key = [...rec.stack, name].join('>'), t = now();
    rec.stack.push(name);
    const end = () => { row[key] = (row[key] || 0) + now() - t; rec.stack.pop(); };
    let r;
    try { r = f.apply(this, args); } catch (e) { end(); throw e; }
    if (r?.then) return r.then((v) => { end(); return v; }, (e) => { end(); throw e; });
    end();
    return r;
  };
  // For two, the same stage runs twice at the same time: from the start of the first to the end of the last.
  const open = {};
  function together(row, name, f) {
    const o = open[name] ??= { n: 0, t: 0 }; if (!o.n++) o.t = now();
    const end = () => { if (!--o.n) row[name] = (row[name] || 0) + now() - o.t; };
    let r; try { r = f(); } catch (e) { end(); throw e; }
    if (r?.then) return r.then((v) => { end(); return v; }, (e) => { end(); throw e; });
    end(); return r;
  }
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
    if (fresh && guest) guest(t);
    if (fresh) frame++; else rec.cur = null;
    return fresh;
  };
  let guest = null; // draws the made-up second person into the camera picture
  if (PAIR) {
    const paint2 = paintBoth;
    paintBoth = (t, fresh) => {
      paint2(t, fresh); const shown = people.length ? [0, 1].filter((k) => { use(k); const v = crowded[k].lm && !crowded[k].hide && lids && state.amount * state.sure > 0.5; return v; }).length : 0; use(0);
      if (fresh && rec.cur) rec.rows.push({ start: rec.start, end: now(), face: crowded.some((c) => c.lm), active: shown > 0, shown, looks: 0, late: false, stages: rec.cur });
      rec.cur = null;
    };
  }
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
      gap: Math.max(...rows.slice(1).map((r, i) => r.start - rows[i].start)), // the longest time the picture stood still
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
  if (!demo && !PAIR) requestEdit = async (photo) => {
    await sleep(300);
    return { blob: await new Promise((r) => photo.toBlob(r, 'image/jpeg', 0.9)), apiMs: null, model: 'unedited' };
  };

  // ---------------------------------------------------------------- one person, then two
  async function onePersonThenTwo(r, S, run, hold) {
    const pause = () => idle(), both = (n) => rec.rows.filter((q) => q.shown === n).length;
    const { cutHead } = await import('/bench/pair.js'), im = new Image(); im.src = '/bench/faces/synthetic-2.jpg'; await im.decode();
    hold(1, 'one person'); await sleep(1500); await run('one person', 1.5 * S);
    await pause(); const first = lastResult?.faceLandmarks?.[0], head = cutHead(im, imageLM), p = first ? place(first, W, H) : { x: W / 2, y: H / 2, d: W / 4 }, d = Math.min(0.75 * p.d, 0.15 * Math.max(W, 0.6 * H));
    // in the part of the picture that is on the screen: where there is most room
    const cut = W * (1 - Math.min(1, innerWidth / innerHeight / (W / H))) / 2, at = [[0, 0.2], [1, 0.2], [0, 0.5], [1, 0.5], [0, 0.78], [1, 0.78]].map(([x, y]) => [cut + 1.15 * d + x * (W - 2 * cut - 2.3 * d), Math.max(1.6 * d, Math.min(H - 1.8 * d, y * H))]).sort((a, b) => Math.hypot(b[0] - p.x, b[1] - p.y) - Math.hypot(a[0] - p.x, a[1] - p.y))[0];
    const from = now(); guest = (t) => { const f = d / head.d, a = 0.04 * Math.sin(t / 1100); frameCtx.setTransform(f * Math.cos(a), f * Math.sin(a), -f * Math.sin(a), f * Math.cos(a), at[0] + 5 * Math.sin(t / 700), at[1] + 4 * Math.sin(t / 900)); frameCtx.drawImage(head.c, -head.x, -head.y); frameCtx.setTransform(1, 0, 0, 1, 0, 0); };
    company.always = true; company.two = true; beginTwo(first ?? imageLM.detect(frameSource).faceLandmarks[0], lastT);
    hold(2, 'a second person comes in, made up'); r.guest = { x: Math.round(at[0]), y: Math.round(at[1]), eyes: Math.round(d), own: Math.round(p.d) };
    const before = collect(5); r.phases['the second person arrives'] = await before; // with the photo of the second one
    while (now() - from < 15000 && !(people[1]?.lids && people[1].state.phase === 'ready')) await sleep(100);
    r.arrived = people[1]?.lids ? Math.round(r.closed.at(-1)?.at - from) : null; post('partial', JSON.stringify(r));
    hold(3, 'two people'); await run('two people', 1.75 * S);
    r.phases['two people'].both = both(2) / Math.max(1, rec.rows.length);
    await pause(); r.company = { one: company.one, both: company.both, look: company.look, room: company.room };
    guest = null; await sleep(300); await pause(); while (flying[1]) await sleep(50); await pause(); crowd.forget(1); company.always = false; host = 0; endTwo(lastT); company.until = Infinity; hold(4, 'one person again'); await sleep(700); await run('one person, again', S);
  }

  (async () => {
    while (!(state.phase === 'ready' && state.revealed && occ.ready && state.amount === 1)) await sleep(100);
    const ua = navigator.userAgent, device = /iPhone/.test(ua) ? 'iPhone' : /iPad/.test(ua) ? 'iPad' : /Android/.test(ua) ? 'Android' : /Chrome/.test(ua) ? 'Chrome' : 'Safari';
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const r = { id: new Date().toISOString().replace(/[:.]/g, '-'), device, agent: ua, os: (/(?:OS|Version|Chrome)[ /](\d+)[._](\d+)/.exec(ua) ?? []).slice(1).map(Number), camera: !demo, width: W, height: H, touch: phone, screen: [screen.width, screen.height, devicePixelRatio], isolated: crossOriginIsolated,
      models: gpu?.trusted ? 'WebGPU' : 'MediaPipe', renderer: gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER), phases: {} };
    { let a = now(), b, step = Infinity; for (let i = 0; i < 200; i++) { while ((b = now()) === a); step = Math.min(step, b - a); a = b; if (step < 0.01) break; } r.timerUs = step * 1000; }
    if (phone) awake();
    r.closed = closed; r.people = PAIR ? 2 : 1; r.where = eyelids ? { ...(await eyelids.then(({ backend, beside, size }) => ({ backend, beside, size }), () => null)) } : null;
    const S = +(params.get('seconds') ?? 8), run = async (name, seconds) => { r.phases[name] = await collect(seconds); post('partial', JSON.stringify(r)); };
    const parts = PAIR ? 4 : gpu ? 4 : 1, hold = (i, what) => say(`${i} of ${parts}: ${what}\nHold the phone as you normally would.`);
    if (PAIR) await onePersonThenTwo(r, S, run, hold);
    else { hold(1, `the new mirror, models on ${r.models}`); await sleep(1000); await run(`the new mirror (${r.models})`, S); }
    if (gpu && !PAIR) {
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
    if (gpu && !PAIR) r.compared = await compare().catch((e) => ({ error: String(e?.message || e) }));
    rec.halt = false;
    await post('result', JSON.stringify(r));
    box.textContent = `Done, ${site ? 'timings' : 'results'} sent, no picture. Thank you.\n\n` + Object.entries(r.phases).map(([k, p]) => `${k}\n  ${p.fps.toFixed(1)} fps, ${p.behind.toFixed(0)} ms behind the camera, ${p.late} of ${p.detected} frames out of step`).join('\n');
  })();
}
