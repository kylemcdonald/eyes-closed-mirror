// Debug page (?debug=true): the running mirror, with everything it works from laid out around it.
// Loaded only with that flag. mirror.js calls frame() at the end of every loop, after the picture has been drawn.
// All of it works on a paused frame too: pause, move a slider, and the frozen frame is masked and drawn again.
const CLASSES = [ // the segmenter's labels, in its order
  ['background', '#6b7280'], ['hair', '#c98500'], ['body skin', '#199e70'], ['face skin', '#d95926'], ['clothes', '#3987e5'], ['other', '#9085e9'],
];
const INK = '#f4f1ea', DIM = '#a3a19b', LINE = '#3987e5', BAD = '#e66767', PANEL = '#1a1a19', GRID = '#2c2c2a';
const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const RGB = CLASSES.map(([, c]) => hex(c));

const CSS = `
html:has(body.debug), body.debug { height: auto; overflow: auto; }
body.debug { background: #0d0d0d; -webkit-user-select: text; user-select: text; font-size: 12px; }
body.debug #info, body.debug #thumb, body.debug #hud, body.debug #panel { display: none !important; }
#debugpage { display: grid; grid-template-columns: minmax(0, 1.05fr) minmax(0, 1fr); gap: 12px; padding: 0 12px 12px; box-sizing: border-box; }
#dbg-bar { position: sticky; top: 0; z-index: 10; display: flex; flex-wrap: wrap; gap: 6px 8px; align-items: center; padding: 8px 12px; background: #0d0d0d; border-bottom: 1px solid ${GRID}; }
#dbg-bar button, #dbg-bar select { width: auto; padding: 3px 9px; }
#dbg-bar button.on { background: ${INK}; color: #000; }
#dbg-phase { font-weight: 600; min-width: 6.5em; }
#dbg-msg { color: ${DIM}; flex: 1 1 14em; min-width: 0; }
#debugpage h2 { font-size: 12px; font-weight: 600; margin: 14px 0 6px; }
#debugpage h2 span { font-weight: 400; color: ${DIM}; }
#debugpage .col > h2:first-child { margin-top: 10px; }
body.debug #stage { position: relative; inset: auto; width: 100%; display: block; background: #000; overflow: hidden; margin-top: 10px; }
body.debug #out, body.debug #overlay { inset: 0; width: 100%; height: 100%; object-fit: fill; transition: none; }
body.debug.loading #out { filter: none; transform: none; }
body.debug.loading #spinner { opacity: 0; }
#debugpage .checks { display: flex; flex-wrap: wrap; gap: 3px 12px; margin: 6px 0; }
#debugpage .checks label { display: inline-flex; align-items: center; gap: 5px; cursor: pointer; }
#debugpage input[type=checkbox] { margin: 0; }
#debugpage i.sw { width: 9px; height: 9px; border-radius: 2px; display: inline-block; flex: none; }
#debugpage .tiles { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px; }
#debugpage figure { margin: 0; background: ${PANEL}; cursor: zoom-in; min-width: 0; }
#debugpage figure.big { grid-column: 1 / -1; cursor: zoom-out; }
#debugpage figure canvas { display: block; width: 100%; height: auto; background: #000; }
#debugpage figcaption { padding: 3px 6px 5px; line-height: 1.3; }
#debugpage figcaption small { color: ${DIM}; font-size: 11px; display: block; }
#debugpage .sliders { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 4px 14px; margin: 6px 0; }
#debugpage .sliders label { display: block; } #debugpage .sliders output { float: right; font-variant-numeric: tabular-nums; }
#debugpage .sliders input { display: block; margin: 0; height: 18px; }
#debugpage .tables { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 0 16px; }
#debugpage table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
#debugpage td { padding: 1.5px 0; border-bottom: 1px solid ${GRID}; vertical-align: top; } #debugpage td:first-child { color: ${DIM}; padding-right: 8px; white-space: nowrap; }
#debugpage td:last-child { text-align: right; overflow-wrap: anywhere; }
#debugpage .bad { color: ${BAD}; } #debugpage .ok { color: #0ca30c; }
#dbg-strips { display: block; width: 100%; background: ${PANEL}; }
#dbg-probe { color: ${DIM}; min-height: 1.4em; margin: 4px 0; font-variant-numeric: tabular-nums; }
#dbg-log { font: 11px/1.5 ui-monospace, Menlo, Consolas, monospace; height: 200px; overflow-y: auto; background: ${PANEL}; padding: 6px 8px; margin: 0; white-space: pre-wrap; }
@media (max-width: 900px) { #debugpage { grid-template-columns: minmax(0, 1fr); } #debugpage .tiles { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
`;

// What can be drawn over the live picture: [id, label, colour, on at start]
const LAYERS = [
  ['mesh', 'face mesh', '#8b8f98', false], ['landmarks', 'detected landmarks (478)', '#ffffff', true],
  ['band', 'eye band drawn', '#199e70', true], ['points', 'band points (hollow: weight 0)', '#d55181', true], ['head', 'head anchors', '#c98500', false],
  ['flow', 'optical flow x5', '#3987e5', true], ['residual', 'detector minus drawn x5', '#e66767', false],
  ['covered', 'points ignored: covered', '#ff4d4d', true], ['holes', 'eye openings', '#22d3ee', false],
  ['crops', 'segmenter crops', '#9085e9', true], ['roi', 'flow search area', '#5b6472', false], ['photo', 'photo crop if taken now', '#eda100', false],
];
const TILES = {
  layers: [ // [id, caption, note, uView]
    ['cam', '1 Live frame', 'what the camera sees', 10], ['warp', '2 Closed eyes, warped', 'the edited photo on the tracked mesh', 11],
    ['mask', '3 Blend weight', 'cyan: eye opening, left out of the blur', 2], ['occ', '4 Kept live', 'green: not face skin', 4],
    ['dst', '5 Blur of live', 'face skin only', 6], ['src', '6 Blur of closed eyes', 'same pixels', 5],
    ['off', '7 Colour correction', '5 minus 6, x2 around grey', 7], ['clone', '8 Corrected eyes', '2 plus 7', 8],
    ['weight', '9 Final opacity', '3 without 4', 9], ['feather', 'Without correction', '2 over 1', 3], ['raw', 'Without any blend', '2 pasted on 1', 1], ['final', 'Result', '8 over 1, by 9', 0],
  ],
  seg: [
    ['tightIn', 'Tight crop', 'what the model gets'], ['tightCl', 'Tight labels', ''], ['tightLive', 'Tight: not face skin', ''],
    ['wideIn', 'Wide crop', 'what the model gets'], ['wideCl', 'Wide labels', ''], ['wideLive', 'Wide: not face skin', ''],
    ['merged', 'Combined mask', 'higher of the two, drawn on the picture'], ['body', 'Hand or sleeve', 'steers tracking, holds off photos'],
  ],
  flow: [
    ['cur', 'Flow search area', 'lines: motion x5'], ['key', 'Matched against', ''], ['pose', 'Head in 3D', 'near is bright; seen from the side'],
  ],
  edit: [
    ['sent', 'Photo sent', ''], ['got', 'Photo returned', ''], ['diff', 'Difference x3', 'should be mostly the eyes'],
  ],
};
// Time strips: [key, label, unit, digits, minimum scale, limit]. The limit is where the code changes behaviour.
const STRIPS = [
  ['dt', 'time between frames', 'ms', 0, 40, null], ['track', 'tracking', 'ms', 1, 20, null], ['seg', 'segmenter', 'ms', 1, 20, null], ['lk', 'optical flow', 'ms', 1, 5, null],
  ['speed', 'eye band speed', 'px/frame', 1, 10, null], ['det', 'detector vs drawn, median', 'px', 1, 6, 12], ['res', 'flow mismatch, median', 'grey levels', 1, 10, 15],
  ['rms', 'head lock fit error', 'px', 2, 2, 3.5], ['inl', 'points agreeing', '', 0, 60, null], ['cov', 'eye band covered by hand', '%', 0, 20, 5], ['live', 'eye band kept live', '%', 0, 30, null], ['blink', 'eyes closed score', '', 2, 0.6, 0.45],
];
const N = 360;

export function createDebug(c) {
  const { gl, settings, state, tracker, occ, depth, OCC_N, STABLE, HEAD, TRACK, WEIGHTS } = c;
  tracker.debug = true;
  document.head.append(Object.assign(document.createElement('style'), { textContent: CSS }));
  document.body.classList.add('debug');
  const root = document.createElement('div');
  const tiles = (g) => `<div class="tiles">${TILES[g].map(([id, cap, note]) => `<figure><canvas data-t="${id}" width="480" height="${g === 'layers' || id === 'cur' || id === 'key' || id === 'pose' ? 300 : 480}"></canvas><figcaption>${cap}<small data-n="${id}">${note}</small></figcaption></figure>`).join('')}</div>`;
  // (no element may have the id "dbg": it would become a global that MediaPipe's wasm loader trips over)
  root.innerHTML = `
  <div id="dbg-bar"><span id="dbg-phase"></span><span id="dbg-msg"></span>
    <button data-a="pause" title="p">Pause</button><button data-a="step" title=".">Step</button><button data-a="capture" title="space">Take photo</button>
    <button data-a="reset" title="r">Reset</button><button data-a="shot" title="s">Save snapshot</button><button data-a="json">Copy numbers</button></div>
  <div id="debugpage"><div class="col">
    <div id="dbg-stage"></div>
    <div class="checks" id="dbg-layers">${LAYERS.map(([id, l, col, on]) => `<label><input type="checkbox" value="${id}" ${on ? 'checked' : ''}><i class="sw" style="background:${col}"></i>${l}</label>`).join('')}</div>
    <h2>Settings <span>applied at once, also to a paused frame; not saved</span></h2><div class="sliders" id="dbg-sliders"></div><div class="checks" id="dbg-switches"></div>
    <h2>Last ${N} frames <span>red line: limit the code acts on; hover to read a moment</span></h2><canvas id="dbg-strips"></canvas>
    <h2>Image edit</h2>${tiles('edit')}
    <h2>State</h2><div class="tables" id="dbg-tables"></div>
    <h2>Events</h2><pre id="dbg-log"></pre>
  </div><div class="col">
    <h2>Compositing <span>the eye band, in the order it is built</span></h2>${tiles('layers')}
    <h2>Segmenter <span>hover to read its scores</span></h2>
    <div class="checks">${CLASSES.map(([n, col]) => `<span><i class="sw" style="background:${col}"></i> ${n}</span>`).join('')}</div>
    ${tiles('seg')}<div id="dbg-probe"></div>
    <h2>Tracking</h2>${tiles('flow')}
  </div></div>`;
  document.body.append(root);
  const $ = (s) => root.querySelector(s);
  const stage = document.getElementById('stage'); $('#dbg-stage').append(stage);
  const T = {}, note = {};
  root.querySelectorAll('canvas[data-t]').forEach((el) => { T[el.dataset.t] = el.getContext('2d', { willReadFrequently: false }); });
  root.querySelectorAll('[data-n]').forEach((el) => { note[el.dataset.n] = el; });
  root.querySelectorAll('figure').forEach((f) => { f.onclick = () => f.classList.toggle('big'); });
  const text = (el, s) => { if (el.textContent !== s) el.textContent = s; };

  // ---------------------------------------------------------------- events
  const log = [];
  function event(msg) {
    log.push(`${(performance.now() / 1000).toFixed(2).padStart(8)}  ${msg}`); if (log.length > 400) log.shift();
    const el = $('#dbg-log'), end = el.scrollTop + el.clientHeight > el.scrollHeight - 20;
    el.textContent = log.join('\n'); if (end) el.scrollTop = el.scrollHeight;
  }
  for (const k of ['info', 'warn', 'error']) { // the mirror's own messages; the originals still reach the console
    const orig = console[k].bind(console);
    console[k] = (...a) => { orig(...a); if (/^([WI]\d{4} |INFO:)/.test(a[0])) return; event( // (MediaPipe's own chatter)
      `${k === 'info' ? '' : k.toUpperCase() + ' '}${a.map((x) => x?.message || String(x)).join(' ').slice(0, 300)}`); };
  }
  addEventListener('error', (e) => event(`ERROR ${e.message}`));
  addEventListener('unhandledrejection', (e) => event(`ERROR ${e.reason?.message || e.reason}`));
  const seen = {};
  const watch = (key, v, msg) => { if (key in seen && seen[key] !== v) event(msg(v, seen[key])); seen[key] = v; };

  // ---------------------------------------------------------------- controls
  const api = { paused: false, frame, retune, takeStep };
  let step = false, dirty = false, shot = false;
  function takeStep() { const s = step; step = false; return s; }
  function retune() { const d = dirty; dirty = false; return d && api.paused; }
  const act = {
    pause() { api.paused = !api.paused; $('[data-a=pause]').textContent = api.paused ? 'Resume' : 'Pause'; $('[data-a=pause]').classList.toggle('on', api.paused); event(api.paused ? 'paused' : 'resumed'); },
    step() { if (!api.paused) act.pause(); step = true; },
    capture: c.capture, reset: c.reset, shot() { shot = true; },
    async json() { const s = JSON.stringify(numbers(), null, 1); try { await navigator.clipboard.writeText(s); event('numbers copied to the clipboard'); } catch { console.log(s); event('clipboard not available: numbers printed to the console'); } },
  };
  root.querySelectorAll('[data-a]').forEach((b) => { b.onclick = () => { act[b.dataset.a](); b.blur(); }; });
  addEventListener('keydown', (e) => {
    if (/SELECT|INPUT/.test(e.target.tagName) && e.target.type !== 'checkbox' && e.target.type !== 'range') return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === 'p') act.pause(); else if (e.key === '.') act.step(); else if (e.key === 's') act.shot();
  });
  const slider = (label, min, max, st, get, set) => {
    const l = document.createElement('label'); l.innerHTML = `${label}<output></output><input type="range" min="${min}" max="${max}" step="${st}">`;
    const i = l.querySelector('input'), o = l.querySelector('output'), show = () => { o.textContent = get() || (min === 0 ? 'off' : 0); };
    i.value = get(); show(); i.oninput = () => { set(+i.value); show(); dirty = true; }; $('#dbg-sliders').append(l);
  };
  slider('Tight crop, x band width', 1.1, 3, 0.1, () => occ.tight, (v) => { occ.tight = v; });
  slider('Wide crop, x band width', 0, 6, 0.1, () => occ.wide, (v) => { occ.wide = v < 1 ? 0 : v; });
  slider('Mask starts at', 0.02, 0.9, 0.01, () => occ.lo, (v) => { occ.lo = v; });
  slider('Mask full at', 0.05, 1, 0.01, () => occ.hi, (v) => { occ.hi = v; });
  slider('Blur radius, px', 2, 48, 1, () => settings.blur, (v) => { settings.blur = v; });
  slider('Flow: detector weight', 0.01, 1, 0.01, () => tracker.alpha, (v) => { tracker.alpha = v; });
  const toggle = (label, get, set) => {
    const l = document.createElement('label'); l.innerHTML = `<input type="checkbox">${label}`;
    const i = l.firstChild; i.checked = get(); i.onchange = () => { set(i.checked); dirty = true; }; $('#dbg-switches').append(l);
  };
  toggle('mirror', () => settings.mirror, (v) => { settings.mirror = v; });
  toggle('mask hands', () => settings.occlusion, (v) => { settings.occlusion = v; });
  toggle('optical flow', () => settings.flow, (v) => { settings.flow = v; });
  toggle('head lock', () => tracker.rigidOn, (v) => { tracker.rigidOn = v; if (!v) tracker.reset(); });
  toggle('nose hides far eye', () => !depth.off, (v) => { depth.off = !v; });
  toggle('take photos automatically', () => settings.auto, (v) => { settings.auto = v; });
  const on = (id) => $(`#dbg-layers input[value=${id}]`).checked;
  const COL = Object.fromEntries(LAYERS.map(([id, , col]) => [id, col]));

  // ---------------------------------------------------------------- per frame
  const hist = Object.fromEntries([...STRIPS.map((s) => s[0]), 'flag'].map((k) => [k, new Float32Array(N).fill(NaN)]));
  let head = 0, count = 0, tick = 0, prevBand = null, lastFrameAt = 0, cost = 0, L, box = null, lm = null, lastPts = null;
  const median = (a) => (a.length ? a.sort((p, q) => p - q)[a.length >> 1] : NaN);

  function frame({ pts, fresh, active, t }) {
    const t0 = performance.now();
    L = c.live(); const ar = `${L.W} / ${L.H}`; if (stage.style.aspectRatio !== ar) stage.style.aspectRatio = ar;
    lm = L.lastResult?.faceLandmarks?.[0] || null; lastPts = pts;
    if (fresh) sample(pts);
    if (pts) { // the region the tiles show: the eye band with some room, 16:10
      let x0 = 1, y0 = 1, x1 = 0, y1 = 0;
      for (let i = 0; i < pts.length; i += 2) { x0 = Math.min(x0, pts[i]); x1 = Math.max(x1, pts[i]); y0 = Math.min(y0, pts[i + 1]); y1 = Math.max(y1, pts[i + 1]); }
      const w = (x1 - x0) * L.W * 1.3; box = { x: (x0 + x1) / 2 * L.W - w / 2, y: (y0 + y1) / 2 * L.H - w * 0.3125, w, h: w * 0.625 };
    }
    if (fresh || api.paused) tick++;
    if (tick % 3 === 0 || shot) drawLayers(active);
    if (tick % 3 === 1 || shot) { drawSeg(); drawFlow(pts); }
    if (tick % 6 === 2 || shot) { drawEdit(); drawStrips(); drawTables(active); }
    drawOver(pts, active);
    events();
    if (shot) { shot = false; snapshot(); }
    cost += (performance.now() - t0 - cost) * 0.05;
  }

  function sample(pts) {
    const { W, H } = L, s = tracker.stats, now = performance.now(), v = {};
    v.dt = lastFrameAt ? now - lastFrameAt : NaN; lastFrameAt = now;
    v.track = L.trackLast; v.seg = occ.on ? occ.last : NaN; v.lk = pts ? s.lkMs ?? NaN : NaN;
    if (pts) {
      let m = 0; if (prevBand) for (let i = 0; i < pts.length; i += 2) m += Math.hypot((pts[i] - prevBand[i]) * W, (pts[i + 1] - prevBand[i + 1]) * H);
      v.speed = prevBand ? m / STABLE.length : NaN; prevBand = pts.slice();
    } else { v.speed = NaN; prevBand = null; }
    v.det = pts && lm ? median(STABLE.map((_, i) => Math.hypot(c.detPx[2 * i] - pts[2 * i] * W, c.detPx[2 * i + 1] - pts[2 * i + 1] * H))) : NaN;
    const r = tracker.raw; v.res = pts && r ? median(Array.from(r.r).filter((x) => x < 1e8)) : NaN;
    v.rms = tracker.rigid ? Math.min(99, s.rms ?? NaN) : NaN; v.inl = tracker.rigid ? s.inliers ?? NaN : NaN;
    v.cov = occ.on ? occ.frac * 100 : NaN; v.live = occ.on && pts ? keptLive(pts) : NaN;
    v.blink = lm ? c.eyesClosedScore(L.lastResult) ?? NaN : NaN;
    v.flag = !lm ? 1 : state.unsure ? 3 : tracker.rigid ? 2 : 0;
    for (const k in hist) hist[k][head] = v[k];
    head = (head + 1) % N; count++;
  }
  // share of the band's points sitting on pixels where the live frame is kept
  function keptLive(pts) {
    const [rx, ry, rw, rh] = occ.rect; let n = 0, k = 0;
    for (let i = 0; i < pts.length; i += 2) {
      const u = (pts[i] - rx) / rw * OCC_N | 0, w = (pts[i + 1] - ry) / rh * OCC_N | 0;
      if (u >= 0 && w >= 0 && u < OCC_N && w < OCC_N) { n++; k += occ.mask[w * OCC_N + u] / 255 > (occ.lo + occ.hi) / 2; }
    }
    return n ? 100 * k / n : NaN;
  }

  function events() {
    watch('phase', state.phase, (v, o) => `${o} → ${v}`);
    watch('msg', state.message, (v) => (v ? `“${v}”` : 'message cleared'));
    watch('face', !!lm, (v) => (v ? 'face found' : 'face lost by the detector'));
    watch('seg', occ.ready, () => 'segmenter ready');
    watch('models', L.models, (v) => `models on ${v}`);
    watch('rigid', tracker.rigid, (v) => (v ? `head lock on (${(occ.frac * 100).toFixed(0)}% covered)` : 'head lock off'));
    watch('unsure', !!state.unsure, (v) => (v ? 'tracking unsure: eyes hidden' : 'tracking sure again'));
    watch('refresh', tracker.stats.refreshes || 0, () => 'head lock keyframe refreshed');
    watch('reanchor', tracker.stats.reanchors || 0, () => 'head lock re-anchored to the detector');
    watch('snap', !tracker.rigid && tracker.stats.alpha === 1 && !!lm, (v) => (v ? 'lost sync: jumped to the detector' : 'back in sync'));
    watch('edit', state.got, () => `photo back: ${(state.last.total / 1000).toFixed(1)} s, ${(state.got.bytes / 1024).toFixed(0)} KB`);
    watch('sent', state.sent, (v) => `photo sent (${v.kind})`);
  }

  // ---------------------------------------------------------------- over the live picture
  function drawOver(pts, active) {
    const { W, H } = L, x = c.overlay.getContext('2d');
    x.setTransform(1, 0, 0, 1, 0, 0); x.clearRect(0, 0, W, H);
    if (settings.mirror) x.setTransform(-1, 0, 0, 1, W, 0);
    const u = W / 1280, dot = (px, py, r) => { x.moveTo(px + r, py); x.arc(px, py, r, 0, 7); };
    const label = (s, px, py) => { x.save(); x.translate(px, py); if (settings.mirror) x.scale(-1, 1); x.font = `600 ${20 * u}px system-ui`; x.lineJoin = 'round'; x.textAlign = settings.mirror ? 'right' : 'left'; x.fillStyle = '#fff'; x.strokeStyle = '#000'; x.lineWidth = 4 * u; x.strokeText(s, 0, 0); x.fillText(s, 0, 0); x.restore(); };
    const rect = (r, col, s) => { x.strokeStyle = col; x.lineWidth = 1.5 * u; x.strokeRect(r[0], r[1], r[2], r[3]); if (s) label(s, Math.max(4, r[0] + 4 * u), Math.max(20 * u, r[1] + 21 * u)); };
    if (lm && on('mesh') && depth.tri) {
      x.strokeStyle = COL.mesh; x.globalAlpha = 0.5; x.lineWidth = 0.7 * u; x.beginPath();
      for (let i = 0; i < depth.tri.length; i += 3) { const [a, b, d] = [lm[depth.tri[i]], lm[depth.tri[i + 1]], lm[depth.tri[i + 2]]]; x.moveTo(a.x * W, a.y * H); x.lineTo(b.x * W, b.y * H); x.lineTo(d.x * W, d.y * H); x.closePath(); }
      x.stroke(); x.globalAlpha = 1;
    }
    if (lm && on('landmarks')) { x.fillStyle = COL.landmarks; x.beginPath(); for (const p of lm) dot(p.x * W, p.y * H, 1.2 * u); x.fill(); }
    if (lm && on('photo')) { const k = c.faceCrop(lm); rect([k.x, k.y, k.s, k.s], COL.photo, 'photo'); }
    if (occ.on && on('crops')) for (const n of ['tight', 'wide']) { const l = occ.layers[n]; if (l && occ[n]) rect([l.x, l.y, l.s, l.s], COL.crops, `${n} ${Math.round(l.s)} px`); }
    const roi = tracker.pyr; if (roi && on('roi')) rect([roi.x0, roi.y0, roi.w, roi.h], COL.roi, 'flow');
    if (!pts) return;
    if (on('band') && state.triangles) {
      x.strokeStyle = COL.band; x.globalAlpha = 0.6; x.lineWidth = u; x.beginPath();
      for (let i = 0; i < state.triangles.length; i += 3) { const p = [0, 1, 2].map((k) => state.triangles[i + k] * 2); x.moveTo(pts[p[0]] * W, pts[p[0] + 1] * H); x.lineTo(pts[p[1]] * W, pts[p[1] + 1] * H); x.lineTo(pts[p[2]] * W, pts[p[2] + 1] * H); x.closePath(); }
      x.stroke(); x.globalAlpha = 1;
    }
    if (on('holes') && active) {
      x.strokeStyle = COL.holes; x.lineWidth = 1.5 * u;
      for (const [side, [cx, cy, ax, ay]] of c.holeData.entries()) {
        const width = 1 / Math.max(1e-6, Math.hypot(ax, ay));
        x.beginPath(); x.ellipse(cx, cy, width * 0.61, width * 0.28 / c.eyeAspect[side], Math.atan2(ay, ax), 0, 2 * Math.PI); x.stroke();
      }
    }
    if (on('points')) {
      x.fillStyle = x.strokeStyle = COL.points; x.lineWidth = u;
      x.beginPath(); STABLE.forEach((_, i) => { if (WEIGHTS[i]) dot(pts[2 * i] * W, pts[2 * i + 1] * H, 2.2 * u); }); x.fill();
      x.beginPath(); STABLE.forEach((_, i) => { if (!WEIGHTS[i]) dot(pts[2 * i] * W, pts[2 * i + 1] * H, 2.2 * u); }); x.stroke();
    }
    const P = tracker.pts; if (!P) return;
    if (on('head')) { x.fillStyle = COL.head; x.beginPath(); for (let i = STABLE.length; i < TRACK.length; i++) dot(P[2 * i], P[2 * i + 1], 2.2 * u); x.fill(); }
    if (on('flow')) flowLines(x, 1.5 * u, (v) => v, 1);
    if (on('residual') && lm) { x.strokeStyle = COL.residual; x.lineWidth = 1.5 * u; x.beginPath(); for (let i = 0; i < TRACK.length; i++) { const a = P[2 * i], b = P[2 * i + 1]; x.moveTo(a, b); x.lineTo(a + (c.detPx[2 * i] - a) * 5, b + (c.detPx[2 * i + 1] - b) * 5); } x.stroke(); }
    if (on('covered')) { x.strokeStyle = COL.covered; x.lineWidth = 2 * u; x.beginPath(); for (let i = 0; i < TRACK.length; i++) if (tracker.ignore[i]) { const a = P[2 * i], b = P[2 * i + 1], r = 4 * u; x.moveTo(a - r, b - r); x.lineTo(a + r, b + r); x.moveTo(a + r, b - r); x.lineTo(a - r, b + r); } x.stroke(); }
  }
  // measured motion since the last frame, x5: blue where it is used, red where the match was too poor
  function flowLines(x, lw) {
    const r = tracker.raw; if (!r) return;
    const limit = r.key ? tracker.maxRes : 25;
    for (const good of [true, false]) {
      x.strokeStyle = good ? COL.flow : BAD; x.lineWidth = lw; x.beginPath();
      for (let i = 0; i < r.q.length; i++) {
        if (r.r[i] > 1e8 || (r.q[i] > 2 && r.r[i] < limit) !== good) continue;
        const a = r.prev[2 * i], b = r.prev[2 * i + 1]; x.moveTo(a, b); x.lineTo(a + (r.to[2 * i] - a) * 5, b + (r.to[2 * i + 1] - b) * 5);
      }
      x.stroke();
    }
  }

  // ---------------------------------------------------------------- compositing layers
  function drawLayers(active) {
    const { W } = L; if (!box) return;
    const sx = settings.mirror ? W - box.x - box.w : box.x;
    for (const [id, , , view] of TILES.layers) {
      c.composite(view, active);
      const x = T[id]; x.fillStyle = '#000'; x.fillRect(0, 0, 480, 300); x.drawImage(c.canvas, sx, box.y, box.w, box.h, 0, 0, 480, 300);
      if (!active && !['cam', 'occ', 'final'].includes(id)) { x.fillStyle = '#000'; x.fillRect(0, 0, 480, 300); x.fillStyle = DIM; x.font = '18px system-ui'; x.fillText(L.warpCount ? (state.unsure ? 'hidden: tracking unsure' : 'no face') : 'waiting for the edited photo', 14, 30); }
    }
  }

  // ---------------------------------------------------------------- segmenter
  const small = Object.assign(document.createElement('canvas'), { width: OCC_N, height: OCC_N }), sctx = small.getContext('2d'), simg = sctx.createImageData(OCC_N, OCC_N);
  // draw a 256x256 map; mirrored like the picture
  function put(id, fill) {
    const x = T[id]; x.setTransform(1, 0, 0, 1, 0, 0);
    if (fill) { const d = simg.data; for (let i = 0, k = 0; i < OCC_N * OCC_N; i++, k += 4) { fill(i, d, k); d[k + 3] = 255; } sctx.putImageData(simg, 0, 0); } else { x.fillStyle = '#000'; x.fillRect(0, 0, 480, 480); return; }
    if (settings.mirror) x.setTransform(-1, 0, 0, 1, 480, 0); x.drawImage(small, 0, 0, 480, 480); x.setTransform(1, 0, 0, 1, 0, 0);
  }
  function drawSeg() {
    for (const n of ['tight', 'wide']) {
      const l = occ.on && occ[n] ? occ.layers[n] : null, x = T[n + 'In'];
      if (!l?.classes) { put(n + 'In'); put(n + 'Cl'); put(n + 'Live'); text(note[n + 'Cl'], occ.ready ? 'not running' : settings.occlusion ? 'loading' : 'off'); continue; }
      x.setTransform(settings.mirror ? -1 : 1, 0, 0, 1, settings.mirror ? 480 : 0, 0); x.drawImage(l.canvas, 0, 0, 480, 480);
      if (n === 'wide' && occ.layers.tight) { const t = occ.layers.tight, k = 480 / l.s; x.strokeStyle = COL.crops; x.lineWidth = 2; x.strokeRect((t.x - l.x) * k, (t.y - l.y) * k, t.s * k, t.s * k); }
      x.setTransform(1, 0, 0, 1, 0, 0);
      const share = new Array(6).fill(0);
      put(n + 'Cl', (i, d, k) => {
        let b = 0; for (let j = 1; j < l.classes.length; j++) if (l.classes[j][i] > l.classes[b][i]) b = j;
        share[b]++; const q = RGB[b], a = 0.35 + 0.65 * l.classes[b][i]; d[k] = q[0] * a; d[k + 1] = q[1] * a; d[k + 2] = q[2] * a; // darker = less sure
      });
      text(note[n + 'Cl'], `body skin ${(share[2] / 655.36).toFixed(0)}%, face skin ${(share[3] / 655.36).toFixed(0)}%; darker: less sure`);
      put(n + 'Live', (i, d, k) => { d[k] = d[k + 1] = d[k + 2] = l.live[i]; });
      text(note[n + 'In'], `${Math.round(l.s)} px of the frame, ${(l.s / OCC_N).toFixed(1)} px per mask px`);
    }
    if (!occ.on) { put('merged'); put('body'); return; }
    const lo = occ.lo * 255, hi = occ.hi * 255;
    put('merged', (i, d, k) => { const s = Math.max(0, Math.min(1, (occ.mask[i] - lo) / Math.max(1, hi - lo))); d[k] = d[k + 1] = d[k + 2] = s * s * (3 - 2 * s) * 255; });
    put('body', (i, d, k) => { d[k] = d[k + 1] = d[k + 2] = occ.buf[i]; });
  }
  for (const id of TILES.seg.map((s) => s[0])) {
    const el = T[id].canvas;
    el.onmousemove = (e) => {
      const b = el.getBoundingClientRect(); let u = (e.clientX - b.left) / b.width; const v = (e.clientY - b.top) / b.height; if (settings.mirror) u = 1 - u;
      const own = occ.layers[id.startsWith('wide') ? 'wide' : 'tight']; if (!own?.classes) return;
      const fx = own.x + u * own.s, fy = own.y + v * own.s; // the same spot in both crops
      $('#dbg-probe').textContent = ['tight', 'wide'].map((n) => {
        const l = occ.layers[n]; if (!l?.classes || !occ[n]) return '';
        const i = Math.floor((fx - l.x) / l.s * OCC_N), j = Math.floor((fy - l.y) / l.s * OCC_N); if (i < 0 || j < 0 || i >= OCC_N || j >= OCC_N) return `${n}: outside`;
        return `${n}: ` + l.classes.map((m, k) => [CLASSES[k][0], m[j * OCC_N + i]]).filter((q) => q[1] >= 0.02).sort((a, d) => d[1] - a[1]).map(([s, q]) => `${s} ${q.toFixed(2)}`).join(', ');
      }).filter(Boolean).join('   |   ');
    };
  }

  // ---------------------------------------------------------------- tracking
  const gray = document.createElement('canvas');
  function pyrTile(id, pyr, over) {
    const x = T[id]; x.setTransform(1, 0, 0, 1, 0, 0); x.fillStyle = '#000'; x.fillRect(0, 0, 480, 300); if (!pyr) return;
    const l = pyr.levels[0]; if (gray.width !== l.w || gray.height !== l.h) { gray.width = l.w; gray.height = l.h; }
    const g = gray.getContext('2d'), im = g.createImageData(l.w, l.h); for (let i = 0, k = 0; i < l.data.length; i++, k += 4) { im.data[k] = im.data[k + 1] = im.data[k + 2] = l.data[i]; im.data[k + 3] = 255; } g.putImageData(im, 0, 0);
    const s = Math.min(480 / l.w, 300 / l.h), ox = (480 - l.w * s) / 2, oy = (300 - l.h * s) / 2;
    x.setTransform(settings.mirror ? -s : s, 0, 0, s, settings.mirror ? 480 - ox : ox, oy); x.drawImage(gray, 0, 0); x.translate(-pyr.x0, -pyr.y0); over(x, 1 / s); x.setTransform(1, 0, 0, 1, 0, 0);
  }
  function drawFlow(pts) {
    const r = tracker.raw;
    pyrTile('cur', pts && tracker.pyr, (x, u) => flowLines(x, 1.5 * u));
    const usable = r ? r.q.reduce((n, q, i) => n + (q > 2 && r.r[i] < (r.key ? tracker.maxRes : 25)), 0) : 0;
    text(note.cur, `${usable} of ${TRACK.length} points matched; lines: motion x5, red: poor match`);
    // Under head lock the points are matched against an older clean frame; the squares are the patches compared.
    const keyed = tracker.rigid && tracker.key;
    pyrTile('key', pts && (keyed || tracker.pyr), (x, u) => {
      if (!r) return; const hw = c.phone ? 6 : 8;
      for (let i = 0; i < r.q.length; i++) { const skip = r.r[i] > 1e8, ok = r.q[i] > 2 && r.r[i] < (r.key ? tracker.maxRes : 25); x.strokeStyle = skip ? '#5b6472' : ok ? COL.flow : BAD; x.lineWidth = u; x.strokeRect(r.from[2 * i] - hw, r.from[2 * i + 1] - hw, 2 * hw + 1, 2 * hw + 1); }
    });
    text(note.key, keyed ? `keyframe, ${tracker.keyAge} frames old; grey: covered, red: poor match` : 'previous frame; red: poor match');
    // the detector's 3D points turned to a side view
    const x = T.pose; x.fillStyle = '#000'; x.fillRect(0, 0, 480, 300); if (!lm) return;
    const { W, H } = L, m = lm.reduce((a, p) => [a[0] + p.x * W / lm.length, a[1] + p.y * H / lm.length, a[2] + p.z * W / lm.length], [0, 0, 0]);
    const size = Math.max(...lm.map((p) => Math.abs(p.y * H - m[1]))), k = 125 / size, a = 1.0, sa = Math.sin(a), ca = Math.cos(a);
    const eye = new Set(STABLE), anchor = new Set(HEAD);
    lm.forEach((p, i) => { const X = p.x * W - m[0], Y = p.y * H - m[1], Z = p.z * W - m[2], q = Math.max(0, Math.min(1, 0.5 - Z / size / 1.6)); x.fillStyle = eye.has(i) ? COL.points : anchor.has(i) ? COL.head : `rgba(255,255,255,${0.15 + 0.7 * q})`; const e = eye.has(i) || anchor.has(i) ? 4 : 2.5; x.fillRect(240 + (X * ca + Z * sa) * k, 150 + Y * k, e, e); });
  }
  const poseAngles = () => {
    if (!lm) return null; const { W, H } = L, v = (a, b) => [(lm[b].x - lm[a].x) * W, (lm[b].y - lm[a].y) * H, (lm[b].z - lm[a].z) * W], e = v(33, 263), d = v(10, 152), g = 180 / Math.PI;
    return { yaw: Math.atan2(e[2], e[0]) * g, pitch: Math.atan2(d[2], d[1]) * g, roll: Math.atan2(e[1], e[0]) * g };
  };

  // ---------------------------------------------------------------- the edited photo
  let drawnGot = null, drawnSent = null;
  function drawEdit() {
    const { sent, got } = state;
    if (sent && sent !== drawnSent) { drawnSent = sent; T.sent.drawImage(sent.canvas, 0, 0, 480, 480); if (sent !== drawnGot?.sent) for (const id of ['got', 'diff']) { T[id].fillStyle = '#000'; T[id].fillRect(0, 0, 480, 480); } }
    if (sent) text(note.sent, `${sent.kind}, ${((performance.now() - sent.at) / 1000).toFixed(0)} s ago`);
    if (!got) { text(note.got, state.phase === 'generating' && sent ? `waiting ${((performance.now() - sent.at) / 1000).toFixed(1)} s` : 'none yet'); return; }
    if (got === drawnGot) return;
    drawnGot = got; got.sent = sent;
    const x = T.got; x.drawImage(got.bmp, 0, 0, 480, 480);
    x.fillStyle = COL.points; for (const [a, b] of got.srcPts) x.fillRect(a * 480 - 1.5, b * 480 - 1.5, 3, 3);
    x.strokeStyle = COL.band; x.lineWidth = 1.5; x.beginPath(); got.capturePts.forEach(([a, b], i) => { x.moveTo(a * 480, b * 480); x.lineTo(got.srcPts[i][0] * 480, got.srcPts[i][1] * 480); }); x.stroke();
    text(note.got, `${got.bmp.width}x${got.bmp.height}, ${(got.bytes / 1024).toFixed(0)} KB; lines: how far points moved`);
    if (c.demo && c.params.get('gen') !== 'api') { text(note.diff, 'not in the demo: its edit is a stored one'); return; }
    if (!sent) return;
    const y = T.diff; y.globalCompositeOperation = 'copy'; y.drawImage(got.bmp, 0, 0, 480, 480); y.globalCompositeOperation = 'difference'; y.drawImage(sent.canvas, 0, 0, 480, 480);
    y.globalCompositeOperation = 'lighter'; const copy = Object.assign(document.createElement('canvas'), { width: 480, height: 480 }); copy.getContext('2d').drawImage(y.canvas, 0, 0); y.drawImage(copy, 0, 0); y.drawImage(copy, 0, 0); y.globalCompositeOperation = 'source-over';
  }

  // ---------------------------------------------------------------- time strips
  const strips = $('#dbg-strips'), RH = 34, FLAGS = ['', '#5b6472', LINE, BAD];
  let hover = null;
  strips.onmousemove = (e) => { const b = strips.getBoundingClientRect(); hover = (e.clientX - b.left) / b.width; }; strips.onmouseleave = () => { hover = null; };
  function drawStrips() {
    const w = strips.clientWidth, dpr = devicePixelRatio || 1, cols = w > 560 ? 2 : 1, rows = Math.ceil(STRIPS.length / cols), h = rows * RH + 26;
    if (strips.width !== Math.round(w * dpr) || strips.height !== Math.round(h * dpr)) { strips.width = Math.round(w * dpr); strips.height = Math.round(h * dpr); strips.style.height = `${h}px`; }
    const x = strips.getContext('2d'); x.setTransform(dpr, 0, 0, dpr, 0, 0); x.clearRect(0, 0, w, h); x.font = '11px system-ui'; x.textBaseline = 'alphabetic';
    const cw = w / cols, lx = 172, pw = cw - lx - 8, at = (k, i) => hist[k][(head + i) % N];
    let hi = null; if (hover != null) { const f = ((hover * w) % cw - lx) / pw; if (f >= 0 && f <= 1) hi = Math.round(f * (N - 1)); }
    STRIPS.forEach(([key, name, unit, dg, floor, limit], s) => {
      const X = (s / rows | 0) * cw, Y = (s % rows) * RH, y0 = Y + RH - 5, ph = RH - 11;
      let max = floor; for (let i = 0; i < N; i++) if (at(key, i) > max) max = at(key, i); if (limit && max > limit * 0.6) max = Math.max(max, limit * 1.1);
      let v = hi != null ? at(key, hi) : NaN; if (hi == null) for (let i = N - 1; i > N - 20 && Number.isNaN(v); i--) v = at(key, i);
      x.fillStyle = DIM; x.fillText(name, X + 8, Y + 14); x.fillStyle = INK; x.fillText(Number.isNaN(v) ? '–' : `${v.toFixed(dg)} ${unit}`, X + 8, Y + 28);
      x.fillStyle = DIM; x.textAlign = 'right'; x.fillText(max.toFixed(max < 3 ? 1 : 0), X + lx - 5, Y + 14); x.textAlign = 'left';
      x.strokeStyle = GRID; x.lineWidth = 1; x.beginPath(); x.moveTo(X + lx, y0 + 0.5); x.lineTo(X + lx + pw, y0 + 0.5); x.stroke();
      if (limit && limit <= max) { x.strokeStyle = BAD; x.globalAlpha = 0.7; x.beginPath(); x.moveTo(X + lx, y0 - limit / max * ph); x.lineTo(X + lx + pw, y0 - limit / max * ph); x.stroke(); x.globalAlpha = 1; }
      x.strokeStyle = LINE; x.lineWidth = 1.5; x.beginPath(); let pen = false;
      for (let i = 0; i < N; i++) { const q = at(key, i); if (Number.isNaN(q)) { pen = false; continue; } const a = X + lx + i / (N - 1) * pw, b = y0 - q / max * ph; pen ? x.lineTo(a, b) : x.moveTo(a, b); pen = true; }
      x.stroke();
      if (hi != null) { x.strokeStyle = DIM; x.lineWidth = 1; x.beginPath(); x.moveTo(X + lx + hi / (N - 1) * pw, Y + 4); x.lineTo(X + lx + hi / (N - 1) * pw, y0); x.stroke(); }
    });
    for (let k = 0; k < cols; k++) for (let i = 0; i < N; i++) { const f = at('flag', i); if (f > 0) { x.fillStyle = FLAGS[f]; x.fillRect(k * cw + lx + i / N * pw, rows * RH + 1, pw / N + 0.6, 6); } }
    let kx = 8; [['no face', FLAGS[1]], ['head lock', FLAGS[2]], ['unsure, eyes hidden', FLAGS[3]]].forEach(([s, col]) => { x.fillStyle = col; x.fillRect(kx, rows * RH + 13, 9, 9); x.fillStyle = DIM; x.fillText(s, kx + 13, rows * RH + 21); kx += x.measureText(s).width + 30; });
  }

  // ---------------------------------------------------------------- numbers
  const info = gl.getExtension('WEBGL_debug_renderer_info'), gpu = gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER);
  const f = (v, d = 1) => (v == null || !Number.isFinite(v) ? '–' : v.toFixed(d));
  const p95 = (k) => { const a = Array.from(hist[k]).filter((v) => !Number.isNaN(v)).sort((p, q) => p - q); return a[Math.floor(a.length * 0.95)]; };
  function groups(active) {
    const { W, H, fps, lastResult } = L, s = tracker.stats, l = state.last, m = lm && c.faceMetrics(lm), a = poseAngles(), now = performance.now();
    const blink = lm ? c.eyesClosedScore(lastResult) ?? 0 : null, gate = (ok, v) => ({ ok, v });
    const track = c.video?.srcObject?.getVideoTracks()[0], cam = track?.getSettings();
    const shapes = (lastResult?.faceBlendshapes?.[0]?.categories || []).filter((b) => b.categoryName !== '_neutral').sort((p, q) => q.score - p.score).slice(0, 5);
    return {
      'Ready for a photo?': {
        'face found': gate(!!lm, lm ? 'yes' : 'no'), 'eyes at least 40 px apart': gate(m?.iod > 40, `${f(m?.iod, 0)} px`),
        'both eyes in frame': gate(m?.framed, m?.framed ? 'yes' : 'no'),
        'facing the camera': gate(m?.facing, m?.facing ? 'yes' : 'no'),
        'eyes open, under 0.45': gate(blink != null && blink < 0.45, f(blink, 2)), 'hands down, under 5%': gate(!(occ.on && occ.frac > 0.05), occ.on ? `${f(occ.frac * 100, 0)}%` : 'not checked'),
        'exposure settled': gate(c.exposure.settled, c.exposure.settled ? `${c.exposure.frames} frames` : 'waiting'), 'not backing off': gate(now >= (state.retryAt || 0), now >= (state.retryAt || 0) ? 'yes' : `${f((state.retryAt - now) / 1000, 0)} s left`),
      },
      Tracking: {
        mode: tracker.rigid ? 'head lock' : settings.flow ? 'flow + detector' : 'detector only', 'eyes drawn': active ? `yes, ${f(state.amount * 100, 0)}%` : state.unsure ? 'no: unsure' : L.warpCount ? 'no' : 'no: no photo yet',
        'points covered': `${tracker.ignore.reduce((p, q) => p + q, 0)} of ${TRACK.length}`, 'flow outliers': tracker.rigid ? '–' : String(s.outliers ?? '–'), 'detector weight': tracker.rigid ? '–' : f(s.alpha, 2),
        'position from': tracker.rigid ? s.source || '–' : 'flow + detector', 'patches seen / not': tracker.rigid ? `${tracker.visible.filter((v) => v > 0).length} / ${tracker.visible.filter((v) => v < 0).length}` : '–', 'fit measurements': tracker.rigid ? String(s.measurements ?? '–') : '–', 'coasting frames': String(tracker.coast), 'clean reference': tracker.reference ? 'ready' : 'none',
        'keyframe refreshes': String(s.refreshes || 0), 're-anchors': String(s.reanchors || 0), 'flow area': s.roi || '–',
      },
      Face: {
        'yaw / pitch / roll': a ? `${f(a.yaw, 0)}° / ${f(a.pitch, 0)}° / ${f(a.roll, 0)}°` : '–', 'eye distance': `${f(m?.iod, 0)} px`,
        ...Object.fromEntries(shapes.map((b) => [b.categoryName, f(b.score, 2)])),
      },
      'Image edit': {
        model: l?.model || settings.model, 'round trip': l ? `${f(l.total / 1000)} s` : '–', 'of which API': l?.apiMs ? `${f(l.apiMs / 1000)} s` : '–', 'eyes closed in result': l ? f(l.closed, 2) : '–',
        'face moved in result': l ? (l.drift == null ? 'no face found' : `${f(l.drift * 100)}% of eye distance`) : '–', failures: String(state.failures || 0),
      },
      Speed: {
        'frames per second': f(fps, 0), 'frame gap, 95th pct': `${f(p95('dt'), 0)} ms`, 'tracking, avg / 95th': `${f(L.trackMs)} / ${f(p95('track'))} ms`, 'segmenter, avg / 95th': `${f(occ.ms)} / ${f(p95('seg'))} ms`,
        'this debug page': `${f(cost)} ms`, 'frames seen': String(count),
      },
      System: {
        camera: c.demo ? `demo ${c.demo}` : track?.label || '–', picture: `${W}x${H}${cam?.frameRate ? ` at ${f(cam.frameRate, 0)}` : ''}`, 'mean brightness': c.exposure.luma.length ? f(c.exposure.luma.at(-1), 0) : '–',
        models: L.models, segmenter: occ.ready ? 'ready' : occ.loading ? 'loading' : 'not loaded', 'touch device': c.phone ? 'yes: smaller flow windows' : 'no', GPU: gpu, address: location.search,
      },
    };
  }
  const plain = (g) => Object.fromEntries(Object.entries(g).map(([k, v]) => [k, Object.fromEntries(Object.entries(v).map(([a, b]) => [a, b?.v !== undefined ? `${b.v}${b.ok ? '' : ' (blocks)'}` : b]))]));
  let html = '';
  function drawTables(active) {
    text($('#dbg-phase'), api.paused ? `${state.phase} (paused)` : state.phase); text($('#dbg-msg'), state.message || '');
    const esc = (s) => String(s).replace(/[&<>]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[ch]);
    const out = Object.entries(groups(active)).map(([k, rows]) => `<div><h2>${k}</h2><table>${Object.entries(rows).map(([a, b]) => `<tr><td>${esc(a)}</td><td>${b?.v !== undefined ? `${esc(b.v)} <span class="${b.ok ? 'ok">✓' : 'bad">✗'}</span>` : esc(b)}</td></tr>`).join('')}</table></div>`).join('');
    // leave the tables alone while text in them is being selected
    const sel = getSelection(); if (out === html || (!sel.isCollapsed && $('#dbg-tables').contains(sel.anchorNode))) return;
    $('#dbg-tables').innerHTML = html = out;
  }
  const settingsNow = () => ({ tight: occ.tight, wide: occ.wide, maskFrom: occ.lo, maskTo: occ.hi, blur: settings.blur, detectorWeight: tracker.alpha, occlusion: settings.occlusion, flow: settings.flow, headLock: tracker.rigidOn, selfOcclusion: !depth.off });
  function numbers() {
    const r3 = (a) => Array.from(a, (v) => Math.round(v * 1000) / 1000);
    return {
      time: new Date().toISOString(), ...plain(groups(state.amount > 0 && !!lastPts && !state.unsure)), settings: settingsNow(),
      crops: Object.fromEntries(Object.entries(occ.layers).filter(([, l]) => l).map(([k, l]) => [k, r3([l.x, l.y, l.s])])),
      eyeBand: lastPts ? r3(lastPts) : null, landmarks: lm ? lm.map((p) => r3([p.x, p.y, p.z])) : null,
      history: Object.fromEntries(Object.entries(hist).map(([k, a]) => [k, r3(Array.from({ length: N }, (_, i) => a[(head + i) % N])).map((v) => (Number.isNaN(v) ? null : v))])), events: log,
    };
  }

  // One picture with everything on it: enough to diagnose a problem from afar. Saved on this device only.
  function snapshot() {
    const { W, H } = L, S = Object.assign(document.createElement('canvas'), { width: 2400, height: 10 }), mh = Math.round(1180 * H / W);
    const TW = 280, cols = 4, all = Object.values(TILES).flat(); let hs = 40; const place = []; let col = 0, rowH = 0;
    for (const [id, cap] of all) { const cv = T[id].canvas, h = Math.round(TW * cv.height / cv.width); if (col === cols) { col = 0; hs += rowH + 26; rowH = 0; } place.push([cv, cap, 1220 + col * (TW + 12), hs, h]); rowH = Math.max(rowH, h); col++; }
    const sh = Math.round(1180 * strips.height / strips.width), textTop = 40 + mh + 20 + sh + 30, lines = [];
    for (const [g, rows] of Object.entries(plain(groups(state.amount > 0 && !!lastPts && !state.unsure)))) { lines.push([g, true]); for (const [a, b] of Object.entries(rows)) lines.push([`${a}: ${b}`, false]); }
    lines.push(['Settings', true]); for (const [a, b] of Object.entries(settingsNow())) lines.push([`${a}: ${b}`, false]);
    const per = Math.ceil(lines.length / 3), logs = log.slice(-24); S.height = Math.max(hs + rowH + 40, textTop + (per + logs.length + 2) * 19 + 20);
    const x = S.getContext('2d'); x.fillStyle = '#0d0d0d'; x.fillRect(0, 0, S.width, S.height); x.fillStyle = INK; x.font = '16px system-ui';
    x.fillText(`Eyes Closed Mirror   ${new Date().toLocaleString()}   ${state.phase} ${state.message}`, 12, 26);
    c.composite(0, state.amount > 0 && !!lastPts && !state.unsure); x.drawImage(c.canvas, 12, 40, 1180, mh); x.drawImage(c.overlay, 12, 40, 1180, mh);
    x.drawImage(strips, 12, 40 + mh + 20, 1180, sh); x.font = '14px system-ui';
    for (const [cv, cap, px, py, h] of place) { x.drawImage(cv, px, py, TW, h); x.fillText(cap, px, py + h + 17); }
    lines.forEach(([s, bold], i) => { x.font = `${bold ? '600 ' : ''}14px system-ui`; x.fillStyle = bold ? INK : DIM; x.fillText(s.slice(0, 56), 12 + (i / per | 0) * 395, textTop + (i % per) * 19); });
    x.font = '13px ui-monospace, monospace'; x.fillStyle = DIM; logs.forEach((s, i) => x.fillText(s.slice(0, 145), 12, textTop + (per + 1 + i) * 19));
    S.toBlob((b) => { const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(b), download: `eyes-closed-debug-${new Date().toISOString().slice(0, 19).replace(/:/g, '')}.png` }); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); event(`snapshot saved: ${a.download}`); }, 'image/png');
  }

  event('debug page open');
  return api;
}
