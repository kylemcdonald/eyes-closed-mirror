// Compare the rendered pixels with the same camera frame before WebGL
// presents it. Only the mean absolute change leaves this function. A
// nonzero difference is evidence of compositing, not proof of eye closure.
export function eyeSample(gl, camera, x, y, mirror, occ) {
  const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
  const u = Math.round(x) - 4, v = Math.round(y) - 4;
  if (!(u >= 0 && v >= 0 && u + 8 <= w && v + 8 <= h)) return {};
  const raw = camera.getImageData(u, v, 8, 8).data;
  const pixels = new Uint8Array(8 * 8 * 4);
  gl.readPixels(mirror ? w - u - 8 : u, h - v - 8, 8, 8, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
  let diff = 0;
  for (let j = 0; j < 8; j++) for (let i = 0; i < 8; i++) {
    const a = (j * 8 + i) * 4;
    const b = ((7 - j) * 8 + (mirror ? 7 - i : i)) * 4;
    for (let k = 0; k < 3; k++) diff += Math.abs(raw[a + k] - pixels[b + k]);
  }
  let mask = 0;
  if (occ.on) {
    const [x0, y0, rw, rh] = occ.rect, n = Math.sqrt(occ.mask.length);
    const i = Math.floor((x / w - x0) / rw * n), j = Math.floor((y / h - y0) / rh * n);
    if (i >= 0 && i < n && j >= 0 && j < n) mask = Math.round(occ.mask[j * n + i] * 100 / 255);
  }
  return { delta: Math.round(diff / (8 * 8 * 3)), mask };
}

// One random name per document, including reloads. No cookies or storage.
// Buffer nearby milestones and flush on hide, even while an edit is pending.
// `last`: the visit before this one, if the browser ended it (visit.js). `now()`: numbers about this one, sent once a minute: when a page is ended, the log just stops.
export function startTrace(state, canvas, coarse, last = null, now = null) {
  const page = Array.from(crypto.getRandomValues(new Uint8Array(12)), x => x.toString(16).padStart(2, '0')).join('');
  let current = { attempt: 0, stage: 'startup' }, timer, queue = [];
  let due = Infinity, installed = 0, sample = 0, frames = 0, misses = 0, inactive = 0;
  const flush = () => {
    clearTimeout(timer); timer = null;
    if (!queue.length) return;
    const body = JSON.stringify({ page, events: queue });
    queue = [];
    try {
      fetch('/api/diagnostics', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body, keepalive: true, mode: 'same-origin', credentials: 'omit', referrerPolicy: 'origin' }).catch(() => {});
    } catch {} // Reporting must never interrupt the camera or a retry.
  };
  function note(event, fields = {}, ticket = current) {
    queue.push({ event, ms: Math.round(performance.now()), attempt: ticket.attempt, stage: ticket.stage,
      edit: ticket.edit, phase: state.phase, ...fields });
    if (queue.length >= 6 || document.hidden) flush();
    else timer ??= setTimeout(flush, 250);
  }
  function error(e, ticket = current) {
    const name = ['AbortError', 'NotAllowedError', 'InvalidStateError', 'EncodingError',
      'NetworkError', 'NotReadableError', 'TypeError', 'RangeError', 'SecurityError', 'RuntimeError'].includes(e?.name) ? e.name : 'other';
    note('error', { error: name }, ticket);
  }
  note('start', { coarse, navigation: performance.getEntriesByType('navigation')[0]?.type, stopped: !!last,
    ...(last && { ago: last.ago, lastSeconds: last.seconds, lastPeople: last.people, lastPhotos: last.photos, lastMb: last.mb, times: last.times, self: last.self }) });
  if (now) setInterval(() => { if (!document.hidden) note('running', now()); }, 60000);
  document.addEventListener('visibilitychange', () => note(document.hidden ? 'hidden' : 'visible'));
  window.addEventListener('pagehide', e => { note('pagehide', { persisted: e.persisted }); flush(); });
  window.addEventListener('pageshow', e => { if (e.persisted) note('pageshow', { persisted: true }); });
  canvas.addEventListener('webglcontextlost', () => { note('context-lost'); flush(); });
  canvas.addEventListener('webglcontextrestored', () => { note('context-restored'); flush(); });
  window.addEventListener('error', e => error(e.error), { once: true });
  window.addEventListener('unhandledrejection', e => error(e.reason), { once: true });
  return {
    note, error,
    begin(cause, width, height) {
      const attempt = current.attempt + 1;
      current = { attempt, stage: 'encode', tag: [page, attempt, cause].join('.') };
      due = Infinity;
      note('capture', { cause, width, height });
      return current;
    },
    installed(fields) {
      current.stage = 'render';
      installed = performance.now(); sample = frames = misses = inactive = 0;
      due = 0;
      note('installed', fields);
      const ticket = current;
      setTimeout(() => {
        if (current === ticket && !sample && state.phase === 'ready') note('stalled', { frames, misses, inactive });
      }, 3000);
    },
    frame(t, active, detected, gl, camera, centers, settings, occ) {
      if (due === Infinity || state.phase !== 'ready') return;
      frames++;
      if (!detected) misses++;
      if (!active) inactive++;
      if (t < due || (!sample && !active)) return;
      // Never read back at camera rate. Take one sample at reveal and
      // two spaced checks to catch a fade or a mask hiding both eyes.
      due = ++sample === 1 ? installed + 1200 : sample === 2 ? installed + 5500 : Infinity;
      if (due < t) due = t + 1000;
      const fields = { active: !!active, detected, frames, misses, inactive, masked: occ.on,
        hand: Math.round(100 * (occ.on ? occ.frac : 0)), final: settings.view === 'final',
        amount: Math.round(state.amount * state.sure * 100), hidden: document.hidden };
      try {
        if (active && fields.final && !document.hidden) {
          for (const [i, side] of ['right', 'left'].entries()) {
            const [x, y] = centers[i];
            const { delta, mask } = eyeSample(gl, camera, x, y, settings.mirror, occ);
            fields[side + 'Delta'] = delta;
            fields[side + 'Mask'] = mask;
          }
        }
        fields.gl = gl.getError();
        fields.lost = gl.isContextLost();
      } catch (e) { error(e); }
      note('render', fields);
    },
  };
}
