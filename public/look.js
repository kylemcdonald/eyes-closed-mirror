// ?test=1&look=1: each step of closing the eyes, live, side by side for both eyes, to find the one that leaves a piece open.
// No picture leaves the device. The share of each half of each eye that is covered goes to the logs as plain percentages.
// mirror.js hands over its insides, and loads this file only when asked.
import { createSegmenter, drawSquare, SEG_FACE_SKIN } from './face.js';

// The lids from the outer corner to the inner one: the subject's left eye, then the right.
const LIDS = [{ name: 'left', up: [263, 466, 388, 387, 386, 385, 384, 398, 362], lo: [263, 249, 390, 373, 374, 380, 381, 382, 362] },
  { name: 'right', up: [33, 246, 161, 160, 159, 158, 157, 173, 133], lo: [33, 7, 163, 144, 145, 153, 154, 155, 133] }];
const STEPS = ['1  Camera', '2  Photo', '3  Photo, eyes closed', '4  Laid over your face', '5  White = closed eye used', '6  Result'];

export function createLook(m) {
  const box = document.createElement('div'), view = document.createElement('canvas'), text = document.createElement('div'), bar = document.createElement('div');
  box.id = 'look'; box.style.cssText = 'position:fixed;z-index:99;left:0;right:0;bottom:0;padding:6px 6px calc(8px + env(safe-area-inset-bottom));background:#000d;color:#fff;font:14px/1.3 system-ui;text-align:center';
  view.style.cssText = 'display:block;margin:0 auto;max-width:100%'; bar.style.cssText = 'display:flex;gap:8px;justify-content:center;margin-top:6px';
  const button = (label, act) => { const b = document.createElement('button'); b.textContent = label; b.style.cssText = 'width:auto;padding:12px 18px;border:0;border-radius:22px;background:#fff;color:#000;font:600 16px system-ui'; b.onclick = () => act(b); bar.append(b); return b; };
  let frozen = false, sent = false, mp = null, busy = false;
  button('Freeze', (b) => { frozen = !frozen; b.textContent = frozen ? 'Continue' : 'Freeze'; if (frozen) report(); });
  button('Hand mask: on', (b) => { m.occ.off = !m.occ.off; b.textContent = `Hand mask: ${m.occ.off ? 'off' : 'on'}`; });
  text.textContent = 'Waiting for the photo…'; box.append(view, text, bar); document.body.append(box);

  // Mean of get(x, y) over the opening between the lids: [outer half, inner half] in percent.
  function halves(lm, eye, W, H, get) {
    const sum = [0, 0], n = [0, 0];
    for (let k = 1; k < 8; k++) if (k !== 4) for (let j = 0; j <= 6; j++) {
      const a = lm[eye.up[k]], b = lm[eye.lo[k]], v = get(Math.round((a.x + (b.x - a.x) * j / 6) * W), Math.round((a.y + (b.y - a.y) * j / 6) * H));
      if (v != null) { sum[k < 4 ? 0 : 1] += v; n[k < 4 ? 0 : 1]++; }
    }
    return sum.map((s, i) => (n[i] ? Math.round(100 * s / n[i]) : 0));
  }
  const frame = document.createElement('canvas'), fx = frame.getContext('2d', { willReadFrequently: true });
  // One layer of the picture, unmirrored, read in the same task that draws it.
  function layer(id, active, W, H) {
    const was = m.settings.mirror; m.settings.mirror = false; m.composite(id, active); m.settings.mirror = was;
    fx.drawImage(m.now().canvas, 0, 0, W, H);
  }
  const shares = (lm, W, H) => { const d = fx.getImageData(0, 0, W, H).data; return LIDS.map((eye) => halves(lm, eye, W, H, (x, y) => d[(y * W + x) * 4] / 255)); };
  const layerShares = (lm, W, H, { x, y, s }, live) => { const n = Math.sqrt(live.length);
    return LIDS.map((eye) => halves(lm, eye, W, H, (u, v) => { const i = Math.floor((u - x) / s * n), j = Math.floor((v - y) / s * n); return i >= 0 && j >= 0 && i < n && j < n ? live[j * n + i] / 255 : null; })); };

  let last = null;
  function draw() {
    const { W, H, frameSource, lastResult, displayed } = m.now(), lm = lastResult?.faceLandmarks?.[0], s = m.state.stages;
    if (!lm || !s || m.state.phase !== 'ready' || !displayed.active) return false;
    if (frame.width !== W || frame.height !== H) { frame.width = W; frame.height = H; }
    const w = Math.min(innerWidth - 12, 460) / 2 - 2, h = Math.min(w * 0.5, innerHeight * 0.082), px = Math.min(3, devicePixelRatio);
    view.width = (2 * w + 4) * px; view.height = STEPS.length * (h + 2) * px; view.style.width = `${2 * w + 4}px`; const c = view.getContext('2d'); c.scale(px, px);
    // `points`: the landmarks in `img`. In a mirror the left eye is on the left.
    const row = (i, img, points, iw, ih) => LIDS.forEach((eye, e) => {
      const a = points[eye.up[0]], b = points[eye.up[8]], len = Math.hypot((a.x - b.x) * iw, (a.y - b.y) * ih) * 1.9, x = (a.x + b.x) / 2 * iw, y = (a.y + b.y) / 2 * ih, col = m.settings.mirror ? e : 1 - e;
      c.save(); c.translate(col * (w + 4) + w / 2, i * (h + 2) + h / 2); if (m.settings.mirror) c.scale(-1, 1);
      c.drawImage(img, x - len / 2, y - len * h / w / 2, len, len * h / w, -w / 2, -h / 2, w, h); c.restore();
    });
    row(0, frameSource, lm, W, H); row(1, s.photo, s.lm, s.photo.width, s.photo.height); row(2, s.edit, s.lm, s.edit.width, s.edit.height);
    layer(11, true, W, H); row(3, frame, lm, W, H);
    layer(9, true, W, H); row(4, frame, lm, W, H); const used = shares(lm, W, H);
    const off = m.occ.off; m.occ.off = true; layer(9, true, W, H); const mesh = shares(lm, W, H); m.occ.off = off;
    layer(0, true, W, H); row(5, frame, lm, W, H); m.composite(0, displayed.active);
    const tight = m.occ.layers.tight;
    last = { lm, W, H, used, mesh, tight, mask: m.occ.on && tight ? layerShares(lm, W, H, tight, tight.live) : null };
    if (tight) { const n = 256; last.crop = Object.assign(document.createElement('canvas'), { width: n, height: n }); const g = last.crop.getContext('2d', { alpha: false }); g.fillStyle = '#808080'; g.fillRect(0, 0, n, n); drawSquare(g, frameSource, tight.x, tight.y, tight.s, n); }
    c.font = '600 12px system-ui'; c.textAlign = 'center'; c.lineWidth = 3; c.lineJoin = 'round'; c.strokeStyle = '#000'; c.fillStyle = '#fff';
    STEPS.forEach((t, i) => { c.strokeText(t, w + 2, i * (h + 2) + 13); c.fillText(t, w + 2, i * (h + 2) + 13); });
    text.textContent = `Closed eye used: left ${used[0][0]}% outside, ${used[0][1]}% at the nose. Right ${used[1][0]}%, ${used[1][1]}%.`;
    return true;
  }
  // The numbers of the picture on screen, and what MediaPipe's own segmenter makes of the same crop.
  async function report() {
    if (!last) return;
    const { lm, W, H, used, mesh, mask, tight, crop } = last, note = (part, v) => v && m.note('look', { part, leftOuter: v[0][0], leftInner: v[0][1], rightOuter: v[1][0], rightInner: v[1][1], hand: Math.round(100 * m.occ.frac), gpu: m.now().models === 'WebGPU' });
    note('used', used); note('mesh', mesh); note('mask', mask);
    if (!tight || !crop) return;
    try {
      mp ??= await createSegmenter(); const r = mp.segment(crop), face = r.confidenceMasks[SEG_FACE_SKIN].getAsFloat32Array(), live = Float32Array.from(face, (v) => 255 * Math.max(0, Math.min(1, 1 - v))); r.close?.();
      const theirs = layerShares(lm, W, H, tight, live); note('mediapipe', theirs);
      const worst = Math.max(...mask.flatMap((e, i) => e.map((v, j) => Math.abs(v - theirs[i][j]))));
      if (frozen) text.textContent += ` Mask here and in MediaPipe differ by ${worst}%.`;
      m.compared?.({ used, mesh, mask, mediapipe: theirs });
    } catch (e) { console.warn('look: no MediaPipe mask', e); }
  }
  setInterval(async () => {
    if (frozen || busy) return;
    busy = true;
    try { await m.idle(); if (!frozen && draw() && !sent) { sent = true; setTimeout(report, 1500); } } catch (e) { console.error('look', e); }
    busy = false;
  }, 250);
}
