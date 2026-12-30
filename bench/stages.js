// ?stages=1, on the development server only (the public site doesn't have this file, and nowhere to send it): one tap
// saves what each stage makes of the eyes on the computer that runs the server, in data/stages/. Nothing leaves without
// the tap. mirror.js hands over its insides.
export function createStages(m) {
  const button = document.createElement('button');
  button.textContent = 'Save what you see'; button.id = 'save-stages';
  button.style.cssText = 'position:fixed;z-index:99;left:50%;bottom:calc(24px + env(safe-area-inset-bottom));transform:translateX(-50%);width:auto;white-space:nowrap;padding:16px 26px;font:600 18px system-ui;border-radius:30px;border:0;background:#fff;color:#000';
  document.body.append(button);
  const copy = (src, w = src.width, h = src.height) => { const c = document.createElement('canvas'); c.width = w; c.height = h; c.getContext('2d').drawImage(src, 0, 0, w, h); return c; };
  const points = (lm) => lm?.map((p) => [+p.x.toFixed(5), +p.y.toFixed(5), +(p.z ?? 0).toFixed(5)]) ?? null;
  button.onclick = async () => {
    button.disabled = true; button.textContent = 'Saving…';
    try {
      await m.idle();
      const { W, H, frameSource, lastResult, displayed, canvas, gl } = m.now(), images = { frame: copy(frameSource) };
      // read the screen in the same task that draws it
      for (const [name, view] of [['final', 0], ['weight', 9], ['mask', 4], ['warp', 11]]) { m.composite(view, displayed.active); images[name] = copy(canvas, W, H); }
      m.composite(0, displayed.active);
      const s = m.state.stages; // the photo, as the network got it and gave it back
      if (s) { images.photo = s.photo; images.edit = s.edit; }
      const info = {
        size: [W, H], dpr: devicePixelRatio, screen: [innerWidth, innerHeight], agent: navigator.userAgent, mirror: m.settings.mirror,
        maxTexture: gl.getParameter(gl.MAX_TEXTURE_SIZE), halfFloat: !!gl.getExtension('EXT_color_buffer_half_float'), float: !!gl.getExtension('EXT_color_buffer_float'), webgpu: !!navigator.gpu, models: m.now().models,
        shut: s?.shut, tries: s?.tries, backend: s?.backend, ms: s?.ms, photoPoints: points(s?.lm), framePoints: points(lastResult?.faceLandmarks?.[0]), points: m.now().pts && Array.from(m.now().pts, (v) => +v.toFixed(5)), stable: m.STABLE,
        hand: m.occ.frac, turn: m.depth.turn, source: m.tracker.rigid ? m.tracker.source : 'normal', amount: m.state.amount, sure: m.state.sure,
      };
      const body = JSON.stringify({ info, images: Object.fromEntries(Object.entries(images).map(([k, c]) => [k, c.toDataURL('image/png')])) });
      const r = await fetch('/api/stages', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      button.textContent = 'Saved. Tap to save again';
    } catch (e) { console.error(e); button.textContent = `Not saved: ${e.message}`; }
    button.disabled = false;
  };
}
