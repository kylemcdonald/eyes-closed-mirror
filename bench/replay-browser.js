// Loaded only by replay.mjs, in the mirror module's scope. Simulate a camera with
// one decoded frame per step and a faster screen, using the actual animation loop.
window.replay = {
  async start(photo) {
    const image = await createImageBitmap(await (await fetch(photo)).blob());
    this.width = W = image.width; this.height = H = image.height;
    video = Object.assign(document.createElement('canvas'), { width: W, height: H });
    frameSource = document.createElement('canvas');
    frameCtx = frameSource.getContext('2d', { alpha: false, willReadFrequently: true });
    setupGL();
    await Promise.all([trackerReady, loadModels()]);
    frameCtx.drawImage(image, 0, 0);
    image.close();
    // From here on the same models as in the app: WebGPU, if this browser has it and it agrees with MediaPipe.
    const lm = (await findFace(0)).faceLandmarks[0];
    if (!lm) throw new Error('No face in reference photo. Pick a different --at time.');
    const crop = faceCrop(lm);
    this.crop = crop;
    this.landmarks = lm;
    this.reference = cropLandmarks(lm, crop);
    this.original = cropCanvas(frameSource, crop);
    if (!gpu?.trusted) { if (gpu) dropGpu(new Error('no agreement on the reference photo')); settings.gpu = false; while (occ.loading) await new Promise((r) => setTimeout(r, 20)); }
    if (!occ.ready) throw new Error('Segmenter failed to load');
    return this.original.toDataURL('image/jpeg', 0.9).split(',')[1];
  },

  // Close the eyes with the page's own network.
  async close() {
    const { blob, apiMs, model } = await localEdit(this.original, this.reference);
    const url = await new Promise((done) => { const r = new FileReader(); r.onload = () => done(r.result); r.readAsDataURL(blob); });
    return { data: url.split(',')[1], mime: blob.type, model, ms: apiMs };
  },

  async install(url, model) {
    this.url = url;
    await applyEdit(await (await fetch(url)).blob(), { image: this.original, lm: this.reference }, performance.now(), null, model);
    settings.auto = settings.mirror = false;
    state.revealed = true;
    lastT = 0;
    dbg = { frame: (f) => { this.last = f; }, retune: () => false };
    return { ...state.last, models: gpu ? 'WebGPU' : 'MediaPipe' };
  },

  // Capture the static projection separately from the per-frame trace. The
  // 3D benchmark registers its texture using points outside the eye band.
  async mapping() {
    const image = await createImageBitmap(await (await fetch(this.url)).blob());
    const edited = await measure(image, imageLM.detect(image).faceLandmarks[0]);
    image.close();
    if (!edited) throw new Error('No face found in the edited texture');
    const coords = lm => lm.map(p => [p.x, p.y]);
    const src = new Float32Array(STABLE.length * 2);
    gl.bindBuffer(gl.ARRAY_BUFFER, warpTexBuf);
    gl.getBufferSubData(gl.ARRAY_BUFFER, 0, src);
    return { crop: this.crop, input: coords(this.landmarks), edited: coords(edited),
      stable: STABLE, src: Array.from(src), triangles: state.triangles };
  },

  async frame({ n, t, dt, profile, geometry }) {
    const size = W * H * 4;
    const bytes = await document.querySelector('#decoded').files[0].slice(n * size, (n + 1) * size).arrayBuffer();
    video.getContext('2d', { alpha: false }).putImageData(new ImageData(new Uint8ClampedArray(bytes), W, H), 0, 0);
    video.currentTime = t / 1000;
    const start = performance.now();
    await loop(t);
    // Wait for the compositor before recording the time. Exclude the
    // replay's JPEG encoding, mask inspection and extra display refresh.
    if (profile) gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
    const frameMs = profile ? performance.now() - start : undefined;
    const { active, pts } = this.last;
    if (!this.last.fresh) throw new Error(`Skipped camera frame ${n}`);
    const jpeg = canvas.toDataURL('image/jpeg', 0.96).split(',')[1];
    const lm = lastResult?.faceLandmarks?.[0];
    const xy = pts && Array.from(pts, (v, i) => +(v * (i % 2 ? H : W)).toFixed(2));
    const eyes = [];
    let alpha;
    if (xy) {
      // Sample the final alpha including the warp boundary, holes, mask and fade.
      composite(9, active);
      if (geometry) alpha = canvas.toDataURL('image/png').split(',')[1];
      for (const [a, b] of [[33, 133], [263, 362]]) {
        const i = STABLE.indexOf(a) * 2, j = STABLE.indexOf(b) * 2;
        const x = (xy[i] + xy[j]) / 2, y = (xy[i + 1] + xy[j + 1]) / 2;
        const size = Math.hypot(xy[i] - xy[j], xy[i + 1] - xy[j + 1]);
        const w = Math.max(1, Math.round(size * 0.55)), h = Math.max(1, Math.round(size * 0.18));
        const data = new Uint8Array(w * h * 4);
        gl.readPixels(Math.round(x - w / 2), Math.round(H - y - h / 2), w, h, gl.RGBA, gl.UNSIGNED_BYTE, data);
        let opacity = 0;
        for (let k = 0; k < data.length; k += 4) opacity += data[k] / 255;
        eyes.push({ x, y, size, opacity: opacity / (w * h) });
      }
    }
    const row = { t, frameMs, detected: !!lm, active: !!active, eyes, xy, covered: occ.on ? occ.frac : 0,
      source: tracker.rigid ? tracker.source : 'normal', inliers: tracker.rigid ? tracker.stats.inliers : null,
      rms: tracker.rigid ? tracker.stats.rms : null, trackMs: trackLast,
      detector: lm && STABLE.flatMap(i => [+(lm[i].x * W).toFixed(2), +(lm[i].y * H).toFixed(2)]) };
    if (geometry) {
      row.bridge = Array.from(depth.bridge);
      row.turn = depth.turn;
      if (typeof nose !== 'undefined') row.nose = { arc: Array.from(nose.arc), sure: nose.sure };
      row.depth = STABLE.map((_, i) => ref3d.z[i]);
      row.irises = lm && [468, 473].map(i => [lm[i].x * W, lm[i].y * H]);
    }
    await loop(t + dt / 2);
    if (this.last.fresh || gl.getError() !== gl.NO_ERROR) throw new Error(`Invalid redraw at frame ${n}`);
    row.refreshDrop = !!active && !this.last.active;
    row.refreshRedraw = this.last.redraw;
    return { jpeg, row, alpha };
  },
};
