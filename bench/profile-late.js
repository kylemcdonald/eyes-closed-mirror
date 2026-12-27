// Landmarks that arrive a few frames late, for profile-browser.js. The detector works on one frame in the background
// while the optical flow keeps following the face. Its answer says how far off the tracked points were on the frame it
// looked at, and that correction still holds for wherever the points are by now.
//   detectNow(frame)   the ordinary blocking detector, used only when there is nothing to follow yet
//   send(ImageData)    -> promise of x, y, z per landmark (0..1 in that image), or null if it saw no face
export function lateLandmarks({ tracker, track, faceCrop, detectNow, send, size = 320 }) {
  const near = Object.assign(document.createElement('canvas'), { width: size, height: size });
  const ctx = near.getContext('2d', { alpha: false, willReadFrequently: true });
  const update = tracker.update, normal = tracker.trackNormal;
  let found = null; // the newest landmarks, with the tracked points of the frame they were found in
  let sent = null, landed = null, correction = null, frames = 0;

  // The rotation, scale and shift that best take points a to points b
  function motion(a, b) {
    const n = a.length / 2;
    let ax = 0, ay = 0, bx = 0, by = 0, c = 0, s = 0, d = 0;
    for (let i = 0; i < n; i++) { ax += a[2 * i] / n; ay += a[2 * i + 1] / n; bx += b[2 * i] / n; by += b[2 * i + 1] / n; }
    for (let i = 0; i < n; i++) { const x = a[2 * i] - ax, y = a[2 * i + 1] - ay, u = b[2 * i] - bx, v = b[2 * i + 1] - by; c += x * u + y * v; s += x * v - y * u; d += x * x + y * y; }
    c /= d; s /= d;
    return { c, s, x: bx - c * ax + s * ay, y: by - s * ax - c * ay, k: Math.hypot(c, s) };
  }

  function detect(frame) {
    const W = frame.width, H = frame.height;
    if (!tracker.pts) {
      const r = detectNow(frame), lm = r.faceLandmarks[0];
      found = lm ? { lm, pts: null } : null; sent = landed = correction = null;
      return r;
    }
    if (landed) {
      found = landed.lm ? landed : null; landed = null;
      if (found?.pts) {
        correction = new Float32Array(found.pts.length);
        track.forEach((k, i) => { correction[2 * i] = found.lm[k].x * W - found.pts[2 * i]; correction[2 * i + 1] = found.lm[k].y * H - found.pts[2 * i + 1]; });
      }
    }
    // Everything else in the mirror gets the newest landmarks moved to where the tracked points are heading
    let lm = found?.lm;
    if (found?.pts) {
      const m = motion(found.pts, tracker.pts.map((p, i) => p + tracker.vel[i]));
      lm = lm.map((p) => ({ x: (m.c * p.x * W - m.s * p.y * H + m.x) / W, y: (m.s * p.x * W + m.c * p.y * H + m.y) / H, z: p.z * m.k }));
    }
    if (!sent) {
      const all = Math.max(W, H), { x, y, s } = lm ? faceCrop(lm) : { x: (W - all) / 2, y: (H - all) / 2, s: all };
      ctx.fillStyle = '#808080'; ctx.fillRect(0, 0, size, size); ctx.drawImage(frame, x, y, s, s, 0, 0, size, size);
      const job = (sent = { pts: null });
      send(ctx.getImageData(0, 0, size, size)).then((a) => {
        if (sent !== job) return;
        sent = null;
        landed = { pts: job.pts, lm: a && Array.from({ length: a.length / 3 }, (_, i) => ({ x: (x + a[3 * i] * s) / W, y: (y + a[3 * i + 1] * s) / H, z: a[3 * i + 2] * s / W })) };
      });
    }
    return { faceLandmarks: lm ? [lm] : [] };
  }

  tracker.update = function (c, W, H, det, useFlow) {
    // under a hand the head pose weighs the landmarks itself, on the frames that have new ones
    const out = update.call(this, c, W, H, !this.pts || correction ? det : null, useFlow);
    correction = null;
    for (const job of [sent, found]) if (job && !job.pts) job.pts = this.pts?.slice() ?? null;
    return out;
  };
  tracker.trackNormal = function (det, bandW) {
    normal.call(this, null, bandW); // follow the flow alone
    frames++;
    if (!correction) return;
    // then correct with the tracker's own weights, once for every frame since the last correction
    const { n, nEye, ignore } = this, r = correction, errors = [];
    let visible = 0; for (let i = 0; i < nEye; i++) visible += !ignore[i];
    for (let i = 0; i < nEye; i++) if (visible < 8 || !ignore[i]) errors.push(Math.hypot(r[2 * i], r[2 * i + 1]));
    const med = errors.sort((p, q) => p - q)[errors.length >> 1], alpha = med > this.snapPx ? 1 : this.alpha, sigma = Math.max(1.5, this.sigmaFrac * bandW);
    for (let i = 0; i < n; i++) {
      const e = Math.hypot(r[2 * i], r[2 * i + 1]) / sigma, once = alpha + (1 - alpha) * 0.25 * (1 - Math.exp(-0.5 * e * e)), a = 1 - (1 - once) ** frames;
      this.pts[2 * i] += a * r[2 * i]; this.pts[2 * i + 1] += a * r[2 * i + 1];
    }
    Object.assign(this.stats, { med, alpha }); frames = 0;
  };
  return { detect, stop() { tracker.update = update; delete tracker.trackNormal; sent = null; } };
}
