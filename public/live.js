// ?live=1: the eyelid network on every camera frame, instead of one edited photo that is tracked, warped and blended in.
// Nothing has to line up here: each frame is redrawn where the eyes are, from what is there. Hands stay in front because
// the network leaves them alone (train/hands.py).
import { EYES, patchMatrix } from './eyelids.js';

const VS = `#version 300 es
in vec2 aPos; out vec2 vUv; uniform bool uMirror;
void main() { vUv = vec2(aPos.x, -aPos.y) * 0.5 + 0.5; if (uMirror) vUv.x = 1.0 - vUv.x; gl_Position = vec4(aPos, 0.0, 1.0); }`;
// Where the network changed little, add its change to the sharper camera picture. Where it changed a lot (the eye), use its
// picture, or the edge of the iris would shine through.
const FS = `#version 300 es
precision highp float; in vec2 vUv; out vec4 o;
uniform sampler2D uCam, uBefore, uAfter; uniform vec2 uSize; uniform float uN, uAmount; uniform mat3 uEye[2];
void main() {
  vec3 cam = texture(uCam, vUv).rgb; o = vec4(cam, 1.0);
  for (int e = 0; e < 2; e++) {
    vec2 p = (uEye[e] * vec3(vUv * uSize, 1.0)).xy / uN, q = p * 2.0 - 1.0;
    float t = clamp((1.0 - length(q / vec2(0.97, 0.9))) / 0.14, 0.0, 1.0);
    if (t <= 0.0) continue;
    vec2 at = vec2(p.x, (p.y + float(e)) * 0.5);
    vec3 before = texture(uBefore, at).rgb, after = texture(uAfter, at).rgb;
    vec3 far = abs(textureLod(uBefore, at, 3.0).rgb - textureLod(uAfter, at, 3.0).rgb) + 0.5 * abs(before - after);
    float redrawn = smoothstep(0.04, 0.12, max(far.r, max(far.g, far.b)));
    o.rgb = mix(o.rgb, mix(cam + after - before, after, redrawn), t * t * (3.0 - 2.0 * t) * uAmount);
  }
}`;

// A little more of the face around the eye than in training: there is one try per frame, and deep-set eyes close more often
// this way (in 78% of the frames of our recordings instead of 69%; every other face closed with both).
const ZOOM = 1.2;
const HOLD = 1500; // ms to go on where the eyes last were once the face is lost. The effect fades out at the end

// Flicker. The face model's points tremble by half a percent of the distance between the eyes, and the network draws a
// slightly different lid for every slightly different crop: that is most of the flicker, camera noise is the rest. So the
// crop glides after the face instead of jumping with it. The lid still lands in the right place, because it goes back with
// the same matrix it was cut out with; the eye is only a little off the middle of the patch.
const CORNERS = [33, 133, 263, 362], GLIDE = 0.05, LOOSE = 0.05; // share of the way per 1/30 s at rest; how far off (in eye distances) it may be
function glide(was, lm, W, H, dt) {
  const to = CORNERS.map((i) => [lm[i].x * W, lm[i].y * H]);
  if (!was) return to;
  const dist = Math.hypot(to[0][0] - to[2][0], to[0][1] - to[2][1]), off = Math.max(...to.map((p, i) => Math.hypot(p[0] - was[i][0], p[1] - was[i][1]))) / dist;
  if (off > 0.5) return to; // somebody else
  const k = 1 - (1 - Math.min(1, GLIDE + (off / LOOSE) ** 2)) ** Math.min(4, dt / 33);
  return to.map((p, i) => [was[i][0] + k * (p[0] - was[i][0]), was[i][1] + k * (p[1] - was[i][1])]);
}
// Then blend each lid with the last one, wherever the camera shows the same as before. Where it changed (a finger, a turn of
// the head), the new picture counts at once, so nothing trails behind.
const KEEP = 0.85, CELL = 4;
function steady(was, r) {
  const n = r.n, w = n / CELL, h = 2 * w, mean = new Float32Array(w * h * 3), out = new Float32Array(n * n * 2 * 3);
  for (let j = 0, i = 0; j < 2 * n; j++) for (let u = 0; u < n; u++, i += 4) {
    const c = ((j / CELL | 0) * w + (u / CELL | 0)) * 3;
    mean[c] += r.before[i]; mean[c + 1] += r.before[i + 1]; mean[c + 2] += r.before[i + 2];
  }
  const keep = new Float32Array(w * h);
  if (was) for (let c = 0; c < keep.length; c++) {
    let d = 0; for (let k = 0; k < 3; k++) d = Math.max(d, Math.abs(mean[c * 3 + k] - was.mean[c * 3 + k]) / CELL ** 2);
    keep[c] = KEEP * Math.max(0, Math.min(1, 1 - (d - 4) / 10));
  }
  for (let j = 0, i = 0, o = 0; j < 2 * n; j++) for (let u = 0; u < n; u++, i += 4, o += 3) {
    const k = keep[(j / CELL | 0) * w + (u / CELL | 0)];
    for (let c = 0; c < 3; c++) r.after[i + c] = out[o + c] = k ? was.out[o + c] * k + r.after[i + c] * (1 - k) : r.after[i + c];
  }
  return { mean, out };
}

export function createLive(gl, compile, texture) {
  const prog = compile(VS, FS), vao = gl.createVertexArray(), before = texture(), after = texture();
  gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(prog.a('aPos')); gl.vertexAttribPointer(prog.a('aPos'), 2, gl.FLOAT, false, 0, 0); gl.bindVertexArray(null);
  const load = (t, n, data) => {
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, n, 2 * n, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.generateMipmap(gl.TEXTURE_2D);
  };
  const mats = new Float32Array(18); let now = null, last = null;
  const me = {
    ms: 0, sure: 1, seen: -1e9, at: null, get ready() { return !!now; },
    // Close the eyes in this frame. `lm`: its landmarks, or null when the face was lost, as behind a hand: then where it last was.
    async see(gpu, frame, lm, t) {
      const W = frame.width, H = frame.height;
      if (lm) { me.at = glide(me.at, lm, W, H, t - me.seen); me.seen = t; }
      if (!me.at || t - me.seen > HOLD) { now = me.at = last = null; return; }
      me.sure = Math.min(1, (HOLD - (t - me.seen)) / 400);
      const t0 = performance.now(), lm4 = []; CORNERS.forEach((i, k) => { lm4[i] = { x: me.at[k][0], y: me.at[k][1] }; });
      const ms = EYES.map((eye) => patchMatrix(lm4, eye, 1, 1, 128, ZOOM));
      const r = await gpu.lids(frame, ms);
      last = steady(last, r);
      me.ms += (performance.now() - t0 - me.ms) * (me.ms ? 0.1 : 1);
      now = { ...r, ms };
    },
    draw(cam, W, H, mirror, amount) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, W, H); gl.useProgram(prog.p); gl.bindVertexArray(vao);
      if (now) {
        load(before, now.n, new Uint8Array(now.before.buffer)); load(after, now.n, now.after);
        now.ms.forEach((m, e) => mats.set([m.a, m.b, 0, m.c, m.d, 0, m.e, m.f, 1], e * 9));
        gl.uniformMatrix3fv(prog.u['uEye[0]'], false, mats);
      }
      [[cam, 'uCam'], [before, 'uBefore'], [after, 'uAfter']].forEach(([t, name], i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(prog.u[name], i); });
      gl.uniform2f(prog.u.uSize, W, H); gl.uniform1f(prog.u.uN, now?.n ?? 128); gl.uniform1i(prog.u.uMirror, mirror ? 1 : 0); gl.uniform1f(prog.u.uAmount, now ? amount * me.sure : 0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); gl.activeTexture(gl.TEXTURE0);
      return !!now;
    },
  };
  return me;
}
