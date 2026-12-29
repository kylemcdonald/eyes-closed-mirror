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
  const mats = new Float32Array(18); let now = null;
  const me = {
    ms: 0, sure: 1, seen: -1e9, lm: null, get ready() { return !!now; },
    // Close the eyes in this frame. `lm`: its landmarks, or null when the face was lost, as behind a hand: then where it last was.
    async see(gpu, frame, lm, t) {
      if (lm) { me.lm = lm; me.seen = t; }
      if (!me.lm || t - me.seen > HOLD) { now = null; return; }
      me.sure = Math.min(1, (HOLD - (t - me.seen)) / 400);
      const t0 = performance.now(), W = frame.width, H = frame.height, ms = EYES.map((eye) => patchMatrix(me.lm, eye, W, H, 128, ZOOM));
      const r = await gpu.lids(frame, ms);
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
