// Shared by the profiler page and its worker, so a plain script rather than a module.
// Three float masks -> one RGBA8 image (face, hand or sleeve), drawn in the segmenter's own WebGL context.
function packer(g) {
  const sh = (type, source) => { const o = g.createShader(type); g.shaderSource(o, source); g.compileShader(o); return o; };
  const prog = g.createProgram();
  g.attachShader(prog, sh(g.VERTEX_SHADER, `#version 300 es
out vec2 uv; void main() { uv = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0; gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0); }`));
  g.attachShader(prog, sh(g.FRAGMENT_SHADER, `#version 300 es
precision highp float; in vec2 uv; uniform sampler2D face, body, clothes; out vec4 o;
void main() { o = vec4(texture(face, uv).r, texture(body, uv).r + texture(clothes, uv).r, 0.0, 1.0); }`));
  g.linkProgram(prog); g.useProgram(prog);
  ['face', 'body', 'clothes'].forEach((n, i) => g.uniform1i(g.getUniformLocation(prog, n), i));
  const targets = {}, vao = g.createVertexArray();
  return (masks, n) => {
    const t = (targets[n] ??= (() => {
      const tex = g.createTexture(), fb = g.createFramebuffer(); g.bindTexture(g.TEXTURE_2D, tex); g.texStorage2D(g.TEXTURE_2D, 1, g.RGBA8, n, n);
      g.bindFramebuffer(g.FRAMEBUFFER, fb); g.framebufferTexture2D(g.FRAMEBUFFER, g.COLOR_ATTACHMENT0, g.TEXTURE_2D, tex, 0);
      return { fb, data: new Uint8Array(n * n * 4) };
    })());
    const textures = [3, 2, 4].map((k) => masks[k].getAsWebGLTexture()); // face skin, body skin, clothes
    g.useProgram(prog); g.bindVertexArray(vao); g.bindFramebuffer(g.FRAMEBUFFER, t.fb); g.viewport(0, 0, n, n); g.disable(g.BLEND);
    textures.forEach((x, i) => { g.activeTexture(g.TEXTURE0 + i); g.bindTexture(g.TEXTURE_2D, x); });
    g.drawArrays(g.TRIANGLES, 0, 3);
    g.readPixels(0, 0, n, n, g.RGBA, g.UNSIGNED_BYTE, t.data);
    textures.forEach((_, i) => { g.activeTexture(g.TEXTURE0 + i); g.bindTexture(g.TEXTURE_2D, null); });
    g.activeTexture(g.TEXTURE0); g.bindFramebuffer(g.FRAMEBUFFER, null); g.bindVertexArray(null); g.useProgram(null);
    return t.data;
  };
}
