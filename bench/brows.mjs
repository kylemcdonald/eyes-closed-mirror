// Do the eyebrows stay where they are in the camera picture, and only there? People from brows.py stand still in front of the page; once their
// eyes are closed, the brows go up, down or together, or the photo is taken like that and they relax. Above the lids the page must show the camera:
//   left     brow of the photo where the camera has none: dark strips that the camera doesn't have, in % of the eye's width squared. Shading
//            doesn't count, the light on a closed lid is a little different. Creases of the lid do: up to 2
//   covered  how much of the real brow is lighter than in the camera, in %
//   closed   how closed the eyes look, the lower one of the two (0 to 100)
//
//   node bench/brows.mjs DIR [URL] [--names a,b] [--moves as-up,up-as] [--save DIR] [--parallel 3]
import fs from 'node:fs'; import path from 'node:path'; import { createRequire } from 'node:module';
const { chromium } = createRequire(import.meta.url)('playwright');
const args = process.argv.slice(2), opt = (n, or) => (args.includes(`--${n}`) ? args[args.indexOf(`--${n}`) + 1] : or), dir = args[0], base = args[1]?.startsWith('http') ? args[1] : 'http://localhost:8433', save = opt('save');
const names = opt('names')?.split(',') ?? fs.readdirSync(dir).filter((f) => f.endsWith('-as.jpg')).map((f) => f.slice(0, -7)), file = (n, m) => path.join(dir, `${n}-${m}.jpg`);
const moves = (opt('moves') ?? 'as-up,as-up2,as-down,as-frown,up-as,frown-as,frown-up').split(',').map((m) => m.split('-'));
const jobs = names.flatMap((name) => moves.filter((m) => m.every((x) => fs.existsSync(file(name, x)))).map(([from, to]) => ({ name, from, to }))), rows = [];
if (save) fs.mkdirSync(save, { recursive: true });
async function one({ name, from, to }) {
  const b = await chromium.launch({ channel: 'chromium', args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist'] }), p = await b.newPage({ viewport: { width: 1280, height: 720 } }), row = { name, move: `${from}-${to}` };
  await p.route('**/bench/faces/**', (r) => r.fulfill({ contentType: 'image/jpeg', body: fs.readFileSync(file(name, r.request().url().endsWith('other.jpg') ? to : from)) }));
  await p.goto(`${base}/?demo=x&motion=still&light=other.jpg&at=1000000&within=0.25&test=1`);
  try {
    await p.waitForFunction(() => globalThis.__ecm?.state.revealed && __ecm.gpu?.trusted && __ecm.state.phase === 'ready', null, { timeout: 60000 }); await p.waitForTimeout(3000);
    Object.assign(row, await p.evaluate(async () => {
      const e = __ecm, f = await import('/face.js'), wait = (ms) => new Promise((r) => setTimeout(r, ms)), at = (i) => f.STABLE.indexOf(i), S = [0, 1];
      const lm = await f.createLandmarker('IMAGE'), out = document.querySelector('#out');
      const grab = (c, flip, blur = 1.5) => { const k = Object.assign(document.createElement('canvas'), { width: c.width, height: c.height }), x = k.getContext('2d', { willReadFrequently: true }); if (flip) { x.translate(k.width, 0); x.scale(-1, 1); } x.filter = `blur(${blur}px)`; x.drawImage(c, 0, 0); return k; };
      const grey = (k) => { const d = k.getContext('2d').getImageData(0, 0, k.width, k.height).data, g = new Float32Array(d.length / 4); for (let i = 0; i < g.length; i++) g[i] = 0.3 * d[4 * i] + 0.59 * d[4 * i + 1] + 0.11 * d[4 * i + 2]; return g; };
      // The camera picture that the page used for what it shows now: still on the first texture unit after the last pass.
      const camera = () => {
        const gl = out.getContext('webgl2'), W = e.frame().width, H = e.frame().height, fb = gl.createFramebuffer(), d = new ImageData(W, H), k = Object.assign(document.createElement('canvas'), { width: W, height: H });
        gl.activeTexture(gl.TEXTURE0); gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, gl.getParameter(gl.TEXTURE_BINDING_2D), 0);
        gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, d.data); gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.deleteFramebuffer(fb); k.getContext('2d').putImageData(d, 0, 0); return k;
      };
      const look = async (pics) => {
        await new Promise(requestAnimationFrame);
        const taken = camera(), cam = grab(taken), page = grab(out, e.settings.mirror), W = cam.width, H = cam.height, C = grey(cam), O = grey(page), P = e.tracker.pts, left = [], covered = [], wide = 0.13 * Math.hypot(P[2 * at(33)] - P[2 * at(133)], P[2 * at(33) + 1] - P[2 * at(133) + 1]), CW = grey(grab(taken, false, wide)), OW = grey(grab(out, e.settings.mirror, wide));
        for (const [o, i, lower, upper] of [[33, 133, [46, 53, 52, 65, 55], [70, 63, 105, 66, 107]], [263, 362, [276, 283, 282, 295, 285], [300, 293, 334, 296, 336]]]) {
          const q = (n) => [P[2 * at(n)], P[2 * at(n) + 1]], a = q(o), z = q(i), n = Math.hypot(z[0] - a[0], z[1] - a[1]), ex = (z[0] - a[0]) / n, ey = (z[1] - a[1]) / n, s = o === 33 ? 1 : -1, cx = (a[0] + z[0]) / 2, cy = (a[1] + z[1]) / 2;
          const shape = new Path2D(); [...lower, ...upper.slice().reverse()].map(q).forEach(([x, y], k) => shape[k ? 'lineTo' : 'moveTo'](x, y)); shape.closePath();
          const mask = Object.assign(document.createElement('canvas'), { width: W, height: H }).getContext('2d', { willReadFrequently: true }); mask.fill(shape); mask.lineWidth = 0.16 * n; mask.stroke(shape); /* the hair goes on a little below the mesh's points */ const M = mask.getImageData(0, 0, W, H).data, skin = [];
          for (let y = Math.max(0, cy - 1.2 * n) | 0; y < Math.min(H, cy + n); y++) for (let x = Math.max(0, cx - n) | 0; x < Math.min(W, cx + n); x++) if (!M[4 * (y * W + x) + 3]) skin.push(C[y * W + x]);
          const level = Math.max(60, skin.sort((u, v) => u - v)[Math.round(skin.length * 0.6)]); let dark = 0, hair = 0, gone = 0;
          for (let y = Math.max(0, cy - 1.2 * n) | 0; y < Math.min(H, cy + n); y++) for (let x = Math.max(0, cx - n) | 0; x < Math.min(W, cx + n); x++) {
            const u = ((x - cx) * ex + (y - cy) * ey) / n, h = s * ((x - cx) * ey - (y - cy) * ex) / n, k = y * W + x, d = (O[k] - C[k]) / level; // h: up from the line through the corners
            if (Math.abs(u) < 0.8 && h > 0.24 && h < 1 && (O[k] - OW[k]) / level < -0.045 && (C[k] - CW[k]) / level > -0.02) dark++;
            if (M[4 * k + 3] > 128 && C[k] < 0.8 * level) { hair++; if (d > 0.08) gone++; }
          }
          left.push(100 * dark / n / n); covered.push(hair > 20 ? 100 * gone / hair : 0);
        }
        const r = { left: Math.max(...left), covered: Math.max(...covered) };
        if (pics) { const s = f.eyesClosedScore(lm.detect(page)); r.closed = s == null ? null : Math.round(100 * (s.length ? Math.min(...s) : s)); r.pics = [cam, page].map((k) => k.toDataURL('image/jpeg', 0.95)); }
        return r;
      };
      const first = e.lids, before = await look(true); e.demoLight.at = performance.now(); const during = [];
      for (let i = 0; i < 9; i++) { await wait(60); during.push(await look()); }
      await wait(700); const after = await look(true); return { before, during: { left: Math.max(...during.map((r) => r.left)), covered: Math.max(...during.map((r) => r.covered)) }, after, same: e.lids === first };
    }));
  } catch (x) { row.error = x.message.slice(0, 160); }
  await b.close();
  if (save && !row.error) for (const k of ['before', 'after']) row[k].pics.forEach((v, i) => fs.writeFileSync(`${save}/${name}-${from}-${to}-${k}-${i ? 'page' : 'camera'}.jpg`, Buffer.from(v.split(',')[1], 'base64')));
  for (const k of ['before', 'after']) if (row[k]) delete row[k].pics;
  rows.push(row);
}
await Promise.all(Array.from({ length: +opt('parallel', 3) }, async () => { while (jobs.length) await one(jobs.shift()); }));
const n = (v) => v.toFixed(1).padStart(5); let bad = 0;
for (const r of rows.sort((a, b) => (a.move + a.name < b.move + b.name ? -1 : 1))) {
  if (r.error) { bad++; console.log('failed', r.name, r.move, r.error); continue; }
  const ok = r.after.left < 3 && r.after.covered < 5; if (!ok) bad++;
  console.log(`${ok ? 'ok ' : 'BAD'} ${r.move.padEnd(9)} ${r.name.padEnd(16)} left ${n(r.after.left)} (meanwhile up to ${n(r.during.left)}) | covered ${n(r.after.covered)}% (${n(r.during.covered)}%) | before: ${n(r.before.left)} ${n(r.before.covered)}% | closed ${r.before.closed} -> ${r.after.closed}${r.same ? '' : ' | new photo'}`);
}
console.log(bad ? `${bad} of ${rows.length} not right` : `all ${rows.length} right`); process.exitCode = bad ? 1 : 0;
