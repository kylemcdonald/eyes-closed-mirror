// The page's own code on every archived photo, against what the image API made of the same one. Prints totals only.
//
//   node bench/archive.mjs DIR [--model FILE.onnx] [--public DIR] [--out FILE.json] [--save DIR2] [--no-grain]
//
// DIR holds <day>/<id>/{in,out}.jpg (lib/archive.js). These are photos of visitors, kept for testing: they stay on this
// computer, are never trained on, and don't belong in the repo. --save writes the closed eyes next to nothing else, for a
// page that only the owner opens. Without it no picture is written anywhere.
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

const args = process.argv.slice(2), dir = args[0], opt = (k) => (args.includes(k) ? args[args.indexOf(k) + 1] : null);
const { chromium } = createRequire(import.meta.url)('playwright'), pub = opt('--public') || path.join(path.dirname(new URL(import.meta.url).pathname), '..', 'public');
const model = opt('--model'), save = opt('--save');
const ids = fs.readdirSync(dir).flatMap((day) => fs.readdirSync(path.join(dir, day)).map((id) => `${day}/${id}`)).filter((p) => fs.existsSync(path.join(dir, p, 'in.jpg'))).sort();
const browser = await chromium.launch({ channel: 'chromium', args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist'] });
const page = await browser.newPage();
page.on('pageerror', (e) => console.log('page:', e.message));
const type = { js: 'text/javascript', json: 'application/json', jpg: 'image/jpeg' };
await page.route('https://archive.invalid/**', (r) => {
  const p = new URL(r.request().url()).pathname.slice(1);
  if (!p) return r.fulfill({ contentType: 'text/html', body: '<!doctype html><title>archive</title>' });
  const file = p.startsWith('photo/') ? path.join(dir, p.slice(6)) : model && p.startsWith('models/eyelids.') ? model.replace(/onnx$/, p.split('.').pop()) : path.join(pub, p);
  return fs.existsSync(file) ? r.fulfill({ body: fs.readFileSync(file), contentType: type[p.split('.').pop()] || 'application/octet-stream' }) : r.fulfill({ status: 404, body: '' });
});
await page.goto('https://archive.invalid/');
console.log('network on', await page.evaluate(async () => {
  const face = await import('/face.js'), lids = await import('/eyelids.js');
  const net = await lids.loadEyelids(), eyes = await face.createLandmarker('IMAGE'), N = 1024, P = 170;
  const judge = (c) => face.eyesShut(eyes.detect(c));
  // Mean contrast (0-255) of three sizes of detail on the lid and lashes, for each eye (as in train/sharp.py).
  const bands = (img, lm) => lids.EYES.map((eye) => {
    const c = document.createElement('canvas'); c.width = c.height = P; const x = c.getContext('2d', { willReadFrequently: true });
    x.setTransform(lids.patchMatrix(lm, eye, img.width, img.height, P)); x.imageSmoothingQuality = 'high'; x.drawImage(img, 0, 0);
    const d = x.getImageData(0, 0, P, P).data; let a = new Float32Array(P * P); for (let i = 0; i < a.length; i++) a[i] = 0.3 * d[i * 4] + 0.59 * d[i * 4 + 1] + 0.11 * d[i * 4 + 2];
    const blur = (v, s) => { const r = Math.ceil(3 * s), k = Array.from({ length: 2 * r + 1 }, (_, i) => Math.exp(-((i - r) ** 2) / (2 * s * s))), sum = k.reduce((p, q) => p + q); let o = v;
      for (const [step, stride] of [[1, P], [P, 1]]) { const n = new Float32Array(P * P); for (let l = 0; l < P; l++) for (let i = 0; i < P; i++) { let t = 0; for (let j = -r; j <= r; j++) t += k[j + r] * o[l * stride + Math.max(0, Math.min(P - 1, i + j)) * step]; n[l * stride + i * step] = t / sum; } o = n; } return o; };
    const l = [a, blur(a, 1), blur(a, 2), blur(a, 4)], out = [0, 0, 0]; let n = 0;
    for (let j = 0; j < P; j++) for (let i = 0; i < P; i++) { const u = (i + 0.5) / P * 2 - 1, v = (j + 0.5) / P * 2 - 1; if ((u / 0.6) ** 2 + ((v + 0.06) / 0.32) ** 2 >= 1) continue; n++; for (let k = 0; k < 3; k++) out[k] += Math.abs(l[k][j * P + i] - l[k + 1][j * P + i]); }
    return out.map((v) => +(v / n).toFixed(3));
  });
  const load = async (url) => { const r = await fetch(url); if (!r.ok) return null; const b = await createImageBitmap(await r.blob()), c = document.createElement('canvas'); c.width = c.height = N; c.getContext('2d').drawImage(b, 0, 0, N, N); return c; };
  window.test = async (id, keep, grain) => {
    const photo = await load(`/photo/${id}/in.jpg`), api = await load(`/photo/${id}/out.jpg`), f = eyes.detect(photo), lm = f.faceLandmarks?.[0]; if (!lm) return { face: false };
    const r = await net.close(photo, lm, judge, grain), g = api && eyes.detect(api), glm = g?.faceLandmarks?.[0];
    const iod = Math.hypot(lm[33].x - lm[263].x, lm[33].y - lm[263].y) * N;
    return { face: true, open: face.eyesShut(f), shut: r.shut, tries: r.tries, ms: Math.round(r.ms), iod: Math.round(iod), before: bands(photo, lm), detail: bands(r.canvas, lm), api: glm ? { shut: face.eyesShut(g), detail: bands(api, glm) } : null, jpg: keep ? r.canvas.toDataURL('image/jpeg', 0.93) : null };
  };
  return `${net.backend}, ${net.size} px`;
}));
const rows = [];
for (const id of ids) {
  const r = await page.evaluate(([i, k, g]) => test(i, k, g), [id, !!save, !args.includes('--no-grain')]).catch((e) => ({ error: e.message.slice(0, 120) }));
  if (save && r.jpg) { fs.mkdirSync(path.join(save, path.dirname(id)), { recursive: true }); fs.writeFileSync(path.join(save, `${id}.jpg`), Buffer.from(r.jpg.split(',')[1], 'base64')); }
  delete r.jpg; rows.push({ id, ...r });
}
await browser.close();
const median = (v) => (v.length ? [...v].sort((a, b) => a - b)[v.length >> 1] : NaN), pct = (v) => `${Math.round(100 * v)}%`;
const faces = rows.filter((r) => r.face), awake = faces.filter((r) => Math.min(...r.open) < 0.45), asleep = faces.length - awake.length;
console.log(`${rows.length} photos: ${rows.filter((r) => r.error).length} failed, ${rows.filter((r) => r.face === false).length} without a face, ${asleep} with both eyes closed already, ${awake.length} to close`);
const blind = awake.filter((r) => !r.shut); if (blind.length) console.log(`${blind.length} of those with no face found once the eyes were closed, so the page can't judge them: left out below`);
const seen = awake.filter((r) => r.shut);
const both = (list, at) => [0.6, 0.45].map((t) => `${list.filter((r) => Math.min(...at(r)) >= t).length} of ${list.length} at ${t}`).join(', ');
console.log(`both eyes closed, this network:  ${both(seen, (r) => r.shut)}; lowest eye, median ${median(seen.map((r) => Math.min(...r.shut))).toFixed(2)}; tries ${(seen.reduce((s, r) => s + r.tries, 0) / seen.length).toFixed(1)}`);
const api = awake.filter((r) => r.api?.shut); console.log(`both eyes closed, the image API: ${both(api, (r) => r.api.shut)}; lowest eye, median ${median(api.map((r) => Math.min(...r.api.shut))).toFixed(2)}`);
const ratio = (k) => median(api.flatMap((r) => r.detail.map((d, e) => d[k] / r.api.detail[e][k])));
console.log(`detail on the lids against the API: finest ${pct(ratio(0))}, fine ${pct(ratio(1))}, medium ${pct(ratio(2))}`);
if (opt('--out')) fs.writeFileSync(opt('--out'), JSON.stringify(rows));
