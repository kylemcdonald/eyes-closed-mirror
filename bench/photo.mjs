// How good does a photo have to be? Cut generated faces off near the eyes, or blur them as a moving head does, and look at
// what the page's own code makes of them. The limits in public/photo.js come from this.
//
//   node bench/photo.mjs DIR [--count 60]      DIR holds NAME-open.jpg (train/generate.py)
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

const args = process.argv.slice(2), dir = args[0], count = args.includes('--count') ? +args[args.indexOf('--count') + 1] : 60;
const { chromium } = createRequire(import.meta.url)('playwright'), pub = path.join(path.dirname(new URL(import.meta.url).pathname), '..', 'public');
const all = fs.readdirSync(dir).filter((f) => f.endsWith('-open.jpg')).sort(), faces = all.filter((_, i) => i % Math.ceil(all.length / count) === 0);
const type = { js: 'text/javascript', json: 'application/json', jpg: 'image/jpeg' };
const EDGES = ['side', 'top', 'bottom'], MARGINS = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6], BLURS = [0, 1, 2, 3, 4, 6, 8, 12]; // in eye distances; in % of them

async function open() {
  const browser = await chromium.launch({ channel: 'chromium', args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist'] });
  const page = await browser.newPage();
  await page.route('https://photo.invalid/**', (r) => {
    const p = new URL(r.request().url()).pathname.slice(1);
    if (!p) return r.fulfill({ contentType: 'text/html', body: '<!doctype html><title>photo</title>' });
    const file = p.startsWith('face/') ? path.join(dir, p.slice(5)) : path.join(pub, p);
    return fs.existsSync(file) ? r.fulfill({ body: fs.readFileSync(file), contentType: type[p.split('.').pop()] || 'application/octet-stream' }) : r.fulfill({ status: 404, body: '' });
  });
  await page.goto('https://photo.invalid/');
  await page.evaluate(async ({ EDGES, MARGINS, BLURS }) => {
    const face = await import('/face.js'), lids = await import('/eyelids.js'), W = 720, H = 1280, IOD = 200, P = 128;
    const net = await lids.loadEyelids(), eyes = await face.createLandmarker('IMAGE');
    const make = (w, h) => Object.assign(document.createElement('canvas'), { width: w, height: h });
    // The eye patches, level and at a fixed size, as grey numbers.
    const patches = (img, lm, w, h) => lids.EYES.map((eye) => {
      const x = make(P, P).getContext('2d', { willReadFrequently: true }); x.setTransform(lids.patchMatrix(lm, eye, w, h, P)); x.imageSmoothingQuality = 'high'; x.drawImage(img, 0, 0);
      const d = x.getImageData(0, 0, P, P).data; return Float32Array.from({ length: P * P }, (_, i) => 0.3 * d[i * 4] + 0.59 * d[i * 4 + 1] + 0.11 * d[i * 4 + 2]);
    });
    const inside = (i) => ((i % P + 0.5) / P * 2 - 1) ** 2 / 0.36 + (((i / P | 0) + 0.5) / P * 2 - 0.94) ** 2 / 0.1 < 1; // lid and lashes
    const detail = (v) => { let s = 0, n = 0; for (const p of v) for (let i = P + 1; i < P * P - P; i++) if (inside(i)) { s += Math.abs(p[i] - (p[i - 1] + p[i + 1] + p[i - P] + p[i + P]) / 4); n++; } return s / n; };
    const differ = (a, b) => { let s = 0, n = 0; a.forEach((p, e) => { for (let i = 0; i < P * P; i++) if (inside(i)) { s += Math.abs(p[i] - b[e][i]); n++; } }); return s / n; };
    // The page's own way from a camera picture to closed eyes (mirror.js: faceCrop, cropCanvas, photoLandmarks).
    async function shoot(c, lm) {
      const xs = lm.map((p) => p.x * W), ys = lm.map((p) => p.y * H), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
      const s = Math.max(x1 - x0, y1 - y0) * 1.8, x = (x0 + x1) / 2 - s / 2, y = (y0 + y1) / 2 - s / 2, o = make(1024, 1024), g = o.getContext('2d');
      g.fillStyle = '#808080'; g.fillRect(0, 0, 1024, 1024); face.drawSquare(g, c, x, y, s, 1024);
      const there = lm.map((p) => ({ x: (p.x * W - x) / s, y: (p.y * H - y) / s, z: p.z })), own = eyes.detect(o).faceLandmarks?.[0], used = own && face.stableDrift(there, own) < 0.5 ? own : there;
      const r = await net.close(o, used, (q) => face.eyesShut(eyes.detect(q)));
      return { r, k: s, at: (p) => ({ x: (p.x * W - x) / s, y: (p.y * H - y) / s }) };
    }
    window.test = async (name) => {
      const b = await createImageBitmap(await (await fetch(`/face/${name}`)).blob()), big = make(1024, 1024); big.getContext('2d').drawImage(b, 0, 0, 1024, 1024);
      const L = eyes.detect(big).faceLandmarks?.[0]; if (!L) return null;
      const k = IOD / Math.hypot((L[33].x - L[263].x) * 1024, (L[33].y - L[263].y) * 1024) * 1024, lid = [...face.EYE_R, ...face.EYE_L].map((i) => L[i]), rows = [];
      const place = (X, Y, blur, up) => { // blur: px of travel, added up in linear light
        const c = make(W, H), g = c.getContext('2d', { willReadFrequently: true }); g.fillStyle = '#777'; g.fillRect(0, 0, W, H); g.imageSmoothingQuality = 'high';
        if (!blur) g.drawImage(big, X, Y, k, k);
        else { // only around the eyes, and the rest of the picture stays sharp: this is the slow part
          g.drawImage(big, X, Y, k, k);
          const n = Math.ceil(blur * 2) + 1, w = 420, h = 300, x0 = (W - w) / 2, y0 = Math.round(Y + (L[33].y + L[263].y) / 2 * k - h / 2), sum = new Float32Array(w * h * 4), t = make(w, h).getContext('2d', { willReadFrequently: true });
          t.imageSmoothingQuality = 'high';
          for (let q = 0; q < n; q++) { const d = (q / (n - 1) - 0.5) * blur; t.drawImage(big, X - x0 + (up ? 0 : d), Y - y0 + (up ? d : 0), k, k); const p = t.getImageData(0, 0, w, h).data; for (let i = 0; i < sum.length; i++) sum[i] += p[i] * p[i]; }
          const im = t.createImageData(w, h); for (let i = 0; i < sum.length; i++) im.data[i] = Math.sqrt(sum[i] / n); g.putImageData(im, x0, y0); }
        const im = g.getImageData(0, 0, W, H); for (let i = 0; i < im.data.length; i += 4) { const e = (Math.random() + Math.random() + Math.random() - 1.5) * 6; for (let j = 0; j < 3; j++) im.data[i + j] += e; } g.putImageData(im, 0, 0);
        return c;
      };
      const X = (W - k) / 2, Y = (H - k) / 2, truth = (x, y) => L.map((p) => ({ x: (p.x * k + x) / W, y: (p.y * k + y) / H, z: p.z * k / W }));
      const look = async (c, x, y) => { const t = truth(x, y), found = eyes.detect(c).faceLandmarks?.[0]; if (!found) return { found: false };
        const s = await shoot(c, found), v = patches(s.r.canvas, t.map(s.at), 1024, 1024);
        return { found: true, off: face.STABLE.reduce((a, i) => a + Math.hypot((found[i].x - t[i].x) * W, (found[i].y - t[i].y) * H), 0) / face.STABLE.length / IOD, shut: Math.min(...s.r.shut), tries: s.r.tries, v }; };
      const whole = await look(place(X, Y, 0), X, Y); if (!whole.found) return null;
      for (const edge of EDGES) for (const m of MARGINS) {
        const x = edge === 'side' ? m * IOD - Math.min(...lid.map((p) => p.x)) * k : X, y = edge === 'top' ? m * IOD - Math.min(...lid.map((p) => p.y)) * k : edge === 'bottom' ? H - m * IOD - Math.max(...lid.map((p) => p.y)) * k : Y;
        const r = await look(place(x, y, 0), x, y); rows.push({ edge, m, ...r, v: undefined, differ: r.v && differ(r.v, whole.v) });
      }
      for (const blur of BLURS) for (const up of [false, true]) { const r = await look(place(X, Y, blur / 100 * IOD, up), X, Y); rows.push({ blur, ...r, v: undefined, differ: r.v && differ(r.v, whole.v), detail: r.v && detail(r.v) / detail(whole.v) }); }
      return rows;
    };
  }, { EDGES, MARGINS, BLURS });
  return { browser, page };
}
let { browser, page } = await open(); const rows = []; let n = 0;
for (const f of faces) {
  let r = await page.evaluate((x) => test(x), f).catch(() => 'again'); // MediaPipe sometimes fails to start
  if (r === 'again') { await browser.close(); ({ browser, page } = await open()); r = await page.evaluate((x) => test(x), f).catch(() => null); }
  if (r) { rows.push(...r); n++; }
}
await browser.close();
const median = (v) => (v.length ? [...v].sort((a, b) => a - b)[v.length >> 1] : NaN);
const line = (q) => { const s = q.filter((r) => r.found); return { 'face found': `${Math.round(100 * s.length / q.length)}%`, 'landmarks off, %': +(100 * median(s.map((r) => r.off))).toFixed(2), 'both closed': `${Math.round(100 * s.filter((r) => r.shut >= 0.45).length / q.length)}%`, tries: +(s.reduce((a, r) => a + r.tries, 0) / s.length).toFixed(2), 'lid differs, of 255': +median(s.map((r) => r.differ)).toFixed(2) }; };
console.log(`${n} faces, eyes 200 px apart`);
for (const edge of EDGES) { console.log(`\neye to the ${edge} edge, in eye distances`); console.table(Object.fromEntries(MARGINS.map((m) => [m, line(rows.filter((r) => r.edge === edge && r.m === m))]))); }
console.log('\nmotion during the exposure, % of the eye distance'); console.table(Object.fromEntries(BLURS.map((b) => { const q = rows.filter((r) => r.blur === b); return [b, { ...line(q), 'detail on the lids': `${Math.round(100 * median(q.filter((r) => r.found).map((r) => r.detail)))}%` }]; })));
