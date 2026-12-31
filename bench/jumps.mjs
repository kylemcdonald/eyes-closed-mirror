// Do the eyes stay on the face when the camera is swung around? A test face in a picture that jumps from place to place, with
// motion blur, rolling shutter and the frame rate of a phone (?motion=jump in mirror.js). The true position is known in every frame.
//
//   node bench/jumps.mjs [URL] [--scenes a,b] [--faces 1,3] [--extra "&alpha=0.3"] [--json FILE]
//
// Prints the distance between the drawn eyes and the true ones in % of the distance between the eyes, by the number of camera
// frames since the swing began. "found" is what the face model says about the same frame, without optical flow.
import fs from 'node:fs';
import { createRequire } from 'node:module';
const { chromium } = createRequire(import.meta.url)('playwright');
const args = process.argv.slice(2), opt = (k, or) => (args.includes(k) ? args[args.indexOf(k) + 1] : or), base = args[0]?.startsWith('http') ? args[0] : 'http://localhost:8433';
const EYES = 200; // px between the outer corners
const SCENES = { // how far in eye distances, ms, frames per second, shutter in ms
  'small, 30 fps': [0.3, 150, 30, 16], 'fast, 30 fps': [0.8, 180, 30, 16], 'very fast, 30 fps': [1.6, 200, 30, 16],
  'small, 17 fps': [0.3, 150, 17, 16], 'fast, 17 fps': [0.8, 180, 17, 16], 'very fast, 17 fps': [1.6, 200, 17, 16], 'fast, 17 fps, dim': [0.8, 180, 17, 33],
};
const wanted = opt('--scenes')?.split(','), out = {};
const quantile = (v, p) => (v.length ? [...v].sort((a, b) => a - b)[Math.min(v.length - 1, Math.floor(p * v.length))] : NaN), pct = (v) => (100 * v / EYES).toFixed(1).padStart(5);
for (const [name, [far, swing, fps, shutter]] of Object.entries(SCENES)) {
  if (wanted && !wanted.some((w) => name.includes(w))) continue;
  const rows = []; let models;
  for (const face of opt('--faces', '1,3').split(',')) for (let again = 0; again < 4; again++) {
    const b = await chromium.launch({ channel: 'chromium', args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist'] }), p = await b.newPage();
    await p.goto(`${base}/?demo=synthetic-${face}&bench=${opt('--frames', '240')}&motion=jump&jump=${far}&swing=${swing}&fps=${fps}&shutter=${shutter}&eyes=${EYES}${opt('--extra', '')}`);
    const r = await p.waitForFunction(() => window.__bench, null, { timeout: 90000 }).then((h) => h.jsonValue(), () => null);
    models = await p.evaluate(() => (window.__ecm?.gpu?.trusted ? 'WebGPU' : 'MediaPipe')).catch(() => '?'); await b.close();
    if (r?.jumps) { rows.push(...r.jumps.map((j) => ({ ...j, face }))); break; }
  }
  // frames since the swing began: the first one that shows any of it is number 0
  const by = {}, of = {}; for (const r of rows) { const id = `${r.face} ${r.k}`; of[id] ??= 0; (by[of[id]++] ??= []).push(r); }
  const n = Math.min(12, Math.ceil(700 / (1000 / fps)));
  console.log(`\n${name}: ${far} eye distances in ${swing} ms, ${shutter} ms exposure, models on ${models}. Error in % of the eye distance; largest step ${pct(Math.max(...rows.map((r) => r.moved)))}% a frame`);
  console.log(`  frame          ${Array.from({ length: n }, (_, i) => String(i).padStart(5)).join(' ')}`);
  for (const [label, f] of [['drawn, typical', (v) => quantile(v.map((r) => r.err), 0.5)], ['drawn, worst 5%', (v) => quantile(v.map((r) => r.err), 0.95)], ['found, typical', (v) => quantile(v.filter((r) => r.found != null).map((r) => r.found), 0.5)], ['found, worst 5%', (v) => quantile(v.filter((r) => r.found != null).map((r) => r.found), 0.95)]])
    console.log(`  ${label.padEnd(15)}${Array.from({ length: n }, (_, i) => pct(f(by[i] ?? []))).join(' ')}`);
  const lost = rows.filter((r) => r.found == null).length, rigid = rows.filter((r) => r.rigid).length, bad = rows.filter((r) => r.err > 0.05 * EYES).length;
  console.log(`  more than 5% off: ${(100 * bad / rows.length).toFixed(0)}% of all frames. No face found: ${lost}, head lock: ${rigid}, of ${rows.length}`);
  out[name] = rows;
}
if (opt('--json')) fs.writeFileSync(opt('--json'), JSON.stringify(out));
