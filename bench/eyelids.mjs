// Run the on-device eyelid network in a real browser over the test faces: is it right, and how fast?
//   node bench/eyelids.mjs [--backend wasm|webgpu] [--throttle 4] [--model /models/eyelids.onnx] [--out DIR] [--identity]
// --throttle slows the CPU down (4-6x is roughly a phone). --identity checks an untrained network, which must change nothing.
import fs from 'node:fs';
import { chromium } from 'playwright';
const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i < 0 ? d : process.argv[i + 1]; };
const backend = arg('backend', 'wasm'), base = arg('url', 'https://localhost:8427'), out = arg('out'), throttle = +arg('throttle', 1), model = arg('model');
const gpu = backend === 'webgpu' ? ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist'] : [];
const browser = await chromium.launch({ channel: 'chromium', args: gpu });
const page = await (await browser.newContext({ ignoreHTTPSErrors: true })).newPage();
page.on('console', (m) => { if (['error', 'warning'].includes(m.type()) && /eyelid|Error:|failed/i.test(m.text())) console.log('  [page]', m.text().slice(0, 300)); });
if (throttle > 1) await (await page.context().newCDPSession(page)).send('Emulation.setCPUThrottlingRate', { rate: throttle });
await page.goto(`${base}/bench/eyelids.html?quiet&backend=${backend}${model ? `&model=${model}` : ''}`);
await page.waitForFunction(() => globalThis.ready, null, { timeout: 90000 });
let bad = 0;
for (let i = 1; i <= 4; i++) {
  const r = await page.evaluate((u) => test.load(u), `/bench/faces/synthetic-${i}.jpg`);
  const diff = await page.evaluate(() => {
    const [a, b] = ['before', 'after'].map((id) => document.getElementById(id).getContext('2d').getImageData(0, 0, 1024, 1024).data);
    let s = 0, m = 0; for (let k = 0; k < a.length; k++) { const d = Math.abs(a[k] - b[k]); s += d; if (d > m) m = d; }
    return { mean: +(s / a.length).toFixed(3), max: m };
  });
  console.log(`face ${i}`, JSON.stringify({ ...r, diff }));
  if (process.argv.includes('--identity') ? diff.mean > 0.2 : r.closed < 0.45) bad++;
  if (out) {
    fs.mkdirSync(out, { recursive: true });
    for (const id of ['before', 'after']) fs.writeFileSync(`${out}/${i}-${id}.jpg`, Buffer.from((await page.evaluate((x) => document.getElementById(x).toDataURL('image/jpeg', 0.92), id)).split(',')[1], 'base64'));
  }
}
await browser.close();
console.log(bad ? `${bad} of 4 faces FAILED` : 'all 4 faces ok');
process.exitCode = bad ? 1 : 0;
