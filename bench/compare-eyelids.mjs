// Side by side for people the network never trained on: photo | network in the browser | the large image model.
//   node bench/compare-eyelids.mjs OUT.jpg ID [ID ...]      (IDs in data/eyelid-net/pairs; multiples of 12 are held out)
import fs from 'node:fs';
import { chromium } from 'playwright';
const [out, ...ids] = process.argv.slice(2), base = process.env.URL_BASE || 'https://localhost:8427';
const browser = await chromium.launch({ channel: 'chromium' });
const page = await (await browser.newContext({ ignoreHTTPSErrors: true })).newPage();
await page.goto(`${base}/bench/eyelids.html?quiet&backend=wasm${process.env.MODEL ? `&model=${process.env.MODEL}` : ''}`);
await page.waitForFunction(() => globalThis.ready, null, { timeout: 60000 });
const uri = (id, k) => `data:image/jpeg;base64,${fs.readFileSync(new URL(`../data/eyelid-net/pairs/${String(id).padStart(5, '0')}-${k}.jpg`, import.meta.url)).toString('base64')}`;
await page.evaluate((n) => {
  const c = globalThis.sheet = document.createElement('canvas'), N = 420; c.width = N * 3 + 16; c.height = 48 + n * 250;
  const x = c.getContext('2d'); x.fillStyle = '#111'; x.fillRect(0, 0, c.width, c.height); x.fillStyle = '#fff'; x.font = '600 26px system-ui, sans-serif'; x.textAlign = 'center';
  ['Photo', 'Tiny network (browser)', 'Qwen-Image-2.1 (5090)'].forEach((t, i) => x.fillText(t, i * (N + 8) + N / 2, 34));
}, ids.length);
for (const [row, id] of ids.entries()) {
  const r = await page.evaluate(async ([open, closed, row]) => {
    const r = await test.load(open), big = new Image(); big.src = closed; await big.decode();
    const full = document.createElement('canvas'); full.width = full.height = 1024;
    const k = 1024 / test.crop.s; full.getContext('2d').drawImage(big, -test.crop.x * k, -test.crop.y * k, big.naturalWidth * k, big.naturalHeight * k);
    const x = sheet.getContext('2d'); x.imageSmoothingQuality = 'high';
    // the middle of the face: 440 x 254 of the 1024 px crop, around the eyes
    ['before', 'after'].map((q) => document.getElementById(q)).concat(full).forEach((c, i) => x.drawImage(c, 292, 300, 440, 254, i * 428, 48 + row * 250, 420, 242));
    return r;
  }, [uri(id, 'open'), uri(id, 'closed'), row]);
  console.log(id, r.ms, 'ms, closed', r.closed);
}
fs.writeFileSync(out, Buffer.from((await page.evaluate(() => sheet.toDataURL('image/jpeg', 0.93))).split(',')[1], 'base64'));
await browser.close();
