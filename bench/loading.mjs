// How well the loading bar tells the time: its position from the moment it is on screen until the mirror opens, compared
// with a straight line. Needs `node server.mjs`.
//   node bench/loading.mjs [URL] [--only NAME] [--out FILE.json]      (default http://localhost:8417)
import fs from 'node:fs';
import { chromium } from 'playwright';
const args = process.argv.slice(2), option = (name) => { const i = args.indexOf(name); return i < 0 ? null : args.splice(i, 2)[1]; };
const out = option('--out'), only = option('--only'), base = args[0] || 'http://localhost:8417';
const browser = await chromium.launch({ channel: 'chromium', args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist'] });

const mbit = (n) => n * 1e6 / 8;
const CASES = [
  { name: 'first visit, 100 Mbit/s', down: mbit(100), latency: 20 },
  { name: 'first visit, 20 Mbit/s', down: mbit(20), latency: 40 },
  { name: 'first visit, 5 Mbit/s', down: mbit(5), latency: 80 },
  { name: 'first visit, 20 then 4 Mbit/s', down: mbit(20), latency: 40, later: { at: 6000, down: mbit(4) } },
  { name: 'everything in the cache', cached: true },
  { name: 'in the cache, 4x slower', cached: true, cpu: 4 },
  { name: 'first visit, 20 Mbit/s, 4x slower', down: mbit(20), latency: 40, cpu: 4 },
  { name: 'only the network is new, 10 Mbit/s', cached: true, down: mbit(10), latency: 40 }, // server.mjs has our own files downloaded every time
  { name: 'nobody there for 8 s', cached: true, absent: 8000 },
];

// Runs in the page: where the bar is at every frame, 0 to 1.
function watch() {
  const at = globalThis.__bar = [];
  const look = () => {
    const el = document.querySelector('#bar'), out = document.querySelector('#out');
    if (el && out && !at.end) {
      const moving = !!el.getAnimations().length;
      const loading = document.body.classList.contains('loading') && !document.body.classList.contains('intro');
      if (!loading) at.end = document.timeline.currentTime;
      else if (moving && globalThis.__shown?.()) at.push([document.timeline.currentTime, 1 - new DOMMatrix(getComputedStyle(el).transform).a]);
    }
    requestAnimationFrame(look);
  };
  requestAnimationFrame(look);
  // On screen from the first picture of the camera: before that the page is black, and so is the bar.
  let shown = false;
  const draw = WebGL2RenderingContext.prototype.drawArrays;
  WebGL2RenderingContext.prototype.drawArrays = function (...a) { shown = true; return draw.apply(this, a); };
  globalThis.__shown = () => shown;
  // Chromium puts off encoding a canvas, without a screen for up to seconds. On a phone or a laptop it takes 0.1 s.
  HTMLCanvasElement.prototype.toBlob = function (done, type, quality) {
    fetch(this.toDataURL(type, quality)).then((r) => r.blob()).then(done);
  };
}

const results = [];
for (const c of CASES.filter((c) => !only || c.name.includes(only))) {
  const context = await browser.newContext({ ignoreHTTPSErrors: true }), url = `${base}/?demo=synthetic-1&test=1`;
  if (c.cached) { // a first visit to fill the cache
    const page = await context.newPage(); await page.goto(url);
    await page.waitForFunction(() => globalThis.__ecm?.state.revealed && globalThis.__ecm.gpu !== undefined, null, { timeout: 60000 });
    await page.waitForTimeout(5000); await page.close();
  }
  const page = await context.newPage(), cdp = await context.newCDPSession(page);
  await page.addInitScript(watch);
  if (c.absent) await page.addInitScript((ms) => { // no photo before then
    const ask = setInterval(() => { const s = globalThis.__ecm?.state; if (s) { s.retryAt = performance.now() + ms; clearInterval(ask); } }, 1);
  }, c.absent);
  await cdp.send('Network.enable');
  if (c.down) await cdp.send('Network.emulateNetworkConditions', { offline: false, latency: c.latency, downloadThroughput: c.down, uploadThroughput: c.down });
  if (c.cpu) await cdp.send('Emulation.setCPUThrottlingRate', { rate: c.cpu });
  if (c.later) setTimeout(() => cdp.send('Network.emulateNetworkConditions', { offline: false, latency: c.latency, downloadThroughput: c.later.down, uploadThroughput: c.later.down }).catch(() => {}), c.later.at);
  await page.goto(url);
  await page.waitForFunction(() => globalThis.__bar?.end, null, { timeout: 180000 });
  const { at, end } = await page.evaluate(() => ({ at: globalThis.__bar, end: globalThis.__bar.end }));
  await context.close();
  if (!at.length) { console.log(`${c.name}: the bar was never seen`); continue; }
  const [from, zero] = at[0], total = end - from;
  let off = 0, back = 0, jump = 0, late = 0;
  at.forEach(([t, p], i) => {
    off = Math.max(off, Math.abs(p - (t - from) / total));
    if (!i) return;
    const [t0, p0] = at[i - 1];
    back = Math.max(back, p0 - p);
    if (t - t0 < 60) jump = Math.max(jump, p - p0); // a longer gap is the page being busy, not the bar jumping
    if (p > 0.97) late += t - t0;
  });
  const r = { name: c.name, seconds: total / 1000, start: zero, end: at.at(-1)[1], off, back, jump, late, at: at.map(([t, p]) => [Math.round(t - from), +p.toFixed(4)]) };
  results.push(r);
  const pc = (v) => `${(v * 100).toFixed(0)}%`.padStart(4);
  console.log(`${r.name.padEnd(36)} ${r.seconds.toFixed(1).padStart(5)} s | starts at ${pc(zero)}, at the end ${pc(r.end)} | furthest from a straight line ${pc(off)} | back ${pc(back)} | largest jump ${pc(jump)} | above 97% for ${(late / 1000).toFixed(1)} s`);
}
if (out) fs.writeFileSync(out, JSON.stringify(results));
await browser.close();
