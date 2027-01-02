// What a visitor gets when the browser ends the page in the middle of the mirror, as an iPhone does without a word when a page takes too much memory: its process is
// stopped the hard way and the page loaded again, as Safari does by itself. The mirror has to come back without the card, take less, and say so in the log. A visit
// that ends normally must not look like that. Needs `node server.mjs`.
//   node bench/ended.mjs [URL] [chromium|webkit]      WEBKIT=PATH for another WebKit
import fs from 'node:fs'; import * as playwright from 'playwright';
const base = process.argv[2] || 'http://localhost:8417', kind = process.argv[3] || 'chromium', wait = (ms) => new Promise((r) => setTimeout(r, ms)); let bad = 0;
const server = await playwright[kind].launchServer(kind === 'chromium' ? { channel: 'chromium', args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist'] } : { executablePath: process.env.WEBKIT }), browser = await playwright[kind].connect(server.wsEndpoint());
const say = (ok, what) => { if (!ok) bad++; console.log(ok ? 'ok  ' : 'BAD ', what); };
// The processes that show pages, among those this browser has started
function pages() { const kids = {}; for (const p of fs.readdirSync('/proc').filter((d) => /^\d+$/.test(d))) try { (kids[+fs.readFileSync(`/proc/${p}/stat`, 'utf8').split(') ')[1].split(' ')[1]] ??= []).push(+p); } catch {}
  const found = [], walk = (p) => { try { if (/type=renderer|WebProcess/.test(fs.readFileSync(`/proc/${p}/cmdline`, 'utf8'))) found.push(p); } catch {} for (const q of kids[p] ?? []) walk(q); }; walk(server.process().pid); return found; }
async function visit(name, work) {
  const context = await browser.newContext({ ignoreHTTPSErrors: true, viewport: { width: 480, height: 800 } }), page = await context.newPage(), cdp = kind === 'chromium' ? await context.newCDPSession(page) : null, log = [], t0 = Date.now();
  if (kind === 'chromium') await page.addInitScript(() => Object.defineProperty(navigator, 'vendor', { get: () => 'Apple Computer, Inc.' })); // as Safari: the network in a worker
  await page.addInitScript(() => { navigator.mediaDevices.getUserMedia = async () => { // a camera that sees a made-up face: with ?demo there is no log
    const c = Object.assign(document.createElement('canvas'), { width: 720, height: 1280 }), x = c.getContext('2d'), face = new Image(); face.src = '/bench/faces/synthetic-1.jpg'; await face.decode(); const k = Math.max(720 / face.width, 1280 / face.height);
    setInterval(() => { const t = performance.now() / 1000; x.drawImage(face, 360 - k * face.width / 2 + 2 * Math.sin(t), 640 - k * face.height / 2, k * face.width, k * face.height); }, 33); return c.captureStream(30); }; });
  context.on('request', (r) => { if (/api.diagnostics/.test(r.url())) try { log.push(...JSON.parse(r.postData()).events); } catch {} });
  const card = async () => { const q = "!document.getElementById('about').hidden"; try { return cdp ? (await cdp.send('Runtime.evaluate', { expression: q })).result.value : await page.evaluate(q); } catch { return null; } };
  const until = async (f, s = 40) => { const t = Date.now(); let ok; do { await wait(150); ok = await f(); } while (!ok && Date.now() - t < s * 1000); return { ok, s: ((Date.now() - t) / 1000).toFixed(1) }; }, event = (name) => log.find((e) => e.event === name);
  console.log(`-- ${name}`); await work({ page, cdp, log, until, card, event }); await context.close();
}
const url = `${base}/`, start = async ({ page, until, card, event }) => { await page.goto(url); await until(card); await wait(500); await page.click('#begin'); const v = await until(() => event('reveal')); say(v.ok, `the card, then closed eyes after ${v.s} s`); await wait(3000); };
async function end({ page, cdp, log }) { // stopped the hard way, and loaded again
  log.length = 0; for (const p of pages()) process.kill(p, 'SIGKILL'); await wait(1000); await cdp.send('Page.navigate', { url }).catch(() => cdp.send('Page.reload')); }
{ const p = await browser.newPage(); await p.goto(url); await wait(3000); await p.close(); } // Chromium loses the first WebGL context after it has been started, on any page
await visit('the browser ends it, twice', async (v) => {
  await start(v); await end(v); const back = await v.until(async () => v.event('reveal') || (await v.card())); say(back.ok && v.event('reveal'), `back without the card: closed eyes after ${back.s} s`);
  const first = v.event('start'); say(first?.stopped && first.ago < 15000 && first.times === 1 && first.lastPeople === 1 && first.lastPhotos > 0, `the log says so: ${JSON.stringify(first)}`);
  await wait(3000); await end(v); await wait(2000); say((await v.until(v.card, 10)).ok, 'ended again within two minutes: now the card, so that it cannot go round in circles');
});
await visit('the graphics are lost, and the page loads itself again', async (v) => {
  await v.page.addInitScript(() => { const get = HTMLCanvasElement.prototype.getContext; HTMLCanvasElement.prototype.getContext = function (type, ...a) { const g = get.call(this, type, ...a); if (this.id === 'out' && g) globalThis.__out = g; return g; }; });
  await start(v); v.log.length = 0; await v.page.evaluate(() => { const e = __out.getExtension('WEBGL_lose_context'); e.loseContext(); setTimeout(() => e.restoreContext(), 300); });
  const back = await v.until(async () => v.event('reveal') || (await v.card())), first = v.event('start'); say(back.ok && v.event('reveal') && first?.self && first.stopped, `back without the card: closed eyes after ${back.s} s, the log: ${JSON.stringify(first)}`);
});
await visit('somebody loads it again', async (v) => { await start(v); v.log.length = 0; await v.page.reload(); say((await v.until(v.card, 10)).ok, 'the card, as always'); await wait(500); await v.page.click('#begin'); await v.until(() => v.event('start')); const first = v.event('start'); say(first && !first.stopped && first.ago === undefined, `the log: ${JSON.stringify(first)}`); });
await browser.close(); await server.close(); console.log(bad ? `${bad} BAD` : 'all right'); process.exit(bad ? 1 : 0);
