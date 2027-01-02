// How much memory does the mirror take, and does it grow? One person who stays, or three who come and go (scene `party` in pair.js), for minutes. The ledger
// (ledger.js) says what the page has asked for and not given back, and the system how much its processes really take.
//
//   node bench/memory.mjs [URL] [--people 1|3] [--minutes 4] [--browser chromium|webkit] [--safari] [--json FILE] [--extra "&x=1"]
// --safari: Chromium takes the same way as Safari on a phone: WebGPU, and the eyelid network on the CPU. WEBKIT=PATH: another WebKit than Playwright's
import fs from 'node:fs'; import * as playwright from 'playwright';
const args = process.argv.slice(2), opt = (n, or) => (args.includes(`--${n}`) ? args[args.indexOf(`--${n}`) + 1] : or), url = args[0]?.startsWith('http') ? args[0] : 'http://localhost:8433', people = +opt('people', 3), minutes = +opt('minutes', 4), kind = opt('browser', 'chromium');
const server = await playwright[kind].launchServer(kind === 'chromium' ? { channel: 'chromium', args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist', '--enable-precise-memory-info'] } : { executablePath: process.env.WEBKIT || undefined });
const browser = await playwright[kind].connect(server.wsEndpoint()), page = await browser.newPage({ viewport: { width: 480, height: 800 } }), errors = []; let photos = 0, loads = 0;
page.on('pageerror', (e) => errors.push(e.message)); page.on('console', (m) => { if (/eyes closed on this device/.test(m.text())) photos++; }); page.on('framenavigated', (f) => { if (f === page.mainFrame()) loads++; }); page.on('crash', () => errors.push('the page crashed'));
await page.addInitScript({ path: new URL('./ledger.js', import.meta.url).pathname });
if (args.includes('--safari')) await page.addInitScript(() => Object.defineProperty(navigator, 'vendor', { get: () => 'Apple Computer, Inc.' }));
// MB that each kind of process has for itself, all below the browser
function processes() {
  const kids = {}, sum = {}; for (const p of fs.readdirSync('/proc').filter((d) => /^\d+$/.test(d))) try { (kids[+fs.readFileSync(`/proc/${p}/stat`, 'utf8').split(') ')[1].split(' ')[1]] ??= []).push(+p); } catch {}
  const walk = (p) => { try { const c = fs.readFileSync(`/proc/${p}/cmdline`, 'utf8'), k = /--type=([\w-]+)/.exec(c)?.[1] ?? /(Web|GPU|Network)Process/.exec(c)?.[1] ?? 'browser', r = fs.readFileSync(`/proc/${p}/smaps_rollup`, 'utf8'); sum[k] = (sum[k] ?? 0) + ['Private_Dirty', 'Private_Clean', 'Swap'].reduce((a, n) => a + +new RegExp(`^${n}:\\s+(\\d+)`, 'm').exec(r)[1], 0) / 1024; } catch {} for (const q of kids[p] ?? []) walk(q); };
  walk(server.process().pid); return Object.fromEntries(Object.entries(sum).map(([k, v]) => [k, Math.round(v)]));
}
await page.goto(`${url}/?demo=synthetic-1&tall=1${people > 1 ? '&demo2=synthetic-2&demo3=synthetic-3&scene=party&at=12&size=150' : '&motion=slow'}${opt('extra', '')}`);
await page.waitForFunction(() => globalThis.__ecm?.state.revealed, null, { timeout: 90000, polling: 300 });
const rows = [], begun = Date.now(); let peak = {};
while (Date.now() - begun < minutes * 60000 && !page.isClosed()) {
  const p = processes(); for (const k in p) peak[k] = Math.max(peak[k] ?? 0, p[k]);
  const l = await page.evaluate(() => __ledger()).catch((e) => (errors.push(e.message), null)); if (l) rows.push({ s: Math.round((Date.now() - begun) / 1000), photos, ...l, processes: p });
  await page.waitForTimeout(1000);
}
const sizes = await page.evaluate(() => __sizes()).catch(() => []), speed = await page.evaluate(() => __ecm.speed).catch(() => null); await browser.close(); await server.close();
const part = (a, b) => rows.slice(Math.floor(a * rows.length), Math.ceil(b * rows.length)), med = (v) => v.sort((a, b) => a - b)[v.length >> 1], name = `${kind}${args.includes('--safari') ? ' as Safari' : ''}, ${people > 1 ? 'three who come and go' : 'one person'}`;
console.log(`${name}: ${photos} photos in ${minutes} min, ${speed?.fps?.toFixed?.(0) ?? '?'} fps, loaded ${loads} times${errors.length ? `, errors: ${[...new Set(errors)].join(' | ').slice(0, 200)}` : ''}`);
const line = (k, f) => console.log(`  ${k.padEnd(22)} first quarter ${String(med(part(0, 0.25).map(f))).padStart(6)}  last quarter ${String(med(part(0.75, 1).map(f))).padStart(6)}  most ${String(Math.max(...rows.map(f))).padStart(6)} MB`);
for (const k of ['canvases', 'bitmaps', 'textures', 'gpuBuffers', 'wasm']) line(k, (r) => r[k][1]); line('JS heap', (r) => r.heap); for (const k in peak) line(`process ${k}`, (r) => r.processes[k] ?? 0);
console.log('  most of: ' + sizes.slice(0, 10).map(([k, n]) => `${n} x ${k}`).join(', '));
if (opt('json')) fs.writeFileSync(opt('json'), JSON.stringify({ name, photos, minutes, rows, sizes, errors }));
