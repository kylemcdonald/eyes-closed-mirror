// Check what each mode of the mirror uploads and what its about card says. Needs `node server.mjs`.
//   node bench/modes.mjs [URL]      (default http://localhost:8417; also works on the live site)
import { chromium } from 'playwright';
const base = process.argv[2] || 'http://localhost:8417';
const browser = await chromium.launch({ channel: 'chromium', args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist'] });
let bad = 0;
async function visit(name, query, { api = false, closed = true, saved, block } = {}) {
  const context = await browser.newContext({ ignoreHTTPSErrors: true });
  if (saved) await context.addInitScript((m) => localStorage.setItem('ecm.model', m), saved);
  if (block) await context.route(block, (r) => r.abort());
  const page = await context.newPage(), sent = [];
  page.on('request', (r) => {
    const { pathname } = new URL(r.url()); if (pathname === '/cdn-cgi/rum') return; // Cloudflare's page timings, on the live site
    if (r.postDataBuffer()?.length || /^\/(api|bench\/out)\//.test(pathname)) sent.push(`${r.method()} ${pathname}`);
  });
  const start = Date.now();
  await page.goto(`${base}/?demo=synthetic-1&test=1${query}`);
  await page.waitForFunction(() => ['ready', 'error'].includes(globalThis.__ecm?.state.phase), null, { timeout: 60000 }).catch(() => {});
  const phase = await page.evaluate(() => globalThis.__ecm?.state.phase), seconds = ((Date.now() - start) / 1000).toFixed(1);
  const card = await page.evaluate(() => { const a = document.querySelector('#about'); a.hidden = false; return a.innerText; });
  const ok = phase === (closed ? 'ready' : 'error') && /completely private\s+Your photo stays on your device\./i.test(card) === !api && /about your photo\s+In this version your photo is sent/i.test(card) === api && !!sent.length === api;
  if (!ok) bad++;
  console.log(`${ok ? 'ok  ' : 'BAD '} ${name}: ${phase} after ${seconds} s, requests to the server's API: ${[...new Set(sent)].join(', ') || 'none'}`);
  await context.close();
}
await Promise.all([
  visit('default', ''),
  visit('an API model saved earlier, and in the address', '&model=gpt-image-2.6-flare@low-816', { saved: 'mai-image-2.7-flash' }),
  visit('the network cannot load', '', { block: /onnxruntime/, closed: false }),
  visit('?api=true (cached edit)', '&api=true', { api: true }),
]);
await browser.close();
process.exit(bad ? 1 : 0);
