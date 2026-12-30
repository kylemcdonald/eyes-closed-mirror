// What a visitor gets when the network can't start. Safari sometimes has no memory for it after a few reloads. Whatever
// happens, the mirror must not open with the plain video. Needs `node server.mjs`.
//   node bench/failures.mjs [URL]      (default http://localhost:8417)
import { chromium } from 'playwright';
const base = process.argv[2] || 'http://localhost:8417';
const browser = await chromium.launch({ channel: 'chromium', args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist'] });
let bad = 0;
// `refuse`: how often there is no memory for ONNX Runtime. `block`: [address, how often it can't be loaded].
async function visit(name, { refuse = 0, block, seconds = 40, end = 'eyes closed' }) {
  const context = await browser.newContext({ ignoreHTTPSErrors: true }), page = await context.newPage();
  await page.addInitScript((times) => {
    const { Memory } = WebAssembly;
    WebAssembly.Memory = function (d) {
      const left = +(sessionStorage.getItem('test.left') ?? times);
      if (d.shared && d.initial && left > 0) { sessionStorage.setItem('test.left', left - 1); throw new RangeError('Out of memory'); }
      return new Memory(d);
    };
    WebAssembly.Memory.prototype = Memory.prototype;
    // the plain video: open, but without the eyes
    const look = () => { const s = globalThis.__ecm?.state; if (s?.revealed && !s.amount) sessionStorage.setItem('test.plain', '1'); requestAnimationFrame(look); };
    look();
  }, refuse);
  if (block) { let left = block[1]; await context.route(block[0], (r) => (left-- > 0 ? r.abort() : r.continue())); }
  const start = Date.now(), look = () => page.evaluate(() => ({ phase: globalThis.__ecm?.state.phase, open: globalThis.__ecm?.state.revealed, plain: !!sessionStorage.getItem('test.plain') || (globalThis.__ecm?.state.revealed && !globalThis.__ecm.state.amount), says: document.querySelector('#guide').textContent })).catch(() => ({}));
  await page.goto(`${base}/?demo=synthetic-1&test=1`);
  let s; do { await page.waitForTimeout(200); s = await look(); } while (!s.open && !(end !== 'eyes closed' && s.says) && Date.now() - start < seconds * 1000);
  const got = s.open && !s.plain ? 'eyes closed' : s.plain ? 'PLAIN VIDEO' : `frosted, "${s.says}"`;
  if (got !== end) bad++;
  console.log(`${got === end ? 'ok  ' : 'BAD '} ${name}: ${got} after ${((Date.now() - start) / 1000).toFixed(1)} s`);
  await context.close();
}
await visit('nothing wrong', {});
await visit('no memory at first', { refuse: 1 });
await visit('no memory three times', { refuse: 3 });
await visit('no memory until the page is loaded again', { refuse: 8 }); // twice per attempt: for the GPU, then for the CPU
await visit('the network is not there at first', { block: [/eyelids\.onnx/, 1] });
await visit('ONNX Runtime is not there at first', { block: [/ort\.webgpu/, 2] });
await visit('never any memory', { refuse: 1e6, end: 'frosted, "please reload the page"' });
await browser.close();
process.exit(bad ? 1 : 0);
