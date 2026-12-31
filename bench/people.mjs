// Two people in front of the mirror: does everybody get their own closed eyes, and how long does it take?
//   node bench/people.mjs [URL] [--scenes cross,behind] [--faces A,B,C] [--dir FACES] [--safari] [--save DIR] [--json FILE] [--always]
// The mirror notices by itself that there are two. --always: it is told so (?people=2)
import fs from 'node:fs';
import { chromium } from 'playwright';
const args = process.argv.slice(2), opt = (n, or) => (args.includes(`--${n}`) ? args[args.indexOf(`--${n}`) + 1] : or);
const url = args[0]?.startsWith('http') ? args[0] : 'http://localhost:8000', faces = opt('faces', 'synthetic-1,synthetic-2,synthetic-3').split(','), dir = opt('dir'), save = opt('save');
const all = { still: 12, cross: 27, behind: 18, past: 18, close: 14, half: 16, leave: 18, other: 19, jump: 14, come: 17, again: 26, first: 26, pass: 18, relay: 18, third: 20 }, scenes = opt('scenes', Object.keys(all).join(',')).split(',');
const browser = await chromium.launch({ channel: 'chromium', args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist'] });
const out = [], always = args.includes('--always'), later = always ? 0 : 5; // it takes a moment until the second one has closed eyes
for (const scene of scenes) {
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 } }), errors = []; page.on('pageerror', (e) => errors.push(e.message)); page.on('console', (m) => { if (m.type() === 'error' && !/INFO:|WARNING:|status of 404/.test(m.text())) errors.push(m.text().slice(0, 200)); });
  if (args.includes('--safari')) await page.addInitScript(() => { Object.defineProperty(navigator, 'vendor', { get: () => 'Apple Computer, Inc.' }); Object.defineProperty(navigator, 'gpu', { get: () => undefined }); });
  if (dir) await page.route('**/bench/faces/*.jpg', (r) => { const f = `${dir}/${decodeURIComponent(r.request().url().split('/').pop())}`; return fs.existsSync(f) ? r.fulfill({ contentType: 'image/jpeg', body: fs.readFileSync(f) }) : r.continue(); });
  const f = scene === 'other' || scene === 'third' ? faces : faces.slice(0, 2);
  await page.goto(`${url}/?${always ? 'people=2&' : `at=${8 + later}&`}demo=${f[0]}&demo2=${f[1]}${f[2] ? `&demo3=${f[2]}` : ''}&scene=${scene}${opt('extra', '')}`);
  const ok = await page.waitForFunction((s) => globalThis.__ecm?.pair?.time > 1000 * s, all[scene] + later, { timeout: 90000, polling: 500 }).then(() => true, () => false);
  const log = await page.evaluate(() => ({ log: globalThis.__ecm?.pair?.log ?? [], speed: globalThis.__ecm?.speed })), L = log.log;
  // Is something of the one behind painted on the face of the one in front? That face has to look as if the other one wasn't there.
  const spill = await page.evaluate(async () => {
    const { crowd, settings, drawPeople } = __ecm, { mark } = await import('/people.js'); let worst = 0, all = 0;
    for (let n = 0; n < 8; n++) {
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      const { width: W, height: H } = __ecm.frame(), front = crowd.front, lm = crowd.slots[front].lm; if (!lm) continue;
      const read = () => { const x = new OffscreenCanvas(W, H).getContext('2d'); if (settings.mirror) { x.translate(W, 0); x.scale(-1, 1); } x.drawImage(document.querySelector('canvas'), 0, 0, W, H); return x.getImageData(0, 0, W, H).data; };
      drawPeople(); const a = read(); drawPeople([front]); const b = read(), on = new Uint8Array(W * W); mark(on, W, lm, W, H, 0, 0, W);
      let k = 0; all = 0; for (let i = 0; i < W * H; i++) if (on[i]) { all++; if (Math.abs(a[4 * i] - b[4 * i]) + Math.abs(a[4 * i + 1] - b[4 * i + 1]) + Math.abs(a[4 * i + 2] - b[4 * i + 2]) > 24) k++; }
      worst = Math.max(worst, k);
    }
    return { worst, all };
  }).catch((e) => ({ error: e.message }));
  if (save) { fs.mkdirSync(save, { recursive: true }); await page.screenshot({ path: `${save}/${scene}.png` }); }
  const wrong = L.filter((l) => l.shown.some((s) => s.of && s.on && s.of !== s.on)), nobody = L.filter((l) => l.shown.some((s) => !s.on)), has = (l, n) => l.shown.some((s) => s.of === n && s.on === n);
  const since = (from, n) => { const l = L.find((v) => v.t >= from && has(v, n)); return l ? +((l.t - from) / 1000).toFixed(1) : null; };
  const end = L.filter((l) => l.t > 1000 * (all[scene] + later) - 2000), r = { scene, ok, frames: L.length, first: f.map((n) => since(0, n)), wrong: wrong.length, longest: 0, nobody: nobody.length, end: f.map((n) => Math.round(100 * end.filter((l) => has(l, n)).length / Math.max(1, end.length))), fps: +(1000 * end.length / Math.max(1, end.at(-1)?.t - end[0]?.t)).toFixed(0), errors: [...new Set(errors)] };
  let run = null; for (const l of L) { if (wrong.includes(l)) { run ??= l.t; r.longest = Math.max(r.longest, l.t - run + 16); } else run = null; }
  r.hidden = L.filter((l) => l.t > 1000 * (7 + later) && l.there.length && !l.shown.length).length; r.alone = L.filter((l) => l.two === false).length; r.speed = log.speed; r.spill = spill; r.log = L; out.push(r);
  console.log(`${wrong.length || !ok || errors.length || !(spill.worst <= 0.001 * spill.all) ? '!!' : 'ok'} ${scene.padEnd(7)} first eyes after ${r.first.join(' / ')} s | somebody else's eyes in ${r.wrong} of ${r.frames} pictures (longest ${r.longest} ms), on nobody ${r.nobody}, no eyes at all after 7 s ${r.hidden} | at the end ${r.end.join('% / ')}% | ${r.fps} fps, ${spill.error ?? `${spill.worst} of ${spill.all}`} px spilled${errors.length ? ` | ${r.errors.join(' ; ').slice(0, 400)}` : ''}`);
  await page.close();
}
if (opt('json')) fs.writeFileSync(opt('json'), JSON.stringify(out));
await browser.close();
