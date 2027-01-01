// Is there a new photo when the light on the face changes, and only then? DIR has NAME-as.jpg and the same people in other light,
// NAME-LIGHT.jpg. Each one stands in front of the page, the light changes, and after a while it changes back.
//
//   node bench/light.mjs DIR [URL] [--lights left,right] [--names a,b] [--within 0.3] [--extra "&flicker=1"] [--save DIR]
import fs from 'node:fs'; import path from 'node:path'; import { createRequire } from 'node:module';
const { chromium } = createRequire(import.meta.url)('playwright');
const args = process.argv.slice(2), opt = (n, or) => (args.includes(`--${n}`) ? args[args.indexOf(`--${n}`) + 1] : or), dir = args[0], base = args[1]?.startsWith('http') ? args[1] : 'http://localhost:8433', save = opt('save');
const names = opt('names')?.split(',') ?? fs.readdirSync(dir).filter((f) => f.endsWith('-as.jpg')).map((f) => f.slice(0, -7)), lights = (opt('lights') ?? 'left,right,top,front,soft,expose,dimmer,slightly,warm').split(',');
if (save) fs.mkdirSync(save, { recursive: true });
const jobs = names.flatMap((name) => lights.map((light) => ({ name, light }))), rows = [];
async function one({ name, light }) {
  const b = await chromium.launch({ channel: 'chromium', args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist'] }), p = await b.newPage({ viewport: { width: 1280, height: 720 } });
  await p.route('**/bench/faces/**', (r) => r.fulfill({ contentType: 'image/jpeg', body: fs.readFileSync(path.join(dir, `${name}-${r.request().url().endsWith('other.jpg') ? light : 'as'}.jpg`)) }));
  await p.goto(`${base}/?demo=x&motion=slow&light=other.jpg&at=1000000&within=${opt('within', 0.3)}&test=1${opt('extra', '')}`);
  const row = { name, light };
  try {
    await p.waitForFunction(() => globalThis.__ecm?.state.revealed && __ecm.gpu?.trusted, null, { timeout: 60000 }); await p.waitForTimeout(3500);
    Object.assign(row, await p.evaluate(async () => {
      const e = __ecm, wait = (ms) => new Promise((r) => setTimeout(r, ms)), log = []; let first = e.lids, before = first, last = performance.now(), gap = 0, on = true, open = 0;
      (function tick() { const now = performance.now(); gap = Math.max(gap, now - last); if (e.state.amount * e.state.sure < 0.5) open += now - last; last = now; if (e.lids && e.lids !== before) { log.push(Math.round(now - from)); before = e.lids; } if (on) requestAnimationFrame(tick); })();
      var from = performance.now(); await wait(2500); const calm = log.length, calmGap = gap; gap = open = 0;
      from = performance.now(); e.demoLight.at = from; log.length = 0;
      await wait(1000 * 0.6); const old = document.querySelector('#out').toDataURL('image/jpeg', 0.95), score = []; for (let i = 0; i < 27; i++) { await wait(200); score.push(e.light.score); }
      const changes = [...log], now = document.querySelector('#out').toDataURL('image/jpeg', 0.95), moved = gap, openFor = Math.round(open), alarms = e.company?.alarms.slice(); const second = e.lids;
      from = performance.now(); e.demoLight.back = from; log.length = 0; await wait(5000); on = false;
      return { calm, changes, openFor, alarms, score: score[6], after: score.at(-1), gap: Math.round(moved), calmGap: Math.round(calmGap), back: [...log], same: e.lids === first && second !== first, pics: [old, now], fps: Math.round(e.speed.fps) };
    }));
  } catch (e) { row.error = e.message.slice(0, 90); }
  await b.close(); if (save && row.pics) row.pics.forEach((v, i) => fs.writeFileSync(`${save}/${name}-${light}-${i}.jpg`, Buffer.from(v.split(',')[1], 'base64'))); delete row.pics; rows.push(row);
}
await Promise.all(Array.from({ length: +opt('parallel', 3) }, async () => { while (jobs.length) await one(jobs.shift()); }));
const med = (v) => v.slice().sort((a, b) => a - b)[v.length >> 1];
for (const light of lights) {
  const v = rows.filter((r) => r.light === light && !r.error), hit = v.filter((r) => r.changes.length);
  console.log(`${light.padEnd(9)} new photo for ${hit.length} of ${v.length}${hit.length ? ` after ${med(hit.map((r) => r.changes[0]))} ms, more than one: ${hit.filter((r) => r.changes.length > 1).length}` : ''} | score ${v.map((r) => r.score.toFixed(1)).join(' ')} | afterwards ${med(v.map((r) => r.after)).toFixed(1)} | the old one back when the light is: ${v.filter((r) => r.same).length}${v.some((r) => r.same) ? ` after ${med(v.filter((r) => r.same).map((r) => r.back[0]))} ms` : ''} | before the change ${v.reduce((a, r) => a + r.calm, 0)} | own eyes open for ${v.map((r) => r.openFor).join(' ')} ms | longest still ${med(v.map((r) => r.gap))} ms (calm ${med(v.map((r) => r.calmGap))})`);
}
for (const r of rows.filter((r) => r.error)) console.log('failed', r.name, r.light, r.error);
if (opt('json')) fs.writeFileSync(opt('json'), JSON.stringify(rows));
