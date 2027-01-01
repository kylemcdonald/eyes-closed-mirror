// Two people: how long does each of them wait for closed eyes, from the moment their whole face can be seen? On a computer that is slowed down
// to the speed of a phone. Needs `node server.mjs`.
//
//   node bench/soon.mjs [URL] [--slow 4] [--faces A,B] [--dir FACES] [--scenes still,come] [--extra "&shake=3"] [--json FILE]
//
// still: both are there from the start, counted from when the mirror opens. come: the second one comes later. leave, first: the second or the first one
// is gone for 2 or 6 s. pan, nap: the camera turns away from the first or the second one and back. wrong: pictures with the eyes of the other one.
import fs from 'node:fs'; import { chromium } from 'playwright';
const args = process.argv.slice(2), opt = (k, or) => (args.includes(k) ? args[args.indexOf(k) + 1] : or), url = args[0]?.startsWith('http') ? args[0] : 'http://localhost:8417', slow = +opt('--slow', 4), dir = opt('--dir');
const ALL = { still: ['still', '', 14], come: ['come', '', 20], 'leave 2 s': ['leave', '&away=2', 22], 'leave 6 s': ['leave', '&away=6', 26], 'first 2 s': ['first', '&away=2', 22], 'first 6 s': ['first', '&away=6', 26], 'pan 2 s': ['pan', '&away=2', 22], 'pan 6 s': ['pan', '&away=6', 26], 'nap 2 s': ['nap', '&away=2', 22], 'nap 6 s': ['nap', '&away=6', 26] };
const scenes = opt('--scenes')?.split(',') ?? Object.keys(ALL), faces = opt('--faces', 'synthetic-1,synthetic-2').split(','), out = [];
const browser = await chromium.launch({ channel: 'chromium', args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist'] });
export function waits(log, name) { // [when the whole face was there, how many ms until the eyes were closed or null]
  const list = []; let was = false, lost = -1e9, from = null;
  for (const l of log) {
    if (!l.open) continue; const now = l.full.includes(name); if (!now) { if (was) lost = l.t; was = false; if (from != null && l.t - lost > 300) { list.push([from, null]); from = null; } continue; }
    if (!was && l.t - lost > 300) from = l.t; was = true;
    if (from != null && l.shown.some((s) => s.of === name && s.on === name && s.mix >= 0.5)) { list.push([from, l.t - from]); from = null; }
  }
  if (from != null) list.push([from, null]); return list;
}
for (const name of scenes) {
  const [scene, more, secs] = ALL[name], page = await browser.newPage({ viewport: { width: 1280, height: 720 } }), errors = []; page.on('pageerror', (e) => errors.push(e.message));
  if (dir) await page.route('**/bench/faces/*.jpg', (r) => { const f = `${dir}/${decodeURIComponent(r.request().url().split('/').pop())}`; return fs.existsSync(f) ? r.fulfill({ contentType: 'image/jpeg', body: fs.readFileSync(f) }) : r.continue(); });
  if (slow > 1) await (await page.context().newCDPSession(page)).send('Emulation.setCPUThrottlingRate', { rate: slow });
  await page.goto(`${url}/?demo=${faces[0]}&demo2=${faces[1]}&scene=${scene}&at=10&fps=30${more}${opt('--extra', '')}`);
  await page.waitForFunction((s) => globalThis.__ecm?.pair?.time > 1000 * s, secs + 2, { timeout: 120000, polling: 500 }).catch(() => errors.push('never done'));
  const { log, speed } = await page.evaluate(() => ({ log: __ecm.pair.log, speed: { ...__ecm.speed, one: __ecm.company?.one, both: __ecm.company?.both, tooSlow: __ecm.company?.pause > 30000 } })), w = faces.slice(0, 2).map((n) => waits(log, n)), wrong = log.filter((l) => l.shown.some((s) => s.of && s.on && s.of !== s.on)).length;
  out.push({ name, waits: w, wrong, of: log.length, speed, errors });
  console.log(name.padEnd(10), w.map((v, k) => `${['first', 'second'][k]}: ${v.map(([t, ms]) => `${(t / 1000).toFixed(1)} s +${ms == null ? 'never' : (ms / 1000).toFixed(1)}`).join(', ')}`).join(' | ').padEnd(70), `wrong ${wrong}/${log.length}`, `${speed.fps.toFixed(0)} fps, ${speed.behind.toFixed(0)} ms behind (one ${speed.one?.toFixed(0)}, two ${speed.both?.toFixed(0)})${speed.tooSlow ? ", TOO SLOW for two at some point" : ""}`, errors.join('; ')); await page.close();
}
if (opt('--json')) fs.writeFileSync(opt('--json'), JSON.stringify(out)); await browser.close();
