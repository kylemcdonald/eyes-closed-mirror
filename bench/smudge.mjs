// Are the eyes photographed at a bad moment? Something is in front of the outer corner of an eye just when the mirror wants a photo: the head of a
// second person who leans in, a strand of hair, or the eye is only just coming out from behind somebody. It is known how much of each eye is covered in
// the photo that is used, and how far the landmarks are from the eye. Counts bad photos that got on the screen, and for how long they stayed.
//   node bench/smudge.mjs [URL] [--dir FACES] [--pairs A:B,C:D] [--scenes lean,early] [--deeps 0.1,0.3] [--parallel 5] [--json FILE] [--extra "&tall=1"]
// Needs `node server.mjs`.
import fs from 'node:fs';
import { chromium } from 'playwright';
const args = process.argv.slice(2), opt = (n, or) => (args.includes(`--${n}`) ? args[args.indexOf(`--${n}`) + 1] : or), base = args[0]?.startsWith('http') ? args[0] : 'http://localhost:8433', dir = opt('dir');
const SCENES = { lean: '&scene=lean&from=open&at=0.5&within=0.7', 'lean back': '&scene=lean&from=open&at=0.5&within=0.35&away=0.5', early: '&scene=early&from=watch', peek: '&scene=peek&from=open&at=0.3&within=0.7', hair: '&scene=hair&lock=1&from=watch&at=-1' }, END = { lean: 7, 'lean back': 6, early: 6.5, peek: 6.5, hair: 6 };
const jobs = [], rows = []; for (const scene of opt('scenes', Object.keys(SCENES).join(',')).split(',')) for (const p of opt('pairs', 'synthetic-1:synthetic-2,synthetic-3:synthetic-1').split(',')) for (const deep of opt('deeps', '0.1,0.2,0.35,0.5').split(',')) jobs.push({ scene, pair: p.split(':'), deep });
const bad = (v) => !!v && (Math.max(...v.covered) > 0.01 || Math.max(...v.off) > 0.06);
const launch = () => chromium.launch({ channel: 'chromium', args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist'] });
async function one(j, b) {
  const p = await b.newPage({ viewport: { width: 1280, height: 720 } }), errors = []; p.on('pageerror', (e) => errors.push(e.message));
  if (dir) await p.route('**/bench/faces/*.jpg', (r) => { const f = `${dir}/${decodeURIComponent(r.request().url().split('/').pop())}`; return fs.existsSync(f) ? r.fulfill({ contentType: 'image/jpeg', body: fs.readFileSync(f) }) : r.continue(); });
  await p.goto(`${base}/?demo=${j.pair[0]}&demo2=${j.pair[1]}&deep=${j.deep}${SCENES[j.scene]}${opt('extra', '')}`);
  const end = 1000 * END[j.scene]; await p.waitForFunction((end) => globalThis.__ecm?.pair?.time > end, end, { timeout: 20000, polling: 250 }).catch(() => errors.push(`not finished: ${j.scene}`));
  const { log, fps } = await p.evaluate(() => ({ log: __ecm.pair.log, fps: __ecm.speed.fps })); await p.close();
  const first = {}, used = {}; let stays = 0, wrong = 0, last = 0;
  for (const l of log) { let any = false; for (const s of l.shown) { first[s.of] ??= l.t; if (s.of && s.on && s.of !== s.on) wrong++; if (s.id) used[`${s.k}-${s.id}`] ??= { k: s.k, of: s.of, t: l.t, ...s.taken }; if (bad(s.taken) && s.mix > 0.3) any = true; } if (any) stays += Math.min(200, l.t - last); last = l.t; }
  const u = Object.values(used); rows.push({ ...j, used: u, bad: u.filter(bad).length, stays, atEnd: log.at(-1)?.shown.some((s) => bad(s.taken)), first: j.pair.map((n) => first[n] ?? null), wrong, fps, errors });
}
await Promise.all(Array.from({ length: +opt('parallel', 5) }, async (_, i) => { await new Promise((r) => setTimeout(r, 400 * i)); const b = await launch(); while (jobs.length) await one(jobs.shift(), b); await b.close(); }));
if (opt('json')) fs.writeFileSync(opt('json'), JSON.stringify(rows));
const med = (v) => v.length ? (v.sort((a, c) => a - c)[v.length >> 1] / 1000).toFixed(1) : '-';
for (const s of [...new Set(rows.map((r) => r.scene)), 'all']) {
  const v = rows.filter((r) => s === 'all' || r.scene === s), all = v.reduce((a, r) => a + r.used.length, 0), n = v.reduce((a, r) => a + r.bad, 0);
  console.log(s.padEnd(11), `${v.length} visits, ${all} photos used, bad ${n} in ${v.filter((r) => r.bad).length} visits | on the screen for ${(v.reduce((a, r) => a + r.stays, 0) / 1000).toFixed(1)} s in all, still at the end ${v.filter((r) => r.atEnd).length} | closed eyes after, typical: first ${med(v.map((r) => r.first[0]).filter((x) => x != null))} s, never ${v.filter((r) => r.first[0] == null).length}; second ${med(v.map((r) => r.first[1]).filter((x) => x != null))} s, never ${v.filter((r) => r.scene !== 'hair' && r.first[1] == null).length} | ${Math.round(v.reduce((a, r) => a + r.fps, 0) / v.length)} fps | wrong eyes ${v.reduce((a, r) => a + r.wrong, 0)}${v.flatMap((r) => r.errors).slice(0, 2).map((e) => ' | ' + e).join('')}`);
}
if (args.includes('--list')) for (const r of rows) console.log(r.scene, r.pair.join(':'), r.deep, r.used.map((u) => `${u.k}@${(u.t / 1000).toFixed(1)} covered ${u.covered?.map((x) => (100 * x).toFixed(0)).join('/')}% off ${u.off?.map((x) => (100 * x).toFixed(0)).join('/')}%${u.flaw == null ? '' : ` flaw ${u.flaw} veil ${u.veil}`} ${u.cause ?? ''}`).join(' | '), 'stays', r.stays);
