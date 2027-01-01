// Do the eyes stay on a face that comes so close that no model finds it any more? A test face comes closer, moves sideways while it is
// lost, and goes back, again and again (?motion=near in mirror.js). Where its eyes are is known in every frame.
//
//   node bench/near.mjs [URL] [--scenes a,b] [--faces synthetic-1,...] [--dir FACES] [--frames 600] [--extra "&search=0"] [--json FILE]
//
// wrong: how long closed eyes are seen more than 12% of the eye distance from where they belong, and for how long at a stretch.
// open: how long the person's open eyes are seen, while they are in the picture. Times are in seconds per visit up close.
import fs from 'node:fs'; import path from 'node:path'; import { createRequire } from 'node:module';
const { chromium } = createRequire(import.meta.url)('playwright');
const args = process.argv.slice(2), opt = (k, or) => (args.includes(k) ? args[args.indexOf(k) + 1] : or), base = args[0]?.startsWith('http') ? args[0] : 'http://localhost:8433', dir = opt('--dir'), N = +opt('--frames', 600);
const SCENES = { // eye distance up close in widths of the picture, ms to come, frames per second, more
  phone: [1.5, 800, 30, '&tall=1&far=0.35'], 'phone closer': [1.9, 1000, 30, '&tall=1&far=0.35'], 'phone slow': [1.6, 800, 17, '&tall=1&far=0.35'], 'phone sudden': [1.6, 350, 30, '&tall=1&far=0.35'],
  'phone to the side': [1.2, 800, 30, '&tall=1&far=0.35&aside=0.6'], 'phone blurred': [1.3, 800, 30, '&tall=1&far=0.35&soft=1.2'], laptop: [0.9, 900, 30, ''], 'laptop sudden': [0.9, 350, 30, ''],
};
const wanted = opt('--scenes')?.split(','), faces = opt('--faces', 'synthetic-1,synthetic-3').split(','), rows = [], jobs = Object.entries(SCENES).filter(([n]) => !wanted || wanted.includes(n)).flatMap(([name, v]) => faces.map((face) => ({ name, face, v })));
async function one({ name, face, v: [near, come, fps, more] }) {
  for (let again = 0; again < 3; again++) {
    const b = await chromium.launch({ channel: 'chromium', args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist'] }), p = await b.newPage(); p.on('pageerror', (e) => console.log('error', e.message));
    if (dir) await p.route('**/bench/faces/**', (r) => r.fulfill({ contentType: 'image/jpeg', body: fs.readFileSync(path.join(dir, `${face}.jpg`)) }));
    await p.goto(`${base}/?demo=${face}&bench=${N}&motion=near&near=${near}&come=${come}&fps=${fps}${more}${opt('--extra', '')}`);
    const r = await p.waitForFunction(() => window.__bench, null, { timeout: 120000 }).then((h) => h.jsonValue(), () => null); await b.close();
    if (r?.near) { rows.push({ name, face, fps, near: r.near }); return; }
  }
  rows.push({ name, face, failed: true });
}
await Promise.all(Array.from({ length: +opt('--parallel', 3) }, async () => { while (jobs.length) await one(jobs.shift()); }));
let bad = 0;
for (const { name, face, fps, near, failed } of rows.sort((a, b) => (a.name + a.face < b.name + b.face ? -1 : 1))) {
  if (failed) { bad++; console.log('failed', name, face); continue; }
  const visits = new Set(near.filter((f) => f.since > 0).map((f) => f.k)).size, seen = (f) => f.eyes.filter((e) => e.in);
  const wrong = near.map((f) => f.on > 0.15 && seen(f).some((e) => e.off > 0.12)), open = near.map((f) => seen(f).length > 0 && f.on < 0.5), lost = near.filter((f) => !f.found), offs = lost.filter((f) => f.on > 0.15).flatMap((f) => seen(f).map((e) => e.off)).sort((a, b) => a - b);
  let run = 0, longest = 0; for (const w of wrong) { run = w ? run + 1 : 0; longest = Math.max(longest, run); }
  const s = (n) => (n / fps).toFixed(2), sum = (v) => v.filter(Boolean).length, src = {}; for (const f of lost) src[f.source] = (src[f.source] ?? 0) + 1;
  const ok = sum(wrong) / visits / fps < 0.15; if (!ok) bad++;
  console.log(`${ok ? 'ok ' : 'BAD'} ${name.padEnd(19)} ${face.padEnd(14)} lost ${s(lost.length / visits)} s | wrong ${s(sum(wrong) / visits)} s, longest ${s(longest)} s | open ${s(sum(open) / visits)} s | while lost: off by ${(100 * (offs[offs.length >> 1] ?? 0)).toFixed(0)}%, worst 5% ${(100 * (offs[Math.floor(0.95 * offs.length)] ?? 0)).toFixed(0)}% | ${Object.entries(src).map(([k, v]) => `${k} ${v}`).join(', ')}`);
}
if (opt('--json')) fs.writeFileSync(opt('--json'), JSON.stringify(rows));
console.log(bad ? `${bad} of ${rows.length} not right` : `all ${rows.length} right`); process.exitCode = bad ? 1 : 0;
