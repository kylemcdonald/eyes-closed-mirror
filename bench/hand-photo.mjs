// Does a hand end up in the photo whose eyes get closed? A real hand over the face of a test person from the start, pulled away
// after 3 s within 2, 4 or 8 s, or never. Looks at the photo that was really used: how much of the patches around the eyes is hand. Up to 1% is right: a fingertip in the margin, where nothing is painted.
//
//   node bench/hand-photo.mjs [URL] [--save DIR]
import fs from 'node:fs';
import { createRequire } from 'node:module';
const { chromium } = createRequire(import.meta.url)('playwright');
const args = process.argv.slice(2), base = args[0]?.startsWith('http') ? args[0] : 'http://localhost:8433', save = args.includes('--save') && args[args.indexOf('--save') + 1];
if (save) fs.mkdirSync(save, { recursive: true });
const jobs = []; for (const leave of (process.env.LEAVE ? process.env.LEAVE.split(",").map(Number) : [2, 4, 8, 900])) for (const [hand, to, face] of [['most', 'down', 1], ['half', 'side', 2], ['open', 'down', 3], ['open', 'side', 4], ['most', 'side', 3]]) jobs.push({ hand, to, face, leave });
const rows = [];
async function visit(j) {
  for (let again = 0; again < 3; again++) {
    const b = await chromium.launch({ channel: 'chromium', args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist'] }), p = await b.newPage();
    await p.goto(`${base}/?demo=synthetic-${j.face}&motion=slow&hand=${j.hand}&leave=${j.leave}&to=${j.to}&test=1${process.env.QUERY ? `&${process.env.QUERY}` : ""}`);
    await p.waitForFunction(() => window.__photos?.length, null, { timeout: 40000 }).catch(() => {});
    const until = (j.leave > 20 ? 6 : 5) * 1000; await p.waitForTimeout(until); // a photo with a hand has to be replaced
    const r = await p.evaluate(() => ({ photos: window.__photos ?? [], masks: !!window.__ecm?.occ.ready, now: { phase: window.__ecm?.state.phase, makeshift: window.__ecm?.state.makeshift, unchecked: window.__ecm?.state.unchecked, gpu: !!window.__ecm?.gpu?.trusted } })).catch(() => ({ photos: [] })); await b.close();
    // One from before the hand mask was running is looked at once it is: then it is marked, and replaced as soon as possible
    if (r.photos.length && r.now?.makeshift) r.photos.at(-1).makeshift = true;
    if (r.photos.length) { rows.push({ ...j, ...r }); return; }
  }
  rows.push({ ...j, photos: [] });
}
await Promise.all([0, 1, 2].map(async () => { while (jobs.length) await visit(jobs.shift()); }));
let bad = 0;
for (const r of rows.sort((a, b) => a.leave - b.leave || a.face - b.face)) {
  const last = r.photos.at(-1), stays = r.leave > 20, ok = stays ? r.photos.every((p) => p.makeshift) : !!last && last.share <= 0.01; if (!ok) bad++;
  console.log(`${ok ? 'ok  ' : 'BAD '} hand "${r.hand}" ${stays ? 'stays' : `leaves ${r.to} within ${r.leave} s`}: ${r.photos.map((p) => `photo at ${(p.ms / 1000).toFixed(1)} s with ${(100 * p.share).toFixed(1)}% hand${p.makeshift ? ' (for now)' : ''}${p.unchecked ? ' (before the hand mask)' : ''}`).join(', ') || 'no photo'}`);
  if (save) r.photos.forEach((p, i) => fs.writeFileSync(`${save}/${r.hand}-${r.to}-${r.leave}-${i}.jpg`, Buffer.from(p.jpg.split(',')[1], 'base64')));
}
console.log(bad ? `${bad} of ${rows.length} wrong` : `all ${rows.length} right`); process.exitCode = bad ? 1 : 0;
