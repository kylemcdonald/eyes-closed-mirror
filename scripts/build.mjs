// Assemble dist/ for Cloudflare: the static site plus what the camera-free demo needs (test faces, their
// cached edits, the hand cutouts). The other benchmark outputs stay in the repo only.
import fs from 'node:fs';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const dist = path.join(root, 'dist');
fs.rmSync(dist, { recursive: true, force: true });
fs.cpSync(path.join(root, 'public'), dist, { recursive: true });
for (const p of ['faces', 'hands', 'out/mai-image-2.7-flash']) {
  fs.cpSync(path.join(root, 'bench', p), path.join(dist, 'bench', p), { recursive: true });
}
// /measure: the same page with a measurement at the end of its script (bench/profile-browser.js). See "Profile a phone" in the README.
const own = fs.readFileSync(path.join(dist, 'mirror.js'), 'utf8'), timed = `${own}\nconst MEASURE_TO = '/api/measure';\n${fs.readFileSync(path.join(root, 'bench/profile-browser.js'), 'utf8')}`;
const timedName = `measure-${createHash('sha256').update(timed).digest('hex').slice(0, 10)}.js`;
fs.writeFileSync(path.join(dist, timedName), timed); fs.copyFileSync(path.join(root, 'bench/pair.js'), path.join(dist, 'bench/pair.js'));
// A new name for the script with every change to it, so that a page never runs with the script of an earlier deploy.
const page = path.join(dist, 'index.html'), html = fs.readFileSync(page, 'utf8'), tag = 'src="mirror.js"';
if (html.split(tag).length !== 2) throw new Error(`index.html: expected one ${tag}`);
const name = `mirror-${createHash('sha256').update(fs.readFileSync(path.join(dist, 'mirror.js'))).digest('hex').slice(0, 10)}.js`;
fs.renameSync(path.join(dist, 'mirror.js'), path.join(dist, name));
fs.writeFileSync(page, html.replace(tag, `src="${name}"`));
fs.writeFileSync(path.join(dist, 'measure.html'), html.replace(tag, `src="${timedName}"`).replace('<head>', '<head>\n<meta name="robots" content="noindex">'));
console.log('built', dist, name);
// Right after a deploy some of Cloudflare's servers still hand out the page before it. Its script has to be there too, or
// that visitor gets a page that never starts.
const site = /"pattern":\s*"([^"/*]+)"/.exec(fs.readFileSync(path.join(root, 'wrangler.jsonc'), 'utf8'))?.[1];
try {
  const get = async (p) => { const r = await fetch(`https://${site}/${p}`, { signal: AbortSignal.timeout(10000) }); if (!r.ok) throw new Error(`${p}: ${r.status}`); return r.text(); };
  const old = /src="(mirror-[0-9a-f]+\.js)"/.exec(await get(''))?.[1];
  if (old && old !== name) { fs.writeFileSync(path.join(dist, old), await get(old)); console.log('with the script of the live page', old); }
} catch (e) { console.warn(`without the script of the live page: ${e.message}`); }
