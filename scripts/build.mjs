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
// A new name for the script with every change to it, so that a page never runs with the script of an earlier deploy.
const page = path.join(dist, 'index.html'), html = fs.readFileSync(page, 'utf8'), tag = 'src="mirror.js"';
if (html.split(tag).length !== 2) throw new Error(`index.html: expected one ${tag}`);
const name = `mirror-${createHash('sha256').update(fs.readFileSync(path.join(dist, 'mirror.js'))).digest('hex').slice(0, 10)}.js`;
fs.renameSync(path.join(dist, 'mirror.js'), path.join(dist, name));
fs.writeFileSync(page, html.replace(tag, `src="${name}"`));
console.log('built', dist, name);
