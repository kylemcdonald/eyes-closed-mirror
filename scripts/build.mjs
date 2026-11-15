// Assemble dist/ for Cloudflare: the static site plus what the camera-free demo needs (test faces, their
// cached edits, the hand cutouts). The other benchmark outputs stay in the repo only.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const dist = path.join(root, 'dist');
fs.rmSync(dist, { recursive: true, force: true });
fs.cpSync(path.join(root, 'public'), dist, { recursive: true });
for (const p of ['faces', 'hands', 'out/gpt-image-2.6-flare_low']) {
  fs.cpSync(path.join(root, 'bench', p), path.join(dist, 'bench', p), { recursive: true });
}
console.log('built', dist);
