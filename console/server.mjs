// Local-only console for the edit archive: every crop sent to the image API and the edit that came back.
// Not part of the deployed site (the build only ships public/). Usage: npm run console [-- --port 8418]
//
// Pairs live in data/pairs/<source>/<day>/<id>/{in.jpg,out.jpg,meta.json}:
//   cloud/  mirrored from the R2 bucket the Worker writes to (synced on demand through the Cloudflare API,
//           using CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID from the environment, the same as wrangler)
//   local/  written directly by server.mjs
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { KINDS } from '../lib/archive.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const PAIRS = path.join(here, '..', 'data', 'pairs');
const BUCKET = 'eyes-closed-mirror-pairs';
const args = process.argv.slice(2);
const port = Number(args[args.indexOf('--port') + 1]) || 8418;
const { CLOUDFLARE_API_TOKEN: token, CLOUDFLARE_ACCOUNT_ID: account } = process.env;

// ---------- reading the local mirror ----------

const metaCache = new Map(); // meta.json path -> parsed meta
async function listPairs() {
  const out = [];
  for (const source of await dirs(PAIRS)) {
    for (const day of await dirs(path.join(PAIRS, source))) {
      for (const id of await dirs(path.join(PAIRS, source, day))) {
        const dir = path.join(PAIRS, source, day, id), mf = path.join(dir, 'meta.json');
        let meta = metaCache.get(mf);
        if (!meta) {
          try { meta = JSON.parse(await fs.promises.readFile(mf, 'utf8')); } catch { continue; } // incomplete pair
          meta.hasOut = fs.existsSync(path.join(dir, 'out.jpg'));
          metaCache.set(mf, meta);
        }
        out.push({ ...meta, source, path: `${source}/${day}/${id}` });
      }
    }
  }
  return out.sort((a, b) => (a.time < b.time ? 1 : -1));
}
async function dirs(p) {
  try { return (await fs.promises.readdir(p, { withFileTypes: true })).filter((d) => d.isDirectory()).map((d) => d.name); } catch { return []; }
}

// ---------- syncing from R2 ----------

const api = (p) => `https://api.cloudflare.com/client/v4/accounts/${account}/r2/buckets/${BUCKET}${p}`;
async function cf(p) {
  const r = await fetch(api(p), { headers: { Authorization: `Bearer ${token}` } });
  if (!r.ok) throw new Error(`cloudflare ${r.status}: ${(await r.text()).slice(0, 200)}`);
  return r;
}

let syncing = null, lastSync = null;
function sync() { return (syncing ||= runSync().finally(() => { syncing = null; })); }

async function runSync() {
  if (!token || !account) throw new Error('CLOUDFLARE_API_TOKEN / CLOUDFLARE_ACCOUNT_ID not set (source ~/.config/wrangler/env.sh)');
  const root = path.join(PAIRS, 'cloud');
  // Resume a few minutes before the newest pair we already have: pairs are keyed by their start time but
  // written when the edit finishes (up to ~1 min later), so an earlier key can appear after a later one.
  const have = (await listPairs()).filter((p) => p.source === 'cloud');
  // Archives that synced before the classification backfill already have the
  // photos. Refresh just their old metadata, even outside the normal window.
  for (const p of have.filter(p => !KINDS.includes(p.kind))) {
    const key = `pairs/${p.time.slice(0, 10)}/${p.id}/meta.json`;
    const meta = await (await cf(`/objects/${encodeURIComponent(key)}`)).json();
    if (meta.id !== p.id || !KINDS.includes(meta.kind)) continue;
    const file = path.join(PAIRS, p.path, 'meta.json');
    await fs.promises.writeFile(file + '.part', JSON.stringify(meta));
    await fs.promises.rename(file + '.part', file);
    metaCache.delete(file);
  }
  let startAfter = 'pairs/';
  if (have.length) {
    const t = new Date(Date.parse(have[0].time) - 5 * 60e3).toISOString();
    startAfter = `pairs/${t.slice(0, 10)}/${t.slice(11, 23).replace(/[:.]/g, '')}`;
  }
  const byDir = new Map();
  let cursor = null;
  do {
    const q = new URLSearchParams({ prefix: 'pairs/', per_page: '1000' });
    if (cursor) q.set('cursor', cursor); else q.set('start_after', startAfter);
    const j = await (await cf(`/objects?${q}`)).json();
    for (const o of j.result) {
      const m = o.key.match(/^pairs\/(\d{4}-\d\d-\d\d\/[\w-]+)\/(in\.jpg|out\.jpg|meta\.json)$/);
      if (m) (byDir.get(m[1]) || byDir.set(m[1], new Set()).get(m[1])).add(m[2]);
    }
    cursor = j.result_info?.is_truncated ? j.result_info.cursor : null;
  } while (cursor);

  const todo = [...byDir].filter(([dir, files]) => files.has('meta.json') && !fs.existsSync(path.join(root, dir, 'meta.json')));
  let added = 0;
  const worker = async () => {
    for (let job; (job = todo.shift());) {
      const [dir, files] = job, local = path.join(root, dir);
      await fs.promises.mkdir(local, { recursive: true });
      // meta.json last, so an interrupted sync leaves the pair incomplete (and retried) rather than half-shown
      for (const f of ['in.jpg', 'out.jpg', 'meta.json'].filter((f) => files.has(f))) {
        const buf = Buffer.from(await (await cf(`/objects/${encodeURIComponent(`pairs/${dir}/${f}`)}`)).arrayBuffer());
        await fs.promises.writeFile(path.join(local, f + '.part'), buf);
        await fs.promises.rename(path.join(local, f + '.part'), path.join(local, f));
      }
      added++;
    }
  };
  await Promise.all(Array.from({ length: 6 }, worker));
  lastSync = new Date().toISOString();
  return { added, lastSync };
}

// ---------- http ----------

const TYPES = { '.html': 'text/html; charset=utf-8', '.jpg': 'image/jpeg', '.json': 'application/json', '.js': 'text/javascript' };
const send = (res, status, body, type = 'application/json') => {
  res.writeHead(status, { 'Content-Type': type, 'Cache-Control': 'no-store' });
  res.end(typeof body === 'string' || Buffer.isBuffer(body) ? body : JSON.stringify(body));
};

http.createServer(async (req, res) => {
  const url = new URL(req.url, 'http://x');
  try {
    if (url.pathname === '/') return send(res, 200, await fs.promises.readFile(path.join(here, 'index.html')), TYPES['.html']);
    if (url.pathname === '/api/pairs') {
      const kind = url.searchParams.get('kind');
      if (kind && !KINDS.includes(kind)) return send(res, 400, { error: 'unknown capture type' });
      const pairs = (await listPairs()).map(p => KINDS.includes(p.kind) ? p : { ...p, kind: 'testing' });
      return send(res, 200, { pairs: kind ? pairs.filter(p => p.kind === kind) : pairs, lastSync, cloud: Boolean(token && account) });
    }
    if (url.pathname === '/api/sync' && req.method === 'POST') return send(res, 200, await sync());
    if (url.pathname.startsWith('/pairs/')) {
      const file = path.normalize(path.join(PAIRS, decodeURIComponent(url.pathname.slice(7))));
      if (!file.startsWith(PAIRS + path.sep) || !fs.existsSync(file)) return send(res, 404, { error: 'not found' });
      res.writeHead(200, { 'Content-Type': TYPES[path.extname(file)] || 'application/octet-stream', 'Cache-Control': 'max-age=31536000, immutable' });
      return fs.createReadStream(file).pipe(res);
    }
    send(res, 404, { error: 'not found' });
  } catch (e) {
    console.error('[console]', url.pathname, e.message);
    send(res, 500, { error: e.message });
  }
}).listen(port, '0.0.0.0', () => {
  console.log(`Edit archive console on http://localhost:${port}/  (pairs in ${PAIRS})`);
  if (!token || !account) console.warn('no Cloudflare credentials in the environment: showing local pairs only');
});
