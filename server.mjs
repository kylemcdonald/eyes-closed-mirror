// Eyes Closed Mirror: static server + image-edit proxy (keeps API keys server-side).
// Usage: node server.mjs [--port 8417] [--https]
//   --https generates a self-signed cert in .certs/ so the camera works from other devices
//   (browsers only allow getUserMedia on https:// or http://localhost).
import http from 'node:http';
import https from 'node:https';
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { editWithFallback, availableModels, DEFAULT_PROMPT, DEFAULT_MODEL } from './providers.mjs';
import { newPair, finishMeta, promptId } from './lib/archive.js';
import { captureTag, parseDiagnostics } from './lib/diagnostics.js';

const root = path.dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const port = Number(args[args.indexOf('--port') + 1]) || Number(process.env.PORT) || 8417;
const useHttps = args.includes('--https');
// every edit is archived here, in the same layout the Worker uses in R2 (browse with `npm run console`)
const PAIRS_DIR = path.join(root, 'data', 'pairs', 'local');

async function archive(dir, input, output, meta) {
  const d = path.join(PAIRS_DIR, dir);
  await fs.promises.mkdir(d, { recursive: true });
  await fs.promises.writeFile(path.join(d, 'in.jpg'), input);
  if (output) await fs.promises.writeFile(path.join(d, 'out.jpg'), output);
  await fs.promises.writeFile(path.join(d, 'meta.json'), JSON.stringify(meta));
}

const TYPES = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css',
  '.json': 'application/json', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png', '.svg': 'image/svg+xml',
  '.webp': 'image/webp', '.log': 'text/plain; charset=utf-8',
};

// URL -> file. "/" and pages come from public/, benchmark data from bench/, and nothing from outside those two: the API
// keys are in .env right next to them, and an encoded slash (/bench/..%2F) gets past the URL parser.
function resolve(urlPath) {
  const p = decodeURIComponent(urlPath.split('?')[0]), bench = p.startsWith('/bench/');
  const base = path.join(root, bench ? 'bench' : 'public');
  const file = path.join(base, bench ? p.slice(6) : p === '/' ? 'index.html' : p);
  if (!file.startsWith(base + path.sep)) return null;
  // clean URLs like Cloudflare's assets: /page -> page.html
  if (!path.extname(file) && fs.existsSync(file + '.html')) return file + '.html';
  return file;
}

async function readBody(req, limit = 15e6) {
  const chunks = []; let n = 0;
  for await (const c of req) { n += c.length; if (n > limit) throw new Error('body too large'); chunks.push(c); }
  return Buffer.concat(chunks);
}

async function handler(req, res) {
  const url = new URL(req.url, 'http://x');
  try {
    if (url.pathname === '/api/models') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      return res.end(JSON.stringify({ models: availableModels(), prompt: DEFAULT_PROMPT }));
    }
    if (url.pathname === '/api/diagnostics' && req.method === 'POST') {
      let report;
      try { report = parseDiagnostics(JSON.parse(await readBody(req, 4096))); }
      catch {} // Do not pass a malformed diagnostic body to the error logger.
      if (report) console.log('[browser]', JSON.stringify(report));
      res.writeHead(report ? 204 : 400);
      return res.end();
    }
    // ?stages=1 (bench/stages.js): pictures of every stage, saved when somebody at the camera taps the button. Only this
    // development server has it; the Worker doesn't.
    if (url.pathname === '/api/stages' && req.method === 'POST') {
      const { info, images } = JSON.parse(await readBody(req, 60e6)), dir = path.join(process.env.STAGES_DIR || path.join(root, 'data', 'stages'), new Date().toISOString().replace(/[:.]/g, '-'));
      await fs.promises.mkdir(dir, { recursive: true });
      await fs.promises.writeFile(path.join(dir, 'info.json'), JSON.stringify(info));
      for (const [name, data] of Object.entries(images)) {
        if (/^\w+$/.test(name) && data.startsWith('data:image/png;base64,')) await fs.promises.writeFile(path.join(dir, `${name}.png`), Buffer.from(data.slice(22), 'base64'));
      }
      console.log('[stages]', dir);
      res.writeHead(204); return res.end();
    }
    if (url.pathname === '/api/edit' && req.method === 'POST') {
      const model = url.searchParams.get('model') || DEFAULT_MODEL;
      if (!availableModels().some((m) => m.id === model)) {
        res.writeHead(503, { 'Content-Type': 'application/json', 'Retry-After': '300' });
        return res.end(JSON.stringify({ error: `no API key for ${model}: add its key to .env (see .env.example) and restart` }));
      }
      const prompt = req.headers['x-prompt'] ? decodeURIComponent(req.headers['x-prompt']) : DEFAULT_PROMPT;
      const jpeg = await readBody(req);
      const t0 = Date.now();
      const pair = newPair(model, 'testing'); // development server
      Object.assign(pair.meta, captureTag(req.headers['x-mirror-trace']));
      res.setHeader('X-Edit-Id', pair.meta.id);
      let out, err, gone = false;
      res.on('close', () => { if (!res.writableEnded) gone = true; });
      try { out = await editWithFallback(model, jpeg, prompt, { onModel: (id) => { res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Cache-Control': 'no-store', 'X-Model': id }); res.flushHeaders(); } }); } catch (e) { err = e; }
      archive(pair.dir, jpeg, out?.data, { ...finishMeta(pair.meta, jpeg, out, err), source: 'local', promptId: await promptId(prompt), clientAborted: gone })
        .catch((e) => console.error('[archive]', e.message));
      if (err) { if (res.headersSent) res.destroy(); throw err; }
      console.log(`[edit] ${out.model} in=${(jpeg.length / 1024) | 0}KB api=${out.ms}ms total=${Date.now() - t0}ms`);
      if (!res.headersSent) res.writeHead(200, {
        'X-Model': out.model, 'Content-Type': out.mime, 'X-Api-Ms': String(out.ms), 'Access-Control-Expose-Headers': 'X-Api-Ms', 'Cache-Control': 'no-store',
      });
      return res.end(out.data);
    }
    const file = resolve(url.pathname);
    if (['/about', '/about.html', '/mirror', '/mirror.html'].includes(url.pathname)) { res.writeHead(301, { Location: '/' }); return res.end(); }
    if (!file || !fs.existsSync(file) || fs.statSync(file).isDirectory()) { res.writeHead(404); return res.end('not found'); }
    res.writeHead(200, { 'Content-Type': TYPES[path.extname(file).toLowerCase()] || 'application/octet-stream', 'Cache-Control': 'no-cache' });
    fs.createReadStream(file).pipe(res);
  } catch (e) {
    console.error('[error]', url.pathname, e.message);
    if (!res.headersSent) res.writeHead(502, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ error: e.message }));
  }
}

function selfSigned() {
  const dir = path.join(root, '.certs');
  const key = path.join(dir, 'key.pem'), cert = path.join(dir, 'cert.pem');
  if (!fs.existsSync(cert)) {
    fs.mkdirSync(dir, { recursive: true });
    execFileSync('openssl', ['req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '825', '-subj', '/CN=eyes-closed-mirror',
      '-keyout', key, '-out', cert], { stdio: 'ignore' });
  }
  return { key: fs.readFileSync(key), cert: fs.readFileSync(cert) };
}

const server = useHttps ? https.createServer(selfSigned(), handler) : http.createServer(handler);
server.listen(port, '0.0.0.0', () => {
  const s = useHttps ? 'https' : 'http';
  console.log(`Eyes Closed Mirror on ${s}://localhost:${port}/  (models: ${availableModels().map((m) => m.id).join(', ') || 'none - add keys to .env'})`);
});
