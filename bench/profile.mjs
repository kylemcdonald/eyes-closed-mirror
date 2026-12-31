// Time every stage of the mirror on the device that runs it. See "Profile a phone" in the README.
//   node bench/profile.mjs                      serve it over https; open the address on the phone and tap BEGIN
//   node bench/profile.mjs --browser webkit     run the camera-free demo here instead (or chromium)
// ?people=2 on the address (or --query people=2): one person, then two, in a minute, with the real network closing the eyes.
// The page is the real app with bench/profile-browser.js appended to mirror.js. The "edit" is the visitor's own
// photo, unedited, so nothing is sent to an image model and no picture leaves the phone: only timings come back.
import http from 'node:http';
import https from 'node:https';
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { parseArgs } from 'node:util';
import { fileURLToPath } from 'node:url';

const { values: opt } = parseArgs({ options: {
  port: { type: 'string', default: '8443' }, browser: { type: 'string' }, query: { type: 'string', default: '' },
  http: { type: 'boolean' }, label: { type: 'string', default: '' }, touch: { type: 'boolean' }, isolate: { type: 'boolean' }, executable: { type: 'string' },
} });
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const out = path.join(root, 'data', 'profile');
fs.mkdirSync(out, { recursive: true });

// Stands in for the camera where there is none: a test face drifting at 30 fps.
const clip = path.join(out, 'face.mp4');
if (!fs.existsSync(clip)) {
  execFileSync('ffmpeg', ['-v', 'error', '-f', 'lavfi', '-i', 'color=0xdddddd:s=720x1280:r=30', '-loop', '1', '-i', path.join(root, 'bench/faces/synthetic-1.jpg'),
    '-filter_complex', "[1]scale=900:900[f];[0][f]overlay=x='-90+30*sin(t*1.57)':y='190+20*cos(t*1.57)'", '-t', '4', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-y', clip]);
}

const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript', '.jpg': 'image/jpeg', '.png': 'image/png', '.mp4': 'video/mp4', '.wasm': 'application/wasm' };
let finished, heard = Date.now(), lastWords = 'nothing';
const done = new Promise((resolve) => { finished = resolve; });

async function handler(req, res) {
  const url = new URL(req.url, 'http://x');
  // --isolate: cross-origin isolation sharpens Safari's timer from 1 ms to 20 us, but the live site isn't isolated
  const headers = { ...(opt.isolate ? { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' } : {}), 'Cache-Control': 'no-store' };
  if (req.method === 'POST') {
    const chunks = []; for await (const c of req) chunks.push(c);
    const body = Buffer.concat(chunks).toString();
    res.writeHead(204, headers).end();
    heard = Date.now(); if (url.pathname === '/profile/log') lastWords = body.slice(0, 200);
    if (url.pathname === '/profile/log') console.log('  [page]', body.slice(0, 2000));
    if (['/profile/result', '/profile/partial'].includes(url.pathname)) { // partial: in case a later part crashes the tab
      const report = JSON.parse(body), partial = url.pathname.endsWith('partial');
      report.label = opt.label;
      // one file per run, rewritten as results come in
      const file = path.join(out, `${[report.id, report.device, opt.label].filter(Boolean).map((v) => String(v).replace(/[^\w-]/g, '')).join('-')}.json`);
      fs.writeFileSync(file, JSON.stringify(report));
      if (partial) return console.log('so far:', Object.entries(report.phases).map(([name, p]) => `${name} ${p.fps.toFixed(1)} fps`).at(-1));
      print(report); console.log('saved', file); finished();
    }
    return;
  }
  if (url.pathname === '/api/models') return res.writeHead(200, { ...headers, 'Content-Type': 'application/json' }).end('{"models":[]}');
  // Anyone on the network can ask, so serve only the app and the pictures the demo uses
  const p = url.pathname === '/' ? '/index.html' : url.pathname;
  const file = p === '/profile/face.mp4' ? clip : p === '/bench/pair.js' ? path.join(root, p) : /^\/bench\/(faces|hands|out\/\w[\w.-]*)\/[\w-]+\.(jpg|png)$/.test(p) ? path.join(root, p) : /^(\/\w[\w.-]*)+$/.test(p) && !p.startsWith('/bench/') ? path.join(root, 'public', p) : null;
  if (!file || !fs.existsSync(file) || fs.statSync(file).isDirectory()) return res.writeHead(404, headers).end();
  let body = fs.readFileSync(file);
  if (url.pathname === '/mirror.js') body = Buffer.concat([body, Buffer.from('\n'), fs.readFileSync(path.join(root, 'bench/profile-browser.js'))]);
  headers['Content-Type'] = TYPES[path.extname(file)] || 'application/octet-stream';
  // Safari only plays video from servers that answer range requests
  const range = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || '');
  if (range) {
    const a = +range[1], b = range[2] ? Math.min(+range[2], body.length - 1) : body.length - 1;
    return res.writeHead(206, { ...headers, 'Accept-Ranges': 'bytes', 'Content-Range': `bytes ${a}-${b}/${body.length}`, 'Content-Length': b - a + 1 }).end(body.subarray(a, b + 1));
  }
  if (p === '/index.html') console.log(`opened by ${req.socket.remoteAddress.replace('::ffff:', '')}, ${/iPhone|iPad|Android|Macintosh/.exec(req.headers['user-agent'])?.[0] ?? 'something else'}`);
  res.writeHead(200, { ...headers, 'Accept-Ranges': 'bytes', 'Content-Length': body.length }).end(body);
}

function print(r) {
  const pad = (s, n) => String(s).padEnd(n), num = (v, n = 8) => (v == null ? '-' : v.toFixed(1)).padStart(n);
  console.log(`\n${r.device} · ${r.agent}\n${r.width}x${r.height} camera frames${r.camera ? '' : ' (synthetic)'} · screen ${r.refresh?.toFixed(0)} Hz · timer ${r.timerUs?.toFixed(0)} us · models on ${r.models}`);
  for (const [name, p] of Object.entries(r.phases)) {
    console.log(`\n${name}: ${p.fps.toFixed(1)} fps${p.camera ? ` of the camera's ${p.camera.toFixed(1)}` : ''} (${p.frames} frames, ${p.detected} with a face) · longest standstill ${p.gap?.toFixed(0) ?? '-'} ms${p.both == null ? '' : ` · both with closed eyes in ${Math.round(100 * p.both)}%`} · drawn ${p.behind.toFixed(1)} ms after it was copied, ${(p.waiting ?? 0).toFixed(1)} of that waiting for the GPU${p.looks ? ` · looked for the landmarks ${p.looks.toFixed(2)} times a frame` : ''} · ${p.late} frames drawn with results from another frame`);
    console.log(pad('  stage', 46) + '    mean  median     p90');
    for (const [k, s] of Object.entries(p.stages)) if (s.mean >= 0.05) console.log(pad('  ' + '  '.repeat(k.split('>').length - 1) + k.split('>').at(-1), 46) + num(s.mean) + num(s.median) + num(s.p90));
  }
  if (r.closed?.length) console.log(`\neyes closed (${r.where?.backend}${r.where?.beside ? ', in a worker' : ''}): ${r.closed.map((c) => `${c.ms} ms with ${c.tries} ${c.tries === 1 ? 'try' : 'tries'}`).join(', ')}${r.arrived ? ` · the second person had closed eyes ${(r.arrived / 1000).toFixed(1)} s after arriving` : ''}`);
  const c = r.compared;
  if (c) console.log('\nWebGPU against MediaPipe on this device:', c.error ?? `landmarks ${c.landmarks == null ? 'NOT FOUND' : `${(100 * c.landmarks).toFixed(2)}% of the eye distance apart`} · masks agree on ${c.masks.map((v) => (100 * v).toFixed(2) + '%').join(' and ')} of pixels`);
}

function selfSigned() { // the same throwaway certificate server.mjs makes
  const dir = path.join(root, '.certs'), key = path.join(dir, 'key.pem'), cert = path.join(dir, 'cert.pem');
  if (!fs.existsSync(cert)) {
    fs.mkdirSync(dir, { recursive: true });
    execFileSync('openssl', ['req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '825', '-subj', '/CN=eyes-closed-mirror', '-keyout', key, '-out', cert], { stdio: 'ignore' });
  }
  return { key: fs.readFileSync(key), cert: fs.readFileSync(cert) };
}

const guarded = (req, res) => handler(req, res).catch((e) => { console.error(e); if (!res.headersSent) res.writeHead(500); res.end(); });
const secure = !opt.browser && !opt.http;
const server = secure ? https.createServer(selfSigned(), guarded) : http.createServer(guarded);
server.on('tlsClientError', (e, s) => console.log(`${(s.remoteAddress ?? 'a device').replace('::ffff:', '')} connected but has not accepted the certificate yet (${e.code})`));
const port = opt.browser ? 0 : +opt.port;
await new Promise((resolve) => server.listen(port, opt.browser ? '127.0.0.1' : '0.0.0.0', resolve));
const base = `${secure ? 'https' : 'http'}://localhost:${server.address().port}/`;
if (!opt.browser) console.log(`Profiler on ${base}  (camera)   ${base}?demo=synthetic-1  (no camera)`);
else {
  const playwright = await import('playwright');
  // the real GPU: headless Chromium would otherwise fall back to software rendering
  const args = opt.browser === 'chromium' ? [...(process.platform === 'darwin' ? ['--use-angle=metal'] : ['--use-angle=vulkan', '--enable-features=Vulkan']), '--enable-gpu', '--ignore-gpu-blocklist', '--enable-unsafe-webgpu'] : [];
  const browser = await playwright[opt.browser].launch({ args, ...(opt.browser === 'chromium' ? { channel: 'chromium' } : {}), ...(opt.executable ? { executablePath: opt.executable } : {}) });
  try {
    const page = await browser.newPage({ viewport: { width: 393, height: 852 }, deviceScaleFactor: 3, hasTouch: !!opt.touch });
    page.on('pageerror', (e) => console.error('  [error]', e.message));
    page.on('console', (m) => { if (process.env.VERBOSE) console.log('  [console]', m.text()); });
    await page.goto(`${base}?demo=synthetic-1&${opt.query}`);
    const quiet = new Promise((_, no) => setInterval(() => { if (Date.now() - heard > 30000) no(new Error(`the page went quiet after: ${lastWords}`)); }, 1000).unref());
    await Promise.race([done, quiet]);
  } finally { await browser.close(); server.close(); server.closeAllConnections(); }
}
