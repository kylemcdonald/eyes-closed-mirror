// Frame-accurate local replay. No uploads unless --edit is supplied, and then
// only the reference crop goes to the configured mirror editor. See README.
import { chromium } from 'playwright';
import { execFileSync, spawn } from 'node:child_process';
import { once } from 'node:events';
import fs from 'node:fs';
import path from 'node:path';
import { parseArgs } from 'node:util';
import { DEFAULT_MODEL, editWithFallback } from '../providers.mjs';

const { values, positionals: [file] } = parseArgs({ allowPositionals: true, options: {
  phone: { type: 'boolean' }, edit: { type: 'boolean' }, local: { type: 'boolean' }, at: { type: 'string' }, run: { type: 'string', default: 'output' },
  throttle: { type: 'string' }, model: { type: 'string' }, geometry: { type: 'boolean' },
} });
if (!file || ['reference', 'video'].includes(values.run) || !/^[\w-]+$/.test(values.run)) throw new Error('node bench/replay.mjs VIDEO [--local | --edit] [--model ID] [--geometry] [--phone] [--at SECONDS] [--run NAME] [--throttle RATE]');
if (values.at != null && !(Number(values.at) >= 0 && Number.isFinite(+values.at))) throw new Error('Invalid --at time');
const profile = values.throttle != null;
if (profile && !(+values.throttle >= 1 && Number.isFinite(+values.throttle))) throw new Error('Expected --throttle >= 1');
const root = path.join('data/replay', path.basename(file)), out = path.join(root, values.run);
fs.mkdirSync(root, { recursive: true });
const photo = path.join(root, 'frame.png'), crop = path.join(root, 'in.jpg'), edit = path.join(root, 'out.jpg');
const transfer = execFileSync('ffprobe', ['-v', 'error', '-select_streams', 'v:0', '-show_entries',
  'stream=color_transfer', '-of', 'csv=p=0', file], { encoding: 'utf8' }).trim();
const scale = "scale=w='min(iw,1280)':h='min(ih,1280)':force_original_aspect_ratio=decrease:force_divisible_by=2";
const hlg = ',zscale=t=linear:npl=700,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=hable:desat=0.5:peak=1.5,zscale=t=bt709:m=bt709:r=tv,format=yuv420p';
if (!values.edit && !values.local && !fs.existsSync(edit)) throw new Error('No cached edit. Use --local once to close the eyes with the page\'s own network, or --edit to send the reference crop.');
const ff = ['-v', 'error', '-i', file, '-map', '0:v:0', '-vf', scale + (transfer.startsWith('arib-std-b67') ? hlg : ''), '-fps_mode', 'passthrough'];
// A second run reuses the same photo, edit and timestamps. Fail if a
// different video has since been dropped under this name.
const stamp = path.join(root, 'video.json');
const stat = fs.statSync(file);
const cached = fs.existsSync(stamp) && JSON.parse(fs.readFileSync(stamp));
if (cached && (stat.size !== cached.size || stat.mtimeMs !== cached.mtimeMs)) {
  throw new Error('Different clip with this name. Give the new recording a distinct filename.');
}
const pts = cached ? cached.pts : execFileSync('ffprobe', ['-v', 'error', '-select_streams', 'v:0', '-show_entries',
  'frame=best_effort_timestamp_time', '-threads', '12', '-of', 'csv=p=0', file], { encoding: 'utf8', maxBuffer: 1e8 })
  .trim().split('\n').map(s => parseFloat(s)).filter(Number.isFinite);
if (pts.length < 2) throw new Error('Expected at least two video frames');
if (!cached) fs.writeFileSync(stamp, JSON.stringify({ size: stat.size, mtimeMs: stat.mtimeMs, pts }));
const time = pts.map(t => 1000 * (t - pts[0]));
const fps = 1000 * (time.length - 1) / time.at(-1);
const metaPath = path.join(root, 'reference.json');
if (fs.existsSync(edit) && values.at != null && +values.at !== JSON.parse(fs.readFileSync(metaPath)).at) {
  throw new Error('A different frame is already cached. Omit --at to reuse it or give the clip a distinct filename.');
}
const args = process.env.REPLAY_VULKAN ? ['--use-gl=angle', '--use-angle=vulkan',
  '--ignore-gpu-blocklist', '--enable-gpu'] : ['--enable-unsafe-swiftshader'];
const browser = await chromium.launch({ channel: 'chromium', args });
try {
  if (!fs.existsSync(edit)) {
    execFileSync('ffmpeg', ['-ss', values.at ?? '0.5', ...ff, '-frames:v', '1', '-y', photo]);
  }
  const page = await browser.newPage({ hasTouch: !!values.phone });
  page.on('pageerror', e => console.error(e.message));

  // No web server or camera required. Only expose the app modules in this browser.
  const src = process.env.REPLAY_PUBLIC || 'public';
  await page.route('https://replay.invalid/**', route => {
    const file = new URL(route.request().url()).pathname.slice(1);
    if (!file) {
      const html = fs.readFileSync(path.join(src, 'index.html'), 'utf8');
      return route.fulfill({ contentType: 'text/html', body: html.replace('<script type="module"',
        '<script>window.asked = new Promise(() => {}); window.requestAnimationFrame = () => 0;</script><script type="module"') });
    }
    if (!/^(models\/)?[\w-]+\.(js|json|onnx)$/.test(file) || !fs.existsSync(path.join(src, file))) return route.abort();
    if (!file.endsWith('.js')) return route.fulfill({ contentType: 'application/octet-stream', body: fs.readFileSync(path.join(src, file)) });
    const body = fs.readFileSync(path.join(src, file), 'utf8') +
      (file === 'mirror.js' ? '\n' + fs.readFileSync('bench/replay-browser.js', 'utf8') : '');
    return route.fulfill({ contentType: 'text/javascript', body });
  });
  await page.goto('https://replay.invalid/?api=true'); // the edit is supplied, so the page needn't load its own network
  const dataUrl = (type, bytes) => 'data:image/' + type + ';base64,' + bytes.toString('base64');
  if (await page.evaluate(() => matchMedia('(pointer: coarse)').matches) !== !!values.phone) {
    throw new Error('Browser did not apply the requested pointer profile');
  }
  const jpeg = await page.evaluate(url => window.replay.start(url), dataUrl('png', fs.readFileSync(photo)));
  if (!fs.existsSync(edit)) {
    fs.writeFileSync(crop, Buffer.from(jpeg, 'base64'));
    const { data, model, ms, mime } = values.local
      ? await page.evaluate(() => window.replay.close()).then((r) => ({ ...r, data: Buffer.from(r.data, 'base64') }))
      : await editWithFallback(values.model ?? DEFAULT_MODEL, fs.readFileSync(crop));
    fs.writeFileSync(metaPath, JSON.stringify({ at: Number(values.at ?? 0.5), model, ms, mime }));
    fs.writeFileSync(edit, data);
  }
  const meta = JSON.parse(fs.readFileSync(metaPath));
  if (values.model && meta.model !== values.model) throw new Error('Cached edit uses a different model');
  const info = await page.evaluate(([url, model]) => window.replay.install(url, model),
    [dataUrl(meta.mime?.split('/')[1] || 'jpeg', fs.readFileSync(edit)), meta.model]);
  if (values.geometry) {
    const mapping = await page.evaluate(() => window.replay.mapping());
    fs.writeFileSync(out + '.mapping.json', JSON.stringify(mapping));
    fs.mkdirSync(out + '-alpha', { recursive: true });
  }
  console.log(file, meta, info, pts.length, 'frames');
  // Stage decoded pixels locally. File slices avoid a round trip through
  // Playwright for every full-resolution input and keep browser RAM bounded.
  const raw = path.join(root, 'frames.rgba');
  const [w, h] = await page.evaluate(() => [replay.width, replay.height]);
  if (!fs.existsSync(raw) || fs.statSync(raw).size !== w * h * 4 * time.length) {
    execFileSync('ffmpeg', [...ff, '-pix_fmt', 'rgba', '-f', 'rawvideo', '-y', raw]);
  }
  if (fs.statSync(raw).size !== w * h * 4 * time.length) throw new Error('Frame count mismatch');
  await page.evaluate(() => {
    const input = document.createElement('input');
    input.type = 'file'; input.id = 'decoded'; document.body.append(input);
  });
  await page.locator('#decoded').setInputFiles(raw);
  if (profile) {
    const cdp = await page.context().newCDPSession(page);
    await cdp.send('Emulation.setCPUThrottlingRate', { rate: +values.throttle });
  }
  const encoder = spawn('ffmpeg', ['-v', 'error', '-r', String(fps), '-f', 'image2pipe', '-c:v', 'mjpeg', '-i', '-',
    '-pix_fmt', 'yuv420p', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '15', '-movflags', '+faststart', '-y', out + '.mp4'], { stdio: ['pipe', 'ignore', 'inherit'] });
  const exit = once(encoder, 'close');
  const rows = [];
  try {
    for (let n = 0; n < time.length; n++) {
      const { row, jpeg, alpha } = await page.evaluate(args => replay.frame(args),
        { n, t: time[n], profile, geometry: values.geometry, dt: (time[n + 1] ?? time[n] + 1000 / fps) - time[n] });
      rows.push(row);
      if (alpha) fs.writeFileSync(path.join(out + '-alpha', n + '.png'), Buffer.from(alpha, 'base64'));
      if (!encoder.stdin.write(Buffer.from(jpeg, 'base64'))) await once(encoder.stdin, 'drain');
      if ((n + 1) % 100 === 0) console.log(n + 1, '/', time.length);
    }
    encoder.stdin.end();
    if ((await exit)[0] !== 0) throw new Error('Video encoding failed');
    fs.writeFileSync(out + '.json', JSON.stringify(rows));
    console.log(out, rows.length, 'frames,', rows.filter(r => !r.detected).length, 'detector misses,',
      rows.filter(r => !r.active).length, 'inactive,', rows.filter(r => r.refreshDrop).length, 'refresh drops');
    if (profile) {
      const times = rows.slice(rows.length > 20 ? 20 : 0).map(r => r.frameMs).sort((a, b) => a - b);
      const mean = times.reduce((a, b) => a + b, 0) / times.length;
      console.log(times.length, 'timed frames, mean', mean.toFixed(1), 'ms, p95',
        times[Math.floor(0.95 * times.length)].toFixed(1), 'ms,', rows.filter(r => r.refreshRedraw).length, 'extra redraws');
    }
  } finally { encoder.kill(); }
} finally { await browser.close(); }
