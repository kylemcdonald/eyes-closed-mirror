// Cloudflare Worker: serves the static site (dist/) and proxies /api/edit to the image model (OpenAI, or
// MAI-Image via OpenRouter while OpenAI rate limits us). The keys are Worker secrets (`wrangler secret put
// OPENAI_API_KEY`, `... OPENROUTER_API_KEY`); they never reach the browser.
// Because this endpoint spends money, it is deliberately narrow:
//   - fixed server-side prompt (clients can't use it as a general image editor)
//   - allowlisted models only
//   - JPEG bodies under 3 MB only
//   - per-IP rate limit (Workers rate limiting binding)
// There is no cap on the total: spending is bounded only by the accounts' own limits at OpenAI and OpenRouter.
// Edits are counted per day (Durable Object), for the archive's records.
// Every request is archived to R2 (binding PAIRS): the crop, the edit, and a meta.json (see lib/archive.js).
// The edit and the archive run under waitUntil, so a visitor who navigates away mid-edit still gets their
// paid-for edit archived.
import { editWithFallback, availableModels, DEFAULT_PROMPT, DEFAULT_MODEL, FALLBACK_MODEL } from '../lib/providers.js';
import { newPair, finishMeta, visitorTag, promptId, requestKind } from '../lib/archive.js';
import { captureTag, parseDiagnostics } from '../lib/diagnostics.js';
import { parseMeasurement } from '../lib/measure.js';

const ALLOWED_MODELS = [DEFAULT_MODEL, FALLBACK_MODEL];
const MAX_BYTES = 3 * 1024 * 1024;

const json = (body, status = 200, headers = {}) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json', 'Cache-Control': 'no-store', ...headers } });

export default {
  async fetch(req, env, ctx) {
    const url = new URL(req.url);

    // Browsers only allow the camera on https. (cf-visitor is set by Cloudflare's edge, so `wrangler dev` is unaffected.)
    if (req.headers.get('cf-visitor')?.includes('"scheme":"http"')) {
      url.protocol = 'https:';
      return Response.redirect(url.href, 301);
    }

    if (url.pathname === '/api/models') {
      return json({ models: availableModels(env, ALLOWED_MODELS), prompt: DEFAULT_PROMPT });
    }

    if (url.pathname === '/api/diagnostics') {
      if (req.method !== 'POST') return new Response(null, { status: 405 });
      if (req.headers.get('origin') !== url.origin ||
          req.headers.get('content-type')?.split(';')[0] !== 'application/json') {
        return new Response(null, { status: 403 });
      }
      const size = Number(req.headers.get('content-length'));
      if (!(size > 0 && size <= 4096)) return new Response(null, { status: 413 });
      const key = req.headers.get('cf-connecting-ip') || 'unknown';
      if (env.DIAGNOSTIC_LIMITER && !(await env.DIAGNOSTIC_LIMITER.limit({ key })).success) {
        return new Response(null, { status: 429 });
      }
      const report = parseDiagnostics(await req.json().catch(() => null));
      if (!report) return new Response(null, { status: 400 });
      for (const event of report.events) console.log({ message: 'mirror.browser', page: report.page, ...event });
      return new Response(null, { status: 204 });
    }

    // How fast the mirror is on a device whose owner has opened /measure. Only timings (lib/measure.js), and not in the visitors' log.
    if (url.pathname === '/api/measure') {
      if (req.method !== 'POST') return new Response(null, { status: 405 });
      if (req.headers.get('origin') !== url.origin || req.headers.get('content-type')?.split(';')[0] !== 'application/json') return new Response(null, { status: 403 });
      const size = Number(req.headers.get('content-length'));
      if (!(size > 0 && size <= 65536)) return new Response(null, { status: 413 });
      if (env.DIAGNOSTIC_LIMITER && !(await env.DIAGNOSTIC_LIMITER.limit({ key: `measure ${req.headers.get('cf-connecting-ip') || 'unknown'}` })).success) return new Response(null, { status: 429 });
      const report = parseMeasurement(await req.json().catch(() => null));
      if (!report) return new Response(null, { status: 400 });
      await env.PAIRS?.put(`measure/${report.id}-${report.device}.json`, JSON.stringify(report), { httpMetadata: { contentType: 'application/json' } });
      return new Response(null, { status: 204 });
    }

    if (url.pathname === '/api/edit') {
      if (req.method !== 'POST') return json({ error: 'POST only' }, 405);
      if (!env.OPENAI_API_KEY) return json({ error: 'server not configured' }, 503);

      const ip = req.headers.get('cf-connecting-ip') || 'unknown';
      if (env.EDIT_LIMITER) {
        const { success } = await env.EDIT_LIMITER.limit({ key: ip });
        if (!success) return json({ error: 'too many requests, try again in a minute' }, 429, { 'Retry-After': '60' });
      }

      const len = Number(req.headers.get('content-length') || 0);
      if (len > MAX_BYTES) return json({ error: 'image too large' }, 413);
      const body = new Uint8Array(await req.arrayBuffer());
      if (body.length > MAX_BYTES) return json({ error: 'image too large' }, 413);
      if (body.length < 1000 || body[0] !== 0xff || body[1] !== 0xd8) return json({ error: 'expected a JPEG' }, 415);

      const q = url.searchParams.get('model');
      const model = ALLOWED_MODELS.includes(q) ? q : ALLOWED_MODELS[0];
      const pair = newPair(model, requestKind(url, req.headers));
      const tag = captureTag(req.headers.get('x-mirror-trace'));
      Object.assign(pair.meta, tag);
      if (tag.page) console.log({ message: 'mirror.edit', edit: pair.meta.id, ...tag });
      const editHeaders = { 'Cache-Control': 'no-store', 'X-Edit-Id': pair.meta.id };
      let onFallback; const fallback = new Promise((r) => { onFallback = r; });
      const edit = editWithFallback(model, body, DEFAULT_PROMPT, env, { timeoutMs: 60000, onModel: onFallback }).then((out) => ({ out }), (err) => ({ err }));
      ctx.waitUntil(edit.then(async ({ out, err }) => {
        // only for the record, so it neither delays an edit nor stops one if it fails
        const count = err ? null : await countEdit(env).catch(() => null);
        const meta = finishMeta(pair.meta, body, out, err);
        Object.assign(meta, {
          visitor: await visitorTag(ip, meta.time.slice(0, 10), env.VISITOR_SALT || env.OPENAI_API_KEY),
          promptId: await promptId(DEFAULT_PROMPT), country: req.cf?.country ?? null, colo: req.cf?.colo ?? null, usageToday: count,
          clientAborted: req.signal?.aborted ?? null,
        });
        await archive(env, pair.dir, body, out?.data, meta);
      }).catch((e) => console.error('archive failed', pair.dir, e.message)));

      // Once the slower fallback has taken over, answer at once with its name in the headers and let the picture follow
      // as the body, so the page can pace its loading bar. (If it then fails, the body breaks off.)
      const first = await Promise.race([edit, fallback]);
      if (typeof first === 'string') {
        const { readable, writable } = new TransformStream();
        ctx.waitUntil(edit.then(async ({ out, err }) => {
          if (err) { console.error('fallback edit failed', first, err.message); await writable.abort(err); return; }
          const w = writable.getWriter(); await w.write(out.data); await w.close();
        }).catch(() => {}));
        return new Response(readable, { headers: { ...editHeaders, 'Content-Type': 'application/octet-stream', 'X-Model': first } });
      }
      const { out, err } = first;
      if (out) {
        return new Response(out.data, {
          headers: {
            ...editHeaders, 'Content-Type': out.mime,
            'X-Model': out.model, 'X-Api-Ms': String(out.ms),
          },
        });
      }
      console.error('edit failed', model, err.message);
      // upstream key/billing problems: tell clients to back off for a while (no details leaked)
      if (/(openai|openrouter) (401|402|403|429)|api key|quota|billing/i.test(err.message)) {
        return json({ error: 'service temporarily unavailable' }, 503, { ...editHeaders, 'Retry-After': '300' });
      }
      return json({ error: 'image edit failed' }, 502, editHeaders);
    }

    return env.ASSETS.fetch(req);
  },
};

async function archive(env, dir, input, output, meta) {
  if (!env.PAIRS) return;
  const type = (t) => ({ httpMetadata: { contentType: t } });
  await Promise.all([
    env.PAIRS.put(`pairs/${dir}/in.jpg`, input, type('image/jpeg')),
    output && env.PAIRS.put(`pairs/${dir}/out.jpg`, output, type(meta.outType || 'image/jpeg')),
  ]);
  await env.PAIRS.put(`pairs/${dir}/meta.json`, JSON.stringify(meta), { httpMetadata: { contentType: 'application/json' } });
}

const countEdit = async (env) =>
  (await (await env.USAGE.get(env.USAGE.idFromName('global')).fetch('https://usage/count', { method: 'POST' })).json()).count;

// One instance (idFromName('global')) counts successful edits per UTC day.
export class UsageCounter {
  constructor(state) { this.state = state; }
  async fetch() {
    const day = new Date().toISOString().slice(0, 10);
    const rec = (await this.state.storage.get('usage')) || { day, count: 0 };
    if (rec.day !== day) { rec.day = day; rec.count = 0; }
    rec.count++;
    await this.state.storage.put('usage', rec);
    return Response.json({ count: rec.count });
  }
}
