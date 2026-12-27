// Cloudflare Worker: serves the static site (dist/) and proxies /api/edit to the image model (OpenAI, or
// MAI-Image via OpenRouter while OpenAI rate limits us). The keys are Worker secrets (`wrangler secret put
// OPENAI_API_KEY`, `... OPENROUTER_API_KEY`); they never reach the browser.
// Because this endpoint spends money, it is deliberately narrow:
//   - fixed server-side prompt (clients can't use it as a general image editor)
//   - allowlisted models only
//   - JPEG bodies under 3 MB only
//   - per-IP rate limit (Workers rate limiting binding)
//   - global daily cap (Durable Object counter, DAILY_LIMIT)
// Every request is archived to R2 (binding PAIRS): the crop, the edit, and a meta.json (see lib/archive.js).
// The edit and the archive run under waitUntil, so a visitor who navigates away mid-edit still gets their
// paid-for edit archived (and a failure still refunds the daily counter).
import { editWithFallback, availableModels, DEFAULT_PROMPT, DEFAULT_MODEL, FALLBACK_MODEL } from '../lib/providers.js';
import { newPair, finishMeta, visitorTag, promptId } from '../lib/archive.js';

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

      // global daily budget
      const counter = env.USAGE.get(env.USAGE.idFromName('global'));
      const { allowed, count, limit } = await (await counter.fetch('https://usage/take', {
        method: 'POST', body: JSON.stringify({ limit: Number(env.DAILY_LIMIT || 300) }),
      })).json();
      if (!allowed) return json({ error: `daily limit reached (${limit}); back tomorrow` }, 429);

      const q = url.searchParams.get('model');
      const model = ALLOWED_MODELS.includes(q) ? q : ALLOWED_MODELS[0];
      const pair = newPair(model, url.searchParams.get('kind'));
      let onFallback; const fallback = new Promise((r) => { onFallback = r; });
      const edit = editWithFallback(model, body, DEFAULT_PROMPT, env, { timeoutMs: 60000, onModel: onFallback }).then((out) => ({ out }), (err) => ({ err }));
      ctx.waitUntil(edit.then(async ({ out, err }) => {
        // failed edits don't spend the daily budget
        if (err) await counter.fetch('https://usage/refund', { method: 'POST', body: '{}' }).catch(() => {});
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
        return new Response(readable, { headers: { 'Content-Type': 'application/octet-stream', 'Cache-Control': 'no-store', 'X-Model': first } });
      }
      const { out, err } = first;
      if (out) {
        return new Response(out.data, {
          headers: {
            'Content-Type': out.mime, 'Cache-Control': 'no-store',
            'X-Model': out.model, 'X-Api-Ms': String(out.ms), 'X-Usage-Today': String(count),
          },
        });
      }
      console.error('edit failed', model, err.message);
      // upstream key/billing problems: tell clients to back off for a while (no details leaked)
      if (/(openai|openrouter) (401|402|403|429)|api key|quota|billing/i.test(err.message)) {
        return json({ error: 'service temporarily unavailable' }, 503, { 'Retry-After': '300' });
      }
      return json({ error: 'image edit failed' }, 502);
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

// One instance (idFromName('global')) counts edits per UTC day.
export class UsageCounter {
  constructor(state) { this.state = state; }
  async fetch(req) {
    const { limit } = await req.json();
    const day = new Date().toISOString().slice(0, 10);
    const rec = (await this.state.storage.get('usage')) || { day, count: 0 };
    if (rec.day !== day) { rec.day = day; rec.count = 0; }
    if (new URL(req.url).pathname === '/refund') {
      rec.count = Math.max(0, rec.count - 1);
      await this.state.storage.put('usage', rec);
      return Response.json({ count: rec.count });
    }
    if (rec.count >= limit) return Response.json({ allowed: false, count: rec.count, limit });
    rec.count++;
    await this.state.storage.put('usage', rec);
    return Response.json({ allowed: true, count: rec.count, limit });
  }
}
