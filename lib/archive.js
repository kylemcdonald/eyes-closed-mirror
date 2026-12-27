// Every image sent to the edit API is archived with the edit that came back (or the error).
// Same layout everywhere, so the console reads cloud (R2) and local-server pairs alike:
//   <day>/<id>/in.jpg     the crop we sent
//   <day>/<id>/out.jpg    what the model returned, bytes as received: may be a PNG despite the name, see
//                         meta.outType (missing when the edit failed)
//   <day>/<id>/meta.json  written last: a pair with meta.json is complete
// <day> is the UTC date and <id> starts with the UTC time, so keys sort chronologically.

// Only an interactive camera request belongs in the user sample. In particular,
// bare API calls (including smoke tests) must never default to a submission.
export const KINDS = ['user-submitted', 'testing'];

function testPage(params) {
  const enabled = key => params.has(key) && !['false', '0'].includes(params.get(key));
  return params.has('demo') || params.has('bench') || enabled('debug') || enabled('test');
}

export function requestKind(url, headers) {
  const kind = url.searchParams.get('kind');
  if (kind !== 'user-submitted' && kind !== 'capture' && kind !== 'early') return 'testing';
  if (testPage(url.searchParams) || /HeadlessChrome|PhantomJS|Playwright/i.test(headers.get('user-agent'))) return 'testing';
  // Older tabs can still send capture/early for both real photos and demos.
  // Use the referring page when available, but never store its URL.
  const ref = headers.get('referer');
  if (ref) {
    let page;
    try { page = new URL(ref); } catch { return 'testing'; }
    if (page.origin !== url.origin || testPage(page.searchParams)) return 'testing';
  }
  const browser = headers.get('sec-fetch-site') === 'same-origin' || headers.get('origin') === url.origin;
  return browser && (kind === 'user-submitted' || ref) ? 'user-submitted' : 'testing';
}

export function newPair(model, kind) {
  const now = new Date();
  const iso = now.toISOString(); // 2026-11-15T16:56:01.234Z
  const rand = [...crypto.getRandomValues(new Uint8Array(3))].map((b) => b.toString(16).padStart(2, '0')).join('');
  const id = iso.slice(11, 23).replace(/[:.]/g, '') + '-' + rand; // 165601234-a1b2c3
  return {
    dir: `${iso.slice(0, 10)}/${id}`,
    meta: { id, time: iso, model, kind: KINDS.includes(kind) ? kind : 'testing' },
  };
}

// Fill in the result of the edit. `out` is editImage()'s return value, `err` the thrown error.
export function finishMeta(meta, input, out, err) {
  meta.inBytes = input.length;
  const by = out || err; // who actually made the edit, or failed to
  if (by?.fallbackFrom) Object.assign(meta, { model: by.model, fallbackFrom: by.fallbackFrom });
  if (out) Object.assign(meta, { status: 'ok', apiMs: out.ms, outBytes: out.data.length, outType: out.mime, usage: out.usage ?? null });
  else Object.assign(meta, { status: 'error', error: String(err?.message || err).slice(0, 500) });
  meta.totalMs = Date.now() - Date.parse(meta.time);
  return meta;
}

// A short id for the prompt text, so results from different prompt versions can be told apart.
export async function promptId(prompt) {
  const h = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(prompt));
  return [...new Uint8Array(h).slice(0, 4)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

// A short tag that groups requests from the same IP within one UTC day, without storing the IP.
export async function visitorTag(ip, day, salt = '') {
  const h = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(`${salt}|${day}|${ip}`));
  return [...new Uint8Array(h).slice(0, 4)].map((b) => b.toString(16).padStart(2, '0')).join('');
}
