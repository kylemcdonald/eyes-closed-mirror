// Read-only lookup in Workers Logs. Works before the private archive has synced.
import { parseDiagnostics } from '../lib/diagnostics.js';

const [id, day] = process.argv.slice(2);
const edit = /^\d{9}-[a-f0-9]{6}$/.test(id);
const start = day ? Date.parse(day + 'T00:00:00Z') : Date.now() - 86400000;
if ((!edit && !/^[a-f0-9]{24}$/.test(id)) || !Number.isFinite(start)) {
  console.error('Usage: node scripts/trace.mjs <edit-id-or-page-id> [YYYY-MM-DD in UTC]');
  process.exit(1);
}
const { CLOUDFLARE_ACCOUNT_ID: account, CLOUDFLARE_API_TOKEN: token } = process.env;
if (!account || !token) throw new Error('Load the Cloudflare account ID and API token in the environment first.');

async function find(key, value) {
  const filters = [['$metadata.service', 'eyes-closed-mirror'], [key, value]]
    .map(([key, value]) => ({ key, value, operation: 'eq', type: 'string' }));
  const res = await fetch(`https://api.cloudflare.com/client/v4/accounts/${account}/workers/observability/telemetry/query`, {
    method: 'POST', headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({
      queryId: 'eyes-closed-mirror-diagnostics', view: 'events', parameters: { filters }, limit: 100,
      timeframe: { from: start - 600000, to: Math.min(Date.now(), start + 86400000 + 600000) },
    }),
  });
  if (!res.ok) throw new Error(`Workers Logs query failed (HTTP ${res.status})`);
  const data = await res.json();
  if (!data.success) throw new Error('Workers Logs query failed');
  const rows = data.result.events?.events ?? [];
  if (rows.length === 100) console.warn('The log query reached its limit. Earlier events may be missing.');
  return rows.map(row => row.source).filter(row => row?.[key] === value);
}

const page = edit ? (await find('edit', id)).find(row => /^[a-f0-9]{24}$/.test(row.page))?.page : id;
const rows = page ? await find('page', page) : [];
if (!rows.length) {
  console.error('No trace found. Check the UTC date, log retention and whether the client sent diagnostics.');
  process.exitCode = 1;
} else {
  console.log('Page', page);
  const requests = rows.filter(r => r.message === 'mirror.edit').sort((a, b) => a.attempt - b.attempt);
  for (const r of requests) console.log('Edit', r.attempt, r.edit, r.cause);
  const events = rows.filter(r => r.message === 'mirror.browser').reverse()
    .flatMap(r => parseDiagnostics({ page, events: [r] })?.events || []).sort((a, b) => a.ms - b.ms);
  if (!events.length) console.warn('The server saw the edit but no browser reports are available.');
  for (const { ms, attempt, event, ...fields } of events) {
    console.log(String(ms).padStart(7) + ' ms', '#' + attempt, event, JSON.stringify(fields));
  }
}
