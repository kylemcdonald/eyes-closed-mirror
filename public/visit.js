// How did the visit before this one end? Safari ends a page that takes too much memory without a word, and loads it again. The page can't notice that
// itself, only the next one can: as long as it is on the screen it leaves a note in this tab (sessionStorage) every two seconds, and takes it back when it is
// closed, reloaded or put in the background. If there is one, the last visit was ended. Or the page had to load itself again (again(), below): that is no end either. Numbers only: when, how long, how many people and photos.
const KEY = 'ecm.visit', BEAT = 2000;
export const SOON = 30000; // ms. Later than that nobody is waiting for the mirror any more

// { ago, seconds, people, photos, mb, times, self } or null. `times`: how often in a row. `self`: the page did it
export function read(store, now = Date.now()) {
  try {
    const v = JSON.parse(store.getItem(KEY)); store.removeItem(KEY); const n = (x) => (Number.isFinite(x) && x >= 0 ? Math.round(x) : 0);
    return v && { ago: n(now - v.at), seconds: n(v.seconds), people: n(v.people), photos: n(v.photos), mb: n(v.mb), times: n(v.times) + 1, self: v.self === true };
  } catch { return null; }
}
let store = null; try { store = globalThis.sessionStorage; } catch {}
export const last = store && read(store);

let leave = null;
// Load the page again, and go on there without the card
export function again() { leave?.(); location.reload(); }

// `now()`: { seconds, people, photos, mb } of this visit
export function keepNote(now, { to = store, page = document, win = window, before = last } = {}) {
  if (!to) return () => {};
  let self = false;
  const write = () => { if (page.hidden) return; try { const v = now(); to.setItem(KEY, JSON.stringify({ at: Date.now(), ...v, times: v.seconds < 120 ? before?.times ?? 0 : 0, self })); } catch {} };
  const erase = () => { if (!self) try { to.removeItem(KEY); } catch {} };
  page.addEventListener('visibilitychange', () => (page.hidden ? erase() : write())); win.addEventListener('pagehide', erase); win.addEventListener('pageshow', (e) => { if (e.persisted) write(); });
  leave = () => { self = true; write(); };
  write(); const timer = setInterval(write, BEAT); return () => { clearInterval(timer); erase(); };
}
