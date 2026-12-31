// What the page /measure may send: how long things take on one device. Everything is checked against this list, and whatever isn't on it
// is left out. So there is no way for a picture, a name or an address to get in.
const number = (v) => typeof v === 'number' && Number.isFinite(v) && Math.abs(v) < 1e7, num = (v) => Math.round(v * 100) / 100;
const pick = (o, names) => Object.fromEntries(names.filter((k) => number(o?.[k])).map((k) => [k, num(o[k])]));
const list = (v, most) => (Array.isArray(v) ? v.slice(0, most) : []);
const entries = (o, name, most) => (o && typeof o === 'object' && !Array.isArray(o) ? Object.entries(o).filter(([k]) => name.test(k)).slice(0, most) : []);

export const DEVICES = ['iPhone', 'iPad', 'Android', 'Chrome', 'Safari'];
export function parseMeasurement(r) {
  if (!r || !/^20\d\d-\d\d-\d\dT\d\d-\d\d-\d\d-\d{3}Z$/.test(r.id) || !DEVICES.includes(r.device)) return null;
  return {
    id: r.id, device: r.device, done: r.done === true, touch: r.touch === true, camera: r.camera === true, models: r.models === 'WebGPU' ? 'WebGPU' : 'MediaPipe',
    ...pick(r, ['width', 'height', 'timerUs', 'refresh', 'arrived']), os: list(r.os, 2).filter(number).map(num), screen: list(r.screen, 3).filter(number).map(num),
    company: { ...pick(r.company, ['one', 'both', 'look']), room: r.company?.room === true },
    closed: list(r.closed, 12).map((c) => ({ ...pick(c, ['at', 'ms', 'tries']), on: c?.on === 'webgpu' ? 'webgpu' : 'wasm' })),
    phases: Object.fromEntries(entries(r.phases, /^[a-z ,]{3,40}$/, 8).map(([k, p]) => [k, { ...pick(p, ['fps', 'camera', 'frames', 'detected', 'behind', 'waiting', 'looks', 'late', 'gap', 'both']),
      stages: Object.fromEntries(entries(p?.stages, /^[\w (),:>-]{2,120}$/, 40).map(([s, v]) => [s, pick(v, ['mean', 'median', 'p90'])])) }])),
  };
}
