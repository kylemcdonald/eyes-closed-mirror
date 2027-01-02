// Per-document correlation, shared by the local server and the Worker.
// Only the capture tag is archived. Short-lived render events go to logs.
const page = /^[a-f0-9]{24}$/;
const id = /^\d{9}-[a-f0-9]{6}$/;
const causes = ['initial', 'manual', 'retry', 'reset', 'face-return', 'better', 'light'];
export function captureTag(header) {
  const parts = header?.split('.');
  if (parts?.length !== 3) return {};
  const [load, number, cause] = parts;
  if (!page.test(load) || !/^[1-9]\d{0,5}$/.test(number) || !causes.includes(cause)) return {};
  return { page: load, attempt: Number(number), cause };
}

// Browser input is untrusted. Never log the original payload, exception
// text, URLs, image data, device labels or landmark coordinates.
const events = new Set([
  'start', 'camera', 'tracker', 'capture', 'response', 'body', 'installed', 'discarded', 'error', 'reveal',
  'render', 'tracking-lost', 'tracking-back', 'reset', 'resize', 'hidden', 'visible',
  'pagehide', 'pageshow', 'context-lost', 'context-restored', 'stalled', 'segmenter-error', 'webgpu', 'webgpu-error', 'eyelids', 'eyelids-failed', 'look', 'running',
]);
const enums = {
  phase: ['loading', 'idle', 'watching', 'generating', 'ready', 'error'],
  stage: ['startup', 'encode', 'request', 'body', 'decode', 'landmarks', 'texture', 'render'],
  error: ['AbortError', 'NotAllowedError', 'InvalidStateError', 'EncodingError', 'NetworkError',
    'NotReadableError', 'TypeError', 'RangeError', 'SecurityError', 'RuntimeError', 'other'],
  navigation: ['navigate', 'reload', 'back_forward', 'prerender'],
  cause: causes,
  why: ['memory', 'download', 'wrong', 'runtime', 'run'], // eyelids-failed: what kept the network from starting, or 'run' if it stopped at a photo
  part: ['used', 'mesh', 'mask', 'mediapipe', 'cut'], // look.js: percent of each half of each eye. cut: see cutFault() in face.js
};
const flags = new Set(['active', 'detected', 'masked', 'coarse', 'persisted', 'hidden', 'lost', 'final', 'gpu', 'wrong', 'stopped', 'spare', 'self']);
const numbers = new Set(['width', 'height', 'status', 'bytes', 'gl', 'closed', 'drift', 'amount',
  'hand', 'leftDelta', 'rightDelta', 'leftMask', 'rightMask', 'frames', 'misses', 'inactive', 'tries', 'took', 'off', 'right', 'left', 'leftOuter', 'leftInner', 'rightOuter', 'rightInner',
  'seconds', 'people', 'photos', 'mb', 'heap', 'ago', 'times', 'lastSeconds', 'lastPeople', 'lastPhotos', 'lastMb']); // running, and about the visit before in start
const integer = n => Number.isSafeInteger(n) && n >= 0 && n <= 2147483647;

export function parseDiagnostics(data) {
  if (typeof data?.page !== 'string' || !page.test(data.page) || !Array.isArray(data.events) ||
      !data.events.length || data.events.length > 6) return null;
  const records = [];
  for (const e of data.events) {
    if (!events.has(e?.event) || !integer(e.ms) || !integer(e.attempt)) return null;
    const record = { event: e.event, ms: e.ms, attempt: e.attempt };
    for (const [key, value] of Object.entries(e)) {
      if ((flags.has(key) && typeof value === 'boolean') || (numbers.has(key) && integer(value)) ||
          (Object.hasOwn(enums, key) && enums[key].includes(value)) ||
          (key === 'edit' && typeof value === 'string' && id.test(value))) record[key] = value;
    }
    records.push(record);
  }
  return { page: data.page, events: records };
}
