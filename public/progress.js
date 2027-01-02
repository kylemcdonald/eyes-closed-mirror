// How long until the mirror opens. The loading bar in mirror.js follows this.
//
// A first visit is mostly downloading, so the bytes of the four big files are counted while they arrive, and the time
// left follows from their speed. The other steps can't be counted. Their times were measured on one iPhone, and every
// device is taken to be about as fast, until it turns out to be slower.

// Everything big that the first picture needs: bytes on the wire, and after unpacking if the server compresses it (a page
// only sees the unpacked bytes). The versions are fixed in face.js and eyelids.js; test/progress.test.mjs checks the sizes.
export const FILES = {
  tracker: { 'vision_wasm_internal.wasm': [2005451, 9423986], 'face_landmarker.task': [3758596] },
  network: { 'eyelids.onnx': [13745835], 'ort-wasm-simd-threaded.asyncify.wasm': [5983404, 28747738] },
  cpu: { 'eyelids.onnx': [13745835], 'ort-wasm-simd-threaded.wasm': [2798035, 14848852] }, // instead of `network` in Safari
};
// Milliseconds on an iPhone, from the page's own log: start the face tracker, start the eyelid network, find the face and
// wait until it holds still, close the eyes in the photo and put it on the face. `again`: what is left of that when the first
// try left an eye open.
export const TIMES = { tracker: 700, network: 700, face: 750, photo: 550, again: 1200 };

const GUESS = 5000, WINDOW = 3000; // bytes per ms before anything has arrived; ms over which the speed is measured
const left = (ms, since, now) => since == null ? ms : Math.max(0, ms - (now - since));

export class Progress {
  // `network`: whether the eyes are closed on this device, 'cpu' if without its GPU. `photo`: ms to close them, if an API does it.
  constructor({ network = true, photo = TIMES.photo } = {}) {
    this.groups = { tracker: this.group('tracker') };
    if (network) this.groups.network = this.group(network === 'cpu' ? 'cpu' : 'network');
    this.photo = photo;
    this.since = {}; // when each step began
    this.speeds = []; // [time, bytes so far]
    this.cached = false;
    this.here = network ? new Promise((resolve) => { this.networkHere = resolve; }) : Promise.resolve(); // the network's files
  }
  group(name) {
    return { ready: false, at: null, files: Object.fromEntries(Object.entries(FILES[name]).map(([file, [wire, size = wire]]) => [file, { wire, size, got: 0, from: null, done: false }])) };
  }
  get all() { return Object.values(this.groups).flatMap((g) => Object.values(g.files)); }
  file(name) { return Object.values(this.groups).map((g) => g.files[name]).find(Boolean); }
  get bytes() { return this.all.reduce((sum, f) => sum + f.wire * (f.done ? 1 : Math.min(1, f.got / f.size)), 0); }
  get downloading() { return this.all.some((f) => !f.done); }

  // ---- what happens
  begin(name, now) {
    const f = this.file(name); f.from = now; f.got = 0;
    if (!this.speeds.length) this.speeds.push([now, this.bytes]);
  }
  got(name, bytes, now) {
    this.file(name).got += bytes;
    if (now - this.speeds.at(-1)[0] > 100) this.speeds.push([now, this.bytes]);
  }
  end(name, now) {
    const f = this.file(name); f.done = true;
    if (now - f.from < 300) { // From the cache. That says nothing about the connection, but the other files should be there too.
      this.cached = true; this.speeds = [[now, this.bytes]];
    }
    this.settle(now);
  }
  // The tracker or the network works, so all of its files are here, even those that weren't seen coming (an older browser
  // gets other files), or it won't be used.
  ready(name, now) {
    const g = this.groups[name]; if (!g || g.ready) return;
    g.ready = true; g.readyAt = now;
    for (const f of Object.values(g.files)) f.done = true;
    this.settle(now);
  }
  settle(now) {
    for (const g of Object.values(this.groups)) if (g.at == null && Object.values(g.files).every((f) => f.done)) {
      g.at = now;
      if (g === this.groups.network) this.networkHere();
    }
  }
  // 'face': looking for a face that holds still. 'taken': the photo is there. 'photo': the eyes are being closed in it.
  // 'again': that takes more than one try.
  step(name, now) {
    if (name === 'face') this.since = { face: now };
    else this.since[name] = now;
  }

  // ---- what is left
  // Bytes per ms.
  speed(now) {
    while (this.speeds.length > 2 && now - this.speeds[1][0] > WINDOW) this.speeds.shift();
    const [first] = this.speeds; if (!first) return GUESS;
    const time = now - first[0], got = this.bytes - first[1];
    return time < 300 ? GUESS : got > 0 ? got / time : this.speeds.length > 1 || time > WINDOW ? 1 : GUESS;
  }
  // How much slower than the iPhone this device is, going by how long the tracker and the network took to start. On the
  // iPhone too that is twice as long when both start at the same time, so only more than that counts.
  get pace() {
    return Math.min(6, Math.max(1, ...Object.entries(this.groups).map(([name, g]) => (g.ready ? (g.readyAt - g.at) / TIMES[name] / 2 : 0))));
  }
  // [ms until the photo can be worked on, ms for that]
  remaining(now) {
    const pace = this.pace, photo = this.photo * (this.groups.network ? pace : 1); // an API doesn't get slower with the device
    if (this.since.again != null) return [left(TIMES.again * pace, this.since.again, now), 0];
    if (this.since.photo != null) return [left(photo, this.since.photo, now), 0];
    const speed = this.speed(now), { tracker, network } = this.groups;
    const missing = (f) => (f.done || (this.cached && f.from == null) ? 0 : f.wire * (1 - Math.min(1, f.got / f.size)));
    const loading = (g) => Object.values(g.files).reduce((sum, f) => sum + missing(f), 0) / speed;
    const start = (g, ms) => g.ready ? 0 : loading(g) + left(ms, g.at, now);
    const face = this.since.taken != null ? 0 : start(tracker, TIMES.tracker) + left(TIMES.face, tracker.ready ? Math.max(tracker.readyAt, this.since.face ?? now) : null, now);
    // The connection is shared: by the time the network is here, so is everything else.
    const net = network && !network.ready ? loading(network) + loading(tracker) + left(TIMES.network * pace, network.at, now) : 0;
    return [Math.max(face, net), photo];
  }
}

// The way ahead for the bar: [ms, how much of the rest is covered by then]. A steady pace, so that it arrives when the
// time is up. If something takes longer it slows down more and more, and never gets past half of what comes after this step,
// or the last few percent. So it never has to go back, or wait at the end.
export function course(now, next) {
  const [steady, rest, reach] = next ? [now, next, 0.5] : [now * 0.7, now * 0.3, 0.9], total = steady + rest, slow = reach * rest;
  if (!(total > 0)) return [[0, 0], [1000, 0.3], [4000, 0.6], [16000, 0.8]]; // late already
  return [[0, 0], ...(steady ? [[steady, steady / total]] : []),
    ...[0.25, 0.5, 1, 2, 4, 8, 16, 32].map((k) => [steady + k * slow, (steady + slow * k / (k + 1)) / total])];
}

// The way ahead while the visitor is asked for something.
export const PAUSE = [[0, 0], [3000, 0.06], [10000, 0.12], [40000, 0.2]];

// Count what the page downloads, whoever asks for it: MediaPipe and ONNX Runtime fetch their own files. They get the
// browser's own answer, and a copy of it is counted, so nothing depends on the counting.
export function countDownloads(progress, clock = () => performance.now()) {
  const { fetch } = globalThis;
  globalThis.fetch = async (...args) => {
    const response = await fetch(...args), name = String(args[0]?.url ?? args[0]).split(/[?#]/)[0].split('/').pop(), file = progress.file(name);
    if (file && !file.done && response.ok && response.body) {
      // a size from the server is the best one, but for a compressed file it is not the size the page sees
      const size = !response.headers.get('Content-Encoding') && file.wire === file.size && +response.headers.get('Content-Length');
      if (size) file.wire = file.size = size;
      progress.begin(name, clock());
      count(response.clone(), name).catch(() => {});
    }
    return response;
  };
  async function count(copy, name) {
    const reader = copy.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      progress.got(name, value.length, clock());
    }
    progress.end(name, clock());
  }
}
