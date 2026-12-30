// Where the nose ends in front of the far eye when the head is turned: found in the camera picture itself.
//
// The face mesh knows an average nose. A high nose with deep-set eyes hides far more of the far eye, a flat one far less,
// and the edge is a curve. So walk outwards across the ridge in ROWS rows around the eye's height, note where the skin of
// the nose sharply gives way to anything else (the socket's shadow, lashes, the eye, the wall behind), and lay the one
// arc through all rows that meets the most of these changes and crosses the fewest. Where little can be seen, the last
// frame and the head's geometry decide.
//
// Lengths are in units of the distance between the outer eye corners in 3D, so the size and turn of the head don't matter.
const ROWS = 14, TOP = -0.20, ROW = 0.027;           // rows along the ridge, from above the lid crease to the lower lid
const COLS = 76, FROM = -0.08, COL = 0.0055;         // places across, starting on the near side of the ridge
const HALF = 3, CALM = 5;                            // samples compared on either side of a place; how far off it must be calm
const SUB = [-0.3, 0, 0.3];                          // samples per row along the ridge, averaged
const CLEAR = 0.18, FAINT = 0.045;                   // contrast, relative to the skin's brightness, of a sure edge and of mere texture
const STOP = 0.6, WEAK = 0.25;                       // how fast an edge stops the search, and which are too weak to
// What an arc costs, against 1 for a sure edge in every row: rows where the search was stopped before it, distance from
// where the head's geometry expects it, an unusual form (LEAN is the usual slope against the ridge), distance from the last.
const PASS = 0.3, NEAR = 0.15, SHAPE = 0.03, LEAN = -0.25, LAST = 0.12;
const SLOPE = 0.12, BOW = 0.015 / 0.04;              // steps of the search: slope, and curvature

export class NoseEdge {
  constructor() {
    this.arc = new Float32Array(3);                  // distance from the ridge s further down: arc[0] + arc[1] s + arc[2] s^2
    this.sure = 0;                                   // 0-1: how clearly it was seen lately
    this.rgb = new Float32Array(3 * COLS); this.raw = new Float32Array(COLS);
    this.edge = new Float32Array(ROWS * COLS); this.cost = new Float32Array(ROWS * COLS);
    this.reset();
  }
  reset() { this.time = -Infinity; this.side = 0; this.guess = 0; this.looks = 0; this.sure = 0; }

  // rgba: w x h pixels of the frame starting at (x0, y0). (ox, oy): the ridge at eye height in frame px. (nx, ny): unit
  // vector across the ridge towards the far eye, which is on `side`. guess: the edge's distance by the head's geometry.
  // blind: something else is in front of the eyes, so only follow.
  update(rgba, w, h, x0, y0, { ox, oy, nx, ny, side, unit, guess, t, blind = false }) {
    const { arc } = this, dt = t - this.time, known = side === this.side && dt >= 0 && dt < 300;
    if (!known) { arc[0] = guess; arc[1] = LEAN; arc[2] = 0; this.sure = 0; this.guess = guess; }
    arc[0] += guess - this.guess;                    // follow the turn since the last look
    this.time = t; this.side = side; this.guess = guess;
    if (blind || !(unit > 40)) {
      const back = 1 - Math.exp(-Math.min(100, dt) / 1500);
      this.sure *= 1 - back; arc[0] += (guess - arc[0]) * back;
      return this;
    }
    this.look(rgba, w, h, ox - x0, oy - y0, nx, ny, -ny * side, nx * side, unit);
    // The best arc, first on a grid, then around it.
    let best = Infinity, a = 0, b = 0, c = 0, seen = 0;
    const attempt = (p, q, r) => {
      let v = 0, e = 0;
      for (let i = 0; i < ROWS; i++) {
        const s = TOP + i * ROW, k = (p + q * s + r * s * s - FROM) / COL;
        if (k < 0 || k >= COLS - 1) { v += 1; continue; }
        const j = i * COLS + (k | 0), f = k - (k | 0);
        v += this.cost[j] + (this.cost[j + 1] - this.cost[j]) * f;
        e += this.edge[j] + (this.edge[j + 1] - this.edge[j]) * f;
      }
      v /= ROWS;
      const off = (p - guess) / 0.1, bow = r * 0.04;
      v += NEAR * Math.min(4, off * off) + SHAPE * ((q - LEAN) * (q - LEAN) / 0.25 + bow * bow / 0.0016);
      if (known) {
        const da = (p - arc[0]) / (p < arc[0] ? 0.08 : 0.04), db = (q - arc[1]) / 0.4, dc = (bow - arc[2] * 0.04) / 0.04;
        v += LAST * this.sure * Math.min(3, da * da + db * db + dc * dc);
      }
      if (v < best) { best = v; a = p; b = q; c = r; seen = e / ROWS; }
    };
    // Once it is clear, look near the last one, and everywhere only now and then. But always look all the way back to the
    // ridge: when the head turns back, the eye appears there, and it mustn't be left open.
    const near = known && this.sure > 0.7 && ++this.looks % 8;
    for (let p = FROM; p < FROM + COLS * COL; p += 2 * COL) {
      if (near && p - arc[0] > 0.045) break;
      for (let i = -9; i <= 5; i++) {
        if (near && Math.abs(i * SLOPE - arc[1]) > 3.5 * SLOPE) continue;
        for (let j = -3; j <= 3; j++) attempt(p, i * SLOPE, j * BOW);
      }
    }
    for (let n = 1, k = 0.5; n <= 3; n++, k /= 2) {
      const p = a, q = b, r = c;
      for (let x = -2; x <= 2; x++) for (let y = -1; y <= 1; y++) for (let z = -1; z <= 1; z++) attempt(p + x * k * COL, q + y * k * SLOPE, r + z * k * BOW);
    }
    // Inwards at once, outwards with a little more patience: too far out leaves the eye open.
    const follow = known ? 1 - Math.exp(-dt / (a < arc[0] ? 12 + 50 * (1 - seen) : 15 + 120 * (1 - seen))) : 1;
    arc[0] += (a - arc[0]) * follow; arc[1] += (b - arc[1]) * follow; arc[2] += (c - arc[2]) * follow;
    this.sure += (seen - this.sure) * (known ? 1 - Math.exp(-dt / 80) : 1);
    return this;
  }

  // For the shader, in px. across: unit vector across the ridge, where the ridge is that way, half the width of the soft
  // edge. along: where eye height is along the ridge, then the arc.
  uniforms(across, along, { ox, oy, nx, ny, side, unit }) {
    const { arc, sure } = this;
    across[0] = nx; across[1] = ny; across[2] = nx * ox + ny * oy;
    across[3] = Math.max(1.2, (0.035 - 0.025 * Math.min(1, sure / 0.4)) * unit);
    along[0] = side * (nx * oy - ny * ox); along[1] = arc[0] * unit; along[2] = arc[1]; along[3] = arc[2] / unit;
  }

  // How well the edge of the nose would sit in each place: `edge` is the change there (0-1), `cost` also counts what was crossed.
  look(rgba, w, h, ox, oy, nx, ny, rx, ry, unit) {
    const { rgb, raw, edge, cost } = this, px = COL * unit;
    for (let r = 0; r < ROWS; r++) {
      const row = r * COLS;
      rgb.fill(0);
      for (const f of SUB) {
        const s = (TOP + (r + f) * ROW) * unit, sx = ox + rx * s + nx * FROM * unit, sy = oy + ry * s + ny * FROM * unit;
        for (let c = 0; c < COLS; c++) {
          const x = Math.max(0, Math.min(w - 1.001, sx + nx * px * c)), y = Math.max(0, Math.min(h - 1.001, sy + ny * px * c));
          const ix = x | 0, iy = y | 0, fx = x - ix, fy = y - iy, i = 4 * (iy * w + ix), j = i + 4 * w;
          const m = (1 - fx) * (1 - fy), n = fx * (1 - fy), o = (1 - fx) * fy, p = fx * fy;
          for (let k = 0; k < 3; k++) rgb[3 * c + k] += m * rgba[i + k] + n * rgba[i + 4 + k] + o * rgba[j + k] + p * rgba[j + 4 + k];
        }
      }
      let light = 0;
      for (let c = 0; c < 24; c++) light += Math.max(rgb[3 * c], rgb[3 * c + 1], rgb[3 * c + 2]) / 24;
      light = Math.max(light, 40 * SUB.length);
      for (let c = HALF; c < COLS - HALF; c++) {
        let sum = 0;
        for (let k = 0; k < 3; k++) {
          let d = 0;
          for (let q = 1; q <= HALF; q++) d += rgb[3 * (c + q) + k] - rgb[3 * (c - q) + k];
          sum += d * d;
        }
        raw[c] = Math.sqrt(sum / 3) / HALF / light;
      }
      // Rows at brow height start at the ridge: the near brow is on this side of it.
      const start = HALF + Math.round(Math.max(0, Math.min(1, (r - 4) / -4)) * -FROM / COL);
      let ray = 1; // what is left of a ray that starts at the ridge: a clear edge stops it, and nothing behind that counts
      for (let c = 0; c < COLS; c++) {
        // An edge stands out from its surroundings. The shading on the side of the nose changes just as much further on.
        const calm = Math.min(raw[Math.max(HALF, c - CALM)], raw[Math.min(COLS - 1 - HALF, c + CALM)]);
        const e = c < start || c >= COLS - HALF ? 0 : Math.min(1, Math.max(0, raw[c] - 0.8 * calm - FAINT) / (CLEAR - FAINT));
        edge[row + c] = e;
        if (c >= HALF + 1) ray *= Math.exp(-STOP * Math.max(0, edge[row + c - HALF - 1] - WEAK));
        cost[row + c] = PASS * (1 - ray) - e * ray;
      }
    }
  }
}
