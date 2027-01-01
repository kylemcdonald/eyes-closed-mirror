// Two or three test people in one picture, for ?people=2: &demo=A&demo2=B&demo3=C&scene=cross (see bench/people.mjs). The heads are
// cut out, so one can pass in front of the other. It is known who is where at any time, and check() writes down whose closed
// eyes are on whom.
const ease = (u) => { u = Math.max(0, Math.min(1, u)); return u * u * (3 - 2 * u); };
const ramp = (t, from, ms) => ease((t - from) / ms);

// x, y: between the eyes, in 0..1 of the frame. d: distance between the outer eye corners in heads of the size asked for. The nearest comes last.
const SCENES = {
  still: () => [[1, 0.7, 0.45, 1], [0, 0.3, 0.45, 1]],
  // they change places again and again, the first one in front
  cross: (t, at, ms) => { const n = Math.floor(Math.max(0, t - at) / 6000), u = t < at ? 0 : ramp(t - at - n * 6000, 0, ms), k = n % 2 ? 1 - u : u; return [[1, 0.7 - 0.4 * k, 0.43, 0.9], [0, 0.3 + 0.4 * k, 0.45, 1.05]]; },
  // the second one goes behind the first one, stays there for 2 s and comes back
  behind: (t, at, ms) => { const k = ramp(t, at, ms) - ramp(t, at + ms + 2000, ms); return [[1, 0.7 - 0.4 * k, 0.42, 0.85], [0, 0.3, 0.45, 1.05]]; },
  // the second one goes behind the first one and comes out on the other side
  past: (t, at, ms) => { const k = ramp(t, at, ms) + ramp(t, at + ms + 1000, ms); return [[1, 0.8 - 0.3 * k, 0.42, 0.85], [0, 0.5, 0.45, 1.05]]; },
  // cheek to cheek
  close: (t, at, ms) => { const k = ramp(t, at, ms); return [[1, 0.7 - 0.13 * k, 0.45 - 0.02 * k, 0.95], [0, 0.3 + 0.12 * k, 0.45, 1.05]]; },
  // the second one looks out from behind the first one, with one eye
  half: (t, at, ms) => { const k = ramp(t, at, ms); return [[1, 0.7 - 0.1475 * k, 0.45 - 0.02 * k, 0.95], [0, 0.3 + 0.125 * k, 0.45, 1.05]]; },
  // the second one leaves the picture and is back 2.5 s later
  leave: (t, at, ms, away = 2500) => { const k = ramp(t, at, ms) - ramp(t, at + ms + away, ms); return [[1, 0.7 + 0.55 * k, 0.45, 1], [0, 0.3, 0.45, 1]]; },
  // the second one leaves, and somebody else comes in their place
  other: (t, at, ms) => [[1, 0.7 + 0.55 * ramp(t, at, ms), 0.45, 1], [2, 1.25 - 0.55 * ramp(t, at + ms + 800, ms), 0.45, 1], [0, 0.3, 0.45, 1]],
  // from one frame to the next they have changed places
  jump: (t, at) => (t < at ? [[1, 0.7, 0.45, 1], [0, 0.3, 0.45, 1]] : [[1, 0.3, 0.45, 1], [0, 0.7, 0.45, 1]]),
  // the second one comes when the mirror is open already
  come: (t, at, ms) => [[1, 1.25 - 0.55 * ramp(t, at, ms), 0.45, 1], [0, 0.35, 0.45, 1]],
  // the second one leaves for 7 s: meanwhile the mirror is for one again
  again: (t, at, ms) => { const k = ramp(t, at, ms) - ramp(t, at + ms + 7000, ms); return [[1, 0.7 + 0.55 * k, 0.45, 1], [0, 0.3, 0.45, 1]]; },
  // the camera is turned away from the first one (`pan`) or the second one (`nap`), so that only the other one is in the picture, and back
  pan: (t, at, ms, away = 4000) => { const k = ramp(t, at, ms) - ramp(t, at + ms + away, ms); return [[1, 0.7 - 0.48 * k, 0.45, 1], [0, 0.3 - 0.48 * k, 0.45, 1]]; },
  nap: (t, at, ms, away = 4000) => { const k = ramp(t, at, ms) - ramp(t, at + ms + away, ms); return [[1, 0.7 + 0.48 * k, 0.45, 1], [0, 0.3 + 0.48 * k, 0.45, 1]]; },
  // the first one leaves for 7 s, the second one stays
  first: (t, at, ms, away = 7000) => { const k = ramp(t, at, ms) - ramp(t, at + ms + away, ms); return [[1, 0.7, 0.45, 1], [0, 0.3 - 0.55 * k, 0.45, 1]]; },
  // somebody comes in, right in front of the one who was alone, and stops on the other side
  pass: (t, at, ms) => [[0, 0.62, 0.45, 0.9], [1, 1.25 - 1.0 * ramp(t, at, ms), 0.46, 1.1]],
  // the first one leaves, and at the same time somebody else comes to the same place
  relay: (t, at, ms) => [[1, 0.5 + 0.75 * (1 - ramp(t, at, ms)), 0.45, 1], [0, 0.5 - 0.75 * ramp(t, at, ms), 0.45, 1]],
  // a third one looks in from behind
  third: (t, at, ms) => [[2, 0.5, 1.4 - 1.0 * ramp(t, at, ms) + ramp(t, at + 5000, ms), 0.6], [1, 0.76, 0.47, 1], [0, 0.24, 0.47, 1]],
};

// The head on its own, faded out around it, and where the eyes are in it
export function cutHead(im, landmarker) {
  const lm = landmarker?.detect(im).faceLandmarks?.[0]; if (!lm) return null;
  const p = (i) => [lm[i].x * im.width, lm[i].y * im.height], [ax, ay] = p(33), [bx, by] = p(263), [lx] = p(234), [rx] = p(454), [, ty] = p(10), [, cy] = p(152);
  const c = Object.assign(document.createElement('canvas'), { width: im.width, height: im.height }), x = c.getContext('2d'), w = 0.72 * (rx - lx), h = 0.72 * (cy - ty);
  x.translate((lx + rx) / 2, (ty + cy) / 2 - 0.06 * (cy - ty)); x.scale(w, h); const g = x.createRadialGradient(0, 0, 0.9, 0, 0, 1); g.addColorStop(0, '#000'); g.addColorStop(1, '#0000'); x.fillStyle = g; x.fillRect(-2, -2, 4, 4);
  x.setTransform(1, 0, 0, 1, 0, 0); x.globalCompositeOperation = 'source-in'; x.drawImage(im, 0, 0);
  return { c, x: (ax + bx) / 2, y: (ay + by) / 2, d: Math.hypot(bx - ax, by - ay) };
}

export async function createPair(first, params, detector) {
  const names = [params.get('demo'), params.get('demo2'), params.get('demo3')].filter(Boolean), num = (k, or) => +(params.get(k) ?? or);
  const images = [first, ...(await Promise.all(names.slice(1).map(async (n) => { const i = new Image(); i.src = `/bench/faces/${n}.jpg`; await i.decode(); return i; })))];
  const scene = SCENES[params.get('scene') ?? 'still'], at = 1000 * num('at', 8), ms = 1000 * num('within', 1.2), size = num('size', 130), away = params.has('away') ? 1000 * num('away') : undefined, shake = num('shake', 0), heads = []; // &shake: of the hand that holds the camera, in px
  let start = null, now = [];
  const head = (k) => heads[k] ??= cutHead(images[k], detector());
  const pair = {
    log: [], names,
    draw(ctx, t, W, H) {
      ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.globalAlpha = 1; ctx.fillStyle = '#b9b4ac'; ctx.fillRect(0, 0, W, H); if (!detector()) return;
      start ??= t; const s = t - start; now = [];
      for (const [k, x, y, d] of scene(s, at, ms, away)) {
        const h = images[k] && head(k); if (!h) continue;
        const f = (size * d * (W < H ? W / 720 : H / 720)) / h.d, px = x * W + 9 * Math.sin(s / 700 + 2 * k) + shake * (Math.sin(s / 90) + Math.sin(s / 230)), py = y * H + 6 * Math.sin(s / 900 + k) + shake * (Math.sin(s / 110 + 1) + Math.sin(s / 310)), roll = 0.04 * Math.sin(s / 1100 + k);
        ctx.setTransform(f * Math.cos(roll), f * Math.sin(roll), -f * Math.sin(roll), f * Math.cos(roll), px, py); ctx.drawImage(h.c, -h.x, -h.y);
        now.push({ of: names[k], x: px, y: py, d: size * d });
      }
      ctx.setTransform(1, 0, 0, 1, 0, 0); pair.time = s;
    },
    // who is seen at this place: the one in front comes first
    who: (x, y) => now.findLast((p) => Math.hypot(p.x - x, p.y - y) < 0.75 * p.d),
    nearest(lm, W, H) { return pair.who((lm[33].x + lm[263].x) / 2 * W, (lm[33].y + lm[263].y) / 2 * H)?.of; },
    // `shown`: for each person with closed eyes in this picture whose they are, and the points they are drawn on
    check(shown, W, H) {
      const all = (p) => p.x > 0.75 * p.d && p.x < W - 0.75 * p.d; // the whole face
      pair.log.push({ t: Math.round(pair.time), open: !!globalThis.__ecm?.state.revealed, two: globalThis.__ecm?.two, full: now.filter(all).map((p) => p.of), there: now.filter((p) => p.x > 0 && p.x < W && p.y > 0 && p.y < H).map((p) => p.of), shown: shown.filter((s) => s.mix > 0.05).map(({ k, of, pts, mix }) => {
        let x = 0, y = 0; for (let i = 0; i < pts.length; i += 2) { x += pts[i] * W; y += pts[i + 1] * H; } x /= pts.length / 2; y /= pts.length / 2;
        const p = pair.who(x, y); return { k, of, on: p?.of ?? null, mix: +mix.toFixed(2) };
      }) });
    },
  };
  return pair;
}
