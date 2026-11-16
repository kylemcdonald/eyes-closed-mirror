# Eyes Closed Mirror

A browser mirror that shows you yourself with your eyes closed. When a new face arrives, one frame is sent to a fast
image-edit model (GPT Image 2.6 Flare, "close the eyes", ~5 s). The closed eyelids are then grafted back onto the live
video at 60 fps: MediaPipe Face Landmarker + pyramidal Lucas-Kanade optical flow for tracking, and a WebGL2 port of the
[FaceSubstitution](https://github.com/arturoc/FaceSubstitution) clone shader for blending. Hands in front of the eyes
stay in front: a MediaPipe multiclass segmenter marks body skin over the eye region and the live frame is kept there.

**Live:** https://eyes-closed-mirror.kcimc.workers.dev/ · [camera-free demo](https://eyes-closed-mirror.kcimc.workers.dev/?demo=synthetic-1)

### Startup

The camera feed appears immediately, frosted, with a spinner. Everything else runs in parallel: the face tracker
downloads while the camera opens, and the first settled frame (centre crop, or the browser's `FaceDetector` box where
available) is sent for editing before the tracker is ready. When the tracker arrives it checks that the eye region
really was inside that crop; if so, the mirror unfrosts straight onto closed eyes. If not, the speculative edit is
dropped and the normal capture runs. On a 20 Mbps connection this cuts time-to-closed-eyes from ~8.8 s to ~5.7 s
(`?early=0` turns it off for comparison). The 16 MB occlusion segmenter loads only after the mirror is open.

### Hand occlusion

`bench/occlusion.html` composites real hand photos onto the synthetic faces and scores occluder masks against the
known hand, inside the eye region: multiclass segmenter (body skin + clothes) IoU 0.82 / recall 0.93 / no false
positives on clean faces, vs 0.41 for a polygon built from the hand landmarker. In the live demo
(`?demo=synthetic-1&hand=open`, benchmark with `&bench=300`) the mask scores IoU ~0.8 at ~5 ms/frame. Points under
the hand are left out of the optical-flow fit and placed from the last unoccluded shape, and a hand over the face
keeps the generated image for 10 s instead of 2 s so covering your eyes doesn't trigger a new (paid) edit.

## Run locally

```sh
cp .env.example .env         # add OPENAI_API_KEY (GEMINI_API_KEY optional, for benchmarking)
node server.mjs              # http://localhost:8417/          the mirror
                             # http://localhost:8417/?demo=synthetic-1   no camera needed
                             # http://localhost:8417/?demo=synthetic-1&hand=open   with a moving hand in front
                             # http://localhost:8417/bench/occlusion.html          occlusion method comparison
node server.mjs --https      # self-signed https so phones/other machines can use their camera
node bench/make-faces.mjs    # (re)generate synthetic test portraits
python3 bench/make-hands.py left_hands.jpg   # hand cutouts from MediaPipe's test photo (see the script)
node bench/bench.mjs 3 [re]  # latency benchmark, optional model-id regex
```

Mirror controls are hidden by default: **double-tap** (or press `h`) to show them, `?ui=1` to start with them shown.
Keys: space = capture now, r = reset, d = cycle debug view (`?view=occlusion` shows the hand mask), f = fullscreen.
Demo params: `&lat=4800` simulated edit latency, `&motion=still|fast`, `&occlusion=0`, `&early=0`.
Tracking benchmark: `/?demo=synthetic-3&bench=300&motion=fast` (results in the console, and `window.__bench`).

## Deploy (Cloudflare Workers)

```sh
wrangler secret put OPENAI_API_KEY   # stored encrypted by Cloudflare, never in the repo or the browser
npm run deploy                       # builds dist/ and deploys worker + static assets
```

`worker/index.js` serves the static site and a deliberately narrow `/api/edit`: fixed prompt, allowlisted models,
JPEG-only bodies under 3 MB, per-IP rate limit (6/min) and a global daily cap (`DAILY_LIMIT` in `wrangler.jsonc`,
counted by a Durable Object).

## Edit archive

Every crop sent to the image API is kept with the edit that came back (or the error), plus a small `meta.json`:
time, model, early or normal capture, API time, token usage, country, whether the visitor had already left, and
a visitor tag (a hash that groups one IP within one UTC day; the IP itself is not stored).

- Live site: R2 bucket `eyes-closed-mirror-pairs` (`wrangler r2 bucket create eyes-closed-mirror-pairs` once).
  The edit and the save run under `waitUntil`, so edits for visitors who leave mid-request are kept too.
- Local server: `data/pairs/local/`.

```sh
npm run console              # http://localhost:8418/  browse the pairs (not deployed; never part of dist/)
```

The console mirrors the bucket into `data/pairs/cloud/` through the Cloudflare API (`CLOUDFLARE_API_TOKEN` and
`CLOUDFLARE_ACCOUNT_ID` from the environment, the same credentials as wrangler) on load, on Sync, and every
minute while open. Click a pair to open it; arrows browse, F shows one big image and Space swaps sent/returned.

## Layout

- `lib/providers.js`: model table and the OpenAI / Gemini edit calls (runtime agnostic; keys passed in)
- `providers.mjs`, `server.mjs`: local Node server (loads `.env`)
- `worker/index.js`, `wrangler.jsonc`: Cloudflare deployment
- `lib/archive.js`: pair ids and metadata for the edit archive; `console/`: the local archive viewer
- `public/mirror.js`: capture state machine, mesh warp, masked blur, clone composite
- `public/flow.js`: pyramidal Lucas-Kanade + fused optical-flow/detector tracker
- `public/face.js`: MediaPipe loaders (face landmarker, occlusion segmenter) and the "stable" landmark sets (eyelids excluded)
- `bench/`: latency benchmark + results, synthetic test faces, hand cutouts, occlusion comparison page
