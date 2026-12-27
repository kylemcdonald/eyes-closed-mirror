# Eyes Closed Mirror

A browser mirror that shows you yourself with your eyes closed. When a new face arrives, one frame is sent to a fast
image-edit model (MAI-Image-2.7 Flash via OpenRouter, "close the eyes", ~9 s, ~1.3 cents). The closed eyelids are then grafted back onto the live
video at 60 fps: MediaPipe Face Landmarker + pyramidal Lucas-Kanade optical flow for tracking, and a WebGL2 port of the
[FaceSubstitution](https://github.com/arturoc/FaceSubstitution) clone shader for blending. Anything in front of the
eyes stays in front: a MediaPipe multiclass segmenter labels the face skin, and the closed eyes are drawn only there.

**Live:** https://eyes-closed.kylemcdonald.net/ · [camera-free demo](https://eyes-closed.kylemcdonald.net/?demo=synthetic-1)

### Startup

If the browser hasn't already granted camera access, the about card is shown first and the camera opens when the
visitor presses **BEGIN** (the tracker downloads meanwhile). Otherwise the mirror opens directly.

The camera feed appears frosted, with a spinner. Everything else runs in parallel: the face tracker
downloads while the camera opens, and the first settled frame (centre crop, or the browser's `FaceDetector` box where
available) is sent for editing before the tracker is ready. When the tracker arrives it checks that the eye region
really was inside that crop; if so, the mirror unfrosts straight onto closed eyes. If not, the speculative edit is
dropped and the normal capture runs (`?early=0` turns it off for comparison). The 16 MB occlusion segmenter loads while
the first edit is being made.

### Hand occlusion

The closed eyes are drawn, and colours sampled for the blend, only on pixels labelled face skin, so hands, hair, glasses
frames and objects all stay in front. Body skin + clothes (a hand or sleeve) separately tells the tracker which points
are covered. Two square crops around the eyes are segmented, taking turns frame by frame, and a pixel is kept live when
either says it isn't face skin. The wide crop (3.2x the eye band's width) shows the model the whole hand and arm; without
that it calls a finger face skin, above all when motion blurs it. The tight one (1.6x) keeps the edges sharp. On generated
photos of people holding a finger over one eye, degraded with blur, motion and dim light, the tight crop alone finds 70% of
the finger, the wide one 77%, both 83%. In the live benchmark (`&hand=point`, a pointing hand in the face's own skin colour)
the finger found goes from 96.9-99.6% to 99.5-99.9%. `&occwide=0` turns the wide crop off, `&occboth=1` runs both every
frame. Hair and glasses count as "not hand" there, so recall is the number to compare, not precision or IoU.

`bench/occlusion.html` composites real hand photos onto the synthetic faces and scores occluder masks against the
known hand, inside the eye region: multiclass segmenter (body skin + clothes) IoU 0.82 / recall 0.93 / no false
positives on clean faces, vs 0.41 for a polygon built from the hand landmarker. The mask takes ~5 ms/frame. A hand over the
face keeps the generated image for 10 s instead of 2 s so covering your eyes doesn't trigger a new (paid) edit.

**Head lock.** The eye region is rigidly attached to the skull, so while anything covers part of the face the eye
band is placed from the pose of the whole head instead of from the landmarks near the hand (`public/flow.js`):

- Besides the eye band, ~40 head anchors are tracked: forehead, nose and cheekbones (not the mouth or jaw, which move
  when talking, and not the face outline, which slides when the head turns).
- A 3D reference shape (the person's own landmarks with the detector's depth, from a recent frame with nothing in
  front of the face) is fitted under weak perspective: rotation, scale and translation, so turning and nodding are
  modelled, not approximated.
- The fit uses only uncovered points. Each is matched against its patch in a keyframe (the last clean frame), warped by
  the head's rotation and scale since then, so errors can't build up from frame to frame and fingers moving past can't
  drag it. The keyframe is refreshed from confident fits as the head turns. The detector re-anchors the pose when it
  is present and consistently disagrees.
- A fit the matches don't agree on is rejected: the detector alone is used if present, otherwise the last pose is
  held (exact for a still head). If the head was moving, the overlay is hidden after a frame until tracking is sure
  again, rather than drawn in the wrong place.
- With head lock, a detector dropout under a hand can be bridged for up to 3 s instead of 0.7 s.

Benchmarks with a real hand photo moving over the synthetic faces (`?demo=synthetic-1&hand=open&bench=600`; mean /
p95 / max eye-band error in px while covered, and frames out of 600 where the overlay was missing):

| | before | head lock |
|---|---|---|
| hand from the side (3 faces) | 6.4-7.2 / 14 / 21-37, lost 20-164 | 2.9-3.1 / 6-7 / 10-15, lost 7-28 |
| hand from above (`&hand=down`) | 25 / 86 / 89, lost 164 | 7.0 / 10 / 14, lost 212 (hidden while unsure) |
| side hand + fast head shake (`&motion=fast`) | 6.6 / 14 / 14, lost 180 | 3.8-4.1 / 7-10 / 21, lost 22-38 |
| side hand + head turning and nodding (`&motion=turn`) | 7.9-9.1 / 23-33 / 38-95 (head lock off) | 4.7-5.4 / 11-12 / 27-54 |
| no hand | 0.87 | 0.88 |

`&motion=turn` renders the test face as a 3D mesh (its own landmarks and depth) that turns and nods, to check this
under real head rotation; there the in-plane-only variant of the model (`&rigid=2d`) is 4x worse than the 3D one.
`&rigid=0` turns head lock off for comparison; the HUD shows when it is active.

The optical flow itself got 2-2.5x faster (gradients computed once per pyramid level, window sampling with shared
bilinear weights), so tracking the extra points still costs less per frame than the eye band alone did before.

### Self-occlusion (the nose in front of the far eye)

The eye band is a flat 2D warp of the generated (frontal) image, so on its own it paints the far eye over the side of
the nose when the head turns. Before the band is drawn, the whole 468-point face mesh (MediaPipe's tessellation, from
the detector's per-landmark depth, or from the head pose under head lock) goes into a depth buffer, shifted to agree
with the tracked band. The band is then drawn with its own live depth and only where nothing of the face is in front
of it, so the live nose stays on top. The mesh is pushed back by 0.06 inter-ocular distances first: the band's
triangles are flat chords across a curved face, and a chord across the brow or nose bridge lies slightly behind the
skin. Frontal faces lose ~0.3% of the band's blend weight, all at its outer, weight ~0 edge. It costs one ~850-triangle
depth-only draw per frame. `&selfocc=0` turns it off, `&depthbias=0.03` changes the push-back; in the demo,
`&motion=turn&turnyaw=0.5&demoz=1.8` turns a face that is deeper than the detector assumes, so the nose covers the far eye.

## Debug page

`?debug=true` shows the running mirror with everything it works from (`public/debug.js`, loaded only with the flag):
overlays on the live picture (landmarks, mesh, optical flow, segmenter crops...), every compositing layer, both segmenter
crops with their labels and scores, the flow keyframe, the photo sent and returned, time strips, all state, and an event
log. Pause (`p`), step (`.`), and move the sliders to re-mask the frozen frame. Save snapshot (`s`) puts all of it in one
PNG on your own device. Works with the demo too: `?demo=synthetic-1&hand=point&debug=true`.

## Run locally

```sh
cp .env.example .env         # add OPENROUTER_API_KEY (OPENAI_API_KEY, GEMINI_API_KEY optional, for comparing models)
node server.mjs              # http://localhost:8417/          the mirror
                             # http://localhost:8417/?demo=synthetic-1   no camera needed
                             # http://localhost:8417/?demo=synthetic-1&hand=open   with a moving hand in front
                             # http://localhost:8417/bench/occlusion.html          occlusion method comparison
node server.mjs --https      # self-signed https so phones/other machines can use their camera
node bench/make-faces.mjs    # (re)generate synthetic test portraits
python3 bench/make-hands.py left_hands.jpg   # hand cutouts from MediaPipe's test photo (see the script)
node bench/bench.mjs 3 [re]  # latency benchmark, optional model-id regex
```

The **?** button (top right) opens the credits card: title, artist, a note on the photo archive with a
removal contact. The same card, with a BEGIN button, is the intro for visitors who haven't allowed the camera yet.

Mirror controls are hidden by default: **double-tap** (or press `h`) to show them, `?ui=1` to start with them shown.
Keys: space = capture now, r = reset, d = cycle debug view (`?view=occlusion` shows the hand mask), f = fullscreen.
Demo params: `&lat=4800` simulated edit latency, `&motion=still|fast|turn`, `&occlusion=0`, `&early=0`.
Tracking benchmark: `/?demo=synthetic-3&bench=300&motion=fast` (results in the console, and `window.__bench`).

## Deploy (Cloudflare Workers)

```sh
wrangler secret put OPENROUTER_API_KEY   # stored encrypted by Cloudflare, never in the repo or the browser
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

- `lib/providers.js`: model table and the OpenRouter / OpenAI / Gemini edit calls (runtime agnostic; keys passed in)
- `providers.mjs`, `server.mjs`: local Node server (loads `.env`)
- `worker/index.js`, `wrangler.jsonc`: Cloudflare deployment
- `lib/archive.js`: pair ids and metadata for the edit archive; `console/`: the local archive viewer
- `public/mirror.js`: capture state machine, mesh warp, masked blur, clone composite
- `public/debug.js`: the debug page
- `public/flow.js`: pyramidal Lucas-Kanade + fused optical-flow/detector tracker
- `public/face.js`: MediaPipe loaders (face landmarker, occlusion segmenter) and the "stable" landmark sets (eyelids excluded)
- `bench/`: latency benchmark + results, synthetic test faces, hand cutouts, occlusion comparison page
