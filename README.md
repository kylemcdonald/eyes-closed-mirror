# Eyes Closed Mirror

A browser mirror that shows you yourself with your eyes closed. When a new face arrives, one frame is sent to a fast
image-edit model (GPT Image 2.6 Flare, "close the eyes", ~5 s; while OpenAI rate limits us, MAI-Image-2.7 Flash via OpenRouter, ~9 s). The closed eyelids are then grafted back onto the live
video at 60 fps: MediaPipe Face Landmarker + pyramidal Lucas-Kanade optical flow for tracking, and a WebGL2 port of the
[FaceSubstitution](https://github.com/arturoc/FaceSubstitution) clone shader for blending. Anything in front of the
eyes stays in front: a MediaPipe multiclass segmenter labels the face skin, and the closed eyes are drawn only there.

**Live:** https://eyes-closed.kylemcdonald.net/ · [camera-free demo](https://eyes-closed.kylemcdonald.net/?demo=synthetic-1)

### Startup

If the browser hasn't already granted camera access, the about card is shown first and the camera opens when the
visitor presses **BEGIN** (the tracker downloads meanwhile). Otherwise the mirror opens directly.

The first thing after BEGIN is the photo: camera, a moment for its exposure to settle (12 frames), and off it goes to be
edited, ~0.5 s after the press. The graphics and the tracker are made ready behind the about card. If the camera opens
without the card, the tracker starts only while the camera is still opening, or else after the photo is sent; the photo is
then the centre of the frame (or the browser's `FaceDetector` box), and dropped if the face turns out not to be in it.
The 16 MB segmenter loads while the edit is being made.

Meanwhile the feed is frosted, with a spinner, and the page starts out dark and is uncovered from left to right in the time an edit usually takes:
4.8 s, or 9.1 s for the fallback. When OpenAI answers 429 the Worker switches to MAI-Image (and stays there for a minute),
sends the model's name in the headers right away, and the bar covers the rest at the slower pace.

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

### Tracking during hand movement

The two eyes share one 3D head pose during occlusion. Each eye also has its own
appearance model. The pose determines where the lid goes. Appearance helps
decide how much of the lid should be visible through gaps between fingers.

- On clear frames, robust affine optical flow carries the motion and landmarks
  correct drift. A sudden shear or scale change gets checked against the median
  landmark translation before that frame can become a reference.
- After checking the current hand mask, the tracker saves the face shape, depth
  and image pyramid together. It matches patches from this clean frame to the
  moving face with pyramidal Lucas–Kanade flow. Correlation checks reject
  low-residual matches to featureless skin. The original patches remain
  available when a newer keyframe could only see part of the face.
- Under occlusion, 81 extra points around the forehead, temples, nose, cheeks
  and lower face help fit the head. When support is sparse or comes from
  consecutive frames, the median translation limits changes in inferred
  scale and rotation on the hidden side. The detector corrects accumulated
  drift gradually, with less influence on the covered side. With no useful
  measurements the pose coasts briefly, then holds.
- The renderer retains the fused pose on display refreshes between camera
  frames. The overlay fades after 1.5 seconds without a detection or a
  reliable lock (adjust with `&hold=` in milliseconds).
- Each eye learns a small grayscale template in coordinates aligned to its
  corners. Learning pauses when a hand enters that eye's patch. Local
  normalized correlation and mask history soften false positives without
  modifying the hand mask used for pose estimation.
- A separate WebGL mask excludes the iris from colour estimation. The
  feather follows the eye corners and the mesh boundary. For a face moving
  into shadow, the renderer scales local contrast using surrounding skin.

The tracker can still drift when the whole face is hidden during fast motion.
Speech, strong side lighting and fingers crossing a lid are useful cases to check.

### Mobile performance

The tracker computes image gradients only inside the patches it samples.
It caches the clean keyframe's patches and their structure tensors, and
reuses grayscale storage as the face crop moves and changes size. Touch
devices use 13 × 13 patches. Desktop devices use 17 × 17.

The renderer blurs the live and edited images together in two passes,
sharing the skin and occlusion weights. Both passes cover the eye mesh
plus the blur radius. With a stationary overlay, display refreshes between
camera frames can reuse the last composite. Fades, edits and changes to
the view, blur or mirror controls still trigger a redraw.

### Earlier occlusion benchmarks

A hand held over half the face or more, trembling slightly (`&hand=half|most`, cut from generated photos of the test
people; `&detdrop=1` makes the detector come and go, `&detdrop=fast` see the face for only 0.15 s of every second, `&maxrms=0` breaks the patch matching), before and after:

| | before | after |
|---|---|---|
| uncovered eye, times it flipped open/closed (10 s) | 0-15 | 0, except 6 in the hardest case (glasses, fast shaking) |
| eye-band error, mean / p95 | 1-10 / 1.4-26 px | 1.0-3.8 / 1.3-6.6 px |

Earlier benchmarks with a real hand photo moving over the synthetic faces (`?demo=synthetic-1&hand=open&bench=600`; mean /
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
the nose when the head turns. Before the band is drawn, the whole 468-point face
mesh (from the detector's depth, or the head pose under head lock) is drawn with a depth test, each pixel recording which
part of the face is frontmost there. The band is hidden where that is the nose and a clearly different place from the
band's own. (Comparing depths directly left small holes near the eye corners and the nose, where the band's flat triangles
dip below the curved face.) `&selfocc=0` turns it off; in the demo, `&motion=turn&turnyaw=0.5&demoz=1.8` turns a face that
is deeper than the detector assumes, so the nose covers the far eye.

## Debug page

`?debug=true` shows the running mirror with everything it works from (`public/debug.js`, loaded only with the flag):
overlays on the live picture (landmarks, mesh, optical flow, segmenter crops...), every compositing layer, both segmenter
crops with their labels and scores, the flow keyframe, the photo sent and returned, time strips, all state, and an event
log. Pause (`p`), step (`.`), and move the sliders to re-mask the frozen frame. Save snapshot (`s`) puts all of it in one
PNG on your own device. Works with the demo too: `?demo=synthetic-1&hand=point&debug=true`.

## Run locally

```sh
cp .env.example .env         # add OPENAI_API_KEY (OPENROUTER_API_KEY for the fallback, GEMINI_API_KEY for comparing)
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

## Replay a local recording

Use Node 20+, Playwright Chromium, FFmpeg and ffprobe. The HLG conversion
also uses the FFmpeg zscale and tonemap filters. Run from the project root.
Keep `data` on a volume with space for decoded RGBA frames (about 211 MiB
per second at 1280 × 720 and 60 fps). Both `data` and `test-videos` are ignored.

```sh
npm ci
npx playwright install chromium
npm test
node bench/replay.mjs test-videos/example.mov --edit --at 0.5 --run before
# After changing the tracker, reuse the same video frames and reference.
node bench/replay.mjs test-videos/example.mov --run after
uv run bench/compare.py data/replay/example.mov before after
```

Choose a clear reference frame with open eyes. On the first run `--edit`
sends only the cropped face to the configured image editor using the
app's default model and fallback. Later runs reuse the edit. Use distinct
clip filenames and run labels. Add `--phone` on **both** runs for the
touchscreen flow window. Set `REPLAY_VULKAN=1` to use Vulkan on supported
machines. The browser loads the same model assets as the app.

To profile a cached recording, run
`node bench/replay.mjs test-videos/example.mov --phone --throttle 3 --run slow`.
Chromium slows the page CPU by the requested factor. GPU performance still
depends on the host. The trace records `frameMs` from camera snapshot through
the final WebGL draw, including a one-pixel readback to wait for the GPU.
Video decoding, diagnostic masks and encoding are outside the timer.
The summary skips the first 20 frames for warmup on longer clips.
`refreshRedraw` records whether the extra screen refresh issued a new draw.

Each run processes every decoded frame using its original timestamp,
with the edit installed from the start and one simulated extra redraw per
camera frame. Output under `data/replay/<filename>/` includes the still,
sent crop, returned edit, cached frames, a silent unmirrored MP4 at the
average frame rate and a JSON trace per run. The long side is capped at
1280 pixels. The MP4 contains camera frames only. See `refreshDrop` in
the trace for between-frame losses.

The comparison uses local optical flow around each eye and reports motion
relative to nearby texture. It requires a visible lid in both runs on both
frames. A fast hand can dominate the estimate, so review the timestamps.
The maximum width change includes hidden eyes. For known motion, use
`?demo=synthetic-1&hand=down&motion=slow&bench=312` in the app.
The benchmark waits for the cached edit and mask, uses repeatable sensor
noise and measures the requested number of frames after warmup.

## Deploy (Cloudflare Workers)

```sh
wrangler secret put OPENAI_API_KEY      # stored encrypted by Cloudflare, never in the repo or the browser
wrangler secret put OPENROUTER_API_KEY  # the fallback
npm run deploy                       # builds dist/ and deploys worker + static assets
```

`worker/index.js` serves the static site and a deliberately narrow `/api/edit`: fixed prompt, allowlisted models,
JPEG-only bodies under 3 MB, per-IP rate limit (6/min). There is no cap on the total number of edits: spending is
bounded only by the limits set on the OpenAI and OpenRouter accounts. A Durable Object counts edits per day for the archive.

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
