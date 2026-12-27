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

**Head lock.** The eye region is rigidly attached to the skull, so while anything covers part of the face the eye
band is placed from the pose of the whole head instead of from the landmarks near the hand (`public/flow.js`):

- Besides the eye band, ~40 head anchors are tracked: forehead, nose and cheekbones (not the mouth or jaw, which move
  when talking, and not the face outline, which slides when the head turns).
- A 3D reference shape (the person's own landmarks with the detector's depth, from a recent frame with nothing in
  front of the face) is fitted under weak perspective: rotation, scale and translation, so turning and nodding are
  modelled, not approximated.
- Every point is matched against its patch in a keyframe (the last clean frame), warped by the head's rotation and scale
  since then, so errors can't build up and fingers moving past can't drag it. The keyframe is refreshed from confident
  fits as the head turns; the first one is kept as a second opinion, and the previous frame as a third.
- **The detector is not trusted while more than 20% of the points are covered.** Of a half-covered face it squeezes a whole
  one into the part it sees, 8-13 px off and jumping. The patches alone are ~1 px off. It only has a veto then, if the
  pose is far (0.2 eye distances) from it for 6 frames, i.e. has latched onto something else.
- As long as the patches match, the lock holds, with or without the detector. Without any match the pose
  coasts for a moment, then holds still.
- **A face that was just there is still there.** The eyes fade out only after 1.5 s (`&hold=` ms) without a detection or a
  matching patch, and every sighting starts the clock again, so a flickering detector can't make the eyes flicker.
- With much of the face covered the segmenter sometimes calls the uncovered eye "hand" too. Where the patches around an eye
  still match the keyframe, it is face, and the mask is cleared.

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
