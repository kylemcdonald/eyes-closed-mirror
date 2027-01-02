# Eyes Closed Mirror

A browser mirror that shows you yourself with your eyes closed. It runs completely on the visitor's device: when a new
face arrives, a small network in the browser closes the eyes in one frame, and no image is sent to any server. The closed
eyelids are then grafted back onto every
frame of the live video: MediaPipe Face Landmarker + pyramidal Lucas-Kanade optical flow for tracking, and a WebGL2 port of the
[FaceSubstitution](https://github.com/arturoc/FaceSubstitution) clone shader for blending. Anything in front of the
eyes stays in front: a MediaPipe multiclass segmenter labels the face skin, and the closed eyes are drawn only there.
Both models run on WebGPU where the browser has it.

**Live:** https://eyes-closed.kylemcdonald.net/ · [camera-free demo](https://eyes-closed.kylemcdonald.net/?demo=synthetic-1)

### Closing the eyes

`public/eyelids.js` cuts a level 192 x 192 patch around each eye, redraws it with the lid down using a small U-Net (7 million
weights, 14 MB), and lays it back over the photo. It runs with ONNX Runtime Web on WebGPU, or on the CPU where that is
missing or slower, and always on the CPU in Safari: about 0.35 s for both eyes on one desktop CPU core. Before it gets a photo,
a backend has to give the known answer for two drawings of an eye (`public/models/eyelids.json`). Some eyes, above all deep-set
ones under low brows, stay half open at the first try, so MediaPipe checks each eye afterwards. Where one isn't closed, the
network tries again with the patch cut a little differently, each eye keeps its best try, and if that isn't enough
the mirror takes another photo, up to three. On the CPU the network runs in a worker (`public/eyelids-worker.js`), so that the mirror
doesn't stand still when it closes the eyes in another photo later on. It paints at 192 px, so its lids are smoother than skin with
camera noise. `regrain` gives them what they lack (`&grain=0` turns it off): made-up noise, as strong, as coarse and as colorful as in the
calmest part of the forehead and cheeks, because pores and wrinkles are not noise. The network and its runtime add about 19 MB to the
first visit, 17 in Safari, which gets the smaller runtime without a GPU part. `bench/eyelids.html` times it on a phone, `bench/compare-eyelids.mjs` puts it next to the large model it learned
from, and `bench/modes.mjs` checks that nothing is uploaded. `bench/archive.mjs` runs the page's code on a folder of photos and
prints how many eyes it closed and how much fine detail the lids have, next to the image API's result for the same photo.

**`?live=1`** is an experiment, set aside in December 2026: it flickered, and the lids it draws move when the visitor blinks.
The network redraws the eyes in every camera frame, so there is no photo, no tracking, no mesh and no hand mask
(`public/live.js`). It was trained with rendered hands in front of the eyes (`train/hands.py`) and leaves them alone. It
runs in LiteRT.js next to the landmarks, needs WebGPU, and spares the visitor ONNX Runtime and the segmenter.
`train/video.py` compares it with the mirror on recordings. If a hand hides so much that the face is lost, it stays where
the eyes last were for 1.5 s. To keep the lids from flickering, the crop glides after the face instead of
trembling with its landmarks, and each lid is blended with the last one where the camera picture stayed the same.

**`?test=1&look=1`** shows each step for both eyes, live: the camera, the photo, the photo with closed eyes, that photo laid
over the face, how much of it is used, and the result (`public/look.js`). A button turns the hand mask off. No picture leaves the
device; the covered share of each half of each eye goes to the logs, next to what MediaPipe's own segmenter finds.

**`?api=true`** uses an image-edit API instead, for demos on a slow device or connection: a photo is about 0.12 MB up and
0.08 MB down (medians of 99 captures). The model is GPT Image 2.6 Flare ("close the
eyes", ~5 s); while OpenAI rate limits us, MAI-Image-2.7 Flash via OpenRouter, ~9 s. The about card then says that the photo
is sent and kept. Nothing else turns the API on, and the page never falls back to it: if the network can't load, it retries.

The network is trained in `train/` on synthetic people only: Qwen-Image-2.1-Turbo draws a face, then the same face with its
eyes closed (`generate.py`), `prepare.py` lines the two up, and `train.py` learns the difference. A third picture of each person
(`generate.py --half`) has the eyes half closed, squinting, looking down, nearly shut or winking, with the same closed answer, so a
photo taken in the middle of a blink ends with both eyes closed too. Asked to close eyes, Qwen paints dark lashes on everybody and
leaves out most creases. So part of the pairs is drawn the other way round, first asleep and then awake (`generate.py --closed-first`): pale
lashes, very dark skin, lids with and without a crease. `train.py --first` and `--pale` set how often they are shown, `--lines` rewards
creases and lashes as strong as the real ones, and `traits.py` measures lash color, creases and noise. In real daylight open lashes are often only a blur, and a network that saw many pale ones made dark lashes ginger there. So in doubt they
are dark: pale ones are only shown with brows less than 35% darker than the skin and in sharp pictures (`--proof`), and the other pale ones are left out. White lashes with
darker brows therefore come out too dark. `real.py` measures lashes and lids on real camera pictures, and `real.py --check` fails if dark lashes get lighter or more colored. In training the pictures are made as soft, flat, dark, overexposed, noisy
and colorful as real camera photos. `sharp.py` shows how much of the fine detail survives. No visitor's photo was used for training;
only overall numbers, such as how sharp and how bright real photos are, set the range. **Built with Qwen**; the Qwen Research License covers non-commercial use only.

### Startup

If the browser hasn't already granted camera access, the about card is shown first and the camera opens when the
visitor presses **BEGIN** (the tracker downloads meanwhile). Otherwise the mirror opens directly.

The face tracker starts as the page loads. The photo then waits for the camera's exposure to settle and for a good moment
(`public/photo.js`). All of this has to last 250 ms, 700 ms for a photo that only replaces another one:

| What | Limit | Hint |
| --- | --- | --- |
| Both eyes whole, on the part of the picture the screen shows | always | Center your face |
| Eyes large enough | over 40 px between the outer corners, always | Move closer |
| Room around the eyes, in distances between the outer corners (d) | 0.3 d to the edge of the picture, 0.15 d to the edge of the screen | Center your face |
| Face towards the camera: nose along the eye line, depth across the eyes and from forehead to chin | about 20° | Face the camera |
| No hand on the patches around the eyes, for 0.3 s (a photo waits up to 1.5 s for the hand mask to start) | 1% | Show both eyes |
| Head still, over 120 ms, or between two frames on a device that is slower than that | 0.7 d per second | Hold still |

Of the frames that pass, the one with the sharpest eyes becomes the photo. As long as the network is still downloading, a
better one replaces it, at no cost. After 3 s with both eyes in the picture the best frame so far has to do, so that nobody gets stuck: somebody
who can't hold still, or a tablet at a fixed angle. A hand is different: those 3 s don't count while one is in the way, because it
would stay in the picture for the whole visit. Only after 8 s, when it may be no hand at all, there is a photo with it, and the next clear
frame replaces it. The same goes for a photo from before the hand mask was running, if it turns out to have a hand in it.

The segmenter calls a headscarf or a beanie clothes, like a sleeve. Next to the eyes that is no hand, and it stays as long as its owner: 18 of 178
synthetic faces with a headscarf and 7 of 167 with a beanie waited 8 s for nothing. So cloth only counts where the closed eye is painted, and skin everywhere. Now it
is none of them, and of 1,266 eyes with a synthetic hand or sleeve over them, 1,239 are noticed instead of 1,246: one hand and 6 sleeves less.

Anything else in front of an eye would stay as a smudge: a strand of hair, or the head of somebody who leans in. So each eye is checked
three times (`public/clear.js`). Before the photo, its surroundings must be face skin, and not within the outline of another face that is followed.
Glasses that reflect can look like that all the time, so after 2.5 s there is a photo for now (8 s if it is more than glasses ever were). In the photo,
both landmark models must see the eye in the same place: in 517 synthetic faces, 80 of them with glasses, they never disagreed by more than 3.5% of d, where
something is in the way or the picture is blurred they do. Such a photo is thrown away before the eyes are closed, which costs about a
quarter of a second. And afterwards, each eye in the mirror is compared with the photo whenever the head is turned the same way. If they look different four
times in a row, or there was a little in front of the eye, there is another photo, faded in. Only if the closed eyes might be those of the other
person a flaw is accepted after two tries, because that is worse.

`bench/smudge.mjs` provokes it: somebody leans in front of an eye, is there from the start, comes out from behind, or a strand of hair falls. In 60 visits
there were 28 photos with something in front of an eye, on the screen for 85 s in all, and 18 stayed until the end. Now there are 9, for 24 s, and 5 stay,
slivers at the corner of the patch. Of 46 faces with nothing in front of them none waits longer. 2 of the 80 with glasses are over the limit.

While a hint shows and everything is loaded, the bar all but stops.
The camera frame and its landmarks stay local, unless `?api=true` is set. Then the editor receives one face crop.

`bench/hand-photo.mjs` pulls a hand away from the face, in 15 ways, and looks for it in the photo that was used: none has more than
a fingertip at the very margin (1%), before it was 8. If the hand stays there is a photo for now, or none if the face isn't found behind it. Of 361 synthetic people without a hand, 2 count as having one, and none of 38 with very dark skin.
`bench/photo.mjs` has the reasons for the limits. With the eyes less than 0.2 d below the top edge the network needs three
tries instead of 1.5 and leaves some eyes open; within 0.2 d of the bottom edge the face is often not found at all. Motion
doesn't keep the eyes from closing, but 2% of d during the exposure costs a quarter of the fine detail on the lids. In four recordings with moving
heads and hands, started at 148 different moments, both eyes now close in all of them instead of 133, a hand is in
17 of the photos instead of 75, and the typical wait grows from 0.6 to 2.9 s, because hardly anybody holds still in them. A face that holds still waits no longer than before.

While all that happens the feed stays frosted, and the bar moves so that it arrives when the mirror opens
(`public/progress.js`). On a first visit most of the time is the download, so the bytes of the four big files are counted as
they arrive. The rest is estimated from the log of an iPhone: start the models, find a face that holds still, close the eyes
(4.8 s for GPT Image, 9.1 for MAI-Image; the Worker signals a fallback in the response headers). Late steps slow the bar
down, it never goes back, and only the first picture with closed eyes completes it. What that picture doesn't need, the hand
model, waits until it is there. `bench/loading.mjs` compares the bar with a straight line on slow connections and slow devices.

ONNX Runtime can fail to start: it sets 4 GB of address space aside for a network that uses 82 MB, and Safari has no room for
that after a few reloads. So its limit is 128 MB, and if it still fails, three more attempts with a fresh copy, then one reload of the page. The
mirror never opens with the plain video: the feed stays frosted and says "please reload the page" while the attempts go on.
The log has the reason (`eyelids-failed`: memory, download, wrong answer, runtime). `bench/failures.mjs` makes it fail.

### Memory

An iPhone ends a page that takes too much memory, without a word, and Safari loads it again: no event, no error, the log just stops. That
happened after two and a half minutes with two people and 13 photos. The page didn't leak. It asked for 40 to 120 MB of new memory a second, mostly
camera pictures that it reads, and Safari only looks for what is no longer needed when a page has grown to about twice its size. So now

- `public/memory.js` gives pictures and masks back as soon as they have been used, instead of leaving them to the garbage collector
- Safari gets the runtime for the CPU alone (15 MB of code instead of 29), and the network's file is handed to the worker, not copied
- canvases and bitmaps of a photo are emptied when its eyes are on the screen, and the picture on the screen has no buffers for depth and smooth edges

`bench/memory.mjs` runs the mirror for minutes and measures its process (`--people 3`: three who come and go, `bench/pair.js` scene `party`). Four
minutes in WebKit, in MB:

| | usually | 90% of the time below | most |
|---|---|---|---|
| one person, before | 657 | 1100 | 1289 |
| one person, now | 631 | 641 | 706 |
| three people, before | 929 | 1294 | 1411 |
| three people, now | 596 | 722 | 824 |

This is WebKit on a computer, without WebGPU. How much an iPhone allows, and how much the page takes there, can't be measured from here. In Chromium
little changed (most: 655, now 644), because it cleans up sooner.

If a page is ended all the same, the next one knows (`public/visit.js`): while the mirror is on the screen it keeps a note in the tab's own storage, with
numbers only, and takes it back when the page is closed, reloaded or put in the background. If the note is still there and less than 30 seconds old, the mirror goes on
without the card, and takes less: the network is put away between photos (`?spare=1`), which costs about half a second per photo. If it
happens twice within two minutes, the card is back. The same goes for a page that had to load itself again because the graphics were lost. The log has `stopped` in
`start`, with how long the last visit was, how many people and photos, and `running` once a minute. `bench/ended.mjs` stops the process the hard way and checks all that.

### Eyebrows

Brows move, the lids of the photo must not take a piece of them along. The mesh only roughly knows where the hair begins: with raised or
drawn-together brows it is off by up to a quarter of the eye's width. So `public/brows.js` looks for it, in the photo once and in the camera picture in
every frame: from the darkest place near the mesh's brow down to where the skin is as light as on the lid, in 15 columns, and one curve through them.

- Above this edge nothing of the photo is used. The skin just below it continues instead, and doesn't count when brightness and color are compared.
- In the camera picture the lids fade out before the real brow begins, and at most 0.12 of the eye's width beyond the photo's edge: there the camera
  shows better skin. The open eye stays covered in any case, even if the brow hangs down to it.
- Where a hand is in front, the edge moves along with the mesh.

`bench/brows.py OUT FACE.jpg ...` moves the brows of test faces up, down and together, `bench/brows.mjs OUT` lets them do that in front of the page (or takes
the photo that way and relaxes them) and counts dark strips above the lids that the camera doesn't have, and how much of the real brow is covered. Eight synthetic people
pass all 48 moves, but did before as well: in moved pictures the mesh follows the hair too closely. On real recordings, where the skin folds as well, the strips went from 3.3-9.9% of the eye's width squared to 0.2-2.4%, most of that creases of the lid. What is
left: a photo taken with a hard frown in dim light is a little too dark at the inner corner once the brows are up (4.7-5.8, was 10). It takes 0.25 ms per frame on a desktop.

### When the light changes

The composite matches the lids to the brightness and color of the skin around them. What it can't do is move the shading: somebody
who turns from a dim room towards a window has light from one side, and lids from a photo without it. So up to 15 times a second
(at least 5, so that it takes no more than 2% of the device's time) `public/light.js` compares twelve spots on the forehead, the cheeks and the nose with the same spots in the photo, in stops.
If they are spread differently (0.35), or all much brighter (0.65) or much darker (1.8), for half a second without changing further, there is
a new photo, under the same conditions as the first one but without a hint or a time limit. The old lids stay until the new ones are
ready, and turn into them within 0.35 s: the finished picture with the new photo is laid over the finished picture with the old one,
so the open eyes never show. The last two photos are kept. If one of them
fits the light much better, it is back within half a second: that needs no steady light, no still head and no work. After each photo there is a
pause of 2.5 s, longer with every other photo in the last minute. The work on the new photo is cut into small steps with a frame of the mirror between them.

`bench/light.mjs DIR` puts people in other light in front of the page (`&light=FILE&at=6&within=0.3&back=12` with a test person) and says when
there was a new photo, and for how long the picture stood still. With eight synthetic people, four of them with very dark
skin: light from the left, the right and the front gave a new photo every time, 2 to 3 s after the change, light from above in 6 of 8. Softer, half as
much, slightly more or warmer light never did, nor did a flickering room or a passing shadow (`test/light.test.mjs`). The old photo was back each time the light was, after 0.5 s. The picture stood still
for 0.1 s at most, 0.18 s before the work was cut up. One look at the light takes 0.4 ms, 1.8 ms on a CPU four times as slow.

### Two people

When a second person comes, the mirror closes the eyes of both, if the device has the time for it. `Company` in `public/people.js`
decides that. With one person the page runs the same code as before and only looks around after a picture is on the screen, up to five
times a second and for no more than 3% of the time, 10% in the first 10 s and in the 30 s after somebody has left: MediaPipe's small face
detector, on the CPU, takes 2 to 4 ms. Two people take 1.1 to 1.6 times as long as one on computers and about twice as long on an iPhone, so a
device that needs more than about 34 ms for one doesn't try, unless it was fast enough for two a moment ago. If two turn out to take more than 62 ms for 2 s,
the eyes of the second one fade out, the first one keeps theirs, and the next attempt is 30 s later, then 2 min. After 3 s alone the
mirror is for one again. `?people=1` turns all of this off, `?people=2` is always for two, however slow.

Each of the two has their own photo, tracking and mesh, and `Crowd` decides who is who: by where they were, how large they are, and how light and dark is
spread over the face. Somebody else's eyes would be the worst mistake, so when it is not clear, for example while two faces cross, a
person has their own open eyes for a moment. Whoever is in front is drawn last, and nothing of the other one is painted on their face.
Whoever leaves and comes back within a minute gets their own closed eyes again at once, if two pictures in a row are more like them than any two
of 4,095 pairs of different synthetic people are, and a new photo replaces them about a second later in any case. In the meantime the page keeps the lids
and the comparison values in its memory, nowhere else. With another expression or in other light that is often not so; then they wait for a new photo
like everybody else, a little more than a second. A third person keeps their eyes open until there is room.

The same comparison of faces helps with one person: if somebody else steps into the place of the first one without a gap, they no longer keep
the eyes of the one before. It only counts for a face that is all in the picture and looks the same way as in the photo, without a hand in front of it, and it is stricter after the
face has jumped or was gone for half a second. If there is a doubt then, a new photo is faded in over the eyes that are there: that is so for 97% of 4,095 pairs
of synthetic people (89% of the 66 pairs of light-haired people), and nobody notices when it was the same person after all.

`bench/people.mjs` lets two or three synthetic people cross, stand behind each other, leave and come back, take each other's place, and counts the pictures in
which somebody has the wrong eyes: none in most scenes. When two people swap places from one frame to the next, or somebody walks in right in front of
the first one, it can take up to 0.5 s. When one takes the place of the other without a gap, nothing was wrong in 13 of 18 runs, and in the others
it took up to 1.9 s.
`bench/soon.mjs` measures how long everybody waits, on a computer slowed down to the speed of a phone (20 pictures per second with two people): two who
are there from the start get their closed eyes 1.1 to 1.4 s apart, somebody who joins later has them after about 1.6 s, and somebody who comes back, after 2 or 6 s,
after 0.3 to 0.5 s. Before, all of this took 2 to 3 s on a computer that is a little faster, and 5 s and more, or never ended, at this speed. After crossing behind somebody it takes about 0.4 s. Somebody who looks out from behind
the other with one eye keeps it open.

### Every frame

A camera frame is drawn once its own landmarks and its own hand mask are in, never with those of an earlier frame. Until
then the screen keeps the last finished one. So a slow device shows fewer frames, not eyes or hands in the wrong place.

MediaPipe finds the face. After that the two models that run on every frame, landmarks and segmenter, run on WebGPU
(`public/gpu.js`): the same model files, through Google's LiteRT.js, about 2.5 MB more to download once. WebGPU takes over
as soon as it puts the landmarks of a live frame where MediaPipe does. Without WebGPU, or when it stops working, MediaPipe
runs both models with WebGL: the same picture, but nearly twice the time per frame. `?gpu=0` forces that, for comparison.

Over twelve scenes of the live benchmark (`&bench=260`, moving and turning faces, hands in front) the eyes are 1.3 px off on
average with WebGPU and 1.6 px with MediaPipe, on a 1280 x 720 picture, and both find 99.8% of the hand or more.

### Hand occlusion

The closed eyes are drawn, and colours sampled for the blend, only on pixels labelled face skin, so hands, hair, glasses
frames and objects all stay in front. Body skin + clothes (a hand or sleeve) separately tells the tracker which points
are covered. Two square crops around the eyes are segmented for every frame. Either can protect a hand or sleeve. The mirror
averages other non-face predictions to reduce false positives from sharp shadows. In almost no light (the face at most 24 of 255 bright) the wide crop takes very
dark skin for background, and then a crop counts less the less face it sees in the middle of the face (`trust` in `public/clear.js`): 4 of 38
people with very dark skin got no closed eyes there, or after 4 to 10 s, and none of 37 with light skin. Now all 75 do, 74 within 1 s and the darkest picture after 1 to 7 s. The wide crop (3.2x the eye band's width) shows the model the whole hand and arm. Without
that it calls a finger face skin, above all when motion blurs it. The tight one (1.6x) keeps the edges sharp. On generated
photos of people holding a finger over one eye, degraded with blur, motion and dim light, the tight crop alone finds 70% of
the finger, the wide one 77%, both 83%. In the live benchmark (`&hand=point`, a pointing hand in the face's own skin colour)
the finger found goes from 96.9-99.6% to 99.5-99.9%. `&occwide=0` turns the wide crop off.
Hair and glasses count as "not hand" there, so recall is the number to compare, not precision or IoU.

`bench/occlusion.html` composites real hand photos onto the synthetic faces and scores occluder masks against the
known hand, inside the eye region: multiclass segmenter (body skin + clothes) IoU 0.82 / recall 0.93 / no false
positives on clean faces, vs 0.41 for a polygon built from the hand landmarker. Both crops take ~8 ms per frame with WebGPU on
a laptop, ~20 ms with MediaPipe. A hand over the face keeps the generated image for 10 s instead of 2 s so covering your eyes doesn't trigger a new edit.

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
  measurements the pose coasts briefly, then holds. A large relocation
  requires two agreeing detections and clears the motion predictor.
  The tracker refreshes both mask crops when it makes that correction.
- The renderer retains the fused pose on display refreshes between camera
  frames. The overlay fades after 1.5 seconds without a detection or a
  reliable lock (adjust with `&hold=` in milliseconds). While hands are
  still visible the tracker keeps matching the clean reference through
  the grace period, even if the overlay has faded out.
- A face right in front of the camera is lost by the detector while it is still in the picture, often with the eyes or the chin outside. Flow then takes
  whatever it can hold on to on the visible part of the face, in a smaller picture the larger the face is, and moves the head with it: sideways, in size, in
  tilt, and in space when it turns, from the last picture in which that worked, up to four pictures back. The landmark model is asked again where flow has the face. With an eye outside the picture it squeezes the whole face into
  the visible part, so a result that disagrees with flow about the eyes doesn't count. If there is nothing to hold on to, the closed eyes fade out
  within 0.1 s instead of standing still. `bench/near.mjs` brings a test face closer until it is lost, moves it and takes it back.
- A hand that hides the whole face can take the pose along, and in dim light the detector and the
  landmark model often miss a dark face that is still half covered. While no landmarks are found, the tracker therefore also compares
  the clean reference where the head was last seen, and around there, one place per frame (`&search=0` turns it off).
- Each eye learns a small grayscale template in coordinates aligned to its
  corners. Learning pauses when a hand enters that eye's patch. Local
  normalized correlation and mask history soften false positives without
  modifying the hand mask used for pose estimation. When landmarks and
  motion estimates are weak, a wider search for the eye's vertical
  gradients can recover translation without changing scale or rotation.
- A separate WebGL mask excludes the iris from colour estimation. The
  feather follows the eye corners and the mesh boundary. For a face moving
  into shadow, the renderer scales local contrast using surrounding skin.
  When that skin brightens and loses saturation together, it reduces lash
  contrast to follow the glare.

The tracker can still drift when the whole face is hidden during fast motion.
Speech, strong side lighting and fingers crossing a lid are useful cases to check.
The [paired GNM replay](bench/gnm/README.md) measures these cases against
animated 3D reference lids and depth-tested hand masks.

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

A turned face can have a hidden eye corner that the detector places on the
nose, and the face mesh knows only an average nose. A high nose with deep-set
eyes hides far more of the far eye, a flat one less, so neither a depth test
nor a fixed distance from the ridge finds the edge. `nose.js` looks for it in
the camera picture: 14 rows across the ridge, each a ray that starts on the
nose and stops at the first sharp change (the socket's shadow, lashes, the
eye, the wall), and one arc through all of them. The head's geometry
(landmarks 168 and 197 for the ridge, 193 and 417 for its width) says where
to expect it and takes over where nothing can be seen or a hand is in front.
When in doubt the arc stays on the nose side, because an edge too far out
leaves the eye open. It takes about 0.2 ms per frame on a desktop and 1 ms on
one slowed down four times. Nothing happens within about 7° of straight ahead.

The warp clips the far eye along this arc, and the same boundary excludes the
nose from colour sampling. The flat mesh also lets some of the photo's nose
come out beyond the real one, so past the inner corner the skin next to it
continues instead.

`bench/gnm/nose.py` measures this on 3D heads with known edges, five of them
with higher or flatter noses and deeper eyes (`bench/gnm/noses.json`):

| 11 heads | Fixed line | Arc |
| --- | ---: | ---: |
| Median distance from the true edge, high noses (% of the eye distance) | 1.6-6.5 | 0.7-1.2 |
| Opacity on the nose right before the edge, highest noses | 52% | 15-16% |
| Open far eye that shows through, all heads | 3.5% | 1.9% |

Use `&selfocc=0` for comparison or `&motion=turn&turnyaw=0.5&demoz=1.8`
with a demo portrait to exaggerate depth.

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

Mirror controls are hidden by default: **double-tap the bottom right corner** (or press `h`) to show them, `?ui=1` to start with them shown.
**Double-tap the top left corner** for the live camera in a small picture, like your own in a video call. It is drawn with the mirror, from the
same camera frame, so the two always show the same moment. With a mouse, double-click instead.
Keys: space = capture now, r = reset, d = cycle debug view (`?view=occlusion` shows the hand mask), f = fullscreen.
Demo params: `&lat=4800` simulated edit latency, `&motion=still|fast|turn`, `&occlusion=0`.
`node bench/jumps.mjs` swings the camera around like a phone in the hand, with motion blur, rolling shutter and 17 or 30 frames a second. The
optical flow loses the face then, and the face model finds it in the same frame. Since a rule against phantom faces in a hand no longer applies without a hand, the
eyes are as exact on the way as the model itself: usually within 5% of the eye distance, 6% in the worst twentieth of the frames. Before, they
could be left behind by more than the whole eye distance for as long as a very fast swing lasted.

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
node bench/replay.mjs test-videos/example.mov --local --at 0.5 --run before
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

## Profile a phone

Time every stage of the mirror on the device that runs it:

```sh
node bench/profile.mjs                      # https on port 8443: open this computer's address on the phone, tap BEGIN
npx playwright install webkit               # once, for the next line
node bench/profile.mjs --browser webkit     # the same on this computer, with a synthetic face (or chromium)
```

The page is the real app with `bench/profile-browser.js` appended to `mirror.js`. It times the mirror as it is, then with
both models on MediaPipe: once with the hand crops taking turns, as they did before WebGPU, and once with both in every
frame. It also counts frames drawn with results from another frame, and checks that WebGPU and MediaPipe agree on that
device. Hold the phone up for about a minute, until the page says to put it down. The "edit" is the visitor's own photo,
unedited, so the eyes stay open, nothing goes to an image model and no picture leaves the phone. Timings are printed and
saved in `data/profile/`, which is ignored.

The page `/measure` of the site does the same for two people without any setup: only timings are sent (`lib/measure.js`), to `measure/` in the R2 bucket
and not to the visitors' log. With `?people=2` on the address (or `--query people=2`) it measures one person, then two, then one again, with the real network. The second
person is made up and painted into the camera picture, so one person is enough to try it.

Heat, Low Power Mode and other apps change the speed from run to run, so compare versions within one run. A screen at
30 Hz in the results means Low Power Mode. `?seconds=20` on the address (or `--query seconds=20`) measures for longer.
The synthetic face on this computer arrives with the screen's refresh, so compare its milliseconds, not its fps.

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

This applies to `?api=true` only; by default there is nothing to keep. Every crop sent to the image API is kept with the edit that came back (or the error), plus a small `meta.json`:
time, model, capture type, API time, token usage, country, whether the browser disconnected, and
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

The viewer opens on **User-submitted**. Its counts and timing statistics follow the current filters.
For analysis, request `/api/pairs?kind=user-submitted` on the private console. Omit the filter for all
rows or use `?kind=testing` for **Testing only**.

- `user-submitted` covers interactive camera captures on the live site, including retries and recaptures.
- `testing` covers demos, benchmarks, browser automation, debug mode, local development and unmarked
  API calls. **Use `/?test=1` for manual tests on the live site.** This tags every capture in that tab
  while the flag is present. A regular camera visit without a test signal looks like a submission.

Capture type is independent of request status. A disconnected request may belong to either group.

### Investigating a missing overlay

Each archive row represents an edit request. A disconnected request can still produce an archived result.
New captures include a random ID for the current page, the attempt number and the trigger. A reload gets
a new ID. The private viewer shows the first eight characters and the full ID is in the metadata.

With the same credentials as the console and Workers Logs read access, run
`node scripts/trace.mjs <edit-id>` for a recent edit. Append a UTC date in `YYYY-MM-DD` format for an
older one. A full page ID also works. Reports are best effort and expire with the Worker logs.

Follow `response` (HTTP status), `body` (bytes received), `installed` (texture and landmark checks),
and `reveal` (first unblurred frame). An error includes the stage where it happened. Up to three
`render` events per edit give the overlay amount, occlusion mask and WebGL status. Each eye's
`Delta` is the mean absolute RGB difference between a small area of the rendered frame and the
matching camera pixels. A nonzero value shows that pixels changed. It cannot establish that the
eyelids were correctly placed or that the display presented the frame. The reports contain no
images, face coordinates, free-form exception messages or persistent browser identifiers.

## Layout

- `lib/providers.js`: model table and the OpenRouter / OpenAI / Gemini edit calls (runtime agnostic; keys passed in)
- `providers.mjs`, `server.mjs`: local Node server (loads `.env`)
- `worker/index.js`, `wrangler.jsonc`: Cloudflare deployment
- `lib/archive.js`: pair ids and metadata for the edit archive; `console/`: the local archive viewer
- `public/mirror.js`: capture state machine, mesh warp, masked blur, clone composite
- `public/debug.js`: the debug page
- `public/flow.js`: pyramidal Lucas-Kanade + fused optical-flow/detector tracker
- `public/face.js`: MediaPipe loaders (face landmarker, occlusion segmenter) and the "stable" landmark sets (eyelids excluded)
- `public/gpu.js`: the same two models on WebGPU
- `public/photo.js`: which frame becomes the photo; `public/light.js`: when the light has changed so much that it takes another one
- `public/people.js`: who is who, with two people
- `public/brows.js`, `public/nose.js`: where the lids end at the eyebrows, and behind the nose
- `public/eyelids.js`, `public/eyelids-worker.js`: the network that closes the eyes, on WebGPU or beside the page on the CPU
- `bench/`: latency benchmark + results, synthetic test faces, hand cutouts, occlusion comparison page, phone profiler
