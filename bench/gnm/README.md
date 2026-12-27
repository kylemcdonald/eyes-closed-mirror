# Paired GNM head replay

This benchmark compares the actual browser mirror at commit `249ae9a` with the current `public/` code. Everything it generates stays under ignored `data/gnm/` and `data/replay/gnmNN.mp4/` paths. The normal app build does not include this benchmark.

## Running it

Run from the repository root with the project's Node dependencies and Playwright Chromium installed. The renderer uses uv, Python 3.12, OpenGL 3.3 via EGL, FFmpeg with libx264rgb, ffprobe, fontconfig and Noto Sans. Reserve about 6 GB of working space. The browser loads MediaPipe and Delaunator over the network.

```sh
# First dataset only. Generates missing synthetic portraits and eye edits via MAI.
REPLAY_VULKAN=1 bench/gnm/run.sh --generate

# Reuse existing pictures, motion clips and reference renders.
REPLAY_VULKAN=1 bench/gnm/run.sh
```

Omit `REPLAY_VULKAN` for Playwright's software renderer. The first run downloads the compact model used by [Google's GNM Head viewer](https://google.github.io/GNM/head/index.html) into the local dataset. See [GNM and its license](https://github.com/google/gnm). The model data is parsed as JSON. The benchmark uses the viewer's first five head identity components, identity-dependent bind joints, a sparse expression basis and four-joint linear blend skinning.

With `--generate`, the existing provider module needs its OpenRouter key. Each missing subject uses two billed MAI-Image-2.7 Flash requests, one for a textured view of a synthetic guide and one for the mirror's actual frontal eye edit. No camera recordings enter these requests. Keep the generated sources, as new generations vary.

`GNM_BASE` selects another compatible baseline git revision. The script refreshes the two browser traces and comparison movies on each run. It caches input clips, masks, edits and ground truth by subject ID. Use a fresh ID or preserve and move the corresponding dataset and replay directories together when changing a subject, camera, rig or motion. The replay checks the clip timestamp and size to reject a stale edit. The comparison expects the baseline to use the same eye landmarks, static texture coordinates and triangle topology interface.

## Construction

1. Render each neutral guide and ask MAI for a matching frontal portrait. Project it into the GNM skin UVs and pad the atlas islands for filtering. The sides blend into an estimate of cheek colour. A single view cannot supply the back of the head.
2. Render 240 lossless 768 × 768 frames per identity at 30 fps. The neck and head share an axis-angle trajectory. Eye joints control gaze and the lower-face expression components add mouth motion. Heads 05 and 06 repeat paths 01 and 04 as checks on new identities.
3. Use the browser's real first-frame face crop, editor prompt, landmark detection, tracker, occlusion mask and compositor. Both versions reuse the same edit. The replay installs it before frame zero, skipping the startup wait.
4. Fit a single similarity transform to landmarks outside the eyes for the reference projection. Bake the edited eye region onto the closed pose. Keep all other materials, pose curves, lighting and camera settings fixed. Eye PC1 is −1 and PC2 is −3.2 bilaterally. Head 06 needs PC1 at −1.25 to seal a small gap during turns. These are reference-render settings only. The evaluator rejects any visible eyeball samples in a closed render.
5. Use depth-tested render attachments to identify the visible eye surface, open eyeball pixels, bridge region and correspondence to the frontal texture. The reference never uses the per-frame mirror warp. The benchmark tests reprojection and blending with a shared edit. It cannot verify what a real person's eyelids would look like or predict performance across the population.

## Reading the output

Open `data/gnm/review/index.html` for an interactive player or watch `comparison.mp4` in the same directory. The four columns show the input, original mirror, updated mirror and 3D reference. The detail windows follow the same projected eye joints. Frame numbers in the page start at 1 and JSON traces start at 0.

- **Placement error** is the mean distance in camera pixels between a visible 3D lid sample and that texture sample projected by the actual mirror triangles. It measures placement before opacity masking. Each eye per frame has equal weight. A tiny sliver of visible skin can therefore contribute a large error.
- **Step error** is the 95th percentile change in the mean 2D error vector for the same eye across adjacent frames, in pixels. It includes changes in which parts of the lid are visible.
- **Coverage** averages final opacity over the visible iris, sclera and pupil, for eyes with at least 20 exposed pixels. Below 50% counts as a low-coverage view. An eye entirely hidden behind the nose is excluded here.
- **Nose overlap** averages opacity on the projected central bridge. **RGB error** is mean absolute channel error against the visible closed-lid render on the 0–255 scale. It includes relighting and replay encoding differences.

For the six cached heads, placement error fell from 7.25 to 5.56 px, RGB error from 23.01 to 16.28, and step error from 1.33 to 1.28 px. Low coverage fell from 196 to 28 of 2,855 views. The remaining low-coverage views are on heads 05 and 06, which were generated after fixing the mirror parameters. The improvement in temporal stability is smaller than the placement improvement. The separate real-video replay remains important for hands, camera noise and fast motion.
