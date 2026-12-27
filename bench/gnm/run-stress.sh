#!/usr/bin/env bash
# Reuse the neutral calibration, trajectory, UV samples and masks from run.sh.
set -euo pipefail
root=data/gnm
python_cmd=bench/gnm/python.sh
base=${GNM_BASE:-f5e6cf5a97e0d844d7d51182c6395d8622880436}
before="$root/public-$(git rev-parse --verify "$base^{commit}")"
mapfile -t ids < <(node -p "Object.keys(require('./bench/gnm/heads.json')).join('\\n')")
for id in "${ids[@]}"; do
  if [[ ! -f "$root/$id/visible.npz" || ! -f "$root/$id/masks.npz" || ! -f "data/replay/gnm$id.mp4/before.mapping.json" ]]; then
    echo "Missing neutral trajectory or reference for $id. Run bench/gnm/run.sh first." >&2
    exit 1
  fi
done
if [[ $# == 1 && $1 == --generate ]]; then
  if [[ ! -f "$root/stress/hand.png" ]]; then
    "$python_cmd" bench/gnm/hand.py
    node bench/gnm/hand-texture.mjs
  fi
elif [[ $# != 0 ]]; then
  echo "Use bench/gnm/run-stress.sh [--generate]" >&2
  exit 2
fi
if [[ ! -f "$root/stress/hand.png" ]]; then
  echo "Use --generate to create the hand texture with MAI." >&2
  exit 1
fi
mkdir -p "$before"
git archive "$base" public/index.html public/mirror.js public/flow.js public/face.js | tar -x -C "$before" --strip-components=1
"$python_cmd" bench/gnm/stress.py
for id in "${ids[@]}"; do
  file="$root/stress/$id/gnm-stress-$id.mp4"
  replay=(node bench/replay.mjs "$file" --geometry --model mai-image-2.7-flash)
  REPLAY_PUBLIC="$before" "${replay[@]}" --run old
  REPLAY_PUBLIC=public "${replay[@]}" --run updated
done
for run in old updated; do "$python_cmd" bench/gnm/measure.py --stress "$run"; done
"$python_cmd" bench/gnm/review.py --stress old updated
