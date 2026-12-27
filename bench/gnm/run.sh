#!/usr/bin/env bash
# From the project root. Only --generate allows a new MAI request.
set -euo pipefail
root=data/gnm
mkdir -p "$root"
base=${GNM_BASE:-249ae9a80605c38c6d1409b30becb5b31ad4da39}
before="$root/public-$(git rev-parse --verify "$base^{commit}")"
mkdir -p "$before"
git archive "$base" public/index.html public/mirror.js public/flow.js public/face.js | tar -x -C "$before" --strip-components=1
python_cmd=bench/gnm/python.sh
model=mai-image-2.7-flash
edit=()
if [[ ${1:-} == --generate ]]; then
  "$python_cmd" bench/gnm/render.py
  node bench/gnm/texture.mjs
  edit=(--edit)
elif [[ $# != 0 ]]; then
  echo "Use bench/gnm/run.sh [--generate]" >&2
  exit 2
fi
for id in $(node -p "Object.keys(require('./bench/gnm/heads.json')).join(' ')"); do
  dir="$root/$id"
  file="$dir/gnm$id.mp4"
  if [[ ! -e "$dir/open.png" && ! -e "$dir/open.jpg" ]]; then
    echo "Missing synthetic texture for $id. Use --generate to create it with MAI." >&2
    exit 1
  fi
  if [[ ! -f "$file" ]]; then "$python_cmd" bench/gnm/sequence.py input "$id"; fi
  if [[ ! -f "$dir/masks.npz" ]]; then "$python_cmd" bench/gnm/sequence.py masks "$id"; fi
  replay=(node bench/replay.mjs "$file" --geometry --at 0 --model "$model")
  REPLAY_PUBLIC="$before" "${replay[@]}" --run before "${edit[@]}"
  if [[ ! -f "$dir/target.mp4" ]]; then "$python_cmd" bench/gnm/sequence.py target "$id"; fi
  REPLAY_PUBLIC=public "${replay[@]}" --run matched
done
for run in before matched; do "$python_cmd" bench/gnm/measure.py "$run"; done
"$python_cmd" bench/gnm/review.py before matched
