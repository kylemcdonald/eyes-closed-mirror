#!/usr/bin/env bash
set -eu
export OPENBLAS_NUM_THREADS=1
exec uv run --python 3.12 --with numpy --with scipy --with moderngl --with opencv-python-headless --with pillow python "$@"
