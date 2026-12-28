#!/usr/bin/env bash
# Install Shema's deep tier: Demucs stem separation, Basic Pitch polyphonic
# transcription (ONNX backend, no TensorFlow), torchcrepe pitch tracking.
set -euo pipefail
cd "$(dirname "$0")"

PIP="${PIP:-.venv/bin/pip}"

"$PIP" install -r requirements-deep.txt
# basic-pitch pins tensorflow<2.15.1 which has no Python 3.12 wheels; the
# bundled ONNX model works fine without it, so skip its dependency resolution.
"$PIP" install --no-deps basic-pitch

echo "Deep tier installed. Verify with:"
echo "  .venv/bin/python -c 'from basic_pitch.inference import Model; from basic_pitch import ICASSP_2022_MODEL_PATH; Model(ICASSP_2022_MODEL_PATH); print(\"OK\")'"
