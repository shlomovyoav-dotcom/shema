#!/usr/bin/env bash
# Install Shema's deep tier: Demucs stem separation, Basic Pitch polyphonic
# transcription (ONNX backend, no TensorFlow), torchcrepe pitch tracking,
# CLAP semantic hearing, faster-whisper lyrics.
#
# Run it from Shema's folder. As a Claude plugin that is
#   ~/.claude/plugins/cache/shema/shema/<version>/install-deep.sh
# and it has to be run again after the plugin updates to a new version.
set -euo pipefail
cd "$(dirname "$0")"

# The plugin's environment is made by uv and has no pip of its own, so install
# through uv when it is there. PIP=... still chooses a pip by hand.
if [ -z "${PIP:-}" ] && command -v uv >/dev/null 2>&1; then
  [ -x .venv/bin/python ] || uv sync --frozen
  install() { uv pip install --python .venv/bin/python "$@"; }
else
  PIP="${PIP:-.venv/bin/pip}"
  if [ ! -x "$PIP" ]; then
    echo "No uv on PATH and no pip at $PIP. Install uv (https://docs.astral.sh/uv/) or set PIP=/path/to/pip." >&2
    exit 1
  fi
  install() { "$PIP" install "$@"; }
fi

install -r requirements-deep.txt
# basic-pitch pins tensorflow<2.15.1 which has no Python 3.12 wheels; the
# bundled ONNX model works fine without it, so skip its dependency resolution.
install --no-deps basic-pitch

echo "Deep tier installed. Restart Claude, then verify with:"
echo "  .venv/bin/python -c 'from basic_pitch.inference import Model; from basic_pitch import ICASSP_2022_MODEL_PATH; Model(ICASSP_2022_MODEL_PATH); print(\"OK\")'"
