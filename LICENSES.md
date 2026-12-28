# Third-party software

Shema's own code is under the LICENSE file. It installs these packages, and contains none of them:

| Package | License |
|---|---|
| numpy, scipy, soundfile, fastapi's starlette, uvicorn | BSD |
| librosa | ISC |
| mcp, mido, pyloudnorm | MIT |
| yt-dlp | Unlicense. Off unless you set `SHEMA_ALLOW_DOWNLOAD=1` |
| soxr (through librosa) | LGPL-2.1-or-later, installed unmodified |
| certifi | MPL-2.0, installed unmodified |

Optional extras you install yourself with `install-deep.sh`: torch, torchaudio (BSD), demucs, torchcrepe, faster-whisper, onnxruntime, pretty-midi (MIT), basic-pitch, transformers (Apache-2.0), resampy (ISC). Their model weights can have terms of their own. YourMT3+ is GPL-3.0; Shema can call a copy you installed as a separate program and does not include it.

The shared model's starting weights (`shema/shared/base.json`) were fitted on synthetic chords made by `training/shared/make_base.js`. No recording, dataset or published transcription was used.
