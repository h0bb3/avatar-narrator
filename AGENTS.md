# Notes for agents working in this repository

Facts that are not obvious from the code. Keep them current when you change what they describe.

## Checking that the Quickstart still works

- The README Quickstart is meant to work literally from an empty clone. After changing `scripts/setup.sh`, the README or a stage, clone into an empty folder and run the README commands in order; `scripts/smoke_test.sh` is the quick check (install checks plus a five-second render, 2–3 min on the AMD box).
- To test "from nothing" on a machine that already has the weights, point `HF_HOME` (Chatterbox, Whisper) and `UV_CACHE_DIR` (Python packages) at empty folders. Ditto's weights land inside the clone (`models/ditto/`).
- Last full walk-through: 2026-12-30 on the Ryzen AI Max+ 395 / Radeon 8060S box with the ROCm 7.2 wheels. The NVIDIA/CUDA line and the LatentSync stage were not part of it; the README says so, and should keep saying so until someone runs them.
- The test machine's GPU is shared with other users. Timings taken there are shared-machine figures; say so next to any number you add.

## Traps

- **Import MediaPipe before PyTorch.** With `torch` (2.14.1+rocm7.2) imported first, MediaPipe 0.10.21 logs at debug verbosity, about 45 lines per frame. `narrator/animate.py` imports `mediapipe` at the top for that reason. Starting Python with `GLOG_v=0` in the environment also worked; `GLOG_minloglevel` does not help.
- The main venv has `numpy < 2` (MediaPipe 0.10.21 pins it), not NumPy 2.
- Ditto builds a Cython extension with `pyximport` on its first run, so a C compiler is a prerequisite, and it writes to `~/.pyxbld`.
- Installing PyTorch's ROCm wheel (5.8 GB) prints nothing for many minutes while it downloads, and once uv's "resolve" step alone took 17 minutes. It is not hung.
- `examples/portrait.jpg` is a public-domain painting. Never commit a real person's portrait or voice: `assets/portrait.*`, `assets/voices/*` and the audio/video extensions are gitignored for that reason.

## Publishing

This is the owner's own project. Finished and tested work goes to `main` and is pushed without asking first, once a model from another family than the one that did the work has reviewed it, the findings are fixed, and the fixes have been reviewed again.

The limit: the owner's own voice, portrait, photos and face mesh never go into this repository, and neither does any other real person's.
