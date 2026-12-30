# avatar-narrator

Turn a script (or voice recording), a stylized portrait, and a background video into a polished picture-in-picture narrated video with a talking avatar in an antique-gold medallion — **rendered locally on your own hardware using open-source tools, with no cloud voice or video APIs.**

- **10-minute walkthrough video (narrated by this pipeline):** [Watch on YouTube](https://youtu.be/PrJi29ZeeNY)
- **Full engineering write-up & failure postmortem:** [How we built a local open-source AI avatar](https://h0bb3.github.io/log/2026/12/20/local-open-source-ai-avatar.html)

```
script.txt ─▶ Chatterbox Multilingual (zero-shot voice clone)
           ─▶ Ditto PyTorch (LivePortrait motion-space portrait animation)
           ─▶ MediaPipe + CIE Lab mouth_fix (245-line CPU inner-mouth & teeth pass)
           ─▶ FFmpeg (gold medallion, sidechain ducking & 48 kHz stereo master)

narration.wav ─▶ Whisper large-v3-turbo (scripts/asr_check.py: a separate QA step you run yourself)
```

`./narrate` runs the first four stages. Whisper is not part of that command: `scripts/asr_check.py` transcribes a finished narration and reports the detected language and word error rate. The per-sentence word-timestamp scoring and tail trim used for the 10-minute video are described in [WORKFLOW.md](WORKFLOW.md), but those production scripts are not in this repository.

## Why This Stack?

The design goal was simple: *"It is totally fine if it looks AI-generated — just do not make it ugly."*

Rather than chasing uncanny photorealism with slow full-frame video diffusion, `avatar-narrator` works best with a **stylized or painted portrait** (for example, an oil painting):

| Tool | License | Role |
|---|---|---|
| [Chatterbox Multilingual](https://huggingface.co/ResembleAI/chatterbox) | MIT | Zero-shot English voice cloning from a 30–60 s reference recording (`cfg_weight=0.65`, `exaggeration=0.40`) |
| [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | MIT | Transcription QA with `faster-whisper` (`scripts/asr_check.py`: language + word error rate). The long video also used word-level timestamps to catch extra trailing words and hallucinated non-speech sounds; see WORKFLOW.md |
| [Ditto TalkingHead](https://github.com/antgroup/ditto-talkinghead) | Apache-2.0 (its bundled InsightFace models: non-commercial research only, see Quickstart step 0) | Audio-driven head motion, blinks, and lip-sync directly in LivePortrait motion space — preserves brushwork |
| [MediaPipe Face Landmarker](https://github.com/google-ai-edge/mediapipe) + CIE Lab (`narrator/mouth_fix.py`) | Apache-2.0 (MediaPipe) + MIT (wrapper) | 245-line CPU inner-mouth pass that fixes Ditto's yellowed open-vowel teeth inside a feathered 20-point inner-lip mask — no diffusion repaint |
| [FFmpeg](https://ffmpeg.org/legal.html) | GPL/LGPL | Antique-gold beveled medallion overlay, dynamic sidechain ducking, two-pass loudness mastering (`-15.4 LUFS` / `-1.3 dBTP`, 48 kHz stereo AAC) |

## Quickstart

Every command below was run in order on an empty clone on 2026-12-30, on the AMD machine named in step 1. What was not re-run is marked as such.

### 0. What you need first

Nothing here needs an account, a token or a payment. The model weights are downloaded for you by `scripts/setup.sh`.

**Hardware.** A Linux machine with a GPU that PyTorch can use: Ditto peaked at 7.1–8.2 GB of GPU memory in our runs, so an 8 GB card is borderline.

- **AMD (tested):** Ryzen AI Max+ 395 / Radeon 8060S (gfx1151) with PyTorch's ROCm 7.2 build. The test machine also has ROCm installed system-wide, so we have not confirmed that the PyTorch wheel alone is enough.
- **NVIDIA (not re-tested):** the `cu130` install line below resolves to `torch 2.14.1+cu130`, but nobody has walked this Quickstart from an empty clone on an NVIDIA card. The RTX 4050 figures under *Measured Performance* come from the original development setup.

**Tools on `PATH`:** `git`, `ffmpeg`, `ffprobe`, [`uv`](https://docs.astral.sh/uv/getting-started/installation/), `python3` (any version, only for the launcher; `uv` fetches Python 3.12 for the virtual environments) and a C compiler such as `gcc` (Ditto compiles a small Cython extension on its first run). On Debian/Ubuntu:

```bash
sudo apt install git ffmpeg build-essential
```

(That line was not run in the test: the machine already had the packages.)

**Disk and download.** About 12 GB is downloaded and about 23 GB of disk is used. On our connection a full install took 33 and 51 minutes in two runs, nearly all of it download.

| What | Size | Lands in | License |
|---|---|---|---|
| PyTorch (ROCm build) and the other Python packages, in three virtual environments | 7 GB download (PyTorch alone is 5.8 GB), 18 GB on disk | `.venv`, `.venv-tts`, `.venv-asr` and uv's cache | BSD-style (PyTorch) and others |
| [Ditto weights](https://huggingface.co/digital-avatar/ditto-talkinghead) | 2.2 GB | `models/ditto/` | Apache-2.0, code and weights repository alike. The weights include InsightFace's face-detection and landmark models, which [InsightFace](https://github.com/deepinsight/insightface#license) releases for non-commercial research only: check before commercial use |
| [Chatterbox weights](https://huggingface.co/ResembleAI/chatterbox) | 3.0 GB | Hugging Face cache (`~/.cache/huggingface`) | MIT |
| [Whisper large-v3-turbo, CTranslate2 conversion](https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo) | 1.6 GB | Hugging Face cache, only when you first run `scripts/asr_check.py` | MIT |

**Your own material, for later.** A portrait, a 30–60 s voice recording and a background video. None of it is needed for the first render: the repo ships a public-domain portrait (`examples/portrait.jpg`), Chatterbox has a built-in voice, and step 3 makes a background with `ffmpeg`.

### 1. Install (3 isolated virtual environments)

Chatterbox (pins `torch==2.6`, so it is installed without its dependencies; `s3tokenizer==0.2.0`), Ditto with MediaPipe (`mediapipe==0.10.21`, which needs `numpy < 2` and Python 3.12) and `faster-whisper` have conflicting dependency pins, so `scripts/setup.sh` creates one venv per stage (`.venv`, `.venv-tts`, `.venv-asr`):

```bash
# AMD ROCm 7.2 (default, tested on Ryzen AI Max+ 395 / Radeon 8060S gfx1151)
WITH_LATENTSYNC=0 scripts/setup.sh
```

```bash
# NVIDIA CUDA (not re-tested, see step 0)
WITH_LATENTSYNC=0 TORCH_INDEX=https://download.pytorch.org/whl/cu130 scripts/setup.sh
```

The script is idempotent: if a download breaks, run it again. It can sit for many minutes on the PyTorch wheel without printing anything. `WITH_LATENTSYNC=0` leaves out the optional LatentSync stage (`--lipsync latentsync`), which was not part of the 2026-12-30 re-run.

### 2. Check the install

```bash
scripts/smoke_test.sh
```

It checks the tools, the three environments, that PyTorch sees the GPU and that the weights are there, then renders a five-second clip to `out/smoke/smoke.mp4` with the bundled portrait and the built-in voice (or your own `assets/voices/voice.wav`, once you have one). It took 2–3 minutes on the test machine and ends with `PASSED` or a list of what failed. `scripts/smoke_test.sh --checks` skips the render.

### 3. Render a first narrated video

Make a 30-second background (or use any video of your own):

```bash
ffmpeg -f lavfi -i "testsrc2=size=1920x1080:rate=30:duration=30" -f lavfi -i "sine=frequency=220:duration=30" -c:v libx264 -pix_fmt yuv420p -c:a aac background.mp4
```

Render the sample script with the bundled portrait and the built-in voice:

```bash
./narrate --script examples/sample_script.txt --video background.mp4 --image examples/portrait.jpg -o out/demo.mp4
```

The result is `out/demo.mp4`; the narration, the bare avatar clip and `timings.json` are in `out/demo/`. With the built-in voice the sample script gave 15 s of narration and took 5 minutes to render on the test machine.

What you will see on the way, all harmless:

- `(null): No such file or directory` when PyTorch's ROCm build starts.
- `Specified provider 'CUDAExecutionProvider' is not in available provider names`: Ditto's small helper models (face detection, landmarks, HuBERT) run on the CPU through ONNX Runtime. The heavy networks run on the GPU.
- A C compiler run and NumPy deprecation warnings on the very first render, when Ditto builds its Cython extension into `~/.pyxbld`.

`./narrate` sets `MIOPEN_FIND_MODE=FAST` unless you set it yourself. On AMD ROCm this avoids long MIOpen convolution kernel searches; on NVIDIA it does nothing.

To check that the narration says what the script says (the first run downloads Whisper, 1.6 GB):

```bash
.venv-asr/bin/python scripts/asr_check.py out/demo/narration.wav
```

For our render it printed `detected=en p=1.00 WER=0.03`. For another script, pass `--ref your_script.txt`.

### 4. Use your own voice and portrait

Record 30–60 seconds of relaxed English speech in a quiet room (e.g., on your phone), then normalize it to a clean 24 kHz mono reference WAV:

```bash
.venv/bin/python scripts/prepare_voice.py recording.m4a assets/voices/voice.wav
```

Place your portrait at `assets/portrait.png` (see `assets/README.md`). Both locations are gitignored, as are `*.wav`, `*.m4a`, `*.mp3` and `*.mp4`, so your voice and face stay out of commits. Clone only voices you have the right to use.

These two paths are the defaults, so from here on the command is:

```bash
./narrate --script examples/sample_script.txt --video background.mp4 -o out/demo.mp4
```

You can also skip TTS and drive the avatar from an existing recording:

```bash
./narrate --audio narration.wav --video background.mp4 -o out/demo.mp4
```

### Useful flags

| Flag | Default | Purpose |
|---|---|---|
| `--corner` | `br` | Corner placement (`br`, `bl`, `tr`, `tl`) |
| `--size` | `0.30` | Medallion diameter as a fraction of the shorter video edge |
| `--crop CX CY SIDE` | `0.495 0.41 0.68` | Normalized face crop inside Ditto's frame (for closer portraits, try `0.50 0.50 0.98`) |
| `--ring-style` | `gold` | `gold` (beveled antique-gold medallion + inner vignette + drop shadow) or `flat` |
| `--image` | `assets/portrait.png` | Portrait to animate |
| `--voice-ref` | `assets/voices/voice.wav` if it exists, else Chatterbox's built-in voice | Reference recording for voice cloning |
| `--seed` | `3` | Chatterbox TTS seed (change if a take has artifacts) |
| `--steps` | `50` | Ditto diffusion sampling steps |
| `--start` | `0` | Start offset in the background video, seconds |
| `--label` | none | Burnt-in label next to the medallion, e.g. `AI avatar` |
| `--workdir` | the output path without `.mp4` | Where narration, avatar clip and `timings.json` go |
| `--no-mouth-fix` | off | Skip `narrator/mouth_fix.py` inner-mouth teeth refinement |
| `--lipsync` | `none` | Optional `latentsync` lower-face diffusion pass (slow, ~18 GB GPU memory) |

## Measured Performance

Benchmarked on two real Linux machines (never mixing VRAM and speed across machines):

| Stage | Laptop (RTX 4050, 6 GB) | Shared AMD Box (Ryzen AI Max+ 395, 128 GB unified) |
|---|---|---|
| Chatterbox TTS | — | ~3.4–4.6 min / video min (+18–35 s model load) |
| Ditto animation | 6.4–7.1 min / video min (1.5 GB VRAM) | ~9.9–10 min / video min (7.2–8.2 GB peak) |
| `mouth_fix.py` (CPU) | ~7 s per 24 s clip | ~35–40 s per 90 s chapter |
| Optional LatentSync 1.6 | Does not fit (~18 GB needed) | +46 min / video min |
| FFmpeg compositing (CPU) | ~2.5 min / video min | — |

### Re-run from an empty clone, 2026-12-30

Same AMD box, this time following the Quickstart above from an empty clone. Another user's LLM server kept the GPU at 80–100 % during the runs, so these are shared-machine figures, and the clips were short (15–18 s of narration), where start-up cost weighs more than in the longer chapters measured above.

| Stage | Measured | Compared with the table above |
|---|---|---|
| `scripts/setup.sh` | 33 and 51 min from nothing (two runs), 11.5 min with a warm uv package cache | not measured before |
| Chatterbox TTS | 3.8–3.9 min / video min (+11–29 s model load) | within range |
| Ditto animation | 12.8–13.5 min / video min, 7.1–7.3 GB peak | about 30 % slower; memory within range |
| `mouth_fix.py` (CPU) | 6.7–10.0 s per 15–18 s clip | about 20 % slower per second of video |
| FFmpeg compositing (CPU) | 4.9–6.7 s per 15–18 s clip (0.3–0.4 min / video min), 1080p test-pattern background | no earlier AMD figure |
| Whole `./narrate` run | 297–365 s for 14.7–18.1 s of narration (20 min / video min) | not measured before |
| `scripts/smoke_test.sh` | 2–3 min | new |

We could not get the GPU to ourselves, so we do not know whether the ~10 min / video min Ditto figure reproduces on an idle machine.

## Hard-Won Production Notes

See [WORKFLOW.md](WORKFLOW.md) for the full long-form (~10-minute documentary) production playbook, including:
- **Neural TTS sound-effect hallucinations:** Chatterbox occasionally invents non-speech sounds (bass horns, synth chimes) after finishing a sentence that plain Whisper WER completely misses. Use Whisper `word_timestamps=True`, conditional tail trimming (`last_word.end + 0.16 s` with a 35 ms raised-cosine fade), and always audition takes by ear.
- **Opening lead-in pads:** Insert `0.65 s` of silence before Chapter 1 (`0.30 s` before subsequent chapters) so fade-ins never clip the first syllable.
- **FFmpeg filtergraph pitfalls:**
  - Always use `alimiter=limit=0.85:level=false` (without `level=false`, FFmpeg auto-normalizes peaks up to `0 dBFS`).
  - Always pass `-loop 1` and `:shortest=1` on single-frame PNG masks/rings and normalize every B-roll segment to uniform `bt709` + `setsar=1`, or mid-stream metadata changes can starve single-frame PNGs and drop the circle mask.
  - Use `tpad=stop_mode=clone` instead of `-stream_loop 1` to avoid 2-frame wraparound flashes at chapter boundaries.
  - Re-encode concatenated chapter audio in a single continuous 48 kHz AAC pass with `aresample=async=1:first_pts=0`.
- **Synthetic content disclosure:** When uploading videos made with a cloned voice and AI-animated avatar to YouTube, mark **Altered or synthetic content = Yes** in YouTube Studio and add a brief disclosure in the description.

## Core Layout

- `narrator/tts.py` — Chatterbox Multilingual zero-shot English TTS, sentence splitting, micro-fades, and pronunciation lexicon
- `narrator/animate.py` — Ditto PyTorch wrapper with chin-pitch calibration, subtle happy-expression blending, speech-aware pause blinking, and `+1 frame` (`40 ms`) audio lead
- `narrator/mouth_fix.py` — 245-line CPU MediaPipe 20-point inner-lip tracker + feathered CIE Lab teeth/cavity refinement
- `narrator/compose.py` — Medallion ring/mask generator, two-pass loudness & dynamic sidechain audio mixer, and FFmpeg video compositor
- `narrator/pipeline.py` & `narrate` — End-to-end single-command CLI orchestrator
- `scripts/setup.sh`, `scripts/smoke_test.sh`, `scripts/prepare_voice.py`, `scripts/asr_check.py`, `scripts/analyze_demo.py` — Setup, install check with a five-second render, voice prep, Whisper QA, and frame/lip-sync inspection utilities
- `examples/sample_script.txt`, `examples/portrait.jpg` — Sample narration and a public-domain test portrait (see `examples/README.md`)

## License

The wrapper code in this repository is released under the [MIT License](LICENSE). Third-party models and tools (Chatterbox, Whisper, Ditto, MediaPipe, FFmpeg, optional LatentSync) retain their respective licenses.
