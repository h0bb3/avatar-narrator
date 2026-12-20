# avatar-narrator

Turn a script (or voice recording), a stylized portrait, and a background video into a polished picture-in-picture narrated video with a talking avatar in an antique-gold medallion — **rendered locally on your own hardware using open-source tools, with no cloud voice or video APIs.**

- **10-minute walkthrough video (narrated by this pipeline):** [Watch on YouTube](https://youtu.be/PrJi29ZeeNY)
- **Full engineering write-up & failure postmortem:** [How we built a local open-source AI avatar](https://h0bb3.github.io/log/2026/12/20/local-open-source-ai-avatar.html)

```
script.txt ─▶ Chatterbox Multilingual (zero-shot voice clone)
           ─▶ Whisper large-v3-turbo (word-timestamp QA & tail trim)
           ─▶ Ditto PyTorch (LivePortrait motion-space portrait animation)
           ─▶ MediaPipe + CIE Lab mouth_fix (245-line CPU inner-mouth & teeth pass)
           ─▶ FFmpeg (gold medallion, sidechain ducking & 48 kHz stereo master)
```

## Why This Stack?

The design goal was simple: *"It is totally fine if it looks AI-generated — just do not make it ugly."*

Rather than chasing uncanny photorealism with slow full-frame video diffusion, `avatar-narrator` works best with a **stylized or painted portrait** (for example, an oil painting):

| Tool | License | Role |
|---|---|---|
| [Chatterbox Multilingual](https://huggingface.co/ResembleAI/chatterbox) | MIT | Zero-shot English voice cloning from a 30–60 s reference recording (`cfg_weight=0.65`, `exaggeration=0.40`) |
| [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | MIT | Word-level timestamp verification (`faster-whisper`) to catch extra trailing words and hallucinated non-speech sounds |
| [Ditto TalkingHead](https://github.com/antgroup/ditto-talkinghead) | Apache-2.0 | Audio-driven head motion, blinks, and lip-sync directly in LivePortrait motion space — preserves brushwork |
| [MediaPipe Face Landmarker](https://github.com/google-ai-edge/mediapipe) + CIE Lab (`narrator/mouth_fix.py`) | Apache-2.0 (MediaPipe) + MIT (wrapper) | 245-line CPU inner-mouth pass that fixes Ditto's yellowed open-vowel teeth inside a feathered 20-point inner-lip mask — no diffusion repaint |
| [FFmpeg](https://ffmpeg.org/legal.html) | GPL/LGPL | Antique-gold beveled medallion overlay, dynamic sidechain ducking, two-pass loudness mastering (`-15.4 LUFS` / `-1.3 dBTP`, 48 kHz stereo AAC) |

## Quickstart

### 1. Install dependencies (3 isolated virtual environments)

Chatterbox (`numpy < 2`, `s3tokenizer == 0.2.0`), Ditto (`numpy 2`, `mediapipe == 0.10.21`), and `faster-whisper` have conflicting dependency pins, so `scripts/setup.sh` creates one venv per stage (`.venv`, `.venv-tts`, `.venv-asr`):

```bash
# AMD ROCm 7.2 (default, tested on Ryzen AI Max+ 395 / Radeon 8060S gfx1151)
WITH_LATENTSYNC=0 scripts/setup.sh

# NVIDIA CUDA
WITH_LATENTSYNC=0 TORCH_INDEX=https://download.pytorch.org/whl/cu130 scripts/setup.sh
```

Requires `ffmpeg`, `ffprobe`, and [`uv`](https://docs.astral.sh/uv/).

### 2. Prepare your voice reference & portrait

Record 30–60 seconds of relaxed English speech in a quiet room (e.g., on your phone), then normalize it to a clean 24 kHz mono reference WAV:

```bash
.venv/bin/python scripts/prepare_voice.py recording.m4a assets/voices/voice.wav
```

Place your portrait at `assets/portrait.png` (see `assets/README.md`).

### 3. Render a narrated video

```bash
./narrate \
  --script examples/sample_script.txt \
  --video background.mp4 \
  --image assets/portrait.png \
  --voice-ref assets/voices/voice.wav \
  -o out/demo.mp4
```

On AMD ROCm, launch with `MIOPEN_FIND_MODE=FAST` to avoid long MIOpen convolution kernel searches:

```bash
MIOPEN_FIND_MODE=FAST ./narrate --script examples/sample_script.txt --video background.mp4 -o out/demo.mp4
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
| `--seed` | `3` | Chatterbox TTS seed (change if a take has artifacts) |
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
- `scripts/setup.sh`, `scripts/prepare_voice.py`, `scripts/asr_check.py`, `scripts/analyze_demo.py` — Setup, voice prep, Whisper QA, and frame/lip-sync inspection utilities

## License

The wrapper code in this repository is released under the [MIT License](LICENSE). Third-party models and tools (Chatterbox, Whisper, Ditto, MediaPipe, FFmpeg, optional LatentSync) retain their respective licenses.
