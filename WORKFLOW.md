# Long-Form Documentary Workflow

Reusable end-to-end playbook for producing ~10-minute narrated YouTube videos with `avatar-narrator` across a laptop (orchestration, cards, B-roll, FFmpeg compositing) and a separate GPU box (Chatterbox TTS + Ditto animation).

**What is in this repository and what is not.** The repository contains the per-clip building blocks: `./narrate` and the three stages it runs (`narrator.tts`, `narrator.animate`, `narrator.compose`), plus `scripts/asr_check.py`. The chapter orchestration this playbook describes was done with project-specific scripts that are **not** included: `script.json`, the `audio/manifest.json` take cache, per-sentence ASR scoring and tail trim, `<chapter_id>.done.json` checkpoints, editorial cards, and the final concatenation and mastering. Read sections 1–3 as a description of what those scripts must do, not as commands you can run from a clone.

What you can run per chapter from a clone, one stage at a time (each line was run on 2026-12-30 on the AMD box):

```bash
# 1. narration for one chapter (needs assets/voices/voice.wav, or uses the built-in voice)
MIOPEN_FIND_MODE=FAST .venv-tts/bin/python -m narrator.tts --text-file chapter1.txt --seed 3 -o work/ch1.wav
```

```bash
# 2. check it against the text
.venv-asr/bin/python scripts/asr_check.py --ref chapter1.txt work/ch1.wav
```

```bash
# 3. animate, memory-capped on a shared host
MIOPEN_FIND_MODE=FAST systemd-run --user --scope -p MemoryMax=40G .venv/bin/python -u -m narrator.animate --image assets/portrait.png --audio work/ch1.wav -o work/ch1_avatar.mp4
```

```bash
# 4. composite over that chapter's B-roll
.venv/bin/python -m narrator.compose broll_ch1.mp4 work/ch1_avatar.mp4 out/ch1.mp4 --voice-lufs -16.0 --bg-lufs -28.5
```

Only `./narrate` sets `MIOPEN_FIND_MODE=FAST` for you; when you call a stage directly on AMD ROCm, set it yourself as above.

## 1. Core Invariants

- **Voice settings:** Chatterbox Multilingual zero-shot English cloning with `cfg_weight=0.65`, `exaggeration=0.40`, `seed=3` (retrying seeds `4..7` if ASR flags a take), plus 12 ms edge micro-fades between sentences.
- **Lead-in breathing room:** Insert **`0.65 s` of silence before Chapter 1** (`0.30 s` before Chapters 2–8) so opening fade-ins never clip the first syllable.
- **Safe zone:** Reserve the bottom-right **`400×400` px** (`x: 1520..1920, y: 680..1080` at 1080p) on all editorial cards and safe-framed clips so the corner medallion never collides with text or UI.
- **Polite GPU execution:** Run heavy Chatterbox/Ditto jobs **one at a time** inside `tmux`, memory-capped on shared hosts:
  ```bash
  MIOPEN_FIND_MODE=FAST systemd-run --user --scope -p MemoryMax=40G .venv/bin/python -u -m narrator.animate --image assets/portrait.png --audio work/ch1.wav -o work/ch1_avatar.mp4
  ```
- **Per-chapter checkpoints:** Cache TTS takes in `audio/manifest.json` (with per-sentence ASR stats) and write `<chapter_id>.done.json` + call `gc.collect()` / `torch.cuda.empty_cache()` after each animated chapter so disconnects or restarts skip finished chapters.

## 2. Five-Stage Production Pipeline

### Stage 1 — Fact-Checked Script (`script.json`)
- Structure into 6–8 chapters (~1,400–1,600 words total for ~10–11 min).
- Verify every number, commit, benchmark, and license directly against the repo before synthesizing speech.
- Spell tricky acronyms phonetically in a pronunciation lexicon (`MediaPipe -> media pipe`, `MuseTalk -> muse talk`, `FFmpeg -> eff-eff-em-peg`, `BT.709 -> bee-tee seven-oh-nine`).

### Stage 2 — Word-Timestamp Verified TTS (GPU Box)
- Synthesize sentence-by-sentence with Chatterbox and verify each take with `faster-whisper` (`large-v3-turbo`, CPU `int8`, `word_timestamps=True`).
- Score each take for WER, trailing filler/extra tokens (`+0.60`), and non-speech mid-sentence bursts inside `>0.60 s` gaps (`+0.80`).
- **Conditional tail trim:** If audio energy exceeds `0.025` peak past `last_word.end + 0.14 s` OR more than `0.35 s` remains after `last_word.end`, slice at `last_word.end + 0.16 s` with a `35 ms` raised-cosine fade.
- **Mandatory ear audit:** Never trust WER alone. Listen to every newly synthesized or flagged sentence before spending GPU time on animation.

### Stage 3 — Editorial Cards & Safe-Framed B-Roll (Laptop)
- Render 1080p editorial cards with phone-readable typography (keep labels strictly **outside** evidence screenshots so nothing obscures faces or timecodes).
- Normalize every B-roll segment to uniform `1920×1080`, `30 fps`, `yuv420p`, `setsar=1`, and `-colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv`.
- Avoid 40–55 s static holds by breaking technical chapters into 15–28 s visual beats (closeup -> diagram -> live comparison -> evidence).

### Stage 4 — Resumable Avatar Animation (GPU Box)
- Run Ditto + `narrator/mouth_fix.py` per chapter (~10 min per video minute on shared AMD ROCm, ~6.5–7 min per video minute on an RTX 4050; a re-run on 2026-12-30 with short clips on a busy GPU measured 12.8–13.5, see README).
- Sync finished chapters back incrementally and pre-compose them on the laptop while later chapters finish animating.

### Stage 5 — Single-Pass Continuous Master & Chapters (Laptop)
- Composite each chapter via `narrator/compose.py` with `--voice-lufs -16.0 --bg-lufs -28.5` (the defaults are `-16.2` and `-29.0`). The limiter (`alimiter=limit=0.85:level=false`), `-loop 1` + `:shortest=1` on mask/ring PNGs and `tpad=stop_mode=clone` are built into `compose.py`.
- Concatenate all chapter MP4s with `-c:v copy`, re-encode audio in **one continuous 48 kHz stereo AAC pass** (`-af aresample=async=1:first_pts=0`), embed `FFMETADATA1` chapter markers, and verify:
  - `ffprobe` streams, chapter markers, and unified container title
  - `ffmpeg -filter_complex ebur128=peak=true` (~`-15.4 LUFS`, true peak `<= -1.3 dBTP`)
  - Contact sheet across the full timeline (confirm gold ring intact on every frame, zero safe-zone collisions)
  - Ear check on opening lead-in, any special audio inserts, and closing fade-out

## 3. Independent Cross-Model Review & YouTube Disclosure

- Before publishing, have an independent reviewer inspect rendered frames, audio seams, transcriptions, and factual claims as a viewer.
- Export a high-contrast 1920×1080 thumbnail (`< 2 MB`) that stays legible at 160 px feed width and keeps the bottom-right duration badge zone clear.
- Upload as **Unlisted** first, include clickable chapter timestamps + a short AI disclosure in the description, and set **Altered or synthetic content = Yes** in YouTube Studio (verify it persists after reload).
