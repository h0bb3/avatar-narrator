#!/usr/bin/env bash
# Smoke test: are the three venvs usable, and does a five-second narrated clip
# render end to end? Uses only what ships with the repo (examples/portrait.jpg,
# Chatterbox's built-in voice) plus a background generated with ffmpeg, so it
# needs no recording, portrait or video of your own. If you have prepared
# assets/voices/voice.wav, that voice is used instead of the built-in one.
#
#   scripts/smoke_test.sh            # full chain: TTS -> Ditto -> mouth fix -> compose
#   scripts/smoke_test.sh --no-tts   # skip Chatterbox, drive the avatar with a test tone
#   scripts/smoke_test.sh --checks   # only check the install, render nothing
#
# Takes about 2-3 minutes on the Ryzen AI Max+ 395 box. The clip is left in
# out/smoke/smoke.mp4. Exit status 0 means everything passed.
set -uo pipefail
cd "$(dirname "$0")/.."

usage() { echo "usage: scripts/smoke_test.sh [--no-tts|--checks]" >&2; exit 2; }
[ $# -le 1 ] || usage
mode=full
case "${1:-}" in
  "") ;;
  --no-tts) mode=notts ;;
  --checks) mode=checks ;;
  *) usage ;;
esac

fails=0
ok()   { printf '  ok    %s\n' "$1"; }
bad()  { printf '  FAIL  %s\n' "$1"; fails=$((fails + 1)); }
note() { printf '  note  %s\n' "$1"; }
# check <label> <command...>: passes when the command exits 0.
check() {
  local label=$1 out; shift
  if out=$("$@" 2>&1); then
    ok "$label"
  else
    bad "$label"
    [ -z "$out" ] || printf '%s\n' "$out" | tail -n 5 | sed 's/^/          /'
  fi
}

echo "1. Tools"
for tool in ffmpeg ffprobe python3; do
  check "$tool on PATH" command -v "$tool"
done
# Ditto compiles a small Cython extension on its first run.
if command -v cc >/dev/null || command -v gcc >/dev/null; then
  ok "C compiler on PATH"
else
  bad "no C compiler (cc or gcc) on PATH, e.g. apt install build-essential"
fi

echo "2. Virtual environments (WITH_LATENTSYNC=0 scripts/setup.sh creates them)"
check ".venv: torch, mediapipe, opencv" \
  .venv/bin/python -c "import torch, mediapipe, cv2, librosa, onnxruntime"
check ".venv-tts: torch, chatterbox" \
  .venv-tts/bin/python -c "import torch; from chatterbox.mtl_tts import ChatterboxMultilingualTTS"
check ".venv-asr: faster-whisper" \
  .venv-asr/bin/python -c "import faster_whisper"
if gpu=$(.venv/bin/python -c "import torch, sys; sys.exit(0) if torch.cuda.is_available() else sys.exit(1)" 2>/dev/null \
         && .venv/bin/python -c "import torch; print(torch.cuda.get_device_name(0))" 2>/dev/null | tail -n 1); then
  ok "GPU visible to PyTorch: $gpu"
else
  bad "PyTorch sees no GPU (torch.cuda.is_available() is False): wrong TORCH_INDEX for this machine, or a driver problem"
fi

echo "3. Model weights"
for f in models/ditto/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl \
         models/ditto/ditto_pytorch/aux_models/face_landmarker.task \
         third_party/ditto-talkinghead/stream_pipeline_offline.py \
         examples/portrait.jpg; do
  check "$f" test -s "$f"
done
if [ "$mode" != notts ]; then
  hub=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
  if [ -d "$hub/models--ResembleAI--chatterbox" ]; then
    ok "Chatterbox weights in the Hugging Face cache"
  else
    note "Chatterbox weights not cached yet: the render below downloads 3.0 GB first"
  fi
fi

if [ "$fails" -gt 0 ]; then
  echo "FAILED: $fails check(s). Fix the install (WITH_LATENTSYNC=0 scripts/setup.sh) before rendering."
  exit 1
fi
if [ "$mode" = checks ]; then
  echo "PASSED (install checks only)"
  exit 0
fi

echo "4. Render a five-second clip"
work=out/smoke
rm -rf "$work"
mkdir -p "$work"
ffmpeg -nostdin -y -loglevel error \
  -f lavfi -i "testsrc2=size=1280x720:rate=30:duration=8" \
  -f lavfi -i "sine=frequency=220:duration=8" \
  -c:v libx264 -preset veryfast -pix_fmt yuv420p -c:a aac -ac 2 -ar 48000 \
  "$work/background.mp4" || { bad "generate background with ffmpeg"; exit 1; }

args=(--video "$work/background.mp4" --image examples/portrait.jpg
      --workdir "$work/work" -o "$work/smoke.mp4")
if [ "$mode" = notts ]; then
  ffmpeg -nostdin -y -loglevel error -f lavfi \
    -i "sine=frequency=180:duration=5,tremolo=f=4:d=0.9" -ar 24000 -ac 1 "$work/tone.wav"
  args+=(--audio "$work/tone.wav")
else
  printf 'This is a short smoke test of the avatar narrator, rendered on this machine.\n' \
    > "$work/script.txt"
  # No --voice-ref: the pipeline uses assets/voices/voice.wav if you have one,
  # else Chatterbox's built-in voice.
  args+=(--script "$work/script.txt")
fi

start=$(date +%s)
if ./narrate "${args[@]}" > "$work/narrate.log" 2>&1; then
  ok "./narrate finished in $(( $(date +%s) - start )) s (log: $work/narrate.log)"
else
  bad "./narrate failed; last lines of $work/narrate.log:"
  tail -n 15 "$work/narrate.log" | sed 's/^/          /'
  echo "FAILED"
  exit 1
fi

echo "5. Check the clip"
out=$work/smoke.mp4
probe() { ffprobe -v error "$@" -of csv=p=0 "$out" 2>/dev/null; }
vcodec=$(probe -select_streams v:0 -show_entries stream=codec_name)
acodec=$(probe -select_streams a:0 -show_entries stream=codec_name)
dur=$(probe -show_entries format=duration)
[ "$vcodec" = h264 ] && ok "video stream: h264" || bad "no h264 video stream in $out (got '${vcodec}')"
[ "$acodec" = aac ] && ok "audio stream: aac" || bad "no aac audio stream in $out (got '${acodec}')"
if awk -v d="${dur:-0}" 'BEGIN { exit !(d >= 3 && d <= 15) }'; then
  ok "duration ${dur} s"
else
  bad "duration '${dur}' s is outside 3-15 s"
fi
# The voice must be audible, and the medallion must actually move. The voice is
# measured on the narration itself: the finished clip also carries the
# background tone, which would pass on its own.
mean_db() {
  ffmpeg -nostdin -hide_banner -i "$1" -vn -af volumedetect -f null - 2>&1 \
    | sed -n 's/.*mean_volume: \(-\{0,1\}[0-9.]*\) dB.*/\1/p'
}
audible() { awk -v m="${1:--91}" 'BEGIN { exit !(m > -45) }'; }
voice=$(mean_db "$work/work/narration.wav")
if audible "$voice"; then
  ok "narration is audible (mean ${voice} dB)"
else
  bad "narration is silent or missing (mean '${voice}' dB in $work/work/narration.wav)"
fi
mix=$(mean_db "$out")
if audible "$mix"; then
  ok "clip audio is audible (mean ${mix} dB)"
else
  bad "clip audio is silent or missing (mean '${mix}' dB)"
fi
avatar=$work/work/avatar.mp4
if [ -s "$avatar" ]; then
  moving=$(ffmpeg -nostdin -hide_banner -i "$avatar" -an \
             -vf "tblend=all_mode=difference,signalstats,metadata=print:key=lavfi.signalstats.YAVG" \
             -f null - 2>&1 | sed -n 's/.*YAVG=\([0-9.]*\)/\1/p' \
           | awk '$1 > 0.05 { n++ } END { print n + 0 }')
  [ "${moving:-0}" -ge 10 ] && ok "avatar is animated ($moving frames with motion)" \
    || bad "avatar video is static ($moving frames with motion)"
else
  bad "missing $avatar"
fi

if [ "$fails" -gt 0 ]; then
  echo "FAILED: $fails check(s)"
  exit 1
fi
echo "PASSED: $out"
[ -f "$work/work/timings.json" ] && cat "$work/work/timings.json"
exit 0
