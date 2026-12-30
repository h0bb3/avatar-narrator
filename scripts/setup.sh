#!/usr/bin/env bash
# Set up avatar-narrator on a GPU machine: third-party repos, model weights and
# one venv per stage. Idempotent. Usage:
#   WITH_LATENTSYNC=0 scripts/setup.sh            # ROCm (AMD gfx1151 / RDNA 3.5)
#   WITH_LATENTSYNC=0 TORCH_INDEX=https://download.pytorch.org/whl/cu130 scripts/setup.sh   # NVIDIA
# Without WITH_LATENTSYNC=0 the optional LatentSync stage is installed too
# (one more venv plus its weights).
#
# Downloads about 12 GB (a 5.8 GB PyTorch wheel, 2.2 GB Ditto weights, 3.0 GB
# Chatterbox weights, the rest Python packages) and uses about 23 GB of disk,
# uv's package cache included. No Hugging Face account or token is needed.
set -euo pipefail
cd "$(dirname "$0")/.."
UV=${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}

missing=()
for tool in git ffmpeg ffprobe python3; do
  command -v "$tool" >/dev/null || missing+=("$tool")
done
command -v "$UV" >/dev/null || missing+=("uv (https://docs.astral.sh/uv/)")
# Ditto compiles a small Cython extension on its first run.
command -v cc >/dev/null || command -v gcc >/dev/null || missing+=("a C compiler (e.g. apt install build-essential)")
if [ ${#missing[@]} -gt 0 ]; then
  printf 'setup.sh: missing prerequisite: %s\n' "${missing[@]}" >&2
  exit 1
fi
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/rocm7.2}
TORCH_VER=${TORCH_VER:-2.14.1}
PY=${PY:-3.12}
HF="$UV tool run --from huggingface_hub hf download"

mkdir -p third_party models

# --- Ditto (audio -> talking head) -------------------------------------------
[ -d third_party/ditto-talkinghead ] || \
  git clone --depth 1 https://github.com/antgroup/ditto-talkinghead.git third_party/ditto-talkinghead
$HF digital-avatar/ditto-talkinghead ditto_cfg/v0.4_hubert_cfg_pytorch.pkl --local-dir models/ditto
$HF digital-avatar/ditto-talkinghead --include "ditto_pytorch/*" --local-dir models/ditto

# --- main venv: Ditto + compositing -----------------------------------------
[ -d .venv ] || $UV venv -p "$PY" .venv
VIRTUAL_ENV=$PWD/.venv $UV pip install "torch==$TORCH_VER" torchvision torchaudio --index-url "$TORCH_INDEX"
VIRTUAL_ENV=$PWD/.venv $UV pip install \
  librosa tqdm filetype imageio imageio-ffmpeg opencv-python-headless scikit-image \
  cython colored onnxruntime "mediapipe==0.10.21" einops scipy soundfile pillow
# mediapipe >= 0.10.22 needs libGLESv2 (often missing on headless Linux); 0.10.21 has
# no cp313 wheel, hence Python 3.12.

# --- TTS venv: Chatterbox Multilingual --------------------------------------
# chatterbox-tts pins torch==2.6 and numpy<2; install it without deps on top of
# the same torch build.
[ -d .venv-tts ] || $UV venv -p "$PY" .venv-tts
VIRTUAL_ENV=$PWD/.venv-tts $UV pip install "torch==$TORCH_VER" torchaudio --index-url "$TORCH_INDEX"
VIRTUAL_ENV=$PWD/.venv-tts $UV pip install --no-deps chatterbox-tts==0.1.7 s3tokenizer==0.2.0
C=$(mktemp); trap 'rm -f "$C"' EXIT; echo "torch==$TORCH_VER" > "$C"
VIRTUAL_ENV=$PWD/.venv-tts $UV pip install -c "$C" --extra-index-url "$TORCH_INDEX" \
  --index-strategy unsafe-best-match \
  "numpy<2" librosa==0.11.0 onnx transformers==5.2.0 diffusers==0.29.0 \
  resemble-perth conformer==0.3.2 safetensors spacy-pkuseg pykakasi==2.3.0 \
  pyloudnorm omegaconf soundfile huggingface_hub einops tqdm

# Chatterbox weights (3.0 GB) go to the Hugging Face cache (~/.cache/huggingface),
# where Chatterbox looks for them; fetching them here keeps the first render
# from starting with a silent multi-gigabyte download.
$HF ResembleAI/chatterbox ve.pt t3_mtl23ls_v2.safetensors s3gen.pt \
  grapheme_mtl_merged_expanded_v1.json conds.pt Cangjie5_TC.json

# --- optional: LatentSync 1.6 (mouth repaint, needs ~18 GB GPU memory) --------
if [ "${WITH_LATENTSYNC:-1}" = 1 ]; then
  [ -d third_party/LatentSync ] || \
    git clone --depth 1 https://github.com/bytedance/LatentSync.git third_party/LatentSync
  $HF ByteDance/LatentSync-1.6 whisper/tiny.pt --local-dir third_party/LatentSync/checkpoints
  $HF ByteDance/LatentSync-1.6 latentsync_unet.pt --local-dir third_party/LatentSync/checkpoints
  [ -d .venv-latentsync ] || $UV venv -p "$PY" .venv-latentsync
  VIRTUAL_ENV=$PWD/.venv-latentsync $UV pip install "torch==$TORCH_VER" torchvision --index-url "$TORCH_INDEX"
  VIRTUAL_ENV=$PWD/.venv-latentsync $UV pip install -c "$C" --extra-index-url "$TORCH_INDEX" \
    --index-strategy unsafe-best-match \
    diffusers==0.32.2 transformers==4.48.0 eva-decord accelerate einops omegaconf \
    opencv-python-headless mediapipe==0.10.21 python_speech_features librosa \
    scenedetect==0.6.1 ffmpeg-python imageio imageio-ffmpeg lpips face-alignment \
    "numpy<2" kornia insightface onnxruntime DeepCache huggingface_hub
fi

# --- ASR check (scripts/asr_check.py) ----------------------------------------
[ -d .venv-asr ] || $UV venv -p "$PY" .venv-asr
VIRTUAL_ENV=$PWD/.venv-asr $UV pip install faster-whisper

echo "setup done. Check it with: scripts/smoke_test.sh"
