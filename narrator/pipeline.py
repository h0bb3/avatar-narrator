"""avatar-narrator: script (text or audio) + video -> video with a talking
avatar in a circle in a corner.

Each stage runs in its own venv (the models pin incompatible numpy/torch
versions), so this orchestrator only needs the standard library:

  1. tts      text -> narration.wav           (.venv-tts, Chatterbox Multilingual)
  2. animate  portrait + wav -> avatar.mp4    (.venv, Ditto)
  3. compose  background + avatar -> out.mp4  (.venv, ffmpeg + numpy/PIL)

Timings for every stage are written to <workdir>/timings.json.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV_MAIN = Path(os.environ.get("AVATAR_VENV", ROOT / ".venv"))
VENV_TTS = Path(os.environ.get("AVATAR_VENV_TTS", ROOT / ".venv-tts"))
DEFAULT_IMAGE = ROOT / "assets" / "portrait.png"
SETUP_HINT = "run `WITH_LATENTSYNC=0 scripts/setup.sh` first"
# One file from each part of what setup.sh fetches for Ditto: the config, the
# source checkout and the big weights download (its last files are the aux models).
DITTO_FILES = [
    ROOT / "models" / "ditto" / "ditto_cfg" / "v0.4_hubert_cfg_pytorch.pkl",
    ROOT / "third_party" / "ditto-talkinghead" / "stream_pipeline_offline.py",
    ROOT / "models" / "ditto" / "ditto_pytorch" / "aux_models" / "face_landmarker.task",
]
LATENTSYNC_FILES = [
    Path(os.environ.get("AVATAR_VENV_LATENTSYNC", ROOT / ".venv-latentsync")) / "bin" / "python",
    ROOT / "third_party" / "LatentSync" / "checkpoints" / "latentsync_unet.pt",
]


def die(msg: str) -> None:
    sys.exit(f"narrate: {msg}")


def preflight(a: argparse.Namespace) -> None:
    """Fail in the first second, not after minutes of model loading."""
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            die(f"`{tool}` not found on PATH (install FFmpeg first)")
    venvs = [VENV_MAIN] + ([VENV_TTS] if a.script else [])
    for venv in venvs:
        if not (venv / "bin" / "python").exists():
            die(f"{venv} is missing: {SETUP_HINT}")
    for f in DITTO_FILES:
        if not f.exists():
            die(f"Ditto is not fully installed ({f} is missing): {SETUP_HINT}")
    if a.lipsync == "latentsync":
        for f in LATENTSYNC_FILES:
            if not f.exists():
                die(f"--lipsync latentsync needs the optional LatentSync install ({f} is "
                    "missing): run `scripts/setup.sh` without WITH_LATENTSYNC=0")
    inputs = {"--video": a.video, "--image": a.image,
              "--script": a.script, "--audio": a.audio, "--voice-ref": a.voice_ref}
    for flag, value in inputs.items():
        if value and not Path(value).is_file():
            hint = ""
            if flag == "--image" and Path(value) == DEFAULT_IMAGE:
                hint = (" (put your portrait there, or try the bundled one: "
                        "--image examples/portrait.jpg)")
            die(f"{flag} file not found: {value}{hint}")


def run_stage(venv: Path, module: str, *args: str) -> float:
    py = venv / "bin" / "python"
    cmd = [str(py), "-m", f"narrator.{module}", *args]
    print("+", " ".join(cmd), flush=True)
    t = time.time()
    subprocess.run(cmd, check=True, cwd=ROOT)
    return time.time() - t


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--script", help="manuscript as a text file")
    src.add_argument("--audio", help="ready narration (wav/mp3), skips TTS")
    p.add_argument("--video", required=True, help="background video")
    p.add_argument("--voice-ref", help="reference recording for English voice cloning (default: "
                   "assets/voices/voice.wav if it exists, else Chatterbox's built-in voice)")
    p.add_argument("--seed", default="3", help="TTS seed (change it if a take has artefacts)")
    p.add_argument("--image", default=str(DEFAULT_IMAGE), help="portrait to animate")
    p.add_argument("--corner", default="br", choices=["br", "bl", "tr", "tl"])
    p.add_argument("--size", default="0.30", help="circle diameter / shorter edge")
    p.add_argument("--crop", nargs=3, default=["0.495", "0.41", "0.68"],
                   metavar=("CX", "CY", "SIDE"), help="face crop in the avatar frame")
    p.add_argument("--ring-style", choices=["gold", "flat"], default="gold",
                   help="circle border style (gold medallion or flat)")
    p.add_argument("--start", default="0", help="start offset in the background video (s)")
    p.add_argument("--label", default=None, help="optional burnt-in label, e.g. 'AI-avatar'")
    p.add_argument("--steps", default="50", help="Ditto diffusion steps")
    p.add_argument("--no-mouth-fix", action="store_true",
                   help="skip inner-mouth teeth/cavity refinement pass")
    p.add_argument("--lipsync", choices=["none", "latentsync"], default="none",
                   help="repaint the mouth with LatentSync after Ditto (slow, ~18 GB GPU)")
    p.add_argument("--workdir", default=None)
    p.add_argument("-o", "--out", required=True)
    a = p.parse_args()
    preflight(a)
    # AMD ROCm: without this MIOpen searches convolution kernels for minutes on
    # the first run. Harmless on NVIDIA. Set MIOPEN_FIND_MODE yourself to override.
    os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

    out = Path(a.out).resolve()
    work = Path(a.workdir or out.with_suffix("")).resolve()
    work.mkdir(parents=True, exist_ok=True)
    t = {}

    if a.script:
        wav = work / "narration.wav"
        tts_args = ["--text-file", str(Path(a.script).resolve()),
                    "--seed", a.seed, "-o", str(wav)]
        if a.voice_ref:
            tts_args += ["--voice-ref", str(Path(a.voice_ref).resolve())]
        t["tts_s"] = run_stage(VENV_TTS, "tts", *tts_args)
    else:
        wav = work / "narration.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", a.audio,
                        "-ac", "1", "-ar", "24000", str(wav)], check=True)

    avatar = work / "avatar.mp4"
    anim_args = ["--image", str(Path(a.image).resolve()),
                 "--audio", str(wav), "-o", str(avatar), "--steps", a.steps]
    if a.no_mouth_fix:
        anim_args.append("--no-mouth-fix")
    t["animate_s"] = run_stage(VENV_MAIN, "animate", *anim_args)
    if a.lipsync == "latentsync":
        synced = work / "avatar_latentsync.mp4"
        t["lipsync_s"] = run_stage(VENV_MAIN, "lipsync_latentsync", "--video", str(avatar),
                                   "--audio", str(wav), "-o", str(synced))
        avatar = synced

    comp = ["--corner", a.corner, "--size", a.size, "--crop", *a.crop,
            "--ring-style", a.ring_style, "--start", a.start]
    if a.label:
        comp += ["--label", a.label]
    t["compose_s"] = run_stage(VENV_MAIN, "compose", str(Path(a.video).resolve()),
                               str(avatar), str(out), *comp)

    dur = float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(wav)]).decode().strip())
    total = sum(t.values())
    t.update({k: round(v, 1) for k, v in t.items()})
    t["narration_s"] = round(dur, 1)
    t["total_s"] = round(total, 1)
    t["seconds_per_video_minute"] = round(total / dur * 60, 1)
    (work / "timings.json").write_text(json.dumps(t, indent=2))
    print(json.dumps(t, indent=2))
    print(out)


if __name__ == "__main__":
    main()
