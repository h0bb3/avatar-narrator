"""Lip-sync an existing face video to new audio with LatentSync 1.6
(ByteDance, Apache-2.0): latent diffusion on the mouth region at 512 px,
conditioned on Whisper audio features.

Used here as the alternative to Ditto's own mouth: Ditto supplies head motion
and blinks (fed with the narration, or with silence for idle motion), and
LatentSync repaints the lower face from the narration.

Runs in .venv-latentsync, with cwd = third_party/LatentSync.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LS = ROOT / "third_party" / "LatentSync"
VENV = Path(os.environ.get("AVATAR_VENV_LATENTSYNC", ROOT / ".venv-latentsync"))


def lipsync(video: str, audio: str, out: str, steps: int = 20,
            guidance: float = 1.5, deepcache: bool = True, seed: int = 1247) -> dict:
    out_p = Path(out).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(VENV / "bin" / "python"), "-m", "scripts.inference",
           "--unet_config_path", "configs/unet/stage2_512.yaml",
           "--inference_ckpt_path", "checkpoints/latentsync_unet.pt",
           "--inference_steps", str(steps), "--guidance_scale", str(guidance),
           "--video_path", str(Path(video).resolve()),
           "--audio_path", str(Path(audio).resolve()),
           "--video_out_path", str(out_p),
           "--temp_dir", str(out_p.parent / f"tmp_{out_p.stem}"),
           "--seed", str(seed)]
    if deepcache:
        cmd.append("--enable_deepcache")
    t = time.time()
    subprocess.run(cmd, check=True, cwd=LS)
    return {"model": "latentsync-1.6", "run_s": round(time.time() - t, 1)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", required=True)
    p.add_argument("--audio", required=True)
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--guidance", type=float, default=1.5)
    p.add_argument("--no-deepcache", action="store_true")
    a = p.parse_args()
    print(lipsync(a.video, a.audio, a.out, a.steps, a.guidance, not a.no_deepcache))


if __name__ == "__main__":
    main()
