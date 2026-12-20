"""Prepare a raw voice recording (m4a, mp3, ogg, wav, ...) for Chatterbox cloning.

Converts to clean 24 kHz mono PCM WAV with gentle 80 Hz rumble filtering,
leading/trailing silence trimming, and -18 LUFS normalization so Chatterbox's
zero-shot voice cloner gets a consistent, clean reference clip.

Usage:
    .venv/bin/python scripts/prepare_voice.py recording.m4a assets/voices/voice.wav
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def prepare(src: Path, dst: Path, sr: int = 24000) -> dict:
    dst.parent.mkdir(parents=True, exist_ok=True)
    af = (
        "highpass=f=80,"
        "silenceremove=start_periods=1:start_silence=0.15:start_threshold=-45dB:"
        "stop_periods=-1:stop_silence=0.6:stop_threshold=-45dB,"
        "loudnorm=I=-18:TP=-1.5:LRA=11"
    )
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-y", "-loglevel", "error",
            "-i", str(src),
            "-ac", "1", "-ar", str(sr),
            "-af", af,
            "-c:a", "pcm_s16le",
            str(dst),
        ],
        check=True,
    )
    dur = float(
        subprocess.check_output(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "csv=p=0",
                str(dst),
            ]
        ).decode().strip()
    )
    return {"src": str(src), "dst": str(dst), "sr": sr, "duration_s": round(dur, 2)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--sr", type=int, default=24000)
    a = p.parse_args()
    print(prepare(a.src, a.dst, sr=a.sr))


if __name__ == "__main__":
    main()
