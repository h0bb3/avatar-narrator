"""Intelligibility check: transcribe English narration with Whisper
(large-v3-turbo, CPU) and report detected language and word error rate against
a reference text (default: examples/sample_script.txt). Runs in .venv-asr
(faster-whisper). Audio is decoded with ffmpeg because PyAV in that venv is
incompatible. The first run downloads the Whisper model (~1.6 GB) to the
Hugging Face cache.

Usage:
    .venv-asr/bin/python scripts/asr_check.py out/demo/narration.wav
    .venv-asr/bin/python scripts/asr_check.py --ref my_script.txt take1.wav take2.wav
"""
import argparse
import re
import subprocess
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel

ROOT = Path(__file__).resolve().parents[1]


def load(f):
    raw = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(f),
        "-ac", "1", "-ar", "16000", "-f", "f32le", "-",
    ])
    return np.frombuffer(raw, np.float32)


def words(s):
    return re.findall(r"\w+", s.lower())


def wer(ref, hyp):
    r, h = words(ref), words(hyp)
    d = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        prev, d[0] = d.copy(), i
        for j in range(1, len(h) + 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
    return d[len(h)] / max(len(r), 1)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("audio", nargs="+", help="narration file(s) to transcribe")
    p.add_argument("--ref", default=str(ROOT / "examples" / "sample_script.txt"),
                   help="text the narration should say (default: examples/sample_script.txt)")
    a = p.parse_args()
    for f in [a.ref, *a.audio]:
        if not Path(f).is_file():
            p.error(f"file not found: {f}")
    ref = Path(a.ref).read_text()
    m = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8", cpu_threads=8)
    for f in a.audio:
        audio = load(f)
        _, info = m.transcribe(audio, language=None)
        segs, _ = m.transcribe(audio, language="en", task="transcribe")
        hyp = " ".join(s.text.strip() for s in segs)
        print(f"{Path(f).name}: detected={info.language} p={info.language_probability:.2f} "
              f"WER={wer(ref, hyp):.2f}\n   {hyp}", flush=True)


if __name__ == "__main__":
    main()
