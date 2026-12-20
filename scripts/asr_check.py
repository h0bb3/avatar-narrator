"""Intelligibility check: transcribe English narration with Whisper
(large-v3-turbo, CPU) and report detected language and word error rate against
examples/noatun_en.txt. Runs in .venv-asr (faster-whisper). Audio is decoded
with ffmpeg because PyAV in that venv is incompatible."""
import re
import subprocess
import sys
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


m = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8", cpu_threads=8)
ref = (ROOT / "examples" / "noatun_en.txt").read_text()
for f in sys.argv[1:]:
    audio = load(f)
    _, info = m.transcribe(audio, language=None)
    segs, _ = m.transcribe(audio, language="en", task="transcribe")
    hyp = " ".join(s.text.strip() for s in segs)
    print(f"{Path(f).name}: detected={info.language} p={info.language_probability:.2f} "
          f"WER={wer(ref, hyp):.2f}\n   {hyp}", flush=True)
