"""English text-to-speech with zero-shot voice cloning (open models only).

Backend
-------
chatterbox  Resemble AI Chatterbox Multilingual (MIT), English mode with
            zero-shot voice cloning from assets/voices/voice.wav (or an
            explicit --voice-ref). Without either, Chatterbox's own built-in
            voice is used, so a first test needs no recording.

Long scripts are split into sentences and generated one by one (Chatterbox
is trained on short utterances and drifts on long ones), micro-faded at the
edges to avoid splice clicks, and joined with a short pause.
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np
import soundfile as sf


def split_sentences(text: str, max_chars: int = 220) -> list[str]:
    text = re.sub(r"\s+", " ", text.strip())
    parts = re.split(r"(?<=[.!?…])\s+", text)
    out: list[str] = []
    for p in parts:
        if not p:
            continue
        while len(p) > max_chars:
            cut = p.rfind(",", 0, max_chars)
            cut = cut if cut > 40 else p.rfind(" ", 0, max_chars)
            if cut <= 0:  # one very long word: hard cut
                cut = max_chars - 1
            out.append(p[: cut + 1].strip())
            p = p[cut + 1 :].strip()
        out.append(p)
    return out


# Spoken forms for English words/acronyms the model mispronounces (whole words only).
LEXICON = {
    "VR": "vee-are",
    "FFmpeg": "eff-eff-em-peg",
    "MediaPipe": "media pipe",
}

# Local reference recording for voice cloning (kept outside git).
DEFAULT_VOICE_REF = Path(__file__).resolve().parents[1] / "assets" / "voices" / "voice.wav"


def apply_lexicon(text: str) -> str:
    for k, v in LEXICON.items():
        text = re.sub(rf"(?<!\w){re.escape(k)}(?!\w)", v, text)
    return text


def trim_silence(wav: np.ndarray, sr: int, top_db: float = 40, keep_s: float = 0.05) -> np.ndarray:
    """Cut leading/trailing silence (Chatterbox sometimes adds 1-2 s at the end
    of a sentence); the joiner then inserts a fixed pause instead."""
    import librosa
    _, (a, b) = librosa.effects.trim(wav, top_db=top_db)
    k = int(keep_s * sr)
    return wav[max(0, a - k) : min(len(wav), b + k)]


class ChatterboxTTS:
    def __init__(self, device: str = "cuda"):
        import torch
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        self.torch = torch
        self.model = ChatterboxMultilingualTTS.from_pretrained(device=device)
        self.sr = self.model.sr

    def synth(
        self,
        text: str,
        voice_ref: str | None = None,
        exaggeration: float = 0.40,
        cfg_weight: float = 0.65,
        temperature: float = 0.8,
        seed: int = 3,
    ) -> np.ndarray:
        self.torch.manual_seed(seed)
        kw = dict(
            language_id="en",
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
            temperature=temperature,
        )
        if voice_ref:
            kw["audio_prompt_path"] = voice_ref
        wav = self.model.generate(text, **kw)
        wav = wav.squeeze(0).detach().cpu().numpy()
        wav = trim_silence(wav, self.sr)
        fade = int(self.sr * 0.012)
        if len(wav) > 2 * fade:
            wav = wav.copy()
            wav[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            wav[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        return wav


def synthesize(
    text: str,
    out_path: str,
    voice_ref: str | None = None,
    pause_s: float = 0.28,
    backend: str = "chatterbox",
    **kw,
) -> dict:
    if voice_ref is None and DEFAULT_VOICE_REF.exists():
        voice_ref = str(DEFAULT_VOICE_REF)
    if voice_ref is None:
        print(
            f"tts: no --voice-ref and no {DEFAULT_VOICE_REF.relative_to(DEFAULT_VOICE_REF.parents[2])}: "
            "using Chatterbox's built-in voice (prepare your own with scripts/prepare_voice.py)",
            flush=True,
        )
    elif not Path(voice_ref).is_file():
        raise FileNotFoundError(f"voice reference not found: {voice_ref}")
    else:
        print(f"tts: cloning the voice in {voice_ref}", flush=True)
    t0 = time.time()
    tts = ChatterboxTTS()
    t_load = time.time() - t0
    chunks = []
    t1 = time.time()
    for s in split_sentences(apply_lexicon(text)):
        chunks.append(tts.synth(s, voice_ref, **kw))
        chunks.append(np.zeros(int(tts.sr * pause_s), np.float32))
    audio = np.concatenate(chunks[:-1]) if chunks else np.zeros(1, np.float32)
    peak = float(np.abs(audio).max() or 1.0)
    audio = audio / peak * 0.89
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_path, audio, tts.sr)
    t_gen = time.time() - t1
    return {
        "backend": backend,
        "load_s": round(t_load, 1),
        "gen_s": round(t_gen, 1),
        "audio_s": round(len(audio) / tts.sr, 1),
        "voice": "cloned" if voice_ref else "built-in",
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--text")
    src.add_argument("--text-file")
    p.add_argument("--voice-ref", help="30-60 s clean English reference WAV (default: "
                   "assets/voices/voice.wav if it exists, else Chatterbox's built-in voice)")
    p.add_argument("--exaggeration", type=float, default=0.40)
    p.add_argument("--cfg-weight", type=float, default=0.65)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("-o", "--out", required=True)
    a = p.parse_args()
    text = a.text or Path(a.text_file).read_text()
    info = synthesize(
        text,
        a.out,
        a.voice_ref,
        exaggeration=a.exaggeration,
        cfg_weight=a.cfg_weight,
        seed=a.seed,
    )
    print(info)


if __name__ == "__main__":
    main()
