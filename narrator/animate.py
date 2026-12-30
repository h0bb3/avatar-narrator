"""Audio-driven animation of a still portrait with Ditto (Ant Group, Apache-2.0).

Ditto predicts LivePortrait-style motion (head pose, expression, lips, blinks)
from HuBERT audio features with a small diffusion model, then warps the source
image with LivePortrait's appearance/warp/decoder networks and pastes the face
back into the full frame. Output: 25 fps mp4 at the source image's resolution
(capped by max_size), with the audio muxed in.

Improvements over raw Ditto defaults:
  - Warm narrator emotion blend (25% Happy + 75% Neutral) instead of stiff pure
    Neutral, avoiding the stern resting frown on the 18th-century oil portrait.
  - Livelier relative head motion (use_d_keys pose scaling + fix_kp_cond=3 so
    head gestures flow across sentences instead of resetting every 2.8 s) plus
    subtle speech-driven prosody nods and organic micro-sway.
  - Speech-aware natural blinks (~15-18/min, aligned with pauses/cadence, no
    7-second unblinking stare at the end).
  - Lip-sync lead compensation (+1 frame / 40 ms HuBERT causal lag fix), gentle
    lip-only VAD relaxation during verified silence, and soft jaw-drop limiting
    on extreme open-vowel outliers.
  - Targeted inner-mouth teeth & oral-cavity refinement (narrator.mouth_fix) to
    remove harsh yellow teeth while preserving 100% of the oil-painting texture.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

# MediaPipe must be imported before PyTorch. With torch loaded first (measured
# with torch 2.14.1+rocm7.2 and mediapipe 0.10.21), MediaPipe logs at debug
# verbosity: about 45 lines per frame, tens of thousands per clip. Starting
# Python with GLOG_v=0 in the environment had the same effect with torch first;
# setting it here, after a caller has already imported torch, is untested.
os.environ.setdefault("GLOG_v", "0")
import mediapipe  # noqa: F401,E402

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DITTO_SRC = ROOT / "third_party" / "ditto-talkinghead"
DITTO_DATA = ROOT / "models" / "ditto" / "ditto_pytorch"
DITTO_CFG = ROOT / "models" / "ditto" / "ditto_cfg" / "v0.4_hubert_cfg_pytorch.pkl"

# LivePortrait 21-keypoint lip indices (matches Ditto's motion_stitch.py)
_LIP_KP = [6, 12, 14, 17, 19, 20]


def _audio_envelope_25fps(wav: np.ndarray, n_frames: int, sr: int = 16000) -> np.ndarray:
    """Normalized per-frame speech RMS envelope at 25 fps in [0, 1]."""
    spf = sr // 25  # 640 samples per frame
    rms = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = wav[i * spf : (i + 1) * spf]
        if len(seg) > 0:
            rms[i] = float(np.sqrt(np.mean(seg ** 2)))
    p95 = float(np.percentile(rms, 95)) if n_frames > 0 else 1.0
    return np.clip(rms / max(p95, 1e-4), 0.0, 1.5)


def _smooth_envelope(x: np.ndarray, attack: float = 0.45, release: float = 0.16) -> np.ndarray:
    """Fast-attack, smooth-release envelope follower."""
    out = np.zeros_like(x, dtype=np.float32)
    cur = 0.0
    for i, v in enumerate(x):
        c = attack if v > cur else release
        cur = cur + c * (float(v) - cur)
        out[i] = cur
    return out


def _build_speech_aware_blinks(
    env: np.ndarray, n_frames: int, blink_len: int, seed: int = 1024
) -> list[int]:
    """Schedule natural blinks (~2.4-4.2 s apart), preferring speech pauses and
    avoiding an unblinking stare in the final seconds."""
    rng = random.Random(seed + 37)
    idx = [0] * n_frames
    if n_frames < blink_len + 30:
        return idx

    # Smooth low-energy score: higher when narrator pauses or finishes a phrase
    sm = _smooth_envelope(env, attack=0.3, release=0.3)
    margin_start = 24
    margin_end = max(blink_len + 14, 30)

    cur = rng.randint(margin_start, 52)
    while cur < n_frames - margin_end:
        # Look within a +-12 frame window for a speech pause / lower energy dip
        w0 = max(margin_start, cur - 12)
        w1 = min(n_frames - margin_end, cur + 12)
        if w1 > w0:
            window = sm[w0:w1]
            # Slight preference for pauses without rigidly locking to them
            best_off = int(np.argmin(window))
            if window[best_off] < 0.25:
                pos = w0 + best_off
            else:
                pos = cur
        else:
            pos = cur

        for k in range(blink_len):
            if pos + k < n_frames:
                idx[pos + k] = k

        gap = rng.randint(58, 96)  # 2.3-3.8 s open time -> ~3.0-4.4 s cadence
        cur = pos + blink_len + gap

    # Ensure no long (>4.5 s) unblinking stare at the end
    last_blink = max((i for i, v in enumerate(idx) if v > 0), default=0)
    if n_frames - last_blink > 112 and n_frames - margin_end > last_blink + 50:
        pos = n_frames - margin_end - rng.randint(8, 22)
        if pos > last_blink + 45:
            for k in range(blink_len):
                if pos + k < n_frames:
                    idx[pos + k] = k
    return idx


def _build_ctrl_info(
    env: np.ndarray,
    n_frames: int,
    delta_pitch: float,
    prosody_motion: float = 1.0,
) -> tuple[dict[int, dict], np.ndarray]:
    """Build per-frame subtle prosody head motion and VAD activity curve."""
    # Speech activity for lip-only silence relaxation (1=speaking, 0=verified silence)
    raw_active = (env > 0.055).astype(np.float32)
    # Dilate speech activity by +-3 frames (~120 ms) so plosives/breaths stay crisp
    dilated = np.convolve(raw_active, np.ones(7, dtype=np.float32), mode="same")
    dilated = np.clip(dilated, 0.0, 1.0)
    vad = _smooth_envelope(dilated, attack=0.65, release=0.22)

    # Smooth prosody envelope for gentle conversational emphasis nods
    # Difference between fast (phrase) and slow (baseline) envelope highlights emphasis
    fast = _smooth_envelope(np.clip(env, 0.0, 1.0), attack=0.14, release=0.07)
    slow = _smooth_envelope(np.clip(env, 0.0, 1.0), attack=0.025, release=0.025)
    emphasis = np.clip(fast - slow * 0.85, 0.0, 0.8)
    # Extra low-pass smoothing (box filter ~0.4 s) so head nods are silky smooth
    k_nod = 11
    emphasis = np.convolve(emphasis, np.ones(k_nod, dtype=np.float32) / k_nod, mode="same")

    t = np.arange(n_frames, dtype=np.float32) / 25.0
    # Organic, non-repeating subtle drift (irrational frequency ratios)
    sway_yaw = (0.95 * np.sin(2 * math.pi * t / 7.3 + 0.4)
                + 0.55 * np.sin(2 * math.pi * t / 11.7 + 1.9)) * prosody_motion
    sway_roll = (0.75 * np.sin(2 * math.pi * t / 8.9 + 1.1)
                 + 0.45 * np.sin(2 * math.pi * t / 13.1 + 2.7)) * prosody_motion
    # Gentle downward nod (+pitch = chin slightly down) on stressed phrases
    nod_pitch = (emphasis * 2.4 + 0.45 * np.sin(2 * math.pi * t / 6.1)) * prosody_motion

    ctrl_info: dict[int, dict] = {}
    for i in range(n_frames):
        ctrl_info[i] = {
            "delta_pitch": float(delta_pitch + nod_pitch[i]),
            "delta_yaw": float(sway_yaw[i]),
            "delta_roll": float(sway_roll[i]),
        }
    return ctrl_info, vad


def _install_lip_refiner(
    sdk,
    vad: np.ndarray,
    *,
    silence_relax: float = 0.72,
    jaw_soft_cap: float = 0.055,
) -> None:
    """Wrap sdk.motion_stitch cleanly without editing third_party/ditto-talkinghead:
      1. During verified silence, gently relax ONLY the 6 lip keypoints toward
         resting closed lips (leaving eyes, blinks, brows and head pose active).
      2. Soft-compress extreme jaw-drop outliers on lip keypoints so LivePortrait
         avoids overly wide gaping mouths that hallucinate jagged lower teeth.
    """
    orig_stitch = sdk.motion_stitch
    lip_mask = np.zeros((21, 3), dtype=np.float32)
    lip_mask[_LIP_KP] = 1.0
    lip_mask_flat = lip_mask.reshape(1, -1)

    def wrapped_stitch(x_s_info, x_d_info, **kwargs):
        fid = orig_stitch.idx
        x_d_mod = dict(x_d_info)
        exp_d = x_d_info["exp"].copy()
        d0 = orig_stitch.d0
        if d0 is not None and fid < len(vad):
            delta = exp_d - d0["exp"]
            # Soft-compress only extreme lip displacement outliers (preserves normal speech)
            lip_delta = delta * lip_mask_flat
            if jaw_soft_cap > 0:
                mag = np.abs(lip_delta)
                # Linear up to 0.7*cap, smooth tanh knee above
                knee = 0.70 * jaw_soft_cap
                excess = np.maximum(mag - knee, 0.0)
                capped = np.where(
                    mag > knee,
                    np.sign(lip_delta) * (knee + (jaw_soft_cap - knee) * np.tanh(excess / (jaw_soft_cap - knee))),
                    lip_delta,
                )
                delta = delta - lip_delta + capped
            # Gentle lip-only relaxation during silence pauses
            act = float(vad[fid])
            lip_scale = (1.0 - silence_relax) + silence_relax * act
            delta = delta * (1.0 - lip_mask_flat) + (delta * lip_mask_flat) * lip_scale
            x_d_mod["exp"] = d0["exp"] + delta
        return orig_stitch(x_s_info, x_d_mod, **kwargs)

    sdk.motion_stitch = wrapped_stitch


def animate(
    image: str,
    audio: str,
    out: str,
    *,
    max_size: int = 1024,
    sampling_timesteps: int = 50,
    emo: int | None = None,
    happy_weight: float = 0.12,
    crop_scale: float = 2.3,
    delta_pitch: float = 6.5,
    pose_scale: float = 1.45,
    prosody_motion: float = 1.0,
    audio_lead_frames: int = 1,
    mouth_fix: bool = True,
    seed: int = 1024,
) -> dict:
    sys.path.insert(0, str(DITTO_SRC))
    cwd = os.getcwd()
    import librosa
    import torch
    from stream_pipeline_offline import StreamSDK

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    t0 = time.time()
    sdk = StreamSDK(str(DITTO_CFG), str(DITTO_DATA))
    t_load = time.time() - t0

    t1 = time.time()
    out = str(Path(out).resolve())
    Path(out).parent.mkdir(parents=True, exist_ok=True)

    # Emotion conditioning: gentle warmth (Happy + Neutral) unless an integer emo is forced
    if emo is not None:
        emo_cond = emo
    else:
        hw = float(np.clip(happy_weight, 0.0, 0.7))
        emo_cond = np.array([[0.0, 0.0, 0.0, hw, 1.0 - hw, 0.0, 0.0, 0.0]], dtype=np.float32)

    # Scale relative driving head motion cleanly around resting pose;
    # keep lip expression slightly crisp (1.06x) for clear articulation.
    use_d_keys = {
        "exp": 1.06,
        "pitch": pose_scale,
        "yaw": pose_scale * 1.05,
        "roll": pose_scale * 1.25,
        "t": min(1.2, 0.85 + 0.2 * pose_scale),
    }

    wav, _ = librosa.core.load(audio, sr=16000)
    n_frames = math.ceil(len(wav) / 16000 * 25)
    env = _audio_envelope_25fps(wav, n_frames)
    ctrl_info, vad = _build_ctrl_info(env, n_frames, delta_pitch, prosody_motion=prosody_motion)

    # Slightly softer blink peak (0.94x) to avoid over-warping round spectacles
    delta_eye_arr = sdk.default_kwargs.get("delta_eye_arr")
    if delta_eye_arr is not None:
        delta_eye_arr = delta_eye_arr * 0.94

    sdk.setup(
        str(Path(image).resolve()),
        out,
        max_size=max_size,
        sampling_timesteps=sampling_timesteps,
        emo=emo_cond,
        crop_scale=crop_scale,
        use_d_keys=use_d_keys,
        fix_kp_cond=3,
        delta_eye_arr=delta_eye_arr,
        fade_type="d0",
        fade_out_keys=("exp",),
        overall_ctrl_info={"delta_pitch": delta_pitch},
    )
    sdk.setup_Nd(N_d=n_frames, fade_in=6, fade_out=8, ctrl_info=ctrl_info)

    # Replace Ditto's default random blinks with speech-aware natural blinks
    if sdk.motion_stitch.drive_eye and sdk.motion_stitch.delta_eye_arr is not None:
        sdk.motion_stitch.delta_eye_idx_list = _build_speech_aware_blinks(
            env, n_frames, len(sdk.motion_stitch.delta_eye_arr), seed=seed
        )

    # Wrap motion_stitch for lip-only silence relaxation & soft jaw-drop cap
    _install_lip_refiner(sdk, vad)

    feat = sdk.wav2feat.wav2feat(wav)
    # Compensate measured +1 frame (~33-40 ms) causal lag between audio and lip opening
    if audio_lead_frames > 0 and len(feat) > audio_lead_frames:
        feat = np.concatenate(
            [feat[audio_lead_frames:], np.repeat(feat[-1:], audio_lead_frames, axis=0)],
            axis=0,
        )

    sdk.audio2motion_queue.put(feat)
    sdk.close()

    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
            "-i", sdk.tmp_output_path,
            "-i", audio,
            "-map", "0:v", "-map", "1:a",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
            out,
        ],
        check=True,
    )
    Path(sdk.tmp_output_path).unlink(missing_ok=True)
    os.chdir(cwd)
    t_ditto = time.time() - t1

    mouth_info = {}
    if mouth_fix:
        from narrator.mouth_fix import refine_mouth_video

        mouth_info = refine_mouth_video(out, out)

    t_run = time.time() - t1
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0
    return {
        "model": "ditto",
        "load_s": round(t_load, 1),
        "ditto_s": round(t_ditto, 1),
        "run_s": round(t_run, 1),
        "audio_s": round(len(wav) / 16000, 1),
        "frames": n_frames,
        "peak_vram_gb": round(peak, 2),
        **mouth_info,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", required=True)
    p.add_argument("--audio", required=True)
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--max-size", type=int, default=1024)
    p.add_argument("--steps", type=int, default=50, help="diffusion sampling steps")
    p.add_argument("--emo", type=int, default=None, help="override integer emotion (0..7)")
    p.add_argument("--happy-weight", type=float, default=0.12,
                   help="warmth blend with Neutral (0=pure Neutral, 0.12=warm engaged)")
    p.add_argument("--delta-pitch", type=float, default=6.5, help="head pitch offset, degrees")
    p.add_argument("--pose-scale", type=float, default=1.45, help="scale relative head motion")
    p.add_argument("--prosody-motion", type=float, default=1.0, help="organic nod/sway strength")
    p.add_argument("--audio-lead", type=int, default=1, help="lip-sync lead compensation (frames)")
    p.add_argument("--no-mouth-fix", action="store_true", help="skip inner-mouth teeth refinement")
    p.add_argument("--seed", type=int, default=1024)
    a = p.parse_args()
    print(
        animate(
            a.image, a.audio, a.out,
            max_size=a.max_size,
            sampling_timesteps=a.steps,
            emo=a.emo,
            happy_weight=a.happy_weight,
            delta_pitch=a.delta_pitch,
            pose_scale=a.pose_scale,
            prosody_motion=a.prosody_motion,
            audio_lead_frames=a.audio_lead,
            mouth_fix=not a.no_mouth_fix,
            seed=a.seed,
        )
    )


if __name__ == "__main__":
    main()
