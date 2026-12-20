"""Quantitative quality check for avatar-narrator demo videos.

Measures and prints:
  - Video & audio stream specs (fps, sample rate, stereo/mono)
  - Integrated loudness (LUFS), true peak (dBTP), LRA
  - Mouth Aspect Ratio (MAR) stats & audio-MAR lip-sync correlation + lag (ms)
  - Yellow-teeth pixel fraction inside inner mouth on open-mouth frames
  - Head pose motion (yaw / roll / pitch std & range)
  - Eye blinks count, timestamps, and durations
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LANDMARKER = (
    ROOT / "models" / "ditto" / "ditto_pytorch" / "aux_models" / "face_landmarker.task"
)
INNER_LIP = [
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
]


def probe_streams(video_path: str) -> dict:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_streams", "-show_format", video_path,
    ])
    info = json.loads(out)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), {})
    return {
        "duration_s": round(float(info["format"]["duration"]), 2),
        "video": f"{v['width']}x{v['height']} @ {v['r_frame_rate']}",
        "audio": f"{a.get('sample_rate', '?')}Hz {a.get('channels', '?')}ch {a.get('codec_name', '?')}",
    }


def measure_ebur128(video_path: str) -> dict:
    res = subprocess.run(
        ["ffmpeg", "-nostdin", "-nostats", "-i", video_path, "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    txt = res.stderr
    m_i = re.findall(r"I:\s+(-?\d+\.\d+)\s+LUFS", txt)
    m_lra = re.findall(r"LRA:\s+(\d+\.\d+)\s+LU", txt)
    m_tp = re.findall(r"Peak:\s+(-?\d+\.\d+)\s+dBFS", txt)
    return {
        "lufs": float(m_i[-1]) if m_i else None,
        "lra": float(m_lra[-1]) if m_lra else None,
        "true_peak_db": float(m_tp[-1]) if m_tp else None,
    }


def analyze(video_path: str, is_circle: bool = True, size_frac: float = 0.30, margin_frac: float = 0.035) -> dict:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(LANDMARKER)),
        num_faces=1,
    )
    detector = vision.FaceLandmarker.create_from_options(opts)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    raw = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-i", video_path, "-ac", "1", "-ar", "16000", "-f", "f32le", "-",
    ])
    wav = np.frombuffer(raw, np.float32)

    if is_circle and W > H:
        d = int(round(min(W, H) * size_frac / 2) * 2)
        m = int(round(min(W, H) * margin_frac))
        x0, y0, rw, rh = W - d - m, H - d - m, d, d
    else:
        x0, y0, rw, rh = 0, 0, W, H

    mar_l, ear_l, yaw_l, pitch_l, roll_l, yell_l = [], [], [], [], [], []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            roi = frame[y0 : y0 + rh, x0 : x0 + rw]
            rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if res.face_landmarks:
                pts = np.array([[p.x * rw, p.y * rh] for p in res.face_landmarks[0]], dtype=np.float32)
                v_m = float(np.linalg.norm(pts[13] - pts[14]))
                h_m = float(np.linalg.norm(pts[78] - pts[308])) + 1e-6
                mar = v_m / h_m
                el = float(np.linalg.norm(pts[159] - pts[145])) / (float(np.linalg.norm(pts[33] - pts[133])) + 1e-6)
                er = float(np.linalg.norm(pts[386] - pts[374])) / (float(np.linalg.norm(pts[362] - pts[263])) + 1e-6)
                ear = 0.5 * (el + er)
                eye_mid = 0.5 * (pts[33] + pts[263])
                nose, chin = pts[1], pts[152]
                eye_w = float(np.linalg.norm(pts[263] - pts[33])) + 1e-6
                yaw = float((nose[0] - eye_mid[0]) / eye_w * 90.0)
                pitch = float((nose[1] - eye_mid[1]) / (float(np.linalg.norm(chin - eye_mid)) + 1e-6))
                roll = float(np.degrees(np.arctan2(pts[263, 1] - pts[33, 1], pts[263, 0] - pts[33, 0])))

                poly = np.round(pts[INNER_LIP]).astype(np.int32)
                mask = np.zeros((rh, rw), np.uint8)
                cv2.fillPoly(mask, [poly], 255)
                yell = 0.0
                if int((mask > 0).sum()) > 20 and mar > 0.12:
                    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                    pix = hsv[mask > 0]
                    ty = (pix[:, 2] > 100) & (pix[:, 0] >= 8) & (pix[:, 0] <= 35) & (pix[:, 1] > 55)
                    yell = float(ty.mean())
                mar_l.append(mar); ear_l.append(ear)
                yaw_l.append(yaw); pitch_l.append(pitch); roll_l.append(roll)
                yell_l.append(yell)
            else:
                mar_l.append(0.0); ear_l.append(0.3); yaw_l.append(0.0); pitch_l.append(0.0); roll_l.append(0.0); yell_l.append(0.0)
    finally:
        cap.release()
        detector.close()

    mar = np.array(mar_l); ear = np.array(ear_l); yell = np.array(yell_l)
    yaw = np.array(yaw_l); pitch = np.array(pitch_l); roll = np.array(roll_l)
    spf = int(round(16000 / fps))
    rms = np.array([
        float(np.sqrt(np.mean(wav[i * spf : (i + 1) * spf] ** 2)))
        if (i + 1) * spf <= len(wav) else 0.0
        for i in range(len(mar))
    ])
    m0 = mar - mar.mean()
    r0 = rms - rms.mean()
    corrs = {}
    for lag in range(-6, 7):
        if lag < 0:
            c = float(np.corrcoef(r0[-lag:], m0[:lag])[0, 1])
        elif lag > 0:
            c = float(np.corrcoef(r0[:-lag], m0[lag:])[0, 1])
        else:
            c = float(np.corrcoef(r0, m0)[0, 1])
        corrs[lag] = c
    best_lag = max(corrs, key=corrs.get)
    med_ear = float(np.median(ear))
    closed = ear < med_ear * 0.65
    blinks = []
    in_b = False
    for i, c in enumerate(closed):
        if c and not in_b:
            s = i; in_b = True
        elif not c and in_b:
            blinks.append((round(s / fps, 2), round((i - s) / fps, 2)))
            in_b = False

    return {
        "file": video_path,
        **probe_streams(video_path),
        **measure_ebur128(video_path),
        "mar_mean": round(float(mar.mean()), 3),
        "mar_p95": round(float(np.percentile(mar, 95)), 3),
        "mar_max": round(float(mar.max()), 3),
        "sync_corr_lag0": round(corrs[0], 3),
        "sync_best_lag_ms": round(best_lag / fps * 1000.0),
        "sync_best_corr": round(corrs[best_lag], 3),
        "yaw_std_deg": round(float(yaw.std()), 2),
        "yaw_range_deg": round(float(yaw.max() - yaw.min()), 2),
        "roll_std_deg": round(float(roll.std()), 2),
        "roll_range_deg": round(float(roll.max() - roll.min()), 2),
        "pitch_std": round(float(pitch.std()), 4),
        "blinks_count": len(blinks),
        "blinks": blinks,
        "yellow_teeth_frames_gt15pct": int((yell > 0.15).sum()),
        "yellow_teeth_max": round(float(yell.max()), 2),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("videos", nargs="+")
    p.add_argument("--raw-avatar", action="store_true", help="full-frame avatar.mp4 instead of composited circle")
    a = p.parse_args()
    for v in a.videos:
        print(json.dumps(analyze(v, is_circle=not a.raw_avatar), indent=2))


if __name__ == "__main__":
    main()
