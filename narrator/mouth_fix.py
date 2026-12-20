"""Targeted inner-mouth teeth & oral-cavity refinement for Ditto talking-head clips.

Ditto / LivePortrait animates a closed-mouth warm oil portrait by warping the
painting and hallucinating the interior of the mouth during open vowels. Because
the source painting's palette is warm sepia-ochre, the hallucinated lower teeth
often come out overly yellow-amber and blocky, and the upper cavity too bright.

This fast CPU post-pass (~6-8 s per 24 s clip) uses MediaPipe's 478-point
FaceLandmarker (already bundled under models/ditto/.../face_landmarker.task) to
locate the exact 20-point inner lip contour on each frame, smoothly tracks it
with an EMA filter to prevent flicker, and refines ONLY the strictly interior
mouth opening in CIE Lab space:
  - pulls excessively yellow tooth chroma gently toward warm painterly ivory
    (matching the portrait's warm lace/lighting rather than sterile blue-white)
  - applies mild bilateral smoothing on tooth pixels to soften jagged vertical
    gaps between lower teeth
  - adds subtle horizontal mouth-corner shading and deepens the non-tooth oral
    cavity slightly for natural depth

Pixels outside the eroded, feathered inner-lip contour (lips, skin, brushwork)
are 100% untouched.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LANDMARKER = (
    ROOT / "models" / "ditto" / "ditto_pytorch" / "aux_models" / "face_landmarker.task"
)

# 20-point inner lip polygon in MediaPipe FaceLandmarker topology
INNER_LIP_IDX = [
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
]


def _create_detector(model_path: Path):
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        num_faces=1,
    )
    return mp, vision.FaceLandmarker.create_from_options(opts)


def refine_mouth_frame(
    bgr: np.ndarray,
    lm_pts: np.ndarray,
    *,
    tooth_desat: float = 0.65,
    tooth_target_b: float = 6.2,
    cavity_darken: float = 0.74,
) -> np.ndarray:
    """Refine inner-mouth teeth & cavity on a single BGR frame in-place-safe."""
    H, W = bgr.shape[:2]
    v_m = float(np.linalg.norm(lm_pts[13] - lm_pts[14]))
    h_m = float(np.linalg.norm(lm_pts[78] - lm_pts[308])) + 1e-6
    mar = v_m / h_m
    if mar < 0.08:
        return bgr
    open_w = float(np.clip((mar - 0.08) / 0.08, 0.0, 1.0))

    poly = np.round(lm_pts[INNER_LIP_IDX]).astype(np.int32)
    x0, y0, bw, bh = cv2.boundingRect(poly)
    if bw < 8 or bh < 4:
        return bgr

    pad = max(8, int(max(bw, bh) * 0.25))
    x1, y1 = max(0, x0 - pad), max(0, y0 - pad)
    x2, y2 = min(W, x0 + bw + pad), min(H, y0 + bh + pad)
    roi = bgr[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]

    mask = np.zeros((rh, rw), np.uint8)
    poly_loc = poly - np.array([x1, y1], dtype=np.int32)
    cv2.fillPoly(mask, [poly_loc], 255)

    # Stay strictly inside the inner lip edge so lips & brushwork never change
    erode_px = max(1, int(round(bw * 0.018)))
    ker = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1)
    )
    mask_in = cv2.erode(mask, ker)
    blur_k = max(3, int(round(bw * 0.045)) | 1)
    alpha = cv2.GaussianBlur(mask_in.astype(np.float32) / 255.0, (blur_k, blur_k), 0) * open_w
    if float(alpha.max()) < 0.01:
        return bgr

    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[..., 0], lab[..., 1] - 128.0, lab[..., 2] - 128.0

    cx = float(poly_loc[:, 0].mean())
    cy = float(poly_loc[:, 1].mean())
    yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
    nx = (xx - cx) / max(bw * 0.5, 1.0)
    ny = (yy - cy) / max(bh * 0.5, 1.0)

    # Soft continuous teeth weight: bright + yellow-amber, excluding redder tongue
    teeth_l = np.clip((L - 86.0) / 54.0, 0.0, 1.0)
    teeth_y = np.clip((b - 5.0) / 14.0, 0.0, 1.0)
    not_tongue = np.clip((18.0 - a) / 12.0, 0.25, 1.0)
    teeth_w = teeth_l * teeth_y * not_tongue

    # Gentle bilateral filter on teeth only to soften blocky vertical gaps
    roi_sm = cv2.bilateralFilter(roi, d=5, sigmaColor=26, sigmaSpace=4)
    lab_sm = cv2.cvtColor(roi_sm, cv2.COLOR_BGR2LAB).astype(np.float32)
    L_sm, a_sm, b_sm = lab_sm[..., 0], lab_sm[..., 1] - 128.0, lab_sm[..., 2] - 128.0

    sm_mix = teeth_w * 0.50
    L_new = L * (1.0 - sm_mix) + L_sm * sm_mix
    a_new = a * (1.0 - sm_mix) + a_sm * sm_mix
    b_new = b * (1.0 - sm_mix) + b_sm * sm_mix

    # Pull harsh tobacco-yellow teeth gently toward warm painterly ivory
    b_new = b_new * (1.0 - tooth_desat * teeth_w) + tooth_target_b * (tooth_desat * teeth_w)
    a_new = a_new * (1.0 - 0.40 * teeth_w) + 1.5 * (0.40 * teeth_w)

    # Soft horizontal corner shading inside the mouth opening for 3D depth
    corner_shade = 1.0 - 0.22 * np.clip(nx ** 2, 0.0, 1.2)
    L_new = L_new + teeth_w * 7.0 * corner_shade

    # Deepen non-tooth oral cavity softly (reduces overly bright flat upper tongue slab)
    cav_w = 1.0 - teeth_w
    cav_factor = cavity_darken + 0.10 * np.clip(ny, -0.5, 1.0)
    L_new = L_new * (1.0 - cav_w * (1.0 - cav_factor)) * corner_shade
    a_new = a_new * (1.0 - 0.20 * cav_w)
    b_new = b_new * (1.0 - 0.22 * cav_w)

    lab_out = np.stack([
        np.clip(L_new, 0.0, 255.0),
        np.clip(a_new + 128.0, 0.0, 255.0),
        np.clip(b_new + 128.0, 0.0, 255.0),
    ], axis=-1).astype(np.uint8)
    roi_fixed = cv2.cvtColor(lab_out, cv2.COLOR_LAB2BGR)

    out = bgr.copy()
    a3 = alpha[..., None]
    out[y1:y2, x1:x2] = np.clip(roi_fixed * a3 + roi * (1.0 - a3), 0, 255).astype(np.uint8)
    return out


def refine_mouth_video(
    video_in: str,
    video_out: str,
    *,
    model_path: Path = DEFAULT_LANDMARKER,
    ema_alpha: float = 0.72,
    crf: int = 14,
) -> dict:
    """Process an entire avatar video, keeping audio intact."""
    t0 = time.time()
    mp, detector = _create_detector(model_path)

    cap = cv2.VideoCapture(video_in)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video_in}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_p = Path(video_out).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".mouth_tmp.mp4")

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", f"{fps:.6f}",
        "-i", "pipe:0",
        "-i", video_in,
        "-map", "0:v:0", "-map", "1:a?",
        "-c:v", "libx264", "-preset", "fast", "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-c:a", "copy", "-shortest",
        str(tmp_p),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    prev_pts: np.ndarray | None = None
    n_frames = 0
    n_refined = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if res.face_landmarks:
                pts = np.array(
                    [[p.x * W, p.y * H] for p in res.face_landmarks[0]],
                    dtype=np.float32,
                )
                if prev_pts is not None:
                    jump = float(np.linalg.norm(pts[13] - prev_pts[13]))
                    if jump < 25.0:
                        pts = ema_alpha * pts + (1.0 - ema_alpha) * prev_pts
                prev_pts = pts
                v_m = float(np.linalg.norm(pts[13] - pts[14]))
                h_m = float(np.linalg.norm(pts[78] - pts[308])) + 1e-6
                if v_m / h_m >= 0.08:
                    frame = refine_mouth_frame(frame, pts)
                    n_refined += 1
            proc.stdin.write(frame.tobytes())
            n_frames += 1
    finally:
        cap.release()
        proc.stdin.close()
        ret = proc.wait()
        detector.close()
    if ret != 0:
        tmp_p.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed with exit code {ret}")
    tmp_p.replace(out_p)
    return {
        "mouth_fix_s": round(time.time() - t0, 1),
        "frames": n_frames,
        "refined_frames": n_refined,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video_in")
    p.add_argument("video_out")
    p.add_argument("--crf", type=int, default=14)
    a = p.parse_args()
    print(refine_mouth_video(a.video_in, a.video_out, crf=a.crf))


if __name__ == "__main__":
    main()
