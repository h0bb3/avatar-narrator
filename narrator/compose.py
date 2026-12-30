"""Composite a talking-head video as a round medallion picture-in-picture.

The circle mask (anti-aliased), subtle portrait inner vignette, and beveled
antique-gold medallion ring + soft offset drop shadow are rendered once as PNGs
with numpy/PIL, then ffmpeg does the per-frame compositing and broadcast-grade
48 kHz stereo audio mixing (voice loudness normalization + dynamic sidechain
ducking of the background video's stereo audio).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def _probe(path: str) -> dict:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_streams", "-show_format", path,
    ])
    return json.loads(out)


def video_size(path: str) -> tuple[int, int]:
    for s in _probe(path)["streams"]:
        if s["codec_type"] == "video":
            return int(s["width"]), int(s["height"])
    raise ValueError(f"no video stream in {path}")


def video_fps(path: str) -> float:
    for s in _probe(path)["streams"]:
        if s["codec_type"] == "video":
            num, den = s["r_frame_rate"].split("/")
            return float(num) / max(float(den), 1.0)
    return 30.0


def duration(path: str) -> float:
    return float(_probe(path)["format"]["duration"])


def has_audio(path: str) -> bool:
    return any(s["codec_type"] == "audio" for s in _probe(path)["streams"])


def measure_lufs(path: str, filter_chain: str = "", start: float = 0.0, dur: float | None = None) -> dict:
    """Measure integrated loudness (I), true peak (TP), LRA, and threshold via ffmpeg loudnorm."""
    cmd = ["ffmpeg", "-nostdin", "-nostats", "-hide_banner"]
    if start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", path]
    if dur is not None:
        cmd += ["-t", f"{dur:.3f}"]
    af = f"{filter_chain}," if filter_chain else ""
    af += "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json"
    cmd += ["-vn", "-af", af, "-f", "null", "-"]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", res.stderr, re.S)
    if not m:
        return {"input_i": -18.0, "input_tp": -1.0, "input_lra": 5.0, "input_thresh": -28.0, "target_offset": 0.0}
    d = json.loads(m.group(0))
    return {k: float(v) if k != "normalization_type" else v for k, v in d.items()}


def make_mask(d: int, feather: float, path: Path) -> None:
    """Grey circle mask, d x d, white inside, soft edge `feather` px wide."""
    y, x = np.mgrid[0:d, 0:d].astype(np.float32) + 0.5
    r = np.hypot(x - d / 2, y - d / 2)
    radius = d / 2 - 1.0
    a = np.clip((radius - r) / max(feather, 1.0) + 0.5, 0, 1)
    Image.fromarray((a * 255).astype(np.uint8), "L").save(path)


def make_ring(
    d: int,
    width: float,
    color: tuple[int, int, int],
    shadow: float,
    path: Path,
    *,
    style: str = "gold",
    vignette: float = 0.22,
) -> int:
    """RGBA ring + optional inner portrait vignette + soft offset drop shadow.

    Returns padding so the caller can offset the overlay.
    """
    if style == "flat":
        pad = int(shadow * 2 + width + 2)
        D = d + 2 * pad
        y, x = np.mgrid[0:D, 0:D].astype(np.float32) + 0.5
        r = np.hypot(x - D / 2, y - D / 2)
        radius = d / 2
        inner = np.clip(r - (radius - width) + 0.5, 0, 1)
        outer = np.clip(radius - r + 0.5, 0, 1)
        ring_a = inner * outer
        sh = (np.clip(1 - (r - radius) / shadow, 0, 1) * (r >= radius - 1)) ** 2 * 0.45 if shadow > 0 else np.zeros_like(r)
        rgba = np.zeros((D, D, 4), np.float32)
        rgba[..., :3] = np.array(color, np.float32)[None, None, :] * ring_a[..., None]
        alpha = ring_a + sh * (1 - ring_a)
        with np.errstate(invalid="ignore", divide="ignore"):
            rgba[..., :3] = np.where(alpha[..., None] > 0, rgba[..., :3] / alpha[..., None], 0)
        rgba[..., 3] = alpha * 255
        Image.fromarray(rgba.clip(0, 255).astype(np.uint8), "RGBA").save(path)
        return pad

    # Refined antique-gold metallic beveled medallion ring + subtle inner vignette + offset drop shadow
    pad = int(shadow * 1.45 + width + 8)
    D = d + 2 * pad
    y, x = np.mgrid[0:D, 0:D].astype(np.float32) + 0.5
    cx, cy = D / 2.0, D / 2.0
    r = np.hypot(x - cx, y - cy)
    radius = d / 2.0

    # Directional metallic-gold light from top-left (-135 deg)
    ang = np.arctan2(y - cy, x - cx)
    light = 0.5 + 0.5 * np.cos(ang + 2.356)
    u = np.clip((r - (radius - width)) / max(width, 1.0), 0, 1)
    bevel = 0.74 + 0.26 * np.sin(u * np.pi)

    # RGB antique-gold palette matching the 18th-century oil portrait's gold embroidery
    bronze = np.array([152, 120, 78], np.float32)   # warm burnished bronze
    gold = np.array([210, 178, 124], np.float32)    # antique gold
    hi = np.array([246, 232, 196], np.float32)      # sunlit champagne highlight
    t1 = np.clip(light * 1.35, 0, 1)[..., None]
    t2 = (np.clip((light - 0.65) / 0.35, 0, 1) ** 1.6)[..., None]
    ring_rgb = ((bronze * (1 - t1) + gold * t1) * (1 - t2) + hi * t2) * bevel[..., None]

    # Crisp dark inner & outer 1px micro-bevel lines for clean contrast on any footage
    inner_line = np.exp(-((r - (radius - width)) / 0.9) ** 2) * 0.52
    outer_line = np.exp(-((r - radius) / 0.9) ** 2) * 0.42
    ring_rgb = ring_rgb * (1.0 - np.clip(inner_line + outer_line, 0, 0.62)[..., None])

    inner = np.clip(r - (radius - width) + 0.5, 0, 1)
    outer = np.clip(radius - r + 0.5, 0, 1)
    ring_a = inner * outer

    # Subtle dark inner vignette just inside the ring so the portrait sits recessed in the medallion
    in_r = radius - width
    if vignette > 0:
        vig_t = np.clip((r - in_r * 0.78) / max(in_r * 0.22, 1.0), 0, 1) ** 1.8
        vig_a = vig_t * vignette * (r < in_r + 0.5)
    else:
        vig_a = np.zeros_like(r)

    # Soft multi-layer offset drop shadow outside the medallion
    if shadow > 0:
        r_sh = np.hypot(x - cx, y - (cy + d * 0.012))
        sh_tight = (np.clip(1 - (r_sh - radius) / (shadow * 0.35), 0, 1) * (r_sh >= radius - 2)) ** 2.0 * 0.42
        sh_wide = (np.clip(1 - (r_sh - radius) / shadow, 0, 1) * (r_sh >= radius - 2)) ** 2.4 * 0.30
        sh_a = np.clip(sh_tight + sh_wide, 0, 0.60) * (r >= radius - 1.5)
    else:
        sh_a = np.zeros_like(r)

    # Composite layers (premultiplied): shadow/vignette are warm near-black (16, 12, 8)
    dark_rgb = np.array([16.0, 12.0, 8.0], np.float32)[None, None, :]
    under_a = np.clip(sh_a + vig_a, 0, 1)
    under_rgb = dark_rgb * under_a[..., None]

    # Ring over under-layer
    out_a = ring_a + under_a * (1.0 - ring_a)
    out_rgb_pre = ring_rgb * ring_a[..., None] + under_rgb * (1.0 - ring_a)[..., None]

    rgba = np.zeros((D, D, 4), np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        rgba[..., :3] = np.where(out_a[..., None] > 1e-5, out_rgb_pre / out_a[..., None], 0)
    rgba[..., 3] = out_a * 255.0
    Image.fromarray(rgba.clip(0, 255).astype(np.uint8), "RGBA").save(path)
    return pad


CORNERS = {
    "br": ("W-w-{m}", "H-h-{m}"),
    "bl": ("{m}", "H-h-{m}"),
    "tr": ("W-w-{m}", "{m}"),
    "tl": ("{m}", "{m}"),
}


def compose(
    background: str,
    avatar: str,
    output: str,
    *,
    corner: str = "br",
    size_frac: float = 0.30,
    margin_frac: float = 0.035,
    crop: tuple[float, float, float] | None = (0.495, 0.41, 0.68),
    ring_style: str = "gold",
    ring_color: str = "f2e6c9",
    ring_frac: float | None = None,
    feather_px: float = 1.5,
    bg_target_lufs: float = -29.0,
    voice_target_lufs: float = -16.2,
    ducking: bool = True,
    bg_volume: float | None = None,
    start: float = 0.0,
    label: str | None = None,
    crf: int = 20,
) -> None:
    """Overlay `avatar` (with its audio) as a medallion circle on `background`.

    crop: (cx, cy, side) as fractions of the avatar frame (cx, cy centre;
    side relative to the frame's shorter edge). None = centred square.
    The output is as long as the avatar (narration) track, preserving the
    background video's frame rate and stereo 48 kHz ambience.
    """
    Path(output).resolve().parent.mkdir(parents=True, exist_ok=True)
    W, H = video_size(background)
    aw, ah = video_size(avatar)
    d = int(round(min(W, H) * size_frac / 2) * 2)
    m = int(round(min(W, H) * margin_frac))
    rf = ring_frac if ring_frac is not None else (0.0155 if ring_style == "gold" else 0.025)
    ring_w = max(2.5, d * rf)
    shadow = d * (0.070 if ring_style == "gold" else 0.04)

    if crop is None:
        side = min(aw, ah)
        cx, cy = aw / 2, ah / 2
    else:
        side = min(aw, ah) * crop[2]
        cx, cy = aw * crop[0], ah * crop[1]
    side = int(min(side, aw, ah)) // 2 * 2
    x0 = int(np.clip(cx - side / 2, 0, aw - side))
    y0 = int(np.clip(cy - side / 2, 0, ah - side))

    rc = tuple(int(ring_color[i : i + 2], 16) for i in (0, 2, 4))
    tmp = Path(tempfile.mkdtemp(prefix="compose_"))
    try:
        mask_p, ring_p = tmp / "mask.png", tmp / "ring.png"
        make_mask(d, feather_px, mask_p)
        pad = make_ring(d, ring_w, rc, shadow, ring_p, style=ring_style)
        dur = duration(avatar)
        fps_bg = video_fps(background)
        # Match exact frame-quantized output video length so audio never stops early
        out_dur = math.ceil(dur * fps_bg) / fps_bg
        bg_dur = duration(background)
        avail_bg = max(bg_dur - start, 1.0)
        # If the background clip already covers (nearly) the full narration, hold its
        # final frame via tpad instead of looping back to frame 0 (avoids 1-2 frame flashes!).
        if avail_bg >= out_dur - 1.5:
            bg_loops = 0
            bg_pad_f = ",tpad=stop_mode=clone:stop_duration=2"
        else:
            bg_loops = max(0, int(math.ceil((out_dur + 1.0) / avail_bg)) - 1)
            bg_pad_f = ""
        bg_loop_args = ["-stream_loop", str(bg_loops)] if bg_loops > 0 else []

        px, py = (s.format(m=m) for s in CORNERS[corner])
        rx = px.replace("w", str(d)).replace("W", "W") + f"-{pad}"
        ry = py.replace("h", str(d)).replace("H", "H") + f"-{pad}"
        ax = px.replace("w", str(d))
        ay = py.replace("h", str(d))

        fc = [
            f"[1:v]crop={side}:{side}:{x0}:{y0},scale={d}:{d}:flags=lanczos,"
            f"format=rgba,setsar=1[av0]",
            f"[2:v]format=gray,setsar=1[mk]",
            f"[av0][mk]alphamerge=shortest=1[av]",
            f"[0:v]setsar=1{bg_pad_f}[bg]",
            f"[bg][av]overlay=x={ax}:y={ay}:shortest=1[v1]",
            f"[v1][3:v]overlay=x={rx}:y={ry}:shortest=1[v2]",
        ]
        last = "v2"
        if label:
            fs = max(14, int(min(W, H) * 0.022))
            esc = label.replace(":", r"\:").replace("'", r"\'")
            ly = f"{ay}+{d}+{int(fs * 0.6)}" if corner.startswith("t") else f"{ay}-{int(fs * 1.8)}"
            lx = f"{ax}+({d}-tw)/2"
            fc.append(
                f"[{last}]drawtext=text='{esc}':fontsize={fs}:fontcolor=white@0.9:"
                f"box=1:boxcolor=black@0.45:boxborderw={int(fs * 0.35)}:x={lx}:y={ly}[v3]"
            )
            last = "v3"

        # --- Step 1: Broadcast 48 kHz stereo audio mastering & dynamic ducking ---
        # Running audio mastering as a short dedicated pass (~0.5 s) avoids
        # ffmpeg filtergraph deadlocks between looped video and sidechaincompress.
        vox_p = tmp / "vox.wav"
        mix_p = tmp / "mix.wav"
        voice_pre = (
            "aresample=48000,highpass=f=80,"
            "equalizer=f=260:width_type=q:w=1.2:g=-1.5,"
            "equalizer=f=3000:width_type=q:w=1.2:g=1.5"
        )
        vm = measure_lufs(avatar, voice_pre)
        voice_ln = (
            f"loudnorm=I={voice_target_lufs}:TP=-1.5:LRA=11:"
            f"measured_I={vm['input_i']:.2f}:measured_TP={vm['input_tp']:.2f}:"
            f"measured_LRA={vm['input_lra']:.2f}:measured_thresh={vm['input_thresh']:.2f}:"
            f"offset={vm['target_offset']:.2f}:linear=true"
        )
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-y", "-loglevel", "error",
                "-i", avatar, "-vn",
                "-af", (
                    f"{voice_pre},{voice_ln},"
                    f"aformat=sample_rates=48000:channel_layouts=stereo,"
                    f"apad=whole_dur={out_dur + 0.2:.3f},atrim=0:{out_dur + 0.2:.3f}"
                ),
                "-c:a", "pcm_s16le", str(vox_p),
            ],
            check=True,
        )

        fade_out_t = max(0.0, out_dur - 0.35)
        if has_audio(background) and (bg_volume is None or bg_volume > 0):
            if bg_volume is not None:
                bg_gain_db = 20.0 * np.log10(max(bg_volume, 1e-4))
            else:
                bm = measure_lufs(background, "aresample=48000", start=start, dur=out_dur)
                bg_gain_db = float(np.clip(bg_target_lufs - bm["input_i"], -24.0, 6.0))

            # Feed vox.wav twice (inputs 1 and 2) so sidechaincompress & amix never share asplit
            afc = [
                f"[0:a]aresample=48000,aformat=sample_rates=48000:channel_layouts=stereo,"
                f"apad=whole_dur={out_dur + 0.2:.3f},atrim=0:{out_dur + 0.2:.3f},asetpts=PTS-STARTPTS,"
                f"equalizer=f=1800:width_type=q:w=1.0:g=-2.5,"
                f"volume={bg_gain_db:.2f}dB[bg_bed]",
            ]
            if ducking:
                # Smooth broadcast ducking (~9-11 dB during speech, gentle 550 ms release)
                afc.append(
                    "[bg_bed][1:a]sidechaincompress="
                    "threshold=0.032:ratio=3.3:attack=40:release=550:knee=4:makeup=1[bga]"
                )
            else:
                afc.append("[bg_bed]anull[bga]")
            afc.append(
                f"[bga][2:a]amix=inputs=2:duration=first:normalize=0,"
                f"alimiter=limit=0.85:level=false:attack=5:release=50,"
                f"apad=whole_dur={out_dur:.3f},atrim=0:{out_dur:.3f},"
                f"afade=t=in:st=0:d=0.04,afade=t=out:st={fade_out_t:.3f}:d=0.35[a]"
            )
            subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-y", "-loglevel", "error",
                    "-ss", str(start), *bg_loop_args, "-t", f"{out_dur + 0.8:.3f}", "-i", background,
                    "-i", str(vox_p),
                    "-i", str(vox_p),
                    "-filter_complex", ";".join(afc),
                    "-map", "[a]", "-t", f"{out_dur:.3f}",
                    "-c:a", "pcm_s16le", str(mix_p),
                ],
                check=True,
            )
        else:
            subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-y", "-loglevel", "error",
                    "-i", str(vox_p),
                    "-af", (
                        f"apad=whole_dur={out_dur:.3f},atrim=0:{out_dur:.3f},"
                        f"afade=t=in:st=0:d=0.04,afade=t=out:st={fade_out_t:.3f}:d=0.35"
                    ),
                    "-t", f"{out_dur:.3f}", "-c:a", "pcm_s16le", str(mix_p),
                ],
                check=True,
            )

        # --- Step 2: Video compositing + muxing mastered stereo audio ---
        # Loop mask & ring PNGs continuously with shortest=1 on alphamerge/overlays
        # so mid-stream B-roll metadata changes (e.g. concat of still cards + video)
        # that trigger ffmpeg filtergraph re-init never starve single-frame PNGs.
        fps_av = video_fps(avatar)
        cmd = [
            "ffmpeg", "-nostdin", "-y", "-loglevel", "error",
            "-ss", str(start), *bg_loop_args, "-t", f"{out_dur + 0.8:.3f}", "-i", background,
            "-i", avatar,
            "-loop", "1", "-framerate", f"{fps_av:.3f}", "-i", str(mask_p),
            "-loop", "1", "-framerate", f"{fps_bg:.3f}", "-i", str(ring_p),
            "-i", str(mix_p),
            "-filter_complex", ";".join(fc),
            "-map", f"[{last}]", "-map", "4:a:0",
            "-t", f"{out_dur:.3f}",
            "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
            "-movflags", "+faststart", output,
        ]
        subprocess.run(cmd, check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("background")
    p.add_argument("avatar")
    p.add_argument("output")
    p.add_argument("--corner", default="br", choices=CORNERS)
    p.add_argument("--size", type=float, default=0.30, help="circle diameter / shorter edge")
    p.add_argument("--crop", type=float, nargs=3, default=[0.495, 0.41, 0.68],
                   metavar=("CX", "CY", "SIDE"))
    p.add_argument("--ring-style", default="gold", choices=["gold", "flat"])
    p.add_argument("--ring-color", default="f2e6c9")
    p.add_argument("--bg-lufs", type=float, default=-29.0)
    p.add_argument("--voice-lufs", type=float, default=-16.2)
    p.add_argument("--no-ducking", action="store_true")
    p.add_argument("--bg-volume", type=float, default=None)
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--label", default=None)
    a = p.parse_args()
    compose(
        a.background, a.avatar, a.output,
        corner=a.corner,
        size_frac=a.size,
        crop=tuple(a.crop) if a.crop else None,
        ring_style=a.ring_style,
        ring_color=a.ring_color,
        bg_target_lufs=a.bg_lufs,
        voice_target_lufs=a.voice_lufs,
        ducking=not a.no_ducking,
        bg_volume=a.bg_volume,
        start=a.start,
        label=a.label,
    )


if __name__ == "__main__":
    main()
