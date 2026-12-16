"""Dynamic OBS webcam & gameplay crop detector for flexible streamer layouts.

Detects where the streamer placed their OBS webcam overlay (top-left, top-right,
bottom-left, bottom-right, custom, or camera-off) using OpenCV YuNet face detection
combined with temporal static-border persistence across multi-timestamp frames.

When a webcam box is found, `gameplay_crop` automatically shifts away from the
webcam edge while keeping the FPS crosshair inside the safe action zone.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

from pipeline_utils import clamp, run_command

_DEFAULT_YUNET_PATH = Path(__file__).resolve().parent / "assets" / "models" / "face_detection_yunet_2023mar.onnx"


def _even_int(value: float, minimum: int = 2) -> int:
    rounded = int(round(value / 2.0)) * 2
    return max(minimum, rounded)


def compute_non_overlapping_gameplay_crop(
    webcam_crop: dict[str, int],
    src_w: int,
    src_h: int,
    desired_w: int = 1080,
    desired_h: int = 1080,
) -> dict[str, int]:
    """Compute a gameplay crop box that avoids the detected webcam while keeping crosshair centered."""
    gp_w = _even_int(min(src_w, max(320, desired_w)))
    gp_h = _even_int(min(src_h, max(320, desired_h)))
    gp_y = _even_int(clamp((src_h - gp_h) / 2.0, 0.0, float(max(0, src_h - gp_h))), minimum=0)

    center_x = (src_w - gp_w) / 2.0
    max_x = float(max(0, src_w - gp_w))
    wc_x = float(webcam_crop["x"])
    wc_w = float(webcam_crop["w"])
    wc_cx = wc_x + wc_w / 2.0
    margin = 8.0

    # Keep screen crosshair (src_w / 2) comfortably inside [0.28 .. 0.72] of gameplay_crop width
    crosshair_x = src_w / 2.0
    safe_min_x = max(0.0, crosshair_x - gp_w * 0.72)
    safe_max_x = min(max_x, crosshair_x - gp_w * 0.28)
    if safe_min_x > safe_max_x:
        safe_min_x, safe_max_x = 0.0, max_x

    if wc_cx < src_w * 0.42:
        # Webcam on left -> push gameplay crop right past webcam edge
        gp_x = clamp(max(center_x, wc_x + wc_w + margin), safe_min_x, safe_max_x)
    elif wc_cx > src_w * 0.58:
        # Webcam on right -> push gameplay crop left before webcam edge
        gp_x = clamp(min(center_x, wc_x - gp_w - margin), safe_min_x, safe_max_x)
    else:
        gp_x = clamp(center_x, safe_min_x, safe_max_x)

    return {"x": _even_int(gp_x, minimum=0), "y": gp_y, "w": gp_w, "h": gp_h}


def _cluster_persistent_faces(
    detections: list[dict[str, float]],
    total_frames: int,
    radius: float = 0.09,
) -> list[dict[str, float]]:
    """Find the most consistent spatial face cluster across sampled frames."""
    if not detections:
        return []

    best_cluster: list[dict[str, float]] = []
    best_rank: tuple[int, float] = (0, 0.0)
    for pt in detections:
        members = [
            other for other in detections
            if abs(other["cx"] - pt["cx"]) <= radius and abs(other["cy"] - pt["cy"]) <= radius
        ]
        # Distinct frame indices only (ignore multiple hits inside one frame)
        by_frame: dict[int, dict[str, float]] = {}
        for m in members:
            fidx = int(m["frame_idx"])
            if fidx not in by_frame or m["score"] > by_frame[fidx]["score"]:
                by_frame[fidx] = m
        unique_members = list(by_frame.values())
        avg_score = sum(m["score"] for m in unique_members) / max(1, len(unique_members))
        rank = (len(unique_members), avg_score)
        if rank > best_rank:
            best_rank = rank
            best_cluster = unique_members

    min_required = 1 if total_frames <= 2 else max(2, math.ceil(total_frames * 0.35))
    if len(best_cluster) < min_required:
        return []
    return best_cluster


def _trace_horizontal_span(
    edge_row: Any,
    center_x: int,
    min_x: int,
    max_x: int,
    thresh: float,
    max_gap: int = 4,
) -> tuple[int, int]:
    """Trace left and right along a persistent horizontal edge row starting from face center."""
    lx = center_x
    gaps = 0
    for x in range(center_x, min_x - 1, -1):
        if float(edge_row[x]) >= thresh:
            lx = x
            gaps = 0
        else:
            gaps += 1
            if gaps > max_gap:
                break

    rx = center_x
    gaps = 0
    for x in range(center_x, max_x):
        if float(edge_row[x]) >= thresh:
            rx = x
            gaps = 0
        else:
            gaps += 1
            if gaps > max_gap:
                break
    return lx, rx


def _snap_box_around_face(
    frames: list[Any],
    face_stats: dict[str, float],
    src_w: int,
    src_h: int,
) -> dict[str, int]:
    """Snap to persistent OBS webcam rectangle borders around a face, or synthesize a clean 16:9 crop."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    h, w = frames[0].shape[:2]
    fx = face_stats["cx"]
    fy = face_stats["cy"]
    fw = face_stats["w"]
    fh = face_stats["h"]

    # Fallback / prior 16:9 framing centered cleanly on head & shoulders
    prior_h = clamp(max(fh * 3.25, 0.24), 0.18, 0.42)
    prior_w = clamp(prior_h * (16.0 / 9.0) * (src_h / float(src_w)), 0.16, 0.42)
    prior_y1 = clamp(fy - prior_h * 0.42, 0.0, 1.0 - prior_h)
    prior_x1 = clamp(fx - prior_w * 0.48, 0.0, 1.0 - prior_w)

    if len(frames) < 2:
        return {
            "x": _even_int(prior_x1 * src_w, minimum=0),
            "y": _even_int(prior_y1 * src_h, minimum=0),
            "w": _even_int(prior_w * src_w),
            "h": _even_int(prior_h * src_h),
        }

    gx_stack, gy_stack = [], []
    for im in frames:
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx_stack.append(np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)))
        gy_stack.append(np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)))
    med_gx = np.percentile(np.stack(gx_stack, axis=0), 25, axis=0)
    med_gy = np.percentile(np.stack(gy_stack, axis=0), 25, axis=0)

    fx_px = int(clamp(fx * w, 1, w - 2))
    fy_px = int(clamp(fy * h, 1, h - 2))
    half_fh = max(4, int(fh * h * 0.5))
    half_fw = max(4, int(fw * w * 0.5))

    x_band_l = max(0, fx_px - int(0.10 * w))
    x_band_r = min(w, fx_px + int(0.10 * w))

    # Find top & bottom persistent horizontal overlay edges bounding the face
    top_min = max(0, fy_px - int(0.32 * h))
    top_max = max(top_min + 1, fy_px - int(0.35 * half_fh))
    top_profile = med_gy[top_min:top_max, x_band_l:x_band_r].mean(axis=1) if top_max > top_min else np.zeros(1)
    y1 = top_min + int(np.argmax(top_profile))

    bot_min = min(h - 1, fy_px + int(0.45 * half_fh))
    bot_max = min(h, fy_px + int(0.34 * h))
    bot_profile = med_gy[bot_min:bot_max, x_band_l:x_band_r].mean(axis=1) if bot_max > bot_min else np.zeros(1)
    y2 = bot_min + int(np.argmax(bot_profile))

    # Trace horizontal edge span along top and bottom border rows
    h_thresh = max(18.0, float(np.percentile(med_gy, 88)))
    span_l_max = max(0, fx_px - int(0.38 * w))
    span_r_min = min(w - 1, fx_px + int(0.38 * w))
    tl, tr = _trace_horizontal_span(med_gy[y1], fx_px, span_l_max, span_r_min, h_thresh)
    bl, br = _trace_horizontal_span(med_gy[y2], fx_px, span_l_max, span_r_min, h_thresh)

    cand_h_norm = (y2 - y1) / float(h)
    valid_top_bottom = (
        float(top_profile.max()) >= 16.0
        and float(bot_profile.max()) >= 16.0
        and 0.14 <= cand_h_norm <= 0.45
        and (y2 - y1) >= fh * h * 2.1
    )

    if valid_top_bottom:
        # Also verify vertical side borders along the traced span
        x_left_span = max(tl, bl) if abs(tl - bl) > 0.12 * w else min(tl, bl)
        x_right_span = min(tr, br) if abs(tr - br) > 0.12 * w else max(tr, br)
        # Refine side edges against persistent vertical edges between y1 and y2
        lx_min = max(0, min(x_left_span, fx_px - half_fw) - int(0.06 * w))
        lx_max = max(lx_min + 1, fx_px - half_fw - 2)
        left_prof = med_gx[y1:max(y1 + 1, y2), lx_min:lx_max].mean(axis=0)
        rx_min = min(w - 2, fx_px + half_fw + 2)
        rx_max = min(w, max(x_right_span, fx_px + half_fw) + int(0.06 * w))
        right_prof = med_gx[y1:max(y1 + 1, y2), rx_min:rx_max].mean(axis=0) if rx_max > rx_min else np.zeros(1)

        if float(left_prof.max()) >= 16.0 and float(right_prof.max()) >= 16.0:
            x1_cand = lx_min + int(np.argmax(left_prof))
            x2_cand = rx_min + int(np.argmax(right_prof))
            cand_w_norm = (x2_cand - x1_cand) / float(w)
            aspect = ((x2_cand - x1_cand) / float(w) * src_w) / max(1.0, cand_h_norm * src_h)
            if 0.18 <= cand_w_norm <= 0.45 and 1.55 <= aspect <= 2.05:
                return {
                    "x": _even_int(x1_cand * (src_w / float(w)), minimum=0),
                    "y": _even_int(y1 * (src_h / float(h)), minimum=0),
                    "w": _even_int((x2_cand - x1_cand) * (src_w / float(w))),
                    "h": _even_int(cand_h_norm * src_h),
                }

        # Fallback width: expand 16:9 from verified vertical height centered on face
        box_h_px = cand_h_norm * src_h
        box_w_px = clamp(box_h_px * (16.0 / 9.0), fh * src_h * 3.0, src_w * 0.42)
        x1_px = clamp((fx * src_w) - box_w_px * 0.48, 0.0, src_w - box_w_px)
        y1_px = clamp(y1 * (src_h / float(h)), 0.0, src_h - box_h_px)
        return {
            "x": _even_int(x1_px, minimum=0),
            "y": _even_int(y1_px, minimum=0),
            "w": _even_int(box_w_px),
            "h": _even_int(box_h_px),
        }

    return {
        "x": _even_int(prior_x1 * src_w, minimum=0),
        "y": _even_int(prior_y1 * src_h, minimum=0),
        "w": _even_int(prior_w * src_w),
        "h": _even_int(prior_h * src_h),
    }


def detect_obs_layout_from_frames(
    frame_paths: list[Path],
    src_w: int,
    src_h: int,
    base_obs_layout: dict[str, Any] | None = None,
    model_path: Path | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Detect OBS webcam vs gameplay layout from sampled frame images."""
    base_cfg = dict(base_obs_layout or {})
    desired_gp = dict(base_cfg.get("gameplay_crop") or {"x": 260, "y": 0, "w": 1080, "h": 1080})
    top_h = int(base_cfg.get("split_top_height", 1260))
    bot_h = int(base_cfg.get("split_bottom_height", 660))
    explicit_mode = str(base_cfg.get("mode", "auto")).strip().lower()

    if explicit_mode == "gameplay_only":
        return {
            "source_width": src_w,
            "source_height": src_h,
            "mode": "gameplay_only",
            "gameplay_crop": desired_gp,
            "webcam_crop": dict(base_cfg.get("webcam_crop") or {"x": 1350, "y": 760, "w": 560, "h": 315}),
            "split_top_height": top_h,
            "split_bottom_height": bot_h,
            "detector_source": "config_fixed",
        }

    if explicit_mode not in {"auto", "auto_split_webcam", "split_webcam_auto"} and not bool(
        base_cfg.get("auto_detect_webcam", False)
    ):
        # Honor static explicit split_webcam unless auto_detect_webcam is enabled
        return {
            "source_width": src_w,
            "source_height": src_h,
            "mode": explicit_mode or "split_webcam",
            "gameplay_crop": desired_gp,
            "webcam_crop": dict(base_cfg.get("webcam_crop") or {"x": 1350, "y": 760, "w": 560, "h": 315}),
            "split_top_height": top_h,
            "split_bottom_height": bot_h,
            "detector_source": "config_fixed",
        }

    yunet_path = Path(model_path or _DEFAULT_YUNET_PATH)
    valid_paths = [Path(p) for p in frame_paths if Path(p).exists()]
    if not valid_paths or not yunet_path.exists():
        return {
            **base_cfg,
            "source_width": src_w,
            "source_height": src_h,
            "mode": "split_webcam" if explicit_mode == "auto" else explicit_mode,
            "gameplay_crop": desired_gp,
            "webcam_crop": dict(base_cfg.get("webcam_crop") or {"x": 1350, "y": 760, "w": 560, "h": 315}),
            "split_top_height": top_h,
            "split_bottom_height": bot_h,
            "detector_source": "fallback_missing_frames_or_model",
        }

    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
    except ImportError:
        return {
            **base_cfg,
            "source_width": src_w,
            "source_height": src_h,
            "mode": "split_webcam" if explicit_mode == "auto" else explicit_mode,
            "detector_source": "fallback_no_cv2",
        }

    loaded_frames: list[Any] = []
    for fp in valid_paths:
        img = cv2.imread(str(fp))
        if img is not None and img.size > 0:
            loaded_frames.append(img)

    if not loaded_frames:
        return {
            **base_cfg,
            "source_width": src_w,
            "source_height": src_h,
            "mode": "gameplay_only",
            "gameplay_crop": compute_non_overlapping_gameplay_crop(
                {"x": src_w, "y": 0, "w": 0, "h": 0}, src_w, src_h,
                desired_w=int(desired_gp.get("w", 1080)),
                desired_h=int(desired_gp.get("h", 1080)),
            ),
            "detector_source": "fallback_unreadable_frames",
        }

    h, w = loaded_frames[0].shape[:2]
    det = cv2.FaceDetectorYN.create(str(yunet_path), "", (w, h), 0.55, 0.3, 500)
    detections: list[dict[str, float]] = []
    for f_idx, im in enumerate(loaded_frames):
        ih, iw = im.shape[:2]
        if (iw, ih) != (w, h):
            im = cv2.resize(im, (w, h))
            loaded_frames[f_idx] = im
        det.setInputSize((w, h))
        _, raw = det.detect(im)
        if raw is None:
            continue
        for row in raw:
            fx, fy, fw_px, fh_px, score = float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[14])
            # Ignore tiny background NPC portraits (<2% height) or absurdly huge false positives
            if fh_px / float(h) < 0.032 or fh_px / float(h) > 0.30:
                continue
            detections.append(
                {
                    "frame_idx": float(f_idx),
                    "cx": (fx + fw_px / 2.0) / float(w),
                    "cy": (fy + fh_px / 2.0) / float(h),
                    "w": fw_px / float(w),
                    "h": fh_px / float(h),
                    "score": score,
                }
            )

    cluster = _cluster_persistent_faces(detections, total_frames=len(loaded_frames))
    if not cluster:
        # No camera face present across sampled frames -> clean full gameplay_only
        gp_center = {
            "x": _even_int(max(0.0, (src_w - int(desired_gp.get("w", 1080))) / 2.0), minimum=0),
            "y": _even_int(max(0.0, (src_h - int(desired_gp.get("h", 1080))) / 2.0), minimum=0),
            "w": _even_int(min(src_w, int(desired_gp.get("w", 1080)))),
            "h": _even_int(min(src_h, int(desired_gp.get("h", 1080)))),
        }
        if logger:
            logger.info("Auto-layout detector: no persistent webcam face found -> mode=gameplay_only")
        return {
            "source_width": src_w,
            "source_height": src_h,
            "mode": "gameplay_only",
            "gameplay_crop": gp_center,
            "webcam_crop": dict(base_cfg.get("webcam_crop") or {"x": 1350, "y": 760, "w": 560, "h": 315}),
            "split_top_height": top_h,
            "split_bottom_height": bot_h,
            "detector_source": "auto_no_webcam_found",
        }

    face_stats = {
        "cx": float(np.median([c["cx"] for c in cluster])),
        "cy": float(np.median([c["cy"] for c in cluster])),
        "w": float(np.median([c["w"] for c in cluster])),
        "h": float(np.median([c["h"] for c in cluster])),
        "confidence": float(np.mean([c["score"] for c in cluster])),
    }
    webcam_crop = _snap_box_around_face(loaded_frames, face_stats, src_w=src_w, src_h=src_h)
    gameplay_crop = compute_non_overlapping_gameplay_crop(
        webcam_crop=webcam_crop,
        src_w=src_w,
        src_h=src_h,
        desired_w=int(desired_gp.get("w", 1080)),
        desired_h=int(desired_gp.get("h", 1080)),
    )
    if logger:
        logger.info(
            "Auto-layout detector: webcam=%s gameplay=%s (face_hits=%d/%d, conf=%.2f)",
            webcam_crop,
            gameplay_crop,
            len(cluster),
            len(loaded_frames),
            face_stats["confidence"],
        )

    return {
        "source_width": src_w,
        "source_height": src_h,
        "mode": "split_webcam",
        "gameplay_crop": gameplay_crop,
        "webcam_crop": webcam_crop,
        "split_top_height": top_h,
        "split_bottom_height": bot_h,
        "detector_source": "auto_yunet_border_snap",
        "face_confidence": round(face_stats["confidence"], 3),
    }


def detect_obs_layout_for_clip(
    video_path: Path,
    clip: dict[str, Any],
    media_info: dict[str, Any],
    config: dict[str, Any],
    sample_dir: Path | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Resolve dynamic OBS layout for a single curated clip (reusing keyframes or sampling frames)."""
    obs_cfg = config.get("obs_layout", {})
    src_w = int(media_info.get("width") or obs_cfg.get("source_width", 1920))
    src_h = int(media_info.get("height") or obs_cfg.get("source_height", 1080))
    ffmpeg_bin = str(config.get("paths", {}).get("ffmpeg_bin", "ffmpeg"))

    mode = str(obs_cfg.get("mode", "auto")).strip().lower()
    if mode not in {"auto", "auto_split_webcam", "split_webcam_auto"} and not bool(
        obs_cfg.get("auto_detect_webcam", False)
    ):
        return detect_obs_layout_from_frames([], src_w, src_h, base_obs_layout=obs_cfg, logger=logger)

    frame_paths = [
        Path(str(kf["path"]))
        for kf in (clip.get("keyframes") or [])
        if isinstance(kf, dict) and kf.get("path") and Path(str(kf["path"])).exists()
    ]

    # Sample evenly spaced frames via FFmpeg if no keyframes exist on the clip dict
    if len(frame_paths) < 4 and video_path.exists() and sample_dir is not None:
        sample_dir.mkdir(parents=True, exist_ok=True)
        c_start = max(0.0, float(clip.get("start_time", 0.0)))
        c_end = max(c_start + 2.0, float(clip.get("end_time", c_start + 30.0)))
        dur = c_end - c_start
        for idx, pct in enumerate((0.10, 0.30, 0.50, 0.70, 0.90)):
            ts = clamp(c_start + dur * pct, c_start + 0.05, max(c_start + 0.1, c_end - 0.1))
            out_jpg = sample_dir / f"{clip.get('clip_id', 'clip')}_layout_{idx}.jpg"
            cmd = [
                ffmpeg_bin, "-y", "-ss", f"{ts:.3f}", "-i", str(video_path),
                "-frames:v", "1", "-vf", "scale=960:-2", "-q:v", "3", str(out_jpg),
            ]
            try:
                run_command(cmd, logger=logger)
                if out_jpg.exists():
                    frame_paths.append(out_jpg)
            except Exception:
                pass

    return detect_obs_layout_from_frames(
        frame_paths=frame_paths,
        src_w=src_w,
        src_h=src_h,
        base_obs_layout=obs_cfg,
        logger=logger,
    )
