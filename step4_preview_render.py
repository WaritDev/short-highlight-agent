"""Step 4: Vertical 9:16 Preview Renderer using FFmpeg + h264_nvenc.

Renders fast preview MP4s into Output_Shorts/ matching the DaVinci Resolve timeline:
  - Teaser cold open + silence jump-cuts with frame-locked A/V sync
  - Dual-layer 9:16 composition (Gameplay top + Webcam bottom, or Gameplay-only)
  - Dynamic smooth punch-in zoom on [ZOOM_IN] markers during reaction/clutch windows
  - Mic audio mastering (highpass=f=80, acompressor, loudnorm=I=-14:TP=-1.5:LRA=11) + game mix
  - Burned-in animated Hook Pill + safe-zone pop-in Thai/English .ass subtitles
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from pipeline_utils import SubprocessError, clamp, load_config, run_command, setup_logger


def resolve_hook_zoom_config(render_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the unified opening hook zoom & motion choreography configuration."""
    rcfg = render_cfg or {}
    hz = rcfg.get("hook_zoom") or {}
    max_scale = float(clamp(float(hz.get("max_scale", 1.28)), 1.05, 1.40))
    zoom_start = float(clamp(float(hz.get("zoom_start", 1.00)), 1.00, 1.10))
    zoom_peak = float(clamp(float(hz.get("zoom_peak", 1.18)), 1.02, max_scale))
    zoom_settle = float(clamp(float(hz.get("zoom_settle", 1.04)), 1.00, zoom_peak))

    snap_dur = float(clamp(float(hz.get("snap_duration", 0.36)), 0.15, 0.60))
    hook_dur = float(clamp(float(hz.get("hook_duration", 2.20)), 0.80, 3.00))
    settle_dur = float(clamp(float(hz.get("settle_duration", 1.35)), 0.30, max(0.30, hook_dur - snap_dur - 0.15)))
    ret_dur = float(clamp(float(hz.get("return_duration", 0.45)), 0.15, 0.90))
    raw_anchor = hz.get("anchor_xy") or [0.50, 0.46]
    anchor_x = float(clamp(float(raw_anchor[0]) if len(raw_anchor) >= 1 else 0.50, 0.15, 0.85))
    anchor_y = float(clamp(float(raw_anchor[1]) if len(raw_anchor) >= 2 else 0.46, 0.15, 0.85))

    easing = str(hz.get("easing_curve", "exp_ease_out")).strip().lower()
    if easing not in {"exp_ease_out", "cubic_ease_out"}:
        easing = "exp_ease_out"

    sfx_enabled = bool(rcfg.get("sfx_enabled", True)) and bool(hz.get("sfx_enabled", True))
    return {
        "enabled": bool(hz.get("enabled", True)) and bool(rcfg.get("zoom_enabled", True)),
        "hook_duration": round(hook_dur, 3),
        "snap_duration": round(snap_dur, 3),
        "settle_duration": round(settle_dur, 3),
        "return_duration": round(ret_dur, 3),
        "zoom_start": round(zoom_start, 3),
        "zoom_peak": round(zoom_peak, 3),
        "zoom_settle": round(zoom_settle, 3),
        "max_scale": round(max_scale, 3),
        "easing_curve": easing,
        "anchor_xy": [round(anchor_x, 4), round(anchor_y, 4)],
        "sfx_enabled": sfx_enabled,
        "sfx_gain_db": round(float(clamp(float(hz.get("sfx_gain_db", -16.0)), -26.0, -4.0)), 2),
        "polish_enabled": bool(hz.get("polish_enabled", True)),
        "polish_flash_strength": round(float(clamp(float(hz.get("polish_flash_strength", 0.055)), 0.0, 0.14)), 4),
        "polish_vignette_angle": round(float(clamp(float(hz.get("polish_vignette_angle", 0.24)), 0.0, 0.45)), 4),
        "trim_leading_silence": bool(hz.get("trim_leading_silence", True)),
    }


def _escape_filter_path(path_str: str) -> str:
    return path_str.replace("\\", "/").replace(":", r"\:")


def select_bgm_track(
    bgm_dir: Path | None,
    category: str,
    clip_id: str,
) -> Path | None:
    """Choose a mood-matched royalty-free meme BGM track deterministically by clip category."""
    if bgm_dir is None or not bgm_dir.is_dir():
        return None
    exts = {".mp3", ".wav", ".ogg", ".m4a"}
    cat_lower = category.lower()
    sub_folder = "clutch" if "clutch" in cat_lower else "funny"
    candidates = sorted(
        p for p in (bgm_dir / sub_folder).glob("*") if p.is_file() and p.suffix.lower() in exts
    )
    if not candidates:
        candidates = sorted(p for p in bgm_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    if not candidates:
        return None
    digits = "".join(ch for ch in clip_id if ch.isdigit())
    idx = (int(digits) - 1) if digits else sum(ord(c) for c in clip_id)
    return candidates[idx % len(candidates)]


def collect_sfx_events(
    sfx_dir: Path | None,
    timeline_markers: list[dict[str, Any]],
    total_duration: float,
    max_hits: int = 5,
    teaser_end: float | None = None,
    include_hook_sfx: bool = False,
    hook_onset_time: float = 0.0,
) -> list[tuple[float, Path]]:
    """Map [SFX_HIT], [ZOOM_IN], teaser transition, and opening hook impact to local WAV assets."""
    if sfx_dir is None or not sfx_dir.is_dir():
        return []
    boom_wav = sfx_dir / "boom.wav"
    whoosh_wav = sfx_dir / "whoosh.wav"
    candidates: list[tuple[float, Path]] = []

    if include_hook_sfx and total_duration >= 1.0:
        hook_wav = whoosh_wav if whoosh_wav.is_file() else (boom_wav if boom_wav.is_file() else None)
        if hook_wav is not None:
            hook_sfx_t = round(clamp(float(hook_onset_time) - 0.18, 0.0, 0.22), 3)
            candidates.append((hook_sfx_t, hook_wav))

    for mk in timeline_markers:
        label = str(mk.get("label", "")).upper()
        t = float(mk.get("timeline_time", 0.0))
        if t <= 0.1 or t >= max(0.2, total_duration - 0.2):
            continue
        if "WHOOSH" in label and whoosh_wav.is_file():
            candidates.append((t, whoosh_wav))
        elif "SFX" in label and boom_wav.is_file():
            candidates.append((t, boom_wav))
        elif "ZOOM" in label and whoosh_wav.is_file():
            candidates.append((t, whoosh_wav))

    if (
        teaser_end is not None
        and 0.25 < teaser_end < max(0.4, total_duration - 0.35)
        and whoosh_wav.is_file()
    ):
        candidates.append((float(teaser_end), whoosh_wav))

    # Sort chronologically and deduplicate SFX events closer than 0.65s so audio stays punchy
    candidates.sort(key=lambda item: item[0])
    events: list[tuple[float, Path]] = []
    for t, path in candidates:
        if events and abs(t - events[-1][0]) < 0.65:
            continue
        events.append((t, path))
        if len(events) >= max_hits:
            break
    return events


def _cover_dimensions(src_w: int, src_h: int, dst_w: int, dst_h: int) -> tuple[int, int]:
    """Compute aspect-preserving cover dimensions >= (dst_w, dst_h), rounded to even pixels."""
    if src_w <= 0 or src_h <= 0:
        return dst_w, dst_h
    scale_factor = max(dst_w / float(src_w), dst_h / float(src_h))
    w = max(dst_w, int(round((src_w * scale_factor) / 2.0)) * 2)
    h = max(dst_h, int(round((src_h * scale_factor) / 2.0)) * 2)
    return w, h


def _collect_zoom_windows(
    timeline_markers: list[dict[str, Any]] | None,
    mode: str,
    total_duration: float,
    render_cfg: dict[str, Any],
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """Build smooth (start, end, zoom_delta) windows for gameplay and webcam panes."""
    if not timeline_markers or not bool(render_cfg.get("zoom_enabled", True)):
        return [], []

    wc_scale = max(1.0, float(render_cfg.get("zoom_webcam_scale", 1.16)))
    gp_scale = max(1.0, float(render_cfg.get("zoom_gameplay_scale", 1.14)))
    companion_scale = max(1.0, float(render_cfg.get("zoom_companion_scale", 1.06)))
    zoom_dur = max(0.8, float(render_cfg.get("zoom_duration_seconds", 1.65)))

    zoom_markers = [
        mk for mk in timeline_markers if "ZOOM" in str(mk.get("label", "")).upper()
    ]
    zoom_markers.sort(key=lambda mk: float(mk.get("timeline_time", 0.0)))

    gp_windows: list[tuple[float, float, float]] = []
    wc_windows: list[tuple[float, float, float]] = []
    last_t = -10.0

    for mk in zoom_markers:
        t_mk = float(mk.get("timeline_time", 0.0))
        if t_mk - last_t < 1.8:
            continue
        t0 = max(0.0, t_mk - 0.08)
        t1 = min(total_duration, t0 + zoom_dur) if total_duration > 0 else (t0 + zoom_dur)
        if t1 - t0 < 0.65 and total_duration > 0.65:
            t0 = max(0.0, t1 - 0.65)
        if t1 - t0 < 0.45:
            continue
        last_t = t_mk

        note = str(mk.get("note", "")).lower()
        if mode != "split_webcam":
            gp_delta = gp_scale - 1.0
            wc_delta = 0.0
        else:
            face_hit = any(k in note for k in ("หน้า", "เหวอ", "ซูมหน้า", "ขำ", "ช็อก", "face", "cam", "webcam", "react"))
            gp_hit = any(k in note for k in ("ยิง", "คลัทช์", "ป้อม", "หัว", "ช็อต", "เกม", "gameplay", "aim", "clutch", "kill", "headshot"))
            if gp_hit and not face_hit:
                gp_delta = gp_scale - 1.0
                wc_delta = companion_scale - 1.0
            else:
                wc_delta = wc_scale - 1.0
                gp_delta = companion_scale - 1.0

        if gp_delta > 0.005:
            gp_windows.append((round(t0, 3), round(t1, 3), round(gp_delta, 3)))
        if wc_delta > 0.005:
            wc_windows.append((round(t0, 3), round(t1, 3), round(wc_delta, 3)))

        if len(gp_windows) >= 6 or len(wc_windows) >= 6:
            break

    return gp_windows, wc_windows


def _build_hook_zoom_delta_expr(hook_window: dict[str, Any], time_var: str = "it") -> str:
    """Build piecewise C0 smooth excess-zoom expression (0.0 .. peak-1.0) for the 0-3s hook window."""
    t0 = float(hook_window["t0"])
    t_peak = float(hook_window["t_peak"])
    t_settle = float(hook_window["t_settle"])
    t_end = float(hook_window["t_end"])
    d0 = max(0.0, float(hook_window["zoom_start"]) - 1.0)
    dp = max(0.0, float(hook_window["zoom_peak"]) - 1.0)
    ds = clamp(float(hook_window["zoom_settle"]) - 1.0, 0.0, dp)
    easing = str(hook_window.get("easing_curve", "exp_ease_out"))

    snap_dur = max(0.10, t_peak - t0)
    settle_dur = max(0.15, t_settle - t_peak)
    ret_dur = max(0.15, t_end - t_settle)

    prog_snap = f"clip(({time_var}-{t0:.3f})/{snap_dur:.3f},0,1)"
    if easing == "cubic_ease_out":
        snap_curve = f"(1-pow(1-{prog_snap},3))"
    else:
        snap_curve = f"((1-exp(-6*{prog_snap}))/0.997521)"

    phase1 = f"gte({time_var},{t0:.3f})*lt({time_var},{t_peak:.3f})*({d0:.4f}+{dp - d0:.4f}*{snap_curve})"
    phase2 = (
        f"gte({time_var},{t_peak:.3f})*lt({time_var},{t_settle:.3f})*"
        f"({dp:.4f}+({ds - dp:.4f})*0.5*(1-cos(PI*clip(({time_var}-{t_peak:.3f})/{settle_dur:.3f},0,1))))"
    )
    phase3 = (
        f"gte({time_var},{t_settle:.3f})*lte({time_var},{t_end:.3f})*"
        f"({ds:.4f}*0.5*(1+cos(PI*clip(({time_var}-{t_settle:.3f})/{ret_dur:.3f},0,1))))"
    )
    return f"({phase1}+{phase2}+{phase3})"


def _build_zoom_delta_expr(windows: list[tuple[float, float, float]], time_var: str = "it") -> str:
    """Build per-frame raised-cosine punch-in excess-zoom expression for marker windows."""
    if not windows:
        return "0"
    terms = [
        f"{delta:.3f}*0.5*(1-cos(PI*min(clip(({time_var}-{t0:.3f})/0.20,0,1),clip(({t1:.3f}-{time_var})/0.35,0,1))))"
        for t0, t1, delta in windows
    ]
    combined = terms[0]
    for term in terms[1:]:
        combined = f"max({combined},{term})"
    return combined


def _build_zoom_expr(
    windows: list[tuple[float, float, float]],
    hook_window: dict[str, Any] | None = None,
    max_scale: float = 1.28,
    time_var: str = "it",
) -> str:
    """Combine opening hook choreography + marker punch-in zooms safely capped at max_scale."""
    hook_delta = _build_hook_zoom_delta_expr(hook_window, time_var=time_var) if hook_window else ""
    mark_delta = _build_zoom_delta_expr(windows, time_var=time_var) if windows else ""
    if hook_delta and mark_delta:
        combined = f"1+max({hook_delta},{mark_delta})"
    elif hook_delta:
        combined = f"1+{hook_delta}"
    elif mark_delta:
        combined = f"1+{mark_delta}"
    else:
        return "1.0"
    return f"min({max_scale:.3f},max(1,{combined}))"


def _build_hook_window_spec(
    hook_cfg: dict[str, Any],
    total_duration: float,
    hook_choreography: dict[str, Any] | None,
    pane_role: str,
    mode: str,
) -> dict[str, Any] | None:
    """Construct the opening hook window timeline parameters for gameplay or webcam pane."""
    if not hook_cfg.get("enabled", True) or total_duration < 0.85:
        return None
    choreo = hook_choreography or {}
    focal_layer = str(choreo.get("focal_layer", "gameplay")).lower()
    if mode != "split_webcam" and pane_role != "gameplay":
        return None

    # Primary focal pane gets full hook_zoom; companion pane gets subtle 1.04x-1.06x breathing motion
    is_focal = (pane_role == focal_layer) or (mode != "split_webcam")
    if is_focal:
        z_peak = float(hook_cfg["zoom_peak"])
        z_settle = float(hook_cfg["zoom_settle"])
    elif pane_role == "gameplay":
        # Even during facecam banter hooks, give top gameplay subtle depth rather than dead stillness
        z_peak = min(float(hook_cfg["max_scale"]), 1.07)
        z_settle = 1.02
    else:
        return None

    t0 = 0.0
    onset = float(choreo.get("onset_time", hook_cfg["snap_duration"]))
    snap_dur = clamp(onset, 0.15, float(hook_cfg["snap_duration"]) + 0.12)
    t_peak = round(t0 + snap_dur, 3)
    max_hook_end = min(3.0, float(hook_cfg["hook_duration"]), max(0.80, total_duration - 0.10))
    t_settle = round(clamp(t_peak + float(hook_cfg["settle_duration"]), t_peak + 0.25, max(t_peak + 0.30, max_hook_end - 0.25)), 3)
    t_end = round(clamp(t_settle + float(hook_cfg["return_duration"]), t_settle + 0.18, max(t_settle + 0.20, min(3.0, total_duration))), 3)

    return {
        "t0": t0,
        "t_peak": t_peak,
        "t_settle": t_settle,
        "t_end": t_end,
        "zoom_start": float(hook_cfg["zoom_start"]),
        "zoom_peak": z_peak,
        "zoom_settle": z_settle,
        "easing_curve": str(hook_cfg["easing_curve"]),
        "polish_enabled": bool(hook_cfg["polish_enabled"]) and is_focal,
        "polish_flash_strength": float(hook_cfg["polish_flash_strength"]),
        "polish_vignette_angle": float(hook_cfg["polish_vignette_angle"]),
    }


def _build_pane_filter(
    in_label: str,
    out_label: str,
    src_crop: dict[str, Any],
    out_w: int,
    pane_h: int,
    windows: list[tuple[float, float, float]],
    y_anchor: float = 0.50,
    hook_window: dict[str, Any] | None = None,
    anchor_xy: tuple[float, float] = (0.50, 0.50),
    max_scale: float = 1.28,
    fps: int = 60,
    total_duration: float = 0.0,
) -> str:
    """Build crop + fast segmented 2x-supersampled zoompan hook choreography + static/marker rest."""
    cx = int(src_crop["x"])
    cy = int(src_crop["y"])
    cw = int(src_crop["w"])
    ch = int(src_crop["h"])
    tag = out_label.strip("[]")

    def _static_chain(src_lbl: str, dst_lbl: str) -> str:
        return (
            f"{src_lbl}crop=w={cw}:h={ch}:x={cx}:y={cy},"
            f"scale={out_w}:{pane_h}:force_original_aspect_ratio=increase,"
            f"setsar=1,crop={out_w}:{pane_h}{dst_lbl};"
        )

    def _marker_chain(src_lbl: str, dst_lbl: str, win_list: list[tuple[float, float, float]]) -> str:
        base_w, base_h = _cover_dimensions(cw, ch, out_w, pane_h)
        zoom_expr = _build_zoom_expr(win_list, hook_window=None, max_scale=max_scale, time_var="t")
        return (
            f"{src_lbl}crop=w={cw}:h={ch}:x={cx}:y={cy},"
            f"scale=w='trunc({base_w}*{zoom_expr}/2)*2':h='trunc({base_h}*{zoom_expr}/2)*2':eval=frame:flags=bicubic,"
            f"setsar=1,crop=w={out_w}:h={pane_h}:x='(iw-{out_w})/2':y='(ih-{pane_h})*{y_anchor:.2f}'{dst_lbl};"
        )

    def _hook_zoompan_chain(src_lbl: str, dst_lbl: str, win_list: list[tuple[float, float, float]]) -> str:
        base_w, base_h = _cover_dimensions(cw, ch, out_w, pane_h)
        ax = clamp(float(anchor_xy[0]), 0.15, 0.85)
        ay = clamp(float(anchor_xy[1]), 0.15, 0.85)
        up_base_w = base_w * 2
        up_base_h = base_h * 2
        up_out_w = out_w * 2
        up_pane_h = pane_h * 2
        zoom_expr = _build_zoom_expr(win_list, hook_window=hook_window, max_scale=max_scale, time_var="it")

        polish_chain = ""
        if hook_window and bool(hook_window.get("polish_enabled", True)):
            flash = float(hook_window.get("polish_flash_strength", 0.055))
            vig = float(hook_window.get("polish_vignette_angle", 0.24))
            t0 = float(hook_window["t0"])
            t_peak = float(hook_window["t_peak"])
            flash_s = max(0.0, t_peak - 0.12)
            flash_e = t_peak + 0.14
            vig_e = min(float(hook_window["t_end"]), t_peak + 0.28)
            if flash > 0.002:
                polish_chain += (
                    f",eq=brightness='{flash:.4f}*exp(-pow((t-{t_peak:.3f})/0.042,2))'"
                    f":eval=frame:enable='between(t,{flash_s:.3f},{flash_e:.3f})'"
                )
            if vig > 0.01:
                polish_chain += f",vignette=angle={vig:.4f}:enable='between(t,{t0:.3f},{vig_e:.3f})'"

        return (
            f"{src_lbl}crop=w={cw}:h={ch}:x={cx}:y={cy},setpts=PTS-STARTPTS,"
            f"scale=w={up_base_w}:h={up_base_h}:eval=frame:flags=bicubic,"
            f"crop=w={up_out_w}:h={up_pane_h}:x='(iw-{up_out_w})/2':y='(ih-{up_pane_h})*{y_anchor:.2f}',"
            f"zoompan=z='{zoom_expr}':x='clip({ax:.4f}*iw-iw/zoom/2,0,iw-iw/zoom)':"
            f"y='clip({ay:.4f}*ih-ih/zoom/2,0,ih-ih/zoom)':d=1:s={out_w}x{pane_h}:fps={fps},"
            f"setpts=PTS-STARTPTS,setsar=1{polish_chain}{dst_lbl};"
        )

    if not windows and not hook_window:
        return _static_chain(in_label, out_label)

    if not hook_window:
        return _marker_chain(in_label, out_label, windows)

    # Isolate zoompan 2x supersampling ONLY to the opening [0..split_t] frames to keep RAM minimal & speed fast
    raw_split = float(hook_window["t_end"])
    split_t = round(round(raw_split * fps) / float(fps), 6)
    if total_duration <= 0.0 or total_duration <= split_t + 0.35:
        return _hook_zoompan_chain(in_label, out_label, windows)

    hook_markers = [w for w in windows if w[0] < split_t]
    rest_markers = [(max(0.0, w[0] - split_t), w[1] - split_t, w[2]) for w in windows if w[1] > split_t]

    h_in = f"[{tag}_hin]"
    r_in = f"[{tag}_rin]"
    h_seg = f"[{tag}_hseg]"
    r_seg = f"[{tag}_rseg]"
    h_out = f"[{tag}_hout]"
    r_out = f"[{tag}_rout]"
    rest_part = _marker_chain(r_seg, r_out, rest_markers) if rest_markers else _static_chain(r_seg, r_out)
    return "\n".join(
        [
            f"{in_label}split=2{h_in}{r_in};",
            f"{h_in}trim=start=0:end={split_t:.6f},setpts=PTS-STARTPTS{h_seg};",
            f"{r_in}trim=start={split_t:.6f},setpts=PTS-STARTPTS{r_seg};",
            _hook_zoompan_chain(h_seg, h_out, hook_markers),
            rest_part,
            f"{h_out}{r_out}concat=n=2:v=1:a=0,setpts=PTS-STARTPTS{out_label};",
        ]
    )


def build_ffmpeg_filtergraph(
    timeline_segments: list[dict[str, Any]],
    media_info: dict[str, Any],
    obs_layout: dict[str, Any],
    resolve_cfg: dict[str, Any],
    audio_cfg: dict[str, Any],
    ass_filename: str = "preview_burn.ass",
    fonts_dir: str | None = None,
    render_cfg: dict[str, Any] | None = None,
    total_duration: float | None = None,
    has_bgm: bool = False,
    sfx_events: list[tuple[float, Path]] | None = None,
    timeline_markers: list[dict[str, Any]] | None = None,
    hook_choreography: dict[str, Any] | None = None,
) -> str:
    """Construct the complete FFmpeg filter_complex script for 9:16 jump-cut + zoom + mastering + BGM/SFX + burn-in."""
    if not timeline_segments:
        raise ValueError("Cannot build filtergraph with empty timeline_segments.")

    render_cfg = render_cfg or {}
    sfx_events = sfx_events or []
    n_segs = len(timeline_segments)
    out_w = int(resolve_cfg.get("width", 1080))
    out_h = int(resolve_cfg.get("height", 1920))
    fps = int(resolve_cfg.get("fps", 60))
    audio_sr = int(render_cfg.get("audio_sample_rate", 48000))
    crossfade_s = max(0.005, float(render_cfg.get("audio_crossfade_seconds", 0.020)))
    clip_dur = float(total_duration or sum(float(s.get("duration", 0.0)) for s in timeline_segments))

    mic_order = int(media_info.get("mic_audio_order", 0))
    game_order = media_info.get("game_audio_order")
    has_game_track = game_order is not None and int(game_order) != mic_order
    game_mix_vol = float(audio_cfg.get("game_mix_volume", 0.85))
    game_target_lufs = float(audio_cfg.get("game_target_lufs", -20.0))
    bgm_vol = float(render_cfg.get("bgm_volume", 0.16))
    sfx_vol = float(render_cfg.get("sfx_volume", 0.55))

    lines: list[str] = []

    # 1. Split video & audio streams with microsecond trim + per-segment CFR fps lock (zero A/V sync drift)
    if n_segs == 1:
        seg = timeline_segments[0]
        s, e = float(seg["source_start"]), float(seg["source_end"])
        lines.append(f"[0:v:0]trim=start={s:.6f}:end={e:.6f},setpts=PTS-STARTPTS,fps={fps},setsar=1[vraw];")
        lines.append(f"[0:a:{mic_order}]atrim=start={s:.6f}:end={e:.6f},asetpts=PTS-STARTPTS[mraw];")
        if has_game_track:
            lines.append(f"[0:a:{int(game_order)}]atrim=start={s:.6f}:end={e:.6f},asetpts=PTS-STARTPTS[graw];")
    else:
        v_labels = "".join(f"[vin{i}]" for i in range(n_segs))
        m_labels = "".join(f"[min{i}]" for i in range(n_segs))
        lines.append(f"[0:v:0]split={n_segs}{v_labels};")
        lines.append(f"[0:a:{mic_order}]asplit={n_segs}{m_labels};")
        if has_game_track:
            g_labels = "".join(f"[gin{i}]" for i in range(n_segs))
            lines.append(f"[0:a:{int(game_order)}]asplit={n_segs}{g_labels};")

        v_cat_in: list[str] = []
        m_cat_in: list[str] = []
        g_cat_in: list[str] = []
        for i, seg in enumerate(timeline_segments):
            s, e = float(seg["source_start"]), float(seg["source_end"])
            seg_dur = max(0.05, e - s)
            fade_d = min(crossfade_s, seg_dur * 0.15)
            fade_out_st = max(0.0, seg_dur - fade_d)
            afade = (
                f",afade=t=in:st=0:d={fade_d:.3f},"
                f"afade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f}"
            )
            lines.append(
                f"[vin{i}]trim=start={s:.6f}:end={e:.6f},setpts=PTS-STARTPTS,fps={fps},setsar=1[vseg{i}];"
            )
            lines.append(f"[min{i}]atrim=start={s:.6f}:end={e:.6f},asetpts=PTS-STARTPTS{afade}[mseg{i}];")
            v_cat_in.append(f"[vseg{i}]")
            m_cat_in.append(f"[mseg{i}]")
            if has_game_track:
                lines.append(f"[gin{i}]atrim=start={s:.6f}:end={e:.6f},asetpts=PTS-STARTPTS{afade}[gseg{i}];")
                g_cat_in.append(f"[gseg{i}]")

        lines.append(f"{''.join(v_cat_in)}concat=n={n_segs}:v=1:a=0[vraw];")
        lines.append(f"{''.join(m_cat_in)}concat=n={n_segs}:v=0:a=1[mraw];")
        if has_game_track:
            lines.append(f"{''.join(g_cat_in)}concat=n={n_segs}:v=0:a=1[graw];")

    # 2. Compose 9:16 vertical layout with dynamic [ZOOM_IN] punch-in emphasis
    mode = str(obs_layout.get("mode", "split_webcam"))
    gp = obs_layout.get("gameplay_crop") or {"x": 260, "y": 0, "w": 1080, "h": 1080}
    wc = obs_layout.get("webcam_crop") or {"x": 1350, "y": 760, "w": 560, "h": 315}
    top_h = int(obs_layout.get("split_top_height", 1260))
    bot_h = int(obs_layout.get("split_bottom_height", out_h - top_h))

    gp_windows, wc_windows = _collect_zoom_windows(
        timeline_markers=timeline_markers,
        mode=mode,
        total_duration=clip_dur,
        render_cfg=render_cfg,
    )

    hook_cfg = resolve_hook_zoom_config(render_cfg)
    max_zoom_scale = float(hook_cfg["max_scale"])
    gp_hook_win = _build_hook_window_spec(hook_cfg, clip_dur, hook_choreography, pane_role="gameplay", mode=mode)
    wc_hook_win = _build_hook_window_spec(hook_cfg, clip_dur, hook_choreography, pane_role="webcam", mode=mode)

    choreo = hook_choreography or {}
    focal_layer = str(choreo.get("focal_layer", "gameplay")).lower()
    raw_anchor = choreo.get("anchor_xy") or hook_cfg["anchor_xy"]
    focal_anchor = (float(raw_anchor[0]), float(raw_anchor[1])) if len(raw_anchor) >= 2 else (0.50, 0.46)
    gp_anchor = focal_anchor if (focal_layer == "gameplay" or mode != "split_webcam") else tuple(hook_cfg["anchor_xy"])
    wc_anchor = focal_anchor if focal_layer == "webcam" else (0.50, 0.40)

    if mode == "split_webcam":
        lines.append("[vraw]split=2[vgp_src][vwc_src];")
        lines.append(
            _build_pane_filter(
                "[vgp_src]", "[vtop]", gp, out_w, top_h, gp_windows,
                y_anchor=0.50, hook_window=gp_hook_win, anchor_xy=gp_anchor, max_scale=max_zoom_scale, fps=fps, total_duration=clip_dur,
            )
        )
        lines.append(
            _build_pane_filter(
                "[vwc_src]", "[vbot]", wc, out_w, bot_h, wc_windows,
                y_anchor=0.35, hook_window=wc_hook_win, anchor_xy=wc_anchor, max_scale=max_zoom_scale, fps=fps, total_duration=clip_dur,
            )
        )
        lines.append(
            f"[vtop][vbot]vstack=inputs=2,"
            f"drawbox=x=0:y={max(0, top_h - 2)}:w={out_w}:h=4:color=0x16161E@0.92:t=fill[vlayout];"
        )
    else:
        lines.append(
            _build_pane_filter(
                "[vraw]", "[vlayout]", gp, out_w, out_h, gp_windows,
                y_anchor=0.50, hook_window=gp_hook_win, anchor_xy=gp_anchor, max_scale=max_zoom_scale, fps=fps, total_duration=clip_dur,
            )
        )

    # 3. Lock SAR 1:1, normalize FPS, and burn-in ASS animated hook pill + clean Thai/English subtitles
    ass_filter = f"ass={ass_filename}"
    if fonts_dir:
        ass_filter += f":fontsdir={_escape_filter_path(fonts_dir)}"
    lines.append(f"[vlayout]setsar=1,fps={fps},{ass_filter},format=yuv420p[vout];")

    # 4. Audio mastering on mic track (48kHz stereo) + optional game track, ducked meme BGM, and SFX
    lines.append(
        "[mraw]highpass=f=80,"
        "acompressor=threshold=-18dB:ratio=3.5:attack=10:release=120,"
        "equalizer=f=3200:t=q:w=1.2:g=1.5,"
        f"loudnorm=I=-14:TP=-1.5:LRA=11,aresample={audio_sr},aformat=channel_layouts=stereo[mmaster];"
    )
    if has_game_track:
        # Normalize OBS Track 3 (Game + Discord) relative to -14 LUFS Mic so gunfights & Discord voices stay crisp
        lines.append(
            "[graw]highpass=f=60,"
            "acompressor=threshold=-24dB:ratio=2.5:attack=12:release=150,"
            f"loudnorm=I={game_target_lufs:.1f}:TP=-2.0:LRA=11,"
            f"volume={game_mix_vol:.2f},aresample={audio_sr},aformat=channel_layouts=stereo[gatten];"
            "[mmaster][gatten]amix=inputs=2:duration=first:normalize=0[voice_mix];"
        )
        voice_node = "[voice_mix]"
    else:
        voice_node = "[mmaster]"

    mix_inputs: list[str] = []
    next_input_idx = 1

    if has_bgm:
        lines.append(f"{voice_node}asplit=2[voice_out][voice_sc];")
        mix_inputs.append("[voice_out]")
        bgm_fade_out_st = max(0.0, clip_dur - 0.8)
        lines.append(
            f"[{next_input_idx}:a]atrim=0:{clip_dur:.3f},asetpts=PTS-STARTPTS,"
            f"highpass=f=120,afade=t=in:st=0:d=0.35,afade=t=out:st={bgm_fade_out_st:.3f}:d=0.8,"
            f"volume={bgm_vol:.2f},aresample={audio_sr},aformat=channel_layouts=stereo[bgm_pre];"
        )
        lines.append(
            "[bgm_pre][voice_sc]sidechaincompress=threshold=0.03:ratio=5:attack=25:release=350[bgm_duck];"
        )
        mix_inputs.append("[bgm_duck]")
        next_input_idx += 1
    else:
        mix_inputs.append(voice_node)

    hook_sfx_cutoff = max(0.45, float(hook_cfg["snap_duration"]) + 0.18)
    hook_sfx_gain_db = float(hook_cfg["sfx_gain_db"])
    for s_idx, (sfx_time, _) in enumerate(sfx_events):
        delay_ms = max(0, int(round(sfx_time * 1000)))
        if hook_cfg["enabled"] and hook_cfg["sfx_enabled"] and float(sfx_time) <= hook_sfx_cutoff:
            vol_expr = f"{hook_sfx_gain_db:.1f}dB"
        else:
            vol_expr = f"{sfx_vol:.2f}"
        lines.append(
            f"[{next_input_idx}:a]aresample={audio_sr},aformat=channel_layouts=stereo,"
            f"volume={vol_expr},adelay={delay_ms}|{delay_ms},apad=whole_dur={clip_dur:.3f},"
            f"atrim=0:{clip_dur:.3f}[sfx{s_idx}];"
        )
        mix_inputs.append(f"[sfx{s_idx}]")
        next_input_idx += 1

    if len(mix_inputs) == 1:
        lines.append(f"{mix_inputs[0]}alimiter=limit=-1.0dB[aout]")
    else:
        lines.append(
            f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:normalize=0,"
            "alimiter=limit=-1.0dB[aout]"
        )

    return "\n".join(lines)


def build_ffmpeg_render_command(
    ffmpeg_bin: str,
    video_path: Path,
    filter_script_name: str,
    output_mp4: Path,
    render_cfg: dict[str, Any],
    use_cpu_fallback: bool = False,
    filter_text: str | None = None,
    bgm_path: Path | None = None,
    sfx_events: list[tuple[float, Path]] | None = None,
    pre_seek_seconds: float | None = None,
) -> list[str]:
    """Build the FFmpeg command for h264_nvenc (or libx264 fallback) MP4 encoding."""
    audio_codec = str(render_cfg.get("audio_codec", "aac"))
    audio_bitrate = str(render_cfg.get("audio_bitrate", "192k"))
    audio_sr = str(render_cfg.get("audio_sample_rate", 48000))

    if use_cpu_fallback:
        video_args = ["-c:v", "libx264", "-preset", "medium", "-crf", "21"]
    else:
        vcodec = str(render_cfg.get("video_codec", "h264_nvenc"))
        preset = str(render_cfg.get("nvenc_preset", "p5"))
        cq = str(render_cfg.get("nvenc_cq", 26))
        video_args = ["-c:v", vcodec, "-preset", preset, "-cq", cq, "-b:v", "0"]
        max_bitrate = str(render_cfg.get("max_bitrate", "")).strip()
        if max_bitrate:
            video_args.extend(["-maxrate", max_bitrate, "-bufsize", "10M"])

    if filter_text is not None and len(filter_text) < 12000:
        filter_args = ["-filter_complex", filter_text]
    else:
        filter_args = ["-/filter_complex", filter_script_name]

    extra_inputs: list[str] = []
    if bgm_path is not None:
        extra_inputs.extend(["-stream_loop", "-1", "-i", str(bgm_path)])
    for _, sfx_path in sfx_events or []:
        extra_inputs.extend(["-i", str(sfx_path)])

    seek_args: list[str] = []
    if pre_seek_seconds is not None and pre_seek_seconds > 10.0:
        seek_args = ["-ss", f"{max(0.0, pre_seek_seconds - 8.0):.3f}", "-copyts"]

    return [
        ffmpeg_bin,
        "-y",
        *seek_args,
        "-i",
        str(video_path),
        *extra_inputs,
        *filter_args,
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        *video_args,
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        audio_codec,
        "-b:a",
        audio_bitrate,
        "-ar",
        audio_sr,
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]


def render_clip_preview(
    package: dict[str, Any],
    media_info: dict[str, Any],
    config: dict[str, Any],
    output_dir: Path,
    logger: logging.Logger | None = None,
) -> tuple[Path, str | None]:
    """Render a single 9:16 preview MP4 clip into output_dir, returning (mp4_path, bgm_name)."""
    paths_cfg = config.get("paths", {})
    resolved_paths = config.get("resolved_paths", {})
    obs_layout = package.get("obs_layout") or package.get("clip", {}).get("obs_layout") or config.get("obs_layout", {})
    resolve_cfg = config.get("resolve_export", {})
    audio_cfg = config.get("audio", {})
    render_cfg = config.get("render", {})

    ffmpeg_bin = str(paths_cfg.get("ffmpeg_bin", "ffmpeg"))
    allow_cpu_fallback = bool(render_cfg.get("allow_cpu_fallback", False))

    package_dir = Path(package["package_dir"])
    package_name = package["package_name"]
    video_path = Path(media_info["video_path"])
    timeline_plan = package["timeline_plan"]
    total_dur = float(timeline_plan.get("total_duration", 0.0))

    output_dir.mkdir(parents=True, exist_ok=True)
    output_mp4 = output_dir / f"{package_name}.mp4"

    burn_ass = Path(package["burn_ass_path"])
    fonts_path = resolved_paths.get("fonts_dir")
    fonts_dir_arg: str | None = None
    if fonts_path and Path(fonts_path).is_dir():
        try:
            fonts_dir_arg = os.path.relpath(Path(fonts_path), package_dir).replace("\\", "/")
        except ValueError:
            fonts_dir_arg = str(Path(fonts_path).resolve())

    bgm_path: Path | None = None
    if bool(render_cfg.get("bgm_enabled", True)):
        bgm_path = select_bgm_track(
            bgm_dir=resolved_paths.get("bgm_dir"),
            category=str(package["clip"].get("category", "funny_fail")),
            clip_id=str(package["clip"].get("clip_id", "clip_01")),
        )

    timeline_segments = timeline_plan["timeline_segments"]
    teaser_end: float | None = None
    if timeline_segments and timeline_segments[0].get("is_teaser"):
        teaser_end = float(timeline_segments[0].get("timeline_end", 0.0))

    hook_cfg = resolve_hook_zoom_config(render_cfg)
    hook_choreo = timeline_plan.get("hook_choreography") or {}
    sfx_events: list[tuple[float, Path]] = []
    if bool(render_cfg.get("sfx_enabled", True)):
        sfx_events = collect_sfx_events(
            sfx_dir=resolved_paths.get("sfx_dir"),
            timeline_markers=timeline_plan.get("timeline_markers", []),
            total_duration=total_dur,
            teaser_end=teaser_end,
            include_hook_sfx=bool(hook_cfg["enabled"] and hook_cfg["sfx_enabled"]),
            hook_onset_time=float(hook_choreo.get("onset_time", hook_cfg["snap_duration"])),
        )

    filter_script_path = package_dir / "render_filter.txt"
    filter_text = build_ffmpeg_filtergraph(
        timeline_segments=timeline_segments,
        media_info=media_info,
        obs_layout=obs_layout,
        resolve_cfg=resolve_cfg,
        audio_cfg=audio_cfg,
        ass_filename=burn_ass.name,
        fonts_dir=fonts_dir_arg,
        render_cfg=render_cfg,
        total_duration=total_dur,
        has_bgm=bgm_path is not None,
        sfx_events=sfx_events,
        timeline_markers=timeline_plan.get("timeline_markers", []),
        hook_choreography=hook_choreo,
    )
    filter_script_path.write_text(filter_text, encoding="utf-8")

    pre_seek_s = min((float(s["source_start"]) for s in timeline_segments), default=0.0)
    cmd = build_ffmpeg_render_command(
        ffmpeg_bin=ffmpeg_bin,
        video_path=video_path,
        filter_script_name=filter_script_path.name,
        output_mp4=output_mp4,
        render_cfg=render_cfg,
        use_cpu_fallback=False,
        filter_text=filter_text,
        bgm_path=bgm_path,
        sfx_events=sfx_events,
        pre_seek_seconds=pre_seek_s,
    )
    if logger:
        logger.info(
            "Rendering 9:16 preview MP4 -> %s (bgm=%s, sfx=%d)",
            output_mp4,
            bgm_path.name if bgm_path else "none",
            len(sfx_events),
        )

    try:
        run_command(cmd, cwd=package_dir, logger=logger)
    except SubprocessError as exc:
        if allow_cpu_fallback:
            if logger:
                logger.warning("NVENC failed (%s); falling back to libx264 CPU encoding.", exc)
            cpu_cmd = build_ffmpeg_render_command(
                ffmpeg_bin=ffmpeg_bin,
                video_path=video_path,
                filter_script_name=filter_script_path.name,
                output_mp4=output_mp4,
                render_cfg=render_cfg,
                use_cpu_fallback=True,
                filter_text=filter_text,
                bgm_path=bgm_path,
                sfx_events=sfx_events,
                pre_seek_seconds=pre_seek_s,
            )
            run_command(cpu_cmd, cwd=package_dir, logger=logger)
        else:
            raise

    return output_mp4, (bgm_path.stem.replace("_", " ") if bgm_path else None)


def run_step4(
    config: dict[str, Any],
    step3_data: dict[str, Any],
    run_dir: Path,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Render 9:16 preview MP4s for all exported Resolve packages."""
    output_dir = config["resolved_paths"]["output_shorts_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    media_info = step3_data["media_info"]
    packages = step3_data.get("packages") or []
    include_credit = bool(config.get("render", {}).get("bgm_include_credit", True))

    rendered_clips: list[dict[str, Any]] = []
    for pkg in packages:
        mp4_path, bgm_title = render_clip_preview(
            package=pkg,
            media_info=media_info,
            config=config,
            output_dir=output_dir,
            logger=logger,
        )
        caption = str(pkg["clip"].get("caption_and_hashtags", "")).strip()
        if bgm_title and include_credit:
            credit_line = f'Music: "{bgm_title}" Kevin MacLeod (incompetech.com) CC-BY 4.0'
            if credit_line not in caption:
                caption = f"{caption}\n{credit_line}".strip()
        size_mb = round(mp4_path.stat().st_size / (1024 * 1024), 2) if mp4_path.exists() else 0.0
        rendered_clips.append(
            {
                "package_name": pkg["package_name"],
                "clip_id": pkg["clip"]["clip_id"],
                "viral_score": pkg["clip"]["viral_score"],
                "category": pkg["clip"]["category"],
                "scene_type": pkg["clip"].get("scene_type", ""),
                "hook_options": pkg["clip"]["hook_options"],
                "caption_and_hashtags": caption,
                "bgm_track": bgm_title,
                "fcpxml_path": pkg["fcpxml_path"],
                "srt_path": pkg["srt_path"],
                "ass_path": pkg["ass_path"],
                "mp4_path": str(mp4_path.resolve()),
                "size_mb": size_mb,
                "duration": pkg["timeline_plan"]["total_duration"],
            }
        )

    step4_summary = {
        "run_id": step3_data["run_id"],
        "rendered_clips": rendered_clips,
    }
    (run_dir / "step4_output.json").write_text(
        json.dumps(step4_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if logger:
        logger.info("Rendered %d vertical 9:16 preview clips.", len(rendered_clips))
    return step4_summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Step 4: Render 9:16 preview MP4s via h264_nvenc")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--run-dir", required=True, help="Workspace directory containing step3_output.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = setup_logger("step4_preview_render", cfg["resolved_paths"].get("log_dir"))
    run_dir = Path(args.run_dir)
    step3_data = json.loads((run_dir / "step3_output.json").read_text(encoding="utf-8"))
    run_step4(config=cfg, step3_data=step3_data, run_dir=run_dir, logger=logger)


if __name__ == "__main__":
    main()
