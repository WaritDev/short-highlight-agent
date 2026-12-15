"""Step 4: Vertical 9:16 Preview Renderer using FFmpeg + h264_nvenc.

Renders fast preview MP4s into Output_Shorts/ matching the DaVinci Resolve timeline:
  - Teaser cold open + silence jump-cuts
  - Dual-layer 9:16 composition (Gameplay top + Webcam bottom, or Gameplay-only)
  - Mic audio mastering (highpass=f=80, acompressor, loudnorm=I=-14:TP=-1.5:LRA=11) + game mix
  - Burned-in top hook banner + safe-zone word-highlighted .ass subtitles
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from pipeline_utils import SubprocessError, load_config, run_command, setup_logger


def _escape_filter_path(path_str: str) -> str:
    return path_str.replace("\\", "/").replace(":", r"\:")


def build_ffmpeg_filtergraph(
    timeline_segments: list[dict[str, Any]],
    media_info: dict[str, Any],
    obs_layout: dict[str, Any],
    resolve_cfg: dict[str, Any],
    audio_cfg: dict[str, Any],
    ass_filename: str = "preview_burn.ass",
    fonts_dir: str | None = None,
    render_cfg: dict[str, Any] | None = None,
) -> str:
    """Construct the complete FFmpeg filter_complex script for 9:16 jump-cut + mastering + burn-in."""
    if not timeline_segments:
        raise ValueError("Cannot build filtergraph with empty timeline_segments.")

    render_cfg = render_cfg or {}
    n_segs = len(timeline_segments)
    out_w = int(resolve_cfg.get("width", 1080))
    out_h = int(resolve_cfg.get("height", 1920))
    fps = int(resolve_cfg.get("fps", 60))
    audio_sr = int(render_cfg.get("audio_sample_rate", 48000))

    mic_order = int(media_info.get("mic_audio_order", 0))
    game_order = media_info.get("game_audio_order")
    has_game_track = game_order is not None and int(game_order) != mic_order
    game_mix_vol = float(audio_cfg.get("game_mix_volume", 0.35))

    lines: list[str] = []

    # 1. Split video & audio streams cleanly for multi-segment trim+concat with edge afade
    if n_segs == 1:
        seg = timeline_segments[0]
        s, e = seg["source_start"], seg["source_end"]
        lines.append(f"[0:v:0]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS[vraw];")
        lines.append(f"[0:a:{mic_order}]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS[mraw];")
        if has_game_track:
            lines.append(f"[0:a:{int(game_order)}]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS[graw];")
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
            s, e = seg["source_start"], seg["source_end"]
            seg_dur = max(0.05, float(e) - float(s))
            fade_d = min(0.015, seg_dur * 0.15)
            fade_out_st = max(0.0, seg_dur - fade_d)
            afade = (
                f",afade=t=in:st=0:d={fade_d:.3f},"
                f"afade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f}"
            )
            lines.append(f"[vin{i}]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS[vseg{i}];")
            lines.append(f"[min{i}]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS{afade}[mseg{i}];")
            v_cat_in.append(f"[vseg{i}]")
            m_cat_in.append(f"[mseg{i}]")
            if has_game_track:
                lines.append(f"[gin{i}]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS{afade}[gseg{i}];")
                g_cat_in.append(f"[gseg{i}]")

        lines.append(f"{''.join(v_cat_in)}concat=n={n_segs}:v=1:a=0[vraw];")
        lines.append(f"{''.join(m_cat_in)}concat=n={n_segs}:v=0:a=1[mraw];")
        if has_game_track:
            lines.append(f"{''.join(g_cat_in)}concat=n={n_segs}:v=0:a=1[graw];")

    # 2. Compose 9:16 vertical layout (Gameplay top + Webcam bottom, or Gameplay-only)
    mode = str(obs_layout.get("mode", "split_webcam"))
    gp = obs_layout.get("gameplay_crop") or {"x": 260, "y": 0, "w": 1080, "h": 1080}
    wc = obs_layout.get("webcam_crop") or {"x": 1350, "y": 760, "w": 560, "h": 315}
    top_h = int(obs_layout.get("split_top_height", 1260))
    bot_h = int(obs_layout.get("split_bottom_height", out_h - top_h))

    if mode == "split_webcam":
        lines.append("[vraw]split=2[vgp_src][vwc_src];")
        lines.append(
            f"[vgp_src]crop=w={int(gp['w'])}:h={int(gp['h'])}:x={int(gp['x'])}:y={int(gp['y'])},"
            f"scale={out_w}:{top_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{top_h}[vtop];"
        )
        lines.append(
            f"[vwc_src]crop=w={int(wc['w'])}:h={int(wc['h'])}:x={int(wc['x'])}:y={int(wc['y'])},"
            f"scale={out_w}:{bot_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{bot_h}[vbot];"
        )
        lines.append("[vtop][vbot]vstack=inputs=2[vlayout];")
    else:
        lines.append(
            f"[vraw]crop=w={int(gp['w'])}:h={int(gp['h'])}:x={int(gp['x'])}:y={int(gp['y'])},"
            f"scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h}[vlayout];"
        )

    # 3. Lock SAR 1:1, normalize FPS, and burn-in ASS hook banner + Kanit subtitles
    ass_filter = f"ass={ass_filename}"
    if fonts_dir:
        ass_filter += f":fontsdir={_escape_filter_path(fonts_dir)}"
    lines.append(f"[vlayout]setsar=1,fps={fps},{ass_filter},format=yuv420p[vout];")

    # 4. Audio mastering on mic track (and optional attenuated game audio mix) locked to 48kHz
    lines.append(
        "[mraw]highpass=f=80,"
        "acompressor=threshold=-18dB:ratio=3.5:attack=10:release=120,"
        f"loudnorm=I=-14:TP=-1.5:LRA=11,aresample={audio_sr}[mmaster];"
    )
    if has_game_track:
        lines.append(
            f"[graw]volume={game_mix_vol:.2f},aresample={audio_sr}[gatten];"
            "[mmaster][gatten]amix=inputs=2:duration=first:normalize=0,"
            "alimiter=limit=-1.0dB[aout]"
        )
    else:
        lines.append("[mmaster]alimiter=limit=-1.0dB[aout]")

    return "\n".join(lines)


def build_ffmpeg_render_command(
    ffmpeg_bin: str,
    video_path: Path,
    filter_script_name: str,
    output_mp4: Path,
    render_cfg: dict[str, Any],
    use_cpu_fallback: bool = False,
    filter_text: str | None = None,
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

    return [
        ffmpeg_bin,
        "-y",
        "-i",
        str(video_path),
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
) -> Path:
    """Render a single 9:16 preview MP4 clip into output_dir."""
    paths_cfg = config.get("paths", {})
    obs_layout = config.get("obs_layout", {})
    resolve_cfg = config.get("resolve_export", {})
    audio_cfg = config.get("audio", {})
    render_cfg = config.get("render", {})

    ffmpeg_bin = str(paths_cfg.get("ffmpeg_bin", "ffmpeg"))
    allow_cpu_fallback = bool(render_cfg.get("allow_cpu_fallback", False))

    package_dir = Path(package["package_dir"])
    package_name = package["package_name"]
    video_path = Path(media_info["video_path"])
    timeline_plan = package["timeline_plan"]

    output_dir.mkdir(parents=True, exist_ok=True)
    output_mp4 = output_dir / f"{package_name}.mp4"

    burn_ass = Path(package["burn_ass_path"])
    fonts_path = config.get("resolved_paths", {}).get("fonts_dir")
    fonts_dir_arg: str | None = None
    if fonts_path and Path(fonts_path).is_dir():
        try:
            fonts_dir_arg = os.path.relpath(Path(fonts_path), package_dir).replace("\\", "/")
        except ValueError:
            fonts_dir_arg = str(Path(fonts_path).resolve())

    filter_script_path = package_dir / "render_filter.txt"
    filter_text = build_ffmpeg_filtergraph(
        timeline_segments=timeline_plan["timeline_segments"],
        media_info=media_info,
        obs_layout=obs_layout,
        resolve_cfg=resolve_cfg,
        audio_cfg=audio_cfg,
        ass_filename=burn_ass.name,
        fonts_dir=fonts_dir_arg,
        render_cfg=render_cfg,
    )
    filter_script_path.write_text(filter_text, encoding="utf-8")

    cmd = build_ffmpeg_render_command(
        ffmpeg_bin=ffmpeg_bin,
        video_path=video_path,
        filter_script_name=filter_script_path.name,
        output_mp4=output_mp4,
        render_cfg=render_cfg,
        use_cpu_fallback=False,
        filter_text=filter_text,
    )
    if logger:
        logger.info("Rendering 9:16 preview MP4 -> %s", output_mp4)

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
            )
            run_command(cpu_cmd, cwd=package_dir, logger=logger)
        else:
            raise

    return output_mp4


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

    rendered_clips: list[dict[str, Any]] = []
    for pkg in packages:
        mp4_path = render_clip_preview(
            package=pkg,
            media_info=media_info,
            config=config,
            output_dir=output_dir,
            logger=logger,
        )
        size_mb = round(mp4_path.stat().st_size / (1024 * 1024), 2) if mp4_path.exists() else 0.0
        rendered_clips.append(
            {
                "package_name": pkg["package_name"],
                "clip_id": pkg["clip"]["clip_id"],
                "viral_score": pkg["clip"]["viral_score"],
                "category": pkg["clip"]["category"],
                "hook_options": pkg["clip"]["hook_options"],
                "caption_and_hashtags": pkg["clip"]["caption_and_hashtags"],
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
