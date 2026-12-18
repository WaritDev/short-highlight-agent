"""Main Sequential Orchestrator for the Viral Stream Highlight Editor Pipeline.

Execution order (strictly sequential for 16GB VRAM safety):
  1. Step 1: Ingestion, OBS lock check, mic track extraction, dB spikes, faster-whisper -> VRAM unload
  2. Step 2: Multimodal two-pass curation with Ollama gemma4:12b -> VRAM unload
  3. Step 3: DaVinci Resolve FCPXML 1.9 + SRT + ASS package export
  4. Step 4: FFmpeg h264_nvenc 9:16 vertical preview rendering
  5. Morning delivery via Telegram + processed_history.json update + 7-day storage hygiene
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import html
import json
import logging
import os
import shutil
import socket
import time
from pathlib import Path
from typing import Any, Callable

from feedback_memory import (
    build_clip_feedback_markup,
    load_personal_glossary,
    record_delivered_clip,
    sync_telegram_feedback,
)
from pipeline_utils import (
    format_hms,
    is_video_processed,
    load_config,
    load_history,
    record_processed_video,
    setup_logger,
    wsl_to_windows_path,
)
from step1_audio_transcribe import (
    is_file_unlocked,
    merge_refined_clip_segments,
    retranscribe_clip_windows,
    run_step1,
)
import step2_llm_curator
from step2_llm_curator import run_step2, verify_and_proofread_subtitles
from step3_resolve_exporter import run_step3
from step4_preview_render import run_step4


def _chunk_text(text: str, limit: int = 3900) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    lines = text.splitlines(keepends=True)
    current = ""
    for line in lines:
        if len(current) + len(line) > limit and current:
            chunks.append(current)
            current = ""
        current += line
    if current:
        chunks.append(current)
    return chunks


def build_telegram_report_html(
    media_info: dict[str, Any],
    clips: list[dict[str, Any]],
) -> str:
    """Format an HTML-safe Telegram morning report for the streamer."""
    src_name = html.escape(str(media_info.get("filename", "stream")))
    dur_str = format_hms(float(media_info.get("duration", 0.0)))

    lines = [
        "<b>🎬 Viral Stream Highlights Ready!</b>",
        f"<b>Source:</b> <code>{src_name}</code> ({dur_str})",
        f"<b>Approved Clips:</b> {len(clips)}",
        "",
    ]

    for clip in clips:
        cid = html.escape(str(clip.get("clip_id", "clip")))
        score = clip.get("viral_score", 0)
        cat = html.escape(str(clip.get("category", "")))
        clip_dur = float(clip.get("duration", 0.0))
        hooks = clip.get("hook_options") or []
        caption = html.escape(str(clip.get("caption_and_hashtags", "")))
        fcpxml_win = html.escape(wsl_to_windows_path(str(clip.get("fcpxml_path", ""))))

        lines.append(f"<b>• {cid}</b> | Score: <b>{score}/10</b> | <i>{cat}</i> ({clip_dur:.1f}s)")
        source = str(clip.get("source", "")).strip()
        highlight_quote = str(clip.get("highlight_quote", "")).strip()
        marker_note = str(clip.get("marker_note", "")).strip()
        badges: list[str] = []
        if source == "manual_marker":
            manual_label = f"Manual: {marker_note}" if marker_note else "Manual"
            badges.append(f"[{html.escape(manual_label)}]")
        if highlight_quote:
            badges.append(f"[Quote: {html.escape(highlight_quote)}]")
        if badges:
            lines.append(f"  <code>{' '.join(badges)}</code>")
        if hooks:
            lines.append("  <b>Hooks:</b>")
            for idx, h in enumerate(hooks[:3], start=1):
                lines.append(f"   {idx}. {html.escape(str(h))}")
        if caption:
            lines.append(f"  <b>Caption:</b> {caption}")
        if fcpxml_win:
            lines.append(f"  <b>Resolve FCPXML:</b> <code>{fcpxml_win}</code>")
        lines.append("")

    return "\n".join(lines).strip()


@contextlib.contextmanager
def _force_ipv4_for_telegram():
    """Prefer IPv4 for Telegram uploads to avoid Windows IPv6 PMTU stalls on large MP4s."""
    try:
        import urllib3.util.connection as urllib3_conn  # type: ignore
    except ImportError:
        yield
        return
    orig_gai = urllib3_conn.allowed_gai_family
    urllib3_conn.allowed_gai_family = lambda: socket.AF_INET
    try:
        yield
    finally:
        urllib3_conn.allowed_gai_family = orig_gai


def send_telegram_delivery(
    telegram_cfg: dict[str, Any],
    media_info: dict[str, Any],
    clips: list[dict[str, Any]],
    resolve_cfg: dict[str, Any] | None = None,
    run_id: str = "",
    data_root: Path | None = None,
    logger: logging.Logger | None = None,
) -> bool:
    """Send the morning summary report and rendered 9:16 MP4 previews to Telegram."""
    if not bool(telegram_cfg.get("enabled", True)):
        if logger:
            logger.info("Telegram delivery disabled in config.")
        return False

    bot_token = str(telegram_cfg.get("bot_token", "")).strip()
    chat_id = str(telegram_cfg.get("chat_id", "")).strip()
    if not bot_token or not chat_id or bot_token == "your_telegram_bot_token_here":
        if logger:
            logger.warning("Telegram bot_token or chat_id not configured; skipping Telegram delivery.")
        return False

    import requests  # type: ignore

    api_base = f"https://api.telegram.org/bot{bot_token}"
    report_html = build_telegram_report_html(media_info, clips)

    with _force_ipv4_for_telegram():
        for chunk in _chunk_text(report_html):
            resp = requests.post(
                f"{api_base}/sendMessage",
                json={
                    "chat_id": chat_id,
                    "text": chunk,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
                timeout=30,
            )
            resp.raise_for_status()

        max_upload_mb = float(telegram_cfg.get("max_upload_mb", 48.0))
        for clip in clips:
            mp4_str = clip.get("mp4_path")
            if not mp4_str:
                continue
            mp4_path = Path(mp4_str)
            if not mp4_path.exists():
                continue

            size_mb = mp4_path.stat().st_size / (1024 * 1024)
            if size_mb > max_upload_mb:
                msg = (
                    f"⚠️ {clip['clip_id']} preview is {size_mb:.1f} MB (exceeds {max_upload_mb:.0f} MB "
                    f"Telegram bot limit). Saved locally at:\n{wsl_to_windows_path(str(mp4_path))}"
                )
                requests.post(
                    f"{api_base}/sendMessage",
                    json={"chat_id": chat_id, "text": msg},
                    timeout=30,
                ).raise_for_status()
                continue

            resolve_cfg = resolve_cfg or {}
            video_width = int(resolve_cfg.get("width", 1080))
            video_height = int(resolve_cfg.get("height", 1920))
            clip_duration = max(1, int(round(float(clip.get("duration", 0)))))
            hook_preview = (clip.get("hook_options") or [""])[0]
            caption = f"{clip['clip_id']} (Score {clip['viral_score']}/10)\n{hook_preview}"[:1000]
            video_data: dict[str, Any] = {
                "chat_id": chat_id,
                "caption": caption,
                "width": video_width,
                "height": video_height,
                "duration": clip_duration,
                "supports_streaming": "true",
            }
            if run_id:
                video_data["reply_markup"] = build_clip_feedback_markup(run_id, str(clip.get("clip_id", "clip_01")))
            sent_msg_id: int | None = None
            for attempt in range(3):
                try:
                    with mp4_path.open("rb") as fh:
                        resp = requests.post(
                            f"{api_base}/sendVideo",
                            data=video_data,
                            files={"video": (mp4_path.name, fh, "video/mp4")},
                            headers={"Connection": "close"},
                            timeout=120,
                        )
                        resp.raise_for_status()
                        try:
                            parsed = resp.json()
                            if isinstance(parsed, dict):
                                raw_mid = (parsed.get("result") or {}).get("message_id")
                                if isinstance(raw_mid, int):
                                    sent_msg_id = raw_mid
                        except Exception:
                            pass
                    break
                except Exception as exc:
                    if attempt < 2:
                        if logger:
                            logger.warning("Retrying Telegram sendVideo for %s after error: %s", mp4_path.name, exc)
                    else:
                        raise

            if data_root is not None and run_id:
                try:
                    record_delivered_clip(
                        delivered_path=data_root / "delivered_clips.jsonl",
                        run_id=run_id,
                        clip=clip,
                        telegram_message_id=sent_msg_id,
                    )
                except Exception:
                    pass

    if logger:
        logger.info("Telegram delivery completed for %d clips.", len(clips))
    return True


_PROTECTED_STORAGE_NAMES = {
    "processed_history.json",
    "delivered_clips.jsonl",
    "feedback_memory.jsonl",
    "personal_glossary.json",
    "logs",
}


def _path_latest_mtime(path: Path) -> float | None:
    """Return the newest mtime across a file or directory tree, or None if unreadable."""
    try:
        latest = path.stat().st_mtime
    except OSError:
        return None
    if path.is_dir():
        for root, dirs, files in os.walk(path):
            root_path = Path(root)
            for name in (*dirs, *files):
                try:
                    mtime = (root_path / name).stat().st_mtime
                    if mtime > latest:
                        latest = mtime
                except OSError:
                    continue
    return latest


def _delete_expired_item(
    target: Path,
    dry_run: bool,
    label: str,
    retention_days: float,
    logger: logging.Logger | None = None,
) -> bool:
    """Unlink an expired file or rmtree an expired directory, honoring dry_run."""
    if dry_run:
        if logger:
            logger.info("[DRY-RUN] Would delete expired %s: %s", label, target)
        return True
    try:
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
        if logger:
            logger.info("Deleted expired %s (>%.0fd): %s", label, retention_days, target.name)
        return True
    except OSError as exc:
        if logger:
            logger.warning("Failed to delete expired %s %s: %s", label, target, exc)
        return False


def _cleanup_expired_files(
    target_dir: Path | None,
    extensions: set[str],
    retention_days: float,
    dry_run: bool,
    label: str,
    logger: logging.Logger | None = None,
    extra_check: Callable[[Path], bool] | None = None,
) -> list[Path]:
    """Delete expired unlocked files matching extensions (and optional extra_check) in target_dir."""
    if target_dir is None or not target_dir.exists() or not target_dir.is_dir():
        return []
    cutoff_epoch = time.time() - (retention_days * 86400.0)
    deleted: list[Path] = []
    for entry in sorted(target_dir.iterdir()):
        if not entry.is_file() or entry.name in _PROTECTED_STORAGE_NAMES:
            continue
        if entry.suffix.lower() not in extensions:
            continue
        mtime = _path_latest_mtime(entry)
        if mtime is None or mtime >= cutoff_epoch:
            continue
        if extra_check is not None and not extra_check(entry):
            continue
        if not is_file_unlocked(entry, lock_check_seconds=0.0, logger=logger):
            continue
        if _delete_expired_item(entry, dry_run=dry_run, label=label, retention_days=retention_days, logger=logger):
            deleted.append(entry)
    return deleted


def _cleanup_expired_dirs(
    target_dir: Path | None,
    retention_days: float,
    dry_run: bool,
    label: str,
    logger: logging.Logger | None = None,
    excluded_dirs: list[Path] | None = None,
) -> list[Path]:
    """Delete expired subdirectories in target_dir whose latest descendant mtime is older than retention_days."""
    if target_dir is None or not target_dir.exists() or not target_dir.is_dir():
        return []
    resolved_excludes: set[Path] = set()
    for ex in excluded_dirs or []:
        try:
            resolved_excludes.add(ex.resolve())
        except OSError:
            resolved_excludes.add(ex)

    cutoff_epoch = time.time() - (retention_days * 86400.0)
    deleted: list[Path] = []
    for entry in sorted(target_dir.iterdir()):
        if not entry.is_dir() or entry.is_symlink() or entry.name in _PROTECTED_STORAGE_NAMES:
            continue
        try:
            if entry.resolve() in resolved_excludes:
                continue
        except OSError:
            pass
        mtime = _path_latest_mtime(entry)
        if mtime is None or mtime >= cutoff_epoch:
            continue
        if _delete_expired_item(entry, dry_run=dry_run, label=label, retention_days=retention_days, logger=logger):
            deleted.append(entry)
    return deleted


def enforce_storage_hygiene(
    videos_dir: Path,
    history_path: Path,
    config: dict[str, Any],
    dry_run_override: bool = False,
    logger: logging.Logger | None = None,
    active_run_dir: Path | None = None,
) -> list[Path]:
    """Delete expired processed streams and generated highlight/Resolve/Workspace artifacts."""
    cleanup_cfg = config.get("cleanup", {})
    if not bool(cleanup_cfg.get("enabled", True)):
        return []

    retention_days = float(cleanup_cfg.get("retention_days", 7))
    highlight_days = float(cleanup_cfg.get("highlight_retention_days", retention_days))
    resolve_days = float(cleanup_cfg.get("resolve_retention_days", retention_days))
    workspace_days = float(cleanup_cfg.get("workspace_retention_days", retention_days))
    dry_run = dry_run_override or bool(cleanup_cfg.get("dry_run", False))
    extensions = {ext.lower() for ext in config.get("ingestion", {}).get("extensions", [".mkv", ".mp4"])}
    resolved_paths = config.get("resolved_paths") or {}

    history = load_history(history_path)

    def _is_verified_stream(entry: Path) -> bool:
        if is_video_processed(history, entry):
            return True
        if logger:
            logger.info(
                "Cleanup skipped (not yet recorded as completed in processed_history.json): %s",
                entry.name,
            )
        return False

    deleted = _cleanup_expired_files(
        target_dir=videos_dir,
        extensions=extensions,
        retention_days=retention_days,
        dry_run=dry_run,
        label="processed stream",
        logger=logger,
        extra_check=_is_verified_stream,
    )

    protected_dirs = [p for p in (resolved_paths.get("log_dir"), active_run_dir) if isinstance(p, Path)]

    if bool(cleanup_cfg.get("cleanup_highlights", True)):
        out_dir = resolved_paths.get("output_shorts_dir")
        deleted.extend(
            _cleanup_expired_files(
                target_dir=Path(out_dir) if out_dir else None,
                extensions={".mp4", ".mkv"},
                retention_days=highlight_days,
                dry_run=dry_run,
                label="highlight clip",
                logger=logger,
            )
        )

    if bool(cleanup_cfg.get("cleanup_resolve_imports", True)):
        resolve_dir = resolved_paths.get("resolve_imports_dir")
        deleted.extend(
            _cleanup_expired_dirs(
                target_dir=Path(resolve_dir) if resolve_dir else None,
                retention_days=resolve_days,
                dry_run=dry_run,
                label="Resolve import folder",
                logger=logger,
                excluded_dirs=protected_dirs,
            )
        )

    if bool(cleanup_cfg.get("cleanup_workspace", True)):
        ws_dir = resolved_paths.get("workspace_dir")
        deleted.extend(
            _cleanup_expired_dirs(
                target_dir=Path(ws_dir) if ws_dir else None,
                retention_days=workspace_days,
                dry_run=dry_run,
                label="workspace run folder",
                logger=logger,
                excluded_dirs=protected_dirs,
            )
        )

    return deleted


def run_pipeline(
    config_path: Path,
    specific_video: Path | None = None,
    skip_lock_check: bool = False,
    skip_render: bool = False,
    skip_telegram: bool = False,
    cleanup_only: bool = False,
    dry_run: bool = False,
    markers_path: Path | None = None,
    markers_only: bool = False,
) -> int:
    """Execute the end-to-end sequential stream highlight pipeline."""
    config = load_config(config_path)
    resolved_paths = config["resolved_paths"]
    logger = setup_logger("main_pipeline", resolved_paths.get("log_dir"))

    videos_dir = resolved_paths["raw_videos_dir"]
    workspace_root = resolved_paths["workspace_dir"]
    history_path = resolved_paths["history_file"]

    if cleanup_only:
        deleted = enforce_storage_hygiene(
            videos_dir=videos_dir,
            history_path=history_path,
            config=config,
            dry_run_override=dry_run,
            logger=logger,
        )
        logger.info("Cleanup-only finished (%d files %s).", len(deleted), "matched" if dry_run else "deleted")
        return 0

    run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = workspace_root / run_id
    data_root = history_path.parent

    logger.info("=== Starting Viral Stream Highlight Pipeline (run_id=%s) ===", run_id)

    # Sync any Telegram morning feedback / glossary replies from prior runs before curating
    if not skip_telegram and not dry_run:
        with _force_ipv4_for_telegram():
            sync_telegram_feedback(
                telegram_cfg=config.get("telegram", {}),
                data_root=data_root,
                logger=logger,
            )

    # Step 1: Audio extraction, dB spikes, Whisper transcription + VRAM cleanup
    step1_data = run_step1(
        config=config,
        run_dir=run_dir,
        skip_lock_check=skip_lock_check,
        specific_video=specific_video,
        markers_path=markers_path,
        markers_only=markers_only,
        logger=logger,
    )
    if step1_data is None:
        logger.info("No eligible video to process. Running storage hygiene check and exiting cleanly.")
        enforce_storage_hygiene(
            videos_dir=videos_dir,
            history_path=history_path,
            config=config,
            dry_run_override=dry_run,
            logger=logger,
        )
        return 0

    # Step 1b: Semantic Quote Miner across full stream transcript (skipped in --markers-only mode)
    if not markers_only:
        try:
            step1_data = step2_llm_curator.mine_quote_candidates(
                config=config,
                step1_data=step1_data,
                run_dir=run_dir,
                logger=logger,
            )
        except Exception as exc:
            logger.warning("Quote mining failed (%s); continuing with spike/manual candidates.", exc)
    else:
        logger.info("Skipping Quote Miner (--markers-only mode).")

    # Step 2: Multimodal Two-Pass Shot Selection (gemma4:12b) + Ollama VRAM unload
    step2_data = run_step2(
        config=config,
        step1_data=step1_data,
        run_dir=run_dir,
        logger=logger,
    )

    # Step 2b (Precision Polish & Dedicated Subtitle Verification):
    # 1) While Ollama is unloaded (16GB VRAM safety), optionally re-transcribe selected clips
    #    with Dual-ASR Whisper and unload Whisper before any local LLM reloads.
    # 2) Run Pass 3a+3b Thai+English subtitle proofreading (Gemini 2.5 Flash Audio -> DeepSeek -> Ollama).
    mic_wav_str = step1_data.get("mic_wav_path")
    game_wav_str = step1_data.get("game_wav_path")
    selected_clips = step2_data.get("selected_clips") or []
    if selected_clips:
        whisper_cfg = config.get("whisper", {})
        if (
            whisper_cfg.get("precision_retranscribe", True) is not False
            and mic_wav_str
            and Path(mic_wav_str).exists()
        ):
            try:
                verify_cfg = (config.get("ollama") or {}).get("subtitle_verification") or {}
                meta_skip = {"obs", "ai", "tiktok", "youtube", "twitch", "discord", "steam"}
                game_terms: list[str] = []
                streamer_cfg = config.get("streamer") or {}
                default_game = str(streamer_cfg.get("default_game", "valorant")).strip().lower()
                profiles_dir = Path(streamer_cfg.get("game_profiles_dir", "prompts/game_profiles"))
                if not profiles_dir.is_absolute():
                    profiles_dir = Path(__file__).resolve().parent / profiles_dir
                profile_file = profiles_dir / f"{default_game}.yaml"
                if default_game and profile_file.is_file():
                    try:
                        import yaml  # type: ignore

                        prof = yaml.safe_load(profile_file.read_text(encoding="utf-8")) or {}
                        for key in ("callouts_and_tactics", "mechanics_and_weapons", "agents"):
                            game_terms.extend(str(x) for x in (prof.get(key) or [])[:12])
                    except Exception:
                        pass
                raw_terms = list(verify_cfg.get("custom_glossary") or []) + game_terms + load_personal_glossary(data_root)
                context_terms: list[str] = []
                seen_terms: set[str] = set()
                for t in raw_terms:
                    cleaned_t = str(t).strip()
                    low_t = cleaned_t.lower()
                    if cleaned_t and low_t not in meta_skip and low_t not in seen_terms:
                        seen_terms.add(low_t)
                        context_terms.append(cleaned_t)
                refined_segs = retranscribe_clip_windows(
                    wav_path=Path(mic_wav_str),
                    clips=selected_clips,
                    whisper_cfg=whisper_cfg,
                    logger=logger,
                    media_info=step1_data.get("media_info"),
                    context_terms=context_terms,
                )
                if refined_segs:
                    step1_data["transcript_segments"] = merge_refined_clip_segments(
                        base_segments=step1_data.get("transcript_segments") or [],
                        refined_segments=refined_segs,
                        clips=selected_clips,
                    )
                    step1_json = run_dir / "step1_output.json"
                    if step1_json.exists():
                        step1_json.write_text(
                            json.dumps(step1_data, indent=2, ensure_ascii=False),
                            encoding="utf-8",
                        )
            except Exception as exc:
                logger.warning(
                    "Precision clip re-transcription failed (%s); keeping Stage 1 transcript.",
                    exc,
                )

        verified_clips = verify_and_proofread_subtitles(
            config=config,
            clips=selected_clips,
            transcript_segments=step1_data.get("transcript_segments") or [],
            mic_wav_path=Path(mic_wav_str) if (mic_wav_str and Path(mic_wav_str).exists()) else None,
            game_wav_path=Path(game_wav_str) if (game_wav_str and Path(game_wav_str).exists()) else None,
            run_dir=run_dir,
            logger=logger,
        )
        step2_data["selected_clips"] = verified_clips

    # Step 3: DaVinci Resolve FCPXML 1.9 + SRT + ASS export
    step3_data = run_step3(
        config=config,
        step1_data=step1_data,
        step2_data=step2_data,
        run_dir=run_dir,
        logger=logger,
    )

    # Step 4: Vertical 9:16 Preview Render (h264_nvenc)
    clips_for_report: list[dict[str, Any]] = []
    if not skip_render:
        step4_data = run_step4(
            config=config,
            step3_data=step3_data,
            run_dir=run_dir,
            logger=logger,
        )
        clips_for_report = step4_data.get("rendered_clips", [])
    else:
        logger.info("Skipping Step 4 MP4 render (--skip-render).")
        for pkg in step3_data.get("packages", []):
            clips_for_report.append(
                {
                    "package_name": pkg["package_name"],
                    "clip_id": pkg["clip"]["clip_id"],
                    "viral_score": pkg["clip"]["viral_score"],
                    "category": pkg["clip"]["category"],
                    "hook_options": pkg["clip"]["hook_options"],
                    "caption_and_hashtags": pkg["clip"]["caption_and_hashtags"],
                    "fcpxml_path": pkg["fcpxml_path"],
                    "duration": pkg["timeline_plan"]["total_duration"],
                }
            )

    # Propagate curation badges (source, highlight_quote, marker_note) onto report dicts
    clip_meta_by_id = {
        str(c.get("clip_id", "")): c for c in (step2_data.get("selected_clips") or [])
    }
    for rclip in clips_for_report:
        src_clip = clip_meta_by_id.get(str(rclip.get("clip_id", "")))
        if not src_clip:
            continue
        for field in ("source", "highlight_quote", "marker_note", "force_include"):
            if field in src_clip and field not in rclip:
                rclip[field] = src_clip[field]

    # Step 5: Telegram Morning Delivery & History Logging + 7-Day Storage Hygiene
    if not skip_telegram and not dry_run:
        try:
            send_telegram_delivery(
                telegram_cfg=config.get("telegram", {}),
                media_info=step1_data["media_info"],
                clips=clips_for_report,
                resolve_cfg=config.get("resolve_export", {}),
                run_id=run_id,
                data_root=data_root,
                logger=logger,
            )
        except Exception as exc:
            logger.error("Telegram delivery failed (continuing pipeline): %s", exc)

    if not dry_run:
        source_video = Path(step1_data["media_info"]["video_path"])
        output_paths = [c.get("mp4_path") or c.get("fcpxml_path", "") for c in clips_for_report]
        record_processed_video(
            history_path=history_path,
            video_path=source_video,
            run_id=run_id,
            clips_generated=len(clips_for_report),
            outputs=output_paths,
        )
        logger.info("Recorded %s in %s.", source_video.name, history_path)

    enforce_storage_hygiene(
        videos_dir=videos_dir,
        history_path=history_path,
        config=config,
        dry_run_override=dry_run,
        logger=logger,
        active_run_dir=run_dir,
    )

    logger.info("=== Pipeline Finished Successfully (%d highlights generated) ===", len(clips_for_report))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="24/7 Local AI Viral Stream Highlight Pipeline")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parent / "config.yaml"),
        help="Path to config.yaml",
    )
    parser.add_argument("--video", default=None, help="Process a specific video file instead of auto-scanning")
    parser.add_argument("--skip-lock-check", action="store_true", help="Skip 30s OBS file lock stability check")
    parser.add_argument("--skip-render", action="store_true", help="Export Resolve FCPXML/SRT/ASS without MP4 rendering")
    parser.add_argument("--skip-telegram", action="store_true", help="Do not send Telegram notifications")
    parser.add_argument("--cleanup-only", action="store_true", help="Only enforce 7-day processed video cleanup")
    parser.add_argument("--dry-run", action="store_true", help="Run without Telegram sends, history writes, or deletions")
    parser.add_argument(
        "--markers",
        default=None,
        help="Path to manual highlight marker .txt file (supports HH:MM:SS and HH:MM:SS-HH:MM:SS)",
    )
    parser.add_argument(
        "--markers-only",
        action="store_true",
        help="Skip full-stream Whisper/Quote Mining and process only manual marker windows",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return run_pipeline(
        config_path=Path(args.config),
        specific_video=Path(args.video) if args.video else None,
        skip_lock_check=args.skip_lock_check,
        skip_render=args.skip_render,
        skip_telegram=args.skip_telegram,
        cleanup_only=args.cleanup_only,
        dry_run=args.dry_run,
        markers_path=Path(args.markers) if args.markers else None,
        markers_only=args.markers_only,
    )


if __name__ == "__main__":
    raise SystemExit(main())
