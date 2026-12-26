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
import inspect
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
    collect_subtitle_requests_from_telegram,
    load_personal_glossary,
    record_delivered_clip,
    sync_telegram_feedback,
    update_subtitle_job_status,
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
from step3_resolve_exporter import (
    rebuild_subtitles_from_human_script,
    run_step3,
    update_clip_package_metadata,
)
import step4_preview_render
from step4_preview_render import run_step4
from subtitle_aligner import align_human_script, extract_clip_timeline_wav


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
    is_clean_draft: bool = False,
) -> str:
    """Format an HTML-safe Telegram morning report for the streamer."""
    src_name = html.escape(str(media_info.get("filename", "stream")))
    dur_str = format_hms(float(media_info.get("duration", 0.0)))
    draft_mode = is_clean_draft or any(
        bool(c.get("is_clean_draft")) or (c.get("subtitles_burned") is False) for c in clips
    )

    header = (
        "<b>🎬 Viral Stream Highlights Ready! [DRAFT - ไม่มีซับ]</b>"
        if draft_mode
        else "<b>🎬 Viral Stream Highlights Ready!</b>"
    )
    lines = [
        header,
        f"<b>Source:</b> <code>{src_name}</code> ({dur_str})",
        f"<b>Approved Clips:</b> {len(clips)}",
    ]
    if draft_mode:
        lines.append(
            "<i>✍️ Reply ใต้คลิปที่เลือกพร้อมพิมพ์บทพูดจริง เพื่อจัดจังหวะและใส่ซับ 100%</i>"
        )
    lines.append("")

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
    is_clean_draft: bool = False,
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
    report_html = build_telegram_report_html(media_info, clips, is_clean_draft=is_clean_draft)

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
            mp4_str = clip.get("mp4_path") or clip.get("clean_mp4_path")
            if not mp4_str:
                continue
            mp4_path = Path(mp4_str)
            if not mp4_path.exists():
                continue

            clip_is_draft = bool(
                is_clean_draft
                or clip.get("is_clean_draft")
                or (clip.get("subtitles_burned") is False)
            )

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
            if clip_is_draft:
                caption = (
                    f"[DRAFT - ไม่มีซับ] {clip['clip_id']} (Score {clip['viral_score']}/10)\n"
                    f"{hook_preview}\n"
                    "✍️ Reply ใต้คลิปที่เลือกพร้อมพิมพ์บทพูดจริง เพื่อจัดจังหวะและใส่ซับ 100%"
                )[:1000]
            else:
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
                video_data["reply_markup"] = build_clip_feedback_markup(
                    run_id,
                    str(clip.get("clip_id", "clip_01")),
                    is_clean_draft=clip_is_draft,
                )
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
                        package_dir=clip.get("package_dir"),
                        clean_mp4_path=clip.get("clean_mp4_path") or (str(mp4_path.resolve()) if clip_is_draft else ""),
                        mic_wav_path=clip.get("mic_wav_path"),
                        is_clean_draft=clip_is_draft,
                    )
                except Exception:
                    pass

    if logger:
        logger.info("Telegram delivery completed for %d clips.", len(clips))
    return True


def send_final_subtitled_video_to_telegram(
    telegram_cfg: dict[str, Any],
    output_mp4: Path,
    clip_id: str,
    resolve_cfg: dict[str, Any] | None = None,
    duration: float = 0.0,
    reply_to_message_id: int | None = None,
    logger: logging.Logger | None = None,
) -> bool:
    """Send a Phase 2 final subtitled MP4 back to Telegram (as a reply when reply_to_message_id is set)."""
    if not bool(telegram_cfg.get("enabled", True)):
        return False
    bot_token = str(telegram_cfg.get("bot_token", "")).strip()
    chat_id = str(telegram_cfg.get("chat_id", "")).strip()
    if not bot_token or not chat_id or bot_token == "your_telegram_bot_token_here":
        if logger:
            logger.warning("Telegram credentials missing; skipping final video upload.")
        return False
    if not output_mp4.is_file():
        return False

    import requests  # type: ignore

    api_base = f"https://api.telegram.org/bot{bot_token}"
    max_upload_mb = float(telegram_cfg.get("max_upload_mb", 48.0))
    size_mb = output_mp4.stat().st_size / (1024 * 1024)
    resolve_cfg = resolve_cfg or {}

    with _force_ipv4_for_telegram():
        if size_mb > max_upload_mb:
            payload: dict[str, Any] = {
                "chat_id": chat_id,
                "text": (
                    f"✅ {clip_id} ซับ 100% เสร็จแล้ว ({size_mb:.1f} MB เกินลิมิต Telegram)\n"
                    f"ไฟล์อยู่ที่: {wsl_to_windows_path(str(output_mp4))}"
                ),
            }
            if reply_to_message_id is not None:
                payload["reply_to_message_id"] = reply_to_message_id
            requests.post(f"{api_base}/sendMessage", json=payload, timeout=30).raise_for_status()
            return True

        video_data: dict[str, Any] = {
            "chat_id": chat_id,
            "caption": f"✅ {clip_id} ใส่ซับ 100% เรียบร้อยพร้อมลงแล้วครับ 🎬",
            "width": int(resolve_cfg.get("width", 1080)),
            "height": int(resolve_cfg.get("height", 1920)),
            "duration": max(1, int(round(duration))) if duration > 0 else 1,
            "supports_streaming": "true",
        }
        if reply_to_message_id is not None:
            video_data["reply_to_message_id"] = reply_to_message_id

        with output_mp4.open("rb") as fh:
            resp = requests.post(
                f"{api_base}/sendVideo",
                data=video_data,
                files={"video": (output_mp4.name, fh, "video/mp4")},
                headers={"Connection": "close"},
                timeout=120,
            )
            resp.raise_for_status()
    if logger:
        logger.info("Sent final subtitled MP4 for %s to Telegram (%s).", clip_id, output_mp4.name)
    return True


_PROTECTED_STORAGE_NAMES = {
    "processed_history.json",
    "delivered_clips.jsonl",
    "feedback_memory.jsonl",
    "feedback_state.json",
    "pending_subtitles.jsonl",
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


def _call_run_step4(
    config: dict[str, Any],
    step3_data: dict[str, Any],
    run_dir: Path,
    logger: logging.Logger | None,
    burn_subtitles: bool,
    output_suffix: str,
) -> dict[str, Any]:
    """Invoke run_step4 cleanly, passing burn_subtitles & output_suffix when supported."""
    kwargs: dict[str, Any] = {
        "config": config,
        "step3_data": step3_data,
        "run_dir": run_dir,
        "logger": logger,
    }
    if not burn_subtitles or output_suffix:
        try:
            sig = inspect.signature(run_step4)
            params = sig.parameters
            accepts_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if accepts_kw or "burn_subtitles" in params:
                kwargs["burn_subtitles"] = burn_subtitles
            if accepts_kw or "output_suffix" in params:
                kwargs["output_suffix"] = output_suffix
        except (TypeError, ValueError):
            kwargs["burn_subtitles"] = burn_subtitles
            kwargs["output_suffix"] = output_suffix
    return run_step4(**kwargs)


def _find_package_dir_for_clip(resolve_imports_dir: Path, clip_id: str) -> Path | None:
    """Locate the most recent Resolve package directory matching `clip_id`."""
    if not resolve_imports_dir.is_dir():
        return None
    target = str(clip_id).strip().lower()
    candidates = [
        p
        for p in resolve_imports_dir.iterdir()
        if p.is_dir() and (p / "clip_package.json").is_file() and p.name.lower().endswith(f"_{target}")
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def apply_human_subtitles_to_package(
    package_dir: Path,
    script_text: str,
    config: dict[str, Any],
    clean_mp4_path: Path | None = None,
    mic_wav_path: Path | None = None,
    output_mp4_path: Path | None = None,
    hook_text: str = "",
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Phase 2 core worker: align human script -> rebuild ASS/SRT/Remotion JSON -> burn on clean master."""
    pkg_dir = Path(package_dir)
    pkg_json_path = pkg_dir / "clip_package.json"
    if not pkg_json_path.is_file():
        raise FileNotFoundError(f"clip_package.json not found in {pkg_dir}")

    pkg_meta = json.loads(pkg_json_path.read_text(encoding="utf-8"))
    package_name = str(pkg_meta.get("package_name") or pkg_dir.name)
    clip_id = str((pkg_meta.get("clip") or {}).get("clip_id") or package_name)
    timeline_plan = pkg_meta.get("timeline_plan") or {}
    total_duration = float(timeline_plan.get("total_duration", 0.0))
    timeline_segments = timeline_plan.get("timeline_segments") or []

    resolved_paths = config.get("resolved_paths") or {}
    output_shorts_dir = Path(resolved_paths.get("output_shorts_dir") or pkg_dir)
    output_shorts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Resolve clip-synced mic WAV for forced alignment
    clip_mic_wav = pkg_dir / "clip_mic.wav"
    audio_for_align: Path | None = clip_mic_wav if clip_mic_wav.is_file() else None
    src_mic_candidate = mic_wav_path or (Path(pkg_meta["mic_wav_path"]) if pkg_meta.get("mic_wav_path") else None)
    if audio_for_align is None and src_mic_candidate is not None and src_mic_candidate.is_file():
        extracted = extract_clip_timeline_wav(
            mic_wav_path=src_mic_candidate,
            timeline_segments=timeline_segments,
            output_wav=clip_mic_wav,
            total_duration=total_duration,
        )
        audio_for_align = extracted or src_mic_candidate

    # 2. Forced alignment (100% verbatim human script)
    sub_cfg = config.get("subtitles") or {}
    aligner_backend = str(sub_cfg.get("aligner_backend", "auto"))
    aligned_segments = align_human_script(
        script_text=script_text,
        audio_path=audio_for_align,
        total_duration=total_duration,
        timeline_segments=timeline_segments,
        backend=aligner_backend,
        logger=logger,
    )

    # 3. Rebuild subtitles.srt, subtitles.ass, preview_burn.ass, and remotion_captions.json
    rebuilt = rebuild_subtitles_from_human_script(
        package_dir=pkg_dir,
        aligned_segments=aligned_segments,
        config=config,
        hook_text=hook_text,
    )

    # 4. Resolve clean master MP4 and final output MP4
    resolved_clean: Path | None = None
    for cand in (
        clean_mp4_path,
        Path(pkg_meta["clean_mp4_path"]) if pkg_meta.get("clean_mp4_path") else None,
        output_shorts_dir / f"{package_name}_clean.mp4",
        output_shorts_dir / f"{package_name}.mp4",
    ):
        if cand is not None and cand.is_file():
            resolved_clean = cand.resolve()
            break
    if resolved_clean is None:
        raise FileNotFoundError(
            f"Clean master MP4 not found for {package_name} (checked clip_package.json and {output_shorts_dir})"
        )

    if output_mp4_path is not None:
        final_mp4 = Path(output_mp4_path).resolve()
    elif resolved_clean.stem.endswith("_clean"):
        final_mp4 = resolved_clean.with_name(f"{resolved_clean.stem[:-6]}.mp4").resolve()
    else:
        final_mp4 = (output_shorts_dir / f"{package_name}_final.mp4").resolve()

    fonts_dir_val = resolved_paths.get("fonts_dir")
    fonts_dir = Path(fonts_dir_val) if fonts_dir_val and Path(fonts_dir_val).is_dir() else None

    burn_fn = getattr(step4_preview_render, "burn_subtitles_on_clean_master", None)
    if burn_fn is None:
        raise RuntimeError("step4_preview_render.burn_subtitles_on_clean_master is not available")

    rendered_mp4 = burn_fn(
        clean_mp4=resolved_clean,
        ass_path=rebuilt["burn_ass_path"],
        output_mp4=final_mp4,
        config=config,
        fonts_dir=fonts_dir,
        remotion_caption_json=rebuilt["remotion_caption_json"],
        logger=logger,
    )
    rendered_path = Path(rendered_mp4) if rendered_mp4 is not None else final_mp4

    update_clip_package_metadata(
        pkg_dir,
        {
            "clean_mp4_path": str(resolved_clean.resolve()),
            "final_mp4_path": str(rendered_path.resolve()),
            "human_script_text": script_text,
            "human_subtitles_applied": True,
        },
    )

    return {
        "package_dir": str(pkg_dir.resolve()),
        "package_name": package_name,
        "clip_id": clip_id,
        "duration": total_duration,
        "aligned_segments": aligned_segments,
        "rebuilt_paths": {k: str(v) for k, v in rebuilt.items()},
        "output_mp4": str(rendered_path.resolve()),
    }


def process_pending_subtitle_replies(
    config: dict[str, Any],
    logger: logging.Logger | None = None,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Poll Telegram for HITL subtitle replies and process all pending jobs into Final Subtitled MP4s."""
    resolved_paths = config["resolved_paths"]
    data_root = resolved_paths["history_file"].parent
    resolve_imports_dir = resolved_paths["resolve_imports_dir"]
    telegram_cfg = config.get("telegram", {})

    reply_prefix_optional = bool((config.get("subtitles") or {}).get("reply_prefix_optional", True))

    with _force_ipv4_for_telegram():
        pending_jobs = collect_subtitle_requests_from_telegram(
            telegram_cfg=telegram_cfg,
            data_root=data_root,
            logger=logger,
            reply_prefix_optional=reply_prefix_optional,
        )

    if not pending_jobs:
        if logger:
            logger.info("No pending HITL subtitle replies found.")
        return []

    results: list[dict[str, Any]] = []
    for job in pending_jobs:
        clip_id = str(job.get("clip_id", "clip_01"))
        reply_mid = job.get("reply_message_id")
        job_id = job.get("job_id")
        pkg_dir_str = str(job.get("package_dir") or "").strip()
        pkg_dir = Path(pkg_dir_str) if pkg_dir_str else _find_package_dir_for_clip(resolve_imports_dir, clip_id)

        if pkg_dir is None or not (pkg_dir / "clip_package.json").is_file():
            err_msg = f"Package directory missing for clip_id={clip_id}"
            if logger:
                logger.error("Skipping subtitle job %s: %s", job_id, err_msg)
            update_subtitle_job_status(
                data_root,
                reply_message_id=reply_mid,
                job_id=job_id,
                status="failed",
                error=err_msg,
            )
            continue

        try:
            res = apply_human_subtitles_to_package(
                package_dir=pkg_dir,
                script_text=str(job.get("script_text", "")),
                config=config,
                clean_mp4_path=Path(job["clean_mp4_path"]) if job.get("clean_mp4_path") else None,
                mic_wav_path=Path(job["mic_wav_path"]) if job.get("mic_wav_path") else None,
                logger=logger,
            )
            if not dry_run:
                send_final_subtitled_video_to_telegram(
                    telegram_cfg=telegram_cfg,
                    output_mp4=Path(res["output_mp4"]),
                    clip_id=clip_id,
                    resolve_cfg=config.get("resolve_export", {}),
                    duration=float(res.get("duration", 0.0)),
                    reply_to_message_id=reply_mid,
                    logger=logger,
                )
            update_subtitle_job_status(
                data_root,
                reply_message_id=reply_mid,
                job_id=job_id,
                status="done",
                output_mp4=res["output_mp4"],
            )
            results.append(res)
            if logger:
                logger.info("Completed HITL subtitle job for %s -> %s", clip_id, res["output_mp4"])
        except Exception as exc:
            if logger:
                logger.error("Failed HITL subtitle job for %s: %s", clip_id, exc)
            update_subtitle_job_status(
                data_root,
                reply_message_id=reply_mid,
                job_id=job_id,
                status="failed",
                error=str(exc),
            )

    return results


def watch_subtitle_replies(
    config_path: Path,
    poll_interval: float = 15.0,
    dry_run: bool = False,
    max_iterations: int | None = None,
) -> int:
    """Continuously poll Telegram for HITL subtitle replies and deliver final subtitled MP4s."""
    config = load_config(config_path)
    logger = setup_logger("main_pipeline", config["resolved_paths"].get("log_dir"))
    interval = max(2.0, float(poll_interval))
    logger.info("Watching Telegram for HITL subtitle replies (poll_interval=%.1fs)...", interval)

    iterations = 0
    try:
        while True:
            iterations += 1
            process_pending_subtitle_replies(config=config, logger=logger, dry_run=dry_run)
            if max_iterations is not None and iterations >= max_iterations:
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        logger.info("Stopped watching Telegram subtitle replies.")
    return 0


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
    subtitle_mode: str | None = None,
) -> int:
    """Execute the end-to-end sequential stream highlight pipeline."""
    config = load_config(config_path)
    resolved_paths = config["resolved_paths"]
    logger = setup_logger("main_pipeline", resolved_paths.get("log_dir"))

    videos_dir = resolved_paths["raw_videos_dir"]
    workspace_root = resolved_paths["workspace_dir"]
    history_path = resolved_paths["history_file"]

    sub_cfg = config.get("subtitles") or {}
    effective_sub_mode = str(subtitle_mode or sub_cfg.get("mode") or "auto").strip().lower()
    is_hitl_draft = effective_sub_mode == "human_in_loop"
    skip_precision_asr = is_hitl_draft and bool(sub_cfg.get("skip_precision_asr_in_draft", True))
    skip_pass3 = is_hitl_draft and bool(sub_cfg.get("skip_pass3_in_draft", True))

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

    logger.info(
        "=== Starting Viral Stream Highlight Pipeline (run_id=%s, subtitle_mode=%s) ===",
        run_id,
        effective_sub_mode,
    )

    # Sync any Telegram morning feedback / glossary / HITL subtitle replies from prior runs before curating
    if not skip_telegram and not dry_run:
        with _force_ipv4_for_telegram():
            sync_telegram_feedback(
                telegram_cfg=config.get("telegram", {}),
                data_root=data_root,
                logger=logger,
                reply_prefix_optional=bool(sub_cfg.get("reply_prefix_optional", True)),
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
    # Skipped in Phase 1 human_in_loop Clean Draft mode to save GPU & API cost!
    mic_wav_str = step1_data.get("mic_wav_path")
    game_wav_str = step1_data.get("game_wav_path")
    selected_clips = step2_data.get("selected_clips") or []
    if selected_clips:
        whisper_cfg = config.get("whisper", {})
        if skip_precision_asr:
            logger.info("Skipping Step 2b precision ASR re-transcription (human_in_loop clean draft mode).")
        elif (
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

        if skip_pass3:
            logger.info("Skipping Pass 3 subtitle verification & proofreading (human_in_loop clean draft mode).")
        else:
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

    # Step 4: Vertical 9:16 Preview Render (h264_nvenc; Clean Draft without subtitles in human_in_loop mode)
    clips_for_report: list[dict[str, Any]] = []
    if not skip_render:
        step4_data = _call_run_step4(
            config=config,
            step3_data=step3_data,
            run_dir=run_dir,
            logger=logger,
            burn_subtitles=not is_hitl_draft,
            output_suffix="_clean" if is_hitl_draft else "",
        )
        clips_for_report = step4_data.get("rendered_clips", [])
    else:
        logger.info("Skipping Step 4 MP4 render (--skip-render).")
        for pkg in step3_data.get("packages", []):
            clips_for_report.append(
                {
                    "package_name": pkg["package_name"],
                    "package_dir": pkg.get("package_dir", ""),
                    "mic_wav_path": pkg.get("mic_wav_path", ""),
                    "clip_id": pkg["clip"]["clip_id"],
                    "viral_score": pkg["clip"]["viral_score"],
                    "category": pkg["clip"]["category"],
                    "hook_options": pkg["clip"]["hook_options"],
                    "caption_and_hashtags": pkg["clip"]["caption_and_hashtags"],
                    "fcpxml_path": pkg["fcpxml_path"],
                    "duration": pkg["timeline_plan"]["total_duration"],
                    "is_clean_draft": is_hitl_draft,
                }
            )

    # Propagate curation badges & Phase 2 package/audio/clean-master metadata onto report dicts
    clip_meta_by_id = {
        str(c.get("clip_id", "")): c for c in (step2_data.get("selected_clips") or [])
    }
    pkg_by_clip_id = {
        str((p.get("clip") or {}).get("clip_id", "")): p for p in (step3_data.get("packages") or [])
    }
    for rclip in clips_for_report:
        cid = str(rclip.get("clip_id", ""))
        src_clip = clip_meta_by_id.get(cid)
        if src_clip:
            for field in ("source", "highlight_quote", "marker_note", "force_include"):
                if field in src_clip and field not in rclip:
                    rclip[field] = src_clip[field]
        pkg = pkg_by_clip_id.get(cid)
        if pkg:
            rclip.setdefault("package_dir", pkg.get("package_dir", ""))
            rclip.setdefault("mic_wav_path", pkg.get("mic_wav_path", "") or (str(Path(mic_wav_str).resolve()) if mic_wav_str else ""))
        if is_hitl_draft:
            rclip["is_clean_draft"] = True
            clean_path = str(rclip.get("clean_mp4_path") or rclip.get("mp4_path") or "")
            if clean_path:
                rclip["clean_mp4_path"] = clean_path
                if rclip.get("package_dir"):
                    try:
                        update_clip_package_metadata(
                            Path(rclip["package_dir"]),
                            {
                                "clean_mp4_path": clean_path,
                                "mic_wav_path": rclip.get("mic_wav_path", ""),
                            },
                        )
                    except Exception:
                        pass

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
                is_clean_draft=is_hitl_draft,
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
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
    parser.add_argument(
        "--subtitle-mode",
        choices=["auto", "human_in_loop"],
        default=None,
        help="Override subtitles.mode ('auto' burns ASR subs in Step 4; 'human_in_loop' renders clean draft)",
    )
    parser.add_argument(
        "--process-subtitle-replies",
        action="store_true",
        help="Phase 2: Poll Telegram for reply-to-clip human scripts, align, burn subtitles, and send final MP4s",
    )
    parser.add_argument(
        "--watch-subtitle-replies",
        action="store_true",
        help="Phase 2: Continuously poll Telegram for human subtitle replies every --poll-interval seconds",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=15.0,
        help="Polling interval in seconds for --watch-subtitle-replies (default: 15)",
    )
    parser.add_argument(
        "--apply-subtitles",
        action="store_true",
        help="Phase 2 manual CLI: apply human script to a clip package directory without Telegram",
    )
    parser.add_argument("--package-dir", default=None, help="Target Resolve clip package directory for --apply-subtitles")
    parser.add_argument("--script-file", default=None, help="Path to UTF-8 text file containing human subtitle script")
    parser.add_argument("--script-text", default=None, help="Inline human subtitle script text for --apply-subtitles")
    parser.add_argument("--hook-text", default="", help="Optional hook banner override for --apply-subtitles")
    parser.add_argument("--output-mp4", default=None, help="Optional output MP4 path override for --apply-subtitles")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = Path(args.config)

    if args.apply_subtitles:
        if not args.package_dir:
            raise SystemExit("--apply-subtitles requires --package-dir")
        if args.script_file:
            script_text = Path(args.script_file).read_text(encoding="utf-8")
        elif args.script_text is not None:
            script_text = str(args.script_text)
        else:
            raise SystemExit("--apply-subtitles requires --script-file or --script-text")
        config = load_config(config_path)
        logger = setup_logger("main_pipeline", config["resolved_paths"].get("log_dir"))
        res = apply_human_subtitles_to_package(
            package_dir=Path(args.package_dir),
            script_text=script_text,
            config=config,
            output_mp4_path=Path(args.output_mp4) if args.output_mp4 else None,
            hook_text=str(args.hook_text or ""),
            logger=logger,
        )
        logger.info("Manual Phase 2 subtitles applied -> %s", res["output_mp4"])
        return 0

    if args.watch_subtitle_replies:
        return watch_subtitle_replies(
            config_path=config_path,
            poll_interval=args.poll_interval,
            dry_run=args.dry_run,
        )

    if args.process_subtitle_replies:
        config = load_config(config_path)
        logger = setup_logger("main_pipeline", config["resolved_paths"].get("log_dir"))
        processed = process_pending_subtitle_replies(
            config=config,
            logger=logger,
            dry_run=args.dry_run,
        )
        logger.info("Processed %d HITL subtitle reply job(s).", len(processed))
        return 0

    return run_pipeline(
        config_path=config_path,
        specific_video=Path(args.video) if args.video else None,
        skip_lock_check=args.skip_lock_check,
        skip_render=args.skip_render,
        skip_telegram=args.skip_telegram,
        cleanup_only=args.cleanup_only,
        dry_run=args.dry_run,
        markers_path=Path(args.markers) if args.markers else None,
        markers_only=args.markers_only,
        subtitle_mode=args.subtitle_mode,
    )


if __name__ == "__main__":
    raise SystemExit(main())
