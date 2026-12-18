"""Step 1: Stream ingestion, OBS file-lock verification, multi-track audio extraction,
dB spike detection, and faster-whisper word-level transcription with strict VRAM cleanup.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import sys
import time
import unicodedata
import wave
from pathlib import Path
from typing import Any

from pipeline_utils import (
    SubprocessError,
    clamp,
    is_video_processed,
    load_config,
    load_history,
    release_cuda_memory,
    run_command,
    setup_logger,
    wsl_to_windows_path,
)

_HMS_RE = re.compile(r"^(?:(\d+):)?(\d{1,2}):(\d{1,2}(?:\.\d+)?)$")
_RANGE_LINE_RE = re.compile(r"^\s*([0-9]+(?::[0-9]{1,2})*(?:\.[0-9]+)?)\s*-\s*([0-9]+(?::[0-9]{1,2})*(?:\.[0-9]+)?)(?:\s*\|\s*|\s+(.*))?$")

# Concise natural Thai+English gaming prompt (strictly spoken callouts; avoid platform meta-words)
_DEFAULT_BILINGUAL_INITIAL_PROMPT = (
    "โอ้ย site A, site B, site C, mid, spike, bait, flank, cover, clutch, ace, "
    "Vandal, Phantom, Omen, Jett, Reyna, Clove, ชุบหน่อย, อัลติ, สวยเพื่อน."
)
_DEFAULT_GAMING_HOTWORDS = (
    "Valorant site A site B site C mid spike bait flank cover clutch ace "
    "Vandal Phantom Omen Jett Reyna Clove eco peek GG โอ้ย สวย ชุบหน่อย อัลติ"
)
# Detect stray non-Thai/non-English scripts (Japanese, CJK, Hangul, Cyrillic, Arabic, Latin diacritics)
_FOREIGN_SCRIPT_RE = re.compile(
    r"[\u00c0-\u024f\u0400-\u04ff\u0600-\u06ff\u1e00-\u1eff\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]"
)
_REPEAT_SHORT_TOKEN_RE = re.compile(r"(\S{1,4})(?:\s+\1){3,}")
_MULTI_SPACE_RE = re.compile(r"\s{2,}")


def is_file_unlocked(
    file_path: Path,
    lock_check_seconds: float = 30.0,
    poll_interval_seconds: float = 5.0,
    logger: logging.Logger | None = None,
) -> bool:
    """Verify a recording is not actively written/locked by OBS by monitoring size & mtime."""
    if not file_path.exists() or not file_path.is_file():
        return False

    try:
        initial_stat = file_path.stat()
    except OSError as exc:
        if logger:
            logger.warning("Cannot stat file %s: %s", file_path, exc)
        return False

    if initial_stat.st_size <= 0:
        if logger:
            logger.info("Skipping zero-byte file: %s", file_path.name)
        return False

    try:
        with file_path.open("rb"):
            pass
    except OSError as exc:
        if logger:
            logger.info("File is locked by another process (%s): %s", exc, file_path.name)
        return False

    if lock_check_seconds <= 0:
        return True

    if logger:
        logger.info(
            "Checking OBS file-lock stability for %.0fs on %s...",
            lock_check_seconds,
            file_path.name,
        )

    elapsed = 0.0
    interval = max(0.1, min(poll_interval_seconds, lock_check_seconds))
    while elapsed < lock_check_seconds:
        sleep_for = min(interval, lock_check_seconds - elapsed)
        time.sleep(sleep_for)
        elapsed += sleep_for

        try:
            current_stat = file_path.stat()
        except OSError as exc:
            if logger:
                logger.warning("File disappeared or became unreadable during lock check: %s", exc)
            return False

        if (
            current_stat.st_size != initial_stat.st_size
            or current_stat.st_mtime_ns != initial_stat.st_mtime_ns
        ):
            if logger:
                logger.info(
                    "File is still actively growing (OBS recording in progress): %s",
                    file_path.name,
                )
            return False

    return True


def find_latest_eligible_video(
    videos_dir: Path,
    config: dict[str, Any],
    history: dict[str, Any],
    skip_lock_check: bool = False,
    specific_video: Path | None = None,
    logger: logging.Logger | None = None,
) -> Path | None:
    """Find the newest unprocessed .mkv/.mp4 within lookback_hours that is not locked by OBS."""
    ingestion_cfg = config.get("ingestion", {})
    lock_seconds = 0.0 if skip_lock_check else float(ingestion_cfg.get("lock_check_seconds", 30.0))
    poll_seconds = float(ingestion_cfg.get("lock_poll_interval_seconds", 5.0))

    if specific_video is not None:
        target = specific_video.resolve()
        if not target.exists():
            raise FileNotFoundError(f"Specified video does not exist: {target}")
        if not is_file_unlocked(target, lock_seconds, poll_seconds, logger=logger):
            raise RuntimeError(f"Specified video is currently locked or actively being written: {target}")
        return target

    if not videos_dir.exists():
        if logger:
            logger.warning("Raw videos directory does not exist: %s", videos_dir)
        return None

    extensions = {ext.lower() for ext in ingestion_cfg.get("extensions", [".mkv", ".mp4"])}
    lookback_hours = float(ingestion_cfg.get("lookback_hours", 18.0))
    cutoff_epoch = time.time() - (lookback_hours * 3600.0)

    candidates: list[tuple[float, Path]] = []
    for entry in videos_dir.iterdir():
        if not entry.is_file():
            continue
        if entry.suffix.lower() not in extensions:
            continue
        try:
            stat = entry.stat()
        except OSError:
            continue
        if stat.st_mtime < cutoff_epoch:
            continue
        if is_video_processed(history, entry):
            if logger:
                logger.debug("Skipping already-processed video: %s", entry.name)
            continue
        candidates.append((stat.st_mtime, entry))

    candidates.sort(key=lambda item: item[0], reverse=True)
    if not candidates:
        if logger:
            logger.info("No new unprocessed recordings found in %s within the last %.1fh.", videos_dir, lookback_hours)
        return None

    for _, candidate_path in candidates:
        if is_file_unlocked(candidate_path, lock_seconds, poll_seconds, logger=logger):
            if logger:
                logger.info("Selected recording for processing: %s", candidate_path)
            return candidate_path

    if logger:
        logger.info("All recent candidate recordings are currently locked/growing.")
    return None


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str in {"0/0", "0"}:
        return 60.0
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            if den > 0:
                return round(num / den, 3)
        except ValueError:
            return 60.0
    try:
        return float(rate_str)
    except ValueError:
        return 60.0


def _are_audio_tracks_identical(
    video_path: Path,
    track_a: int,
    track_b: int,
    duration: float,
    ffmpeg_bin: str = "ffmpeg",
    logger: logging.Logger | None = None,
) -> bool:
    """Detect whether two OBS audio tracks contain identical PCM audio (avoid self-mix phasing)."""
    if track_a == track_b or not video_path.exists():
        return False
    probe_start = min(5.0, max(0.0, duration * 0.25))
    probe_dur = min(10.0, max(1.0, duration - probe_start))
    hashes: list[str] = []
    for idx in (track_a, track_b):
        try:
            res = run_command(
                [
                    ffmpeg_bin,
                    "-v",
                    "quiet",
                    "-ss",
                    f"{probe_start:.2f}",
                    "-t",
                    f"{probe_dur:.2f}",
                    "-i",
                    str(video_path),
                    "-map",
                    f"0:a:{idx}",
                    "-f",
                    "md5",
                    "-",
                ],
                logger=logger,
            )
            out = (res.stdout or "").strip()
            if not out.startswith("MD5="):
                return False
            hashes.append(out)
        except Exception:
            return False
    return len(hashes) == 2 and hashes[0] == hashes[1]


def probe_media(
    video_path: Path,
    audio_cfg: dict[str, Any] | None = None,
    ffprobe_bin: str = "ffprobe",
    ffmpeg_bin: str = "ffmpeg",
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Inspect video resolution, fps, duration, and audio tracks using ffprobe."""
    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    result = run_command(cmd, logger=logger)
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise SubprocessError(
            f"ffprobe returned invalid JSON for {video_path}",
            cmd=cmd,
            stderr=result.stdout[:500],
        ) from exc

    streams = data.get("streams", [])
    fmt = data.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not video_stream:
        raise ValueError(f"No video stream detected in {video_path}")

    audio_streams_raw = [s for s in streams if s.get("codec_type") == "audio"]
    if not audio_streams_raw:
        raise ValueError(f"No audio stream detected in {video_path}")

    duration = float(fmt.get("duration") or video_stream.get("duration") or 0.0)
    fps = _parse_fps(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate"))
    width = int(video_stream.get("width") or 1920)
    height = int(video_stream.get("height") or 1080)

    audio_streams: list[dict[str, Any]] = []
    for order_idx, stream in enumerate(audio_streams_raw):
        tags = stream.get("tags") or {}
        audio_streams.append(
            {
                "audio_order": order_idx,
                "track_number": order_idx + 1,
                "stream_index": int(stream.get("index", order_idx)),
                "codec_name": stream.get("codec_name", "unknown"),
                "channels": int(stream.get("channels") or 2),
                "sample_rate": int(stream.get("sample_rate") or 48000),
                "title": tags.get("title", ""),
            }
        )

    audio_cfg = audio_cfg or {}
    preferred_mic_1based = int(audio_cfg.get("mic_track", 2))
    preferred_game_1based = int(audio_cfg.get("game_track", 3))

    if len(audio_streams) == 1:
        mic_order = 0
        game_order: int | None = None
    else:
        mic_order = min(max(preferred_mic_1based - 1, 0), len(audio_streams) - 1)
        if 1 <= preferred_game_1based <= len(audio_streams) and (preferred_game_1based - 1) != mic_order:
            game_order = preferred_game_1based - 1
        else:
            fallback_order = 0 if mic_order != 0 else 1
            game_order = fallback_order if fallback_order < len(audio_streams) else None

        if game_order is not None and _are_audio_tracks_identical(
            video_path, mic_order, game_order, duration, ffmpeg_bin=ffmpeg_bin, logger=logger
        ):
            if logger:
                logger.info(
                    "OBS tracks %d and %d have identical audio; treating as single-mix audio.",
                    mic_order + 1,
                    game_order + 1,
                )
            game_order = None

    return {
        "video_path": str(video_path.resolve()),
        "windows_video_path": wsl_to_windows_path(str(video_path.resolve())),
        "filename": video_path.name,
        "duration": duration,
        "width": width,
        "height": height,
        "fps": fps,
        "audio_streams": audio_streams,
        "is_multitrack": len(audio_streams) > 1,
        "mic_audio_order": mic_order,
        "game_audio_order": game_order,
    }


def extract_mic_wav(
    video_path: Path,
    output_wav: Path,
    mic_audio_order: int,
    sample_rate: int = 16000,
    ffmpeg_bin: str = "ffmpeg",
    logger: logging.Logger | None = None,
) -> Path:
    """Extract the isolated microphone track to 16kHz mono PCM WAV."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(video_path),
        "-map",
        f"0:a:{mic_audio_order}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]
    if logger:
        logger.info("Extracting audio track 0:a:%d -> %s", mic_audio_order, output_wav.name)
    run_command(cmd, logger=logger)
    return output_wav


def _read_wav_mono_float32(wav_path: Path) -> tuple[int, Any]:
    """Read a WAV file into normalized mono float32 numpy samples in [-1.0, 1.0]."""
    import numpy as np  # type: ignore
    from scipy.io import wavfile  # type: ignore

    sample_rate, data = wavfile.read(str(wav_path))
    if data.size == 0:
        return int(sample_rate), np.zeros(0, dtype=np.float32)

    if data.ndim > 1:
        data = data[:, 0]

    if np.issubdtype(data.dtype, np.integer):
        max_val = float(np.iinfo(data.dtype).max)
        audio = data.astype(np.float32) / max_val
    else:
        audio = data.astype(np.float32)
    return int(sample_rate), audio


def _compute_wav_db_series(wav_path: Path, window_seconds: float) -> dict[str, Any]:
    """Compute fixed-window RMS dBFS and 300-3400 Hz speech-band energy ratio for a WAV file."""
    import numpy as np  # type: ignore
    from scipy.signal import butter, sosfilt  # type: ignore

    sample_rate, audio = _read_wav_mono_float32(wav_path)
    if audio.size == 0:
        return {
            "empty": True,
            "baseline_db": -60.0,
            "db_series": np.zeros(0, dtype=np.float32),
            "speech_ratios": np.ones(0, dtype=np.float32),
        }

    window_samples = max(1, int(sample_rate * window_seconds))
    usable_len = (len(audio) // window_samples) * window_samples
    if usable_len == 0:
        rms_val = float(np.sqrt(np.mean(audio**2)))
        db_val = float(20.0 * np.log10(max(rms_val, 1e-7)))
        return {
            "empty": True,
            "baseline_db": db_val,
            "db_series": np.array([db_val], dtype=np.float32),
            "speech_ratios": np.ones(1, dtype=np.float32),
        }

    blocks = audio[:usable_len].reshape(-1, window_samples)
    rms = np.sqrt(np.mean(blocks**2, axis=1))
    db_series = 20.0 * np.log10(np.maximum(rms, 1e-7))

    # Compute speech-band energy ratio (300-3400 Hz) per window to separate human voice from sub-bass booms
    speech_ratios = np.ones(len(blocks), dtype=np.float32)
    try:
        if sample_rate >= 8000 and usable_len >= sample_rate:
            nyq = 0.5 * sample_rate
            sos = butter(4, [300.0 / nyq, min(3400.0, nyq * 0.95) / nyq], btype="bandpass", output="sos")
            band = sosfilt(sos, audio[:usable_len]).reshape(-1, window_samples)
            band_rms = np.sqrt(np.mean(band**2, axis=1))
            speech_ratios = np.clip(band_rms / np.maximum(rms, 1e-6), 0.0, 1.0)
    except Exception:
        pass

    active_mask = db_series > -75.0
    baseline_db = float(np.median(db_series[active_mask])) if np.any(active_mask) else float(np.median(db_series))
    return {
        "empty": False,
        "baseline_db": baseline_db,
        "db_series": db_series,
        "speech_ratios": speech_ratios,
    }


def detect_audio_spikes(
    wav_path: Path,
    window_seconds: float = 0.5,
    prominence_db: float = 8.5,
    min_distance_seconds: float = 8.0,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Analyze mic_clean.wav with numpy/scipy to detect speech-weighted dB spikes."""
    import numpy as np  # type: ignore
    from scipy.signal import find_peaks  # type: ignore

    stats = _compute_wav_db_series(wav_path, window_seconds)
    db_series = stats["db_series"]
    baseline_db = float(stats["baseline_db"])
    if stats["empty"]:
        return {
            "baseline_db": round(baseline_db, 2),
            "window_seconds": window_seconds,
            "db_series": [round(float(x), 2) for x in db_series.tolist()],
            "spikes": [],
        }

    speech_ratios = stats["speech_ratios"]

    # Floor silent gaps so find_peaks prominence cannot spike to +120 dB next to dead digital silence
    noise_floor = max(baseline_db - 14.0, -58.0)
    floored_db = np.maximum(db_series, noise_floor)
    effective_base = max(baseline_db, -44.0)

    distance_bins = max(1, int(round(min_distance_seconds / window_seconds)))
    min_height = max(effective_base + (prominence_db * 0.55), -38.0)
    peak_indices, props = find_peaks(
        floored_db,
        prominence=prominence_db,
        distance=distance_bins,
        height=min_height,
    )

    spikes: list[dict[str, float]] = []
    prominences = props.get("prominences", [])
    for idx, peak_idx in enumerate(peak_indices):
        peak_db = float(db_series[peak_idx])
        prom = float(prominences[idx]) if idx < len(prominences) else max(0.0, peak_db - effective_base)
        spikes.append(
            {
                "time": round(float(peak_idx) * window_seconds + (window_seconds / 2.0), 3),
                "db": round(peak_db, 2),
                "prominence": round(min(prom, 45.0), 2),
                "relative_db": round(peak_db - baseline_db, 2),
                "speech_band_ratio": round(float(speech_ratios[peak_idx]), 3),
            }
        )

    if logger:
        logger.info(
            "Audio spike analysis: baseline=%.1f dBFS, detected %d spikes.",
            baseline_db,
            len(spikes),
        )

    return {
        "baseline_db": round(baseline_db, 2),
        "window_seconds": window_seconds,
        "db_series": [round(float(x), 2) for x in db_series.tolist()],
        "spikes": spikes,
    }


def detect_game_audio_events(
    wav_path: Path,
    window_seconds: float = 0.5,
    prominence_db: float = 6.5,
    min_distance_seconds: float = 4.0,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Analyze Track 3 (Game + Discord) WAV for action/comms spikes and contiguous active intervals."""
    import numpy as np  # type: ignore
    from scipy.signal import find_peaks  # type: ignore

    stats = _compute_wav_db_series(wav_path, window_seconds)
    db_series = stats["db_series"]
    baseline_db = float(stats["baseline_db"])
    if stats["empty"]:
        return {
            "baseline_db": round(baseline_db, 2),
            "window_seconds": window_seconds,
            "active_threshold_db": -46.0,
            "db_series": [round(float(x), 2) for x in db_series.tolist()],
            "spikes": [],
            "active_intervals": [],
        }

    speech_ratios = stats["speech_ratios"]
    # Track 3 Desktop Audio is often attenuated in OBS (e.g. -10 dB), so allow lower absolute peaks than Mic
    noise_floor = max(baseline_db - 12.0, -68.0)
    floored_db = np.maximum(db_series, noise_floor)
    min_height = clamp(baseline_db + max(7.0, prominence_db * 1.15), -46.0, -28.0)

    distance_bins = max(1, int(round(min_distance_seconds / window_seconds)))
    peak_indices, props = find_peaks(
        floored_db,
        prominence=prominence_db,
        distance=distance_bins,
        height=min_height,
    )

    spikes: list[dict[str, Any]] = []
    prominences = props.get("prominences", [])
    for idx, peak_idx in enumerate(peak_indices):
        peak_db = float(db_series[peak_idx])
        prom = float(prominences[idx]) if idx < len(prominences) else max(0.0, peak_db - baseline_db)
        spikes.append(
            {
                "time": round(float(peak_idx) * window_seconds + (window_seconds / 2.0), 3),
                "db": round(peak_db, 2),
                "prominence": round(min(prom, 45.0), 2),
                "relative_db": round(peak_db - baseline_db, 2),
                "speech_band_ratio": round(float(speech_ratios[peak_idx]), 3),
                "track": "game_discord",
            }
        )

    # Extract contiguous Game/Discord activity intervals so jump-cuts never erase silent-mic gunfights
    active_thresh_db = clamp(baseline_db + 6.5, -48.0, -34.0)
    active_intervals: list[list[float]] = []
    for bin_idx, val_db in enumerate(db_series):
        if float(val_db) >= active_thresh_db:
            b_start = max(0.0, round(bin_idx * window_seconds - 0.5, 3))
            b_end = round((bin_idx + 1) * window_seconds + 0.5, 3)
            if active_intervals and (b_start - active_intervals[-1][1]) <= 2.0:
                active_intervals[-1][1] = max(active_intervals[-1][1], b_end)
            else:
                active_intervals.append([b_start, b_end])

    if logger:
        logger.info(
            "Game+Discord audio analysis: baseline=%.1f dBFS (active>=%.1f), %d spikes, %d active intervals.",
            baseline_db,
            active_thresh_db,
            len(spikes),
            len(active_intervals),
        )

    return {
        "baseline_db": round(baseline_db, 2),
        "window_seconds": window_seconds,
        "active_threshold_db": round(active_thresh_db, 2),
        "db_series": [round(float(x), 2) for x in db_series.tolist()],
        "spikes": spikes,
        "active_intervals": active_intervals,
    }


def _parse_timestamp_token(token: str) -> float | None:
    token = token.strip()
    match = _HMS_RE.match(token)
    if match:
        h = int(match.group(1) or 0)
        m = int(match.group(2))
        s = float(match.group(3))
        return h * 3600.0 + m * 60.0 + s
    try:
        return float(token)
    except ValueError:
        return None


def load_obs_markers(
    video_path: Path,
    explicit_markers_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Load OBS/manual point or range markers from explicit file or sidecar .txt files."""
    raw_candidates: list[Path] = []
    if explicit_markers_path is not None:
        raw_candidates.append(explicit_markers_path)
    raw_candidates.extend(
        [
            video_path.with_suffix(".txt"),
            video_path.with_name(f"{video_path.stem}_markers.txt"),
            video_path.parent / "obs_markers.txt",
        ]
    )

    seen_paths: set[Path] = set()
    candidates: list[Path] = []
    for p in raw_candidates:
        try:
            rp = p.resolve()
        except OSError:
            rp = p
        if rp not in seen_paths:
            seen_paths.add(rp)
            candidates.append(p)

    markers: list[dict[str, Any]] = []
    for marker_file in candidates:
        if not marker_file.exists():
            continue
        for line in marker_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            range_match = _RANGE_LINE_RE.match(stripped)
            if range_match:
                s_val = _parse_timestamp_token(range_match.group(1))
                e_val = _parse_timestamp_token(range_match.group(2))
                note = (range_match.group(3) or "").strip()
                if s_val is not None and e_val is not None:
                    if e_val < s_val:
                        s_val, e_val = e_val, s_val
                    if (e_val - s_val) >= 1.0:
                        markers.append(
                            {
                                "kind": "range",
                                "start": round(s_val, 3),
                                "end": round(e_val, 3),
                                "time": round((s_val + e_val) / 2.0, 3),
                                "note": note or "MANUAL_RANGE",
                                "force_include": True,
                            }
                        )
                        continue

            parts = stripped.split(None, 1)
            ts = _parse_timestamp_token(parts[0])
            if ts is not None:
                note = parts[1].lstrip("| ").strip() if len(parts) > 1 else "MANUAL_MARKER"
                markers.append(
                    {
                        "kind": "point",
                        "time": round(ts, 3),
                        "note": note or "MANUAL_MARKER",
                        "force_include": True,
                    }
                )
    return markers


def load_chat_bursts(video_path: Path, window_seconds: float = 10.0) -> list[dict[str, Any]]:
    """Compute chat velocity bursts from optional .jsonl chat logs if present."""
    candidates = [
        video_path.with_suffix(".jsonl"),
        video_path.with_name(f"{video_path.stem}_chat.jsonl"),
        video_path.parent / "chat.jsonl",
    ]
    timestamps: list[float] = []
    for chat_file in candidates:
        if not chat_file.exists():
            continue
        for line in chat_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            for key in ("offset_seconds", "time_in_seconds", "timestamp", "time"):
                if key in record:
                    try:
                        timestamps.append(float(record[key]))
                        break
                    except (TypeError, ValueError):
                        pass
        if timestamps:
            break

    if not timestamps:
        return []

    buckets: dict[int, int] = {}
    for ts in timestamps:
        if ts < 0:
            continue
        bucket = int(ts // window_seconds)
        buckets[bucket] = buckets.get(bucket, 0) + 1

    if not buckets:
        return []
    max_bucket = max(buckets.keys())
    total_windows = max(1, max_bucket + 1)
    if total_windows <= 2:
        threshold = 5.0
    else:
        zero_count = total_windows - len(buckets)
        sorted_vals = sorted(buckets.values())
        mid_idx = total_windows // 2
        median_rate = 0.0 if mid_idx < zero_count else float(sorted_vals[mid_idx - zero_count])
        avg_rate = sum(sorted_vals) / float(total_windows)
        threshold = max(5.0, median_rate * 2.5, avg_rate * 2.0)

    return [
        {"time": (bucket + 0.5) * window_seconds, "messages": count}
        for bucket, count in sorted(buckets.items())
        if count >= threshold
    ]


_DLL_DIR_HANDLES: list[Any] = []


def _register_windows_cuda_dll_dirs() -> None:
    """Register venv nvidia/*/bin and torch/lib DLL folders so ctranslate2 finds cublas64_12.dll."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    site_pkgs = Path(sys.prefix) / "Lib" / "site-packages"
    candidate_dirs = list((site_pkgs / "nvidia").glob("*/bin")) + [site_pkgs / "torch" / "lib"]
    current_path = os.environ.get("PATH", "")
    for dll_dir in candidate_dirs:
        if dll_dir.is_dir():
            dir_str = str(dll_dir)
            if dir_str not in current_path:
                os.environ["PATH"] = dir_str + os.pathsep + os.environ.get("PATH", "")
                current_path = os.environ["PATH"]
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(dir_str))
            except OSError:
                pass


def _is_turbo_model(model_name: str) -> bool:
    return "turbo" in model_name.lower()


def _is_whisper_model_cached(model_size: str) -> bool:
    """Return True if a faster-whisper model directory or HuggingFace snapshot is cached locally."""
    candidate = Path(model_size)
    if candidate.exists():
        return True
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    if not hub_dir.is_dir():
        return False
    if "/" in model_size:
        hf_folder = hub_dir / f"models--{model_size.replace('/', '--')}"
        if hf_folder.is_dir():
            return any(hf_folder.iterdir())
    target_suffix = f"faster-whisper-{model_size}".lower()
    for entry in hub_dir.iterdir():
        if entry.is_dir() and entry.name.lower().endswith(target_suffix):
            return any(entry.iterdir())
    return False


_RARE_CONSONANT_SOUP_RE = re.compile(r"^[ก-ฮฌฎฏฐฑฒณดตถทธบปผฝพฟภมยรลวศษสหฬอฮ]{1,2}$")
_WHISPER_OUTRO_HALLUCINATIONS = (
    "thank you for watching",
    "thanks for watching",
    "see you in the next video",
    "subscribe to my channel",
    "please subscribe",
    "subtitles by",
    "ขอบคุณที่รับชม",
    "พบกันใหม่",
    "ฝากกดติดตาม",
    "กดติดตาม",
    "สินค้า เป็น",
    "โปรโมท สินค้า",
    "สวัสดีครับ ขอบคุณทุกคน",
    "ขอบคุณ สำหรับ ช่วง นี้",
    "ขอบคุณ สำหรับ เพลง นี้",
    "ขอบคุณสำหรับช่วงนี้",
    "ขอบคุณสำหรับเพลงนี้",
)


def _is_thai_finetuned_model(model_name: str) -> bool:
    low = model_name.lower()
    return any(tag in low for tag in ("biodatlab", "whisper-th", "pathumma", "thonburian"))


def _is_gibberish_transcript(text: str) -> bool:
    """Detect Whisper Thai consonant-soup or YouTube/ad outro hallucinations over non-speech noise."""
    cleaned = _sanitize_segment_text(text)
    if _is_artifact_only_text(cleaned):
        return True
    if _FOREIGN_SCRIPT_RE.search(cleaned):
        return True
    low = cleaned.lower().strip(" .!?,")
    if any(phrase in low for phrase in _WHISPER_OUTRO_HALLUCINATIONS):
        return True
    if low in {"thank you", "thank you.", "you", "bye", "bye."}:
        return True
    tokens = [t for t in cleaned.split() if t]
    if len(tokens) >= 3:
        single_char_count = sum(1 for t in tokens if _RARE_CONSONANT_SOUP_RE.match(t))
        if single_char_count / float(len(tokens)) >= 0.65:
            return True
    rare_chars = sum(1 for ch in cleaned if ch in "ฌฎฏฐฑฒณษศฬฤ")
    non_space = max(1, len(cleaned.replace(" ", "")))
    if non_space >= 4 and (rare_chars / float(non_space)) >= 0.45:
        return True
    return False


def _is_short_chunk_hallucination(text: str, duration_seconds: float) -> bool:
    """Drop gibberish, outro/ad boilerplate, and impossible-rate burst hallucinations."""
    if _is_gibberish_transcript(text):
        return True
    cleaned = _sanitize_segment_text(text)
    if "ครั๊ย" in cleaned or "สวัสดีครัว" in cleaned:
        return True
    compact = re.sub(r"\s+", "", cleaned)
    n_chars = len(compact)
    cps = n_chars / max(0.05, duration_seconds)
    if duration_seconds < 1.2 and ((n_chars >= 25 and cps > 26.0) or (n_chars >= 15 and cps > 35.0)):
        return True
    if n_chars >= 35 and cps > 34.0:
        return True
    return False


def _is_artifact_only_text(text: str) -> bool:
    """Return True for empty text, combining-only marks, or isolated Thai short vowel 'ะ'."""
    stripped = text.strip()
    if not stripped:
        return True
    if stripped == "ะ":
        return True
    return all(unicodedata.category(ch) in {"Mn", "Mc", "Cf"} for ch in stripped)


def _sanitize_segment_text(text: str) -> str:
    """Normalize Thai Unicode to NFC and collapse 4+ repetitive filler syllables."""
    cleaned = unicodedata.normalize("NFC", str(text)).strip()
    if not cleaned:
        return ""
    cleaned = _REPEAT_SHORT_TOKEN_RE.sub(r"\1 \1 \1", cleaned)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def _compute_segment_confidence(
    words: list[dict[str, Any]],
    text: str,
    detected_language: str = "",
) -> dict[str, Any]:
    """Compute segment avg/min word probability and low-confidence flag for Pass 3 proofreading."""
    probs: list[float] = []
    for w in words:
        try:
            probs.append(float(w.get("probability", 1.0)))
        except (TypeError, ValueError):
            probs.append(1.0)
    avg_prob = round(sum(probs) / len(probs), 3) if probs else 1.0
    min_prob = round(min(probs), 3) if probs else 1.0
    has_foreign_leak = bool(_FOREIGN_SCRIPT_RE.search(text))
    low_conf = bool(min_prob < 0.15 or avg_prob < 0.68 or has_foreign_leak)
    meta: dict[str, Any] = {
        "avg_prob": avg_prob,
        "min_prob": min_prob,
        "low_confidence": low_conf,
    }
    if detected_language:
        meta["detected_language"] = detected_language
    return meta


def split_segments_on_word_gaps(
    segments: list[dict[str, Any]],
    max_gap_seconds: float = 0.40,
) -> list[dict[str, Any]]:
    """Split Whisper segments across internal pauses > max_gap_seconds so subtitles stay tight."""
    out: list[dict[str, Any]] = []
    for seg in segments:
        detected_lang = str(seg.get("detected_language") or "").strip()
        words = seg.get("words") or []
        if not words:
            text = _sanitize_segment_text(str(seg.get("text", "")))
            if not _is_artifact_only_text(text):
                item = dict(seg)
                item["text"] = text
                item.update(_compute_segment_confidence([], text, detected_lang))
                out.append(item)
            continue

        groups: list[list[dict[str, Any]]] = [[dict(words[0])]]
        for raw_w in words[1:]:
            w = dict(raw_w)
            prev_w = groups[-1][-1]
            word_text = str(w.get("word", ""))
            is_word_boundary = word_text.startswith((" ", "\t", "\n"))
            gap = float(w["start"]) - float(prev_w["end"])
            # Only split on pauses at real word boundaries (never slice inside a Thai word!)
            if is_word_boundary and gap > max_gap_seconds:
                groups.append([w])
            else:
                groups[-1].append(w)

        for grp in groups:
            raw_text = (
                str(seg.get("text", "")).strip()
                if len(groups) == 1 and str(seg.get("text", "")).strip()
                else "".join(str(w.get("word", "")) for w in grp).strip()
            )
            text = _sanitize_segment_text(raw_text)
            if _is_artifact_only_text(text):
                continue
            g_start = round(float(grp[0]["start"]), 3)
            g_end = round(max(g_start + 0.08, float(grp[-1]["end"])), 3)
            conf = _compute_segment_confidence(grp, text, detected_lang)
            out.append(
                {
                    "start": g_start,
                    "end": g_end,
                    "text": text,
                    "words": grp,
                    **conf,
                }
            )
    return out


def _choose_chunk_language(
    model: Any,
    audio_chunk: Any,
    duration_seconds: float,
    default_language: str = "th",
) -> str:
    """Constrained Thai vs English gate on a VAD speech chunk (prevents spurious EN switches)."""
    if default_language != "th" or duration_seconds < 0.85:
        return default_language
    detect_fn = getattr(model, "detect_language", None)
    if not callable(detect_fn):
        return default_language
    try:
        _, _, all_probs = detect_fn(audio=audio_chunk)
        prob_map = {str(lang): float(prob) for lang, prob in all_probs}
    except Exception:
        return default_language

    p_th = prob_map.get("th", 0.0)
    p_en = prob_map.get("en", 0.0)
    if p_en >= 0.88 and p_en > p_th * 5.0 and p_th <= 0.04:
        return "en"
    return "th"


def transcribe_audio_with_whisper(
    wav_path: Path,
    whisper_cfg: dict[str, Any],
    logger: logging.Logger | None = None,
    time_offset: float = 0.0,
    audio_override: Any = None,
) -> list[dict[str, Any]]:
    """Run faster-whisper with word timestamps and immediately release CUDA VRAM afterward."""
    _register_windows_cuda_dll_dirs()
    from faster_whisper import WhisperModel  # type: ignore

    model_size = str(whisper_cfg.get("model_size", "large-v3-turbo"))
    device = str(whisper_cfg.get("device", "cuda"))
    compute_type = str(whisper_cfg.get("compute_type", "float16"))
    language = str(whisper_cfg.get("language", "th"))
    word_timestamps = bool(whisper_cfg.get("word_timestamps", True))
    vad_filter = bool(whisper_cfg.get("vad_filter", True))
    beam_size = int(whisper_cfg.get("beam_size", 5))
    multilingual = bool(whisper_cfg.get("multilingual", False))

    if logger:
        logger.info(
            "Loading faster-whisper (%s, device=%s, compute_type=%s)...",
            model_size,
            device,
            compute_type,
        )

    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments_out: list[dict[str, Any]] = []
    try:
        audio_input: Any = audio_override if audio_override is not None else str(wav_path)
        if audio_override is None and wav_path.exists():
            sr, wav_audio = _read_wav_mono_float32(wav_path)
            if sr == 16000:
                audio_input = wav_audio
        transcribe_kwargs: dict[str, Any] = {
            "language": language,
            "task": "transcribe",
            "word_timestamps": word_timestamps,
            "vad_filter": vad_filter,
            "beam_size": beam_size,
            "condition_on_previous_text": bool(whisper_cfg.get("condition_on_previous_text", False)),
            "repetition_penalty": float(whisper_cfg.get("repetition_penalty", 1.08)),
            "no_repeat_ngram_size": int(whisper_cfg.get("no_repeat_ngram_size", 3)),
        }
        if "multilingual" in whisper_cfg:
            transcribe_kwargs["multilingual"] = multilingual
        if whisper_cfg.get("compression_ratio_threshold") is not None:
            transcribe_kwargs["compression_ratio_threshold"] = float(
                whisper_cfg["compression_ratio_threshold"]
            )
        if whisper_cfg.get("hallucination_silence_threshold") is not None:
            transcribe_kwargs["hallucination_silence_threshold"] = float(
                whisper_cfg["hallucination_silence_threshold"]
            )

        initial_prompt = whisper_cfg.get("initial_prompt")
        if initial_prompt:
            transcribe_kwargs["initial_prompt"] = str(initial_prompt)
        elif language == "th" and not multilingual:
            transcribe_kwargs["initial_prompt"] = _DEFAULT_BILINGUAL_INITIAL_PROMPT

        if whisper_cfg.get("hotwords"):
            transcribe_kwargs["hotwords"] = str(whisper_cfg["hotwords"])
        elif not _is_turbo_model(model_size):
            transcribe_kwargs["hotwords"] = _DEFAULT_GAMING_HOTWORDS

        if isinstance(whisper_cfg.get("vad_parameters"), dict):
            transcribe_kwargs["vad_parameters"] = whisper_cfg["vad_parameters"]

        segments_iter, info = model.transcribe(audio_input, **transcribe_kwargs)
        detected_lang = str(getattr(info, "language", language) or language)
        if logger:
            logger.info(
                "Transcribing audio (detected_language=%s, prob=%.2f)...",
                detected_lang,
                getattr(info, "language_probability", 1.0),
            )
        for seg in segments_iter:
            words_list: list[dict[str, Any]] = []
            for word in getattr(seg, "words", None) or []:
                words_list.append(
                    {
                        "start": round(float(word.start) + time_offset, 3),
                        "end": round(float(word.end) + time_offset, 3),
                        "word": str(word.word),
                        "probability": round(float(getattr(word, "probability", 1.0)), 3),
                    }
                )
            segments_out.append(
                {
                    "start": round(float(seg.start) + time_offset, 3),
                    "end": round(float(seg.end) + time_offset, 3),
                    "text": str(seg.text).strip(),
                    "words": words_list,
                    "detected_language": detected_lang,
                }
            )
    finally:
        # Critical 16GB VRAM protection: drop Whisper before Ollama loads gemma4:12b
        del model
        release_cuda_memory(logger=logger)

    tight_segments = split_segments_on_word_gaps(segments_out, max_gap_seconds=0.40)
    if logger:
        logger.info("Whisper transcription complete: %d speech segments.", len(tight_segments))
    return tight_segments


def _resolve_precision_model(whisper_cfg: dict[str, Any]) -> str | None:
    """Resolve the precision Whisper model for selected clips, or None if explicitly disabled."""
    if whisper_cfg.get("precision_retranscribe") is False:
        return None
    raw_prec = str(whisper_cfg.get("precision_model_size") or "").strip()
    if raw_prec.lower() in {"off", "none", "false", "disabled"}:
        return None
    if raw_prec:
        return raw_prec
    if _is_whisper_model_cached("large-v3"):
        return "large-v3"
    fallback = str(whisper_cfg.get("model_size", "large-v3-turbo")).strip()
    return fallback or None


def _should_isolate_vocals(whisper_cfg: dict[str, Any], media_info: dict[str, Any] | None) -> bool:
    mode = str(whisper_cfg.get("vocal_isolation", "auto")).strip().lower()
    if mode in {"off", "false", "0", "none", "disabled"}:
        return False
    if mode in {"always", "on", "true", "1"}:
        return True
    # "auto": isolate vocals when OBS gave us single-mix audio (no isolated game track)
    if media_info is None:
        return True
    mic_ord = media_info.get("mic_audio_order")
    game_ord = media_info.get("game_audio_order")
    return game_ord is None or game_ord == mic_ord


def _should_isolate_stage1_vocals(whisper_cfg: dict[str, Any], media_info: dict[str, Any] | None) -> bool:
    mode = str(whisper_cfg.get("stage1_vocal_isolation", "auto")).strip().lower()
    if mode in {"off", "false", "0", "none", "disabled"}:
        return False
    if mode in {"always", "on", "true", "1"}:
        return True
    if media_info is None:
        return False
    mic_ord = media_info.get("mic_audio_order")
    game_ord = media_info.get("game_audio_order")
    return game_ord is None or game_ord == mic_ord


def _merge_vad_batches(
    chunks: list[dict[str, int]],
    max_gap_samples: int,
    max_batch_samples: int,
) -> list[tuple[int, int]]:
    """Batch nearby Silero-VAD speech chunks (gap<=1.5s, dur<=30s) for efficient Demucs throughput."""
    if not chunks:
        return []
    merged: list[list[int]] = [[int(chunks[0]["start"]), int(chunks[0]["end"])]]
    for ch in chunks[1:]:
        s = int(ch["start"])
        e = int(ch["end"])
        if (s - merged[-1][1]) <= max_gap_samples and (e - merged[-1][0]) <= max_batch_samples:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged if e > s]


def isolate_vocals_demucs_vad(
    wav_path: Path,
    sample_rate: int = 16000,
    device: str = "cuda",
    model_name: str = "htdemucs",
    max_gap_seconds: float = 1.5,
    max_batch_seconds: float = 30.0,
    logger: logging.Logger | None = None,
) -> tuple[Any | None, dict[str, Any]]:
    """Isolate vocals ONLY on Silero-VAD batched speech chunks, preserving exact original timestamps."""
    if not wav_path.exists():
        return None, {}

    sr, wav_audio = _read_wav_mono_float32(wav_path)
    if sr <= 0 or wav_audio.size == 0:
        return None, {}

    try:
        from math import gcd
        import numpy as np  # type: ignore
        import scipy.signal as sps  # type: ignore
        import torch  # type: ignore
        import demucs.api  # type: ignore
        from faster_whisper.vad import VadOptions, get_speech_timestamps  # type: ignore
    except Exception as exc:
        if logger:
            logger.warning("Stage 1 VAD-Demucs unavailable (%s); using raw mic_clean.wav.", exc)
        return None, {}

    vad_opts = VadOptions(min_silence_duration_ms=450, speech_pad_ms=200, threshold=0.35)
    raw_chunks = get_speech_timestamps(wav_audio, vad_opts, sampling_rate=sr)
    batches = _merge_vad_batches(
        raw_chunks,
        max_gap_samples=int(max_gap_seconds * sr),
        max_batch_samples=int(max_batch_seconds * sr),
    )
    if not batches:
        return None, {"batches": 0, "active_seconds": 0.0}

    active_seconds = sum((e - s) for s, e in batches) / float(sr)
    if logger:
        logger.info(
            "Running Stage 1 VAD-batched Demucs (%s) on %d active speech batches (%.1fs / %.1fs)...",
            model_name,
            len(batches),
            active_seconds,
            len(wav_audio) / float(sr),
        )

    sep = None
    try:
        eff_device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        sep = demucs.api.Separator(model=model_name, device=eff_device)
        g = gcd(sr, sep.samplerate)
        up = sep.samplerate // g
        down = sr // g
        nyq = 0.5 * sr
        hp_sos = sps.butter(2, 90.0 / nyq, btype="highpass", output="sos") if sr >= 8000 else None

        reconstructed = np.zeros_like(wav_audio, dtype=np.float32)
        for s_i, e_i in batches:
            if e_i <= s_i + int(0.15 * sr):
                continue
            raw_slice = wav_audio[s_i:e_i].astype(np.float32)
            up_mono = sps.resample_poly(raw_slice, up, down).astype(np.float32)
            stereo = torch.from_numpy(np.stack([up_mono, up_mono], axis=0))
            _, stems = sep.separate_tensor(stereo)
            voc_up = stems["vocals"].mean(dim=0).cpu().numpy()
            voc_sr = sps.resample_poly(voc_up, down, up).astype(np.float32)[: len(raw_slice)]
            if hp_sos is not None:
                voc_sr = sps.sosfilt(hp_sos, voc_sr).astype(np.float32)
            voc_sr = _normalize_speech_rms(
                voc_sr,
                sample_rate=sr,
                target_rms_db=-18.0,
                peak_ceiling=0.95,
            )
            reconstructed[s_i : s_i + len(voc_sr)] = voc_sr

        return reconstructed, {"batches": len(batches), "active_seconds": round(active_seconds, 2)}
    except Exception as exc:
        if logger:
            logger.warning("Stage 1 VAD-Demucs failed (%s); falling back to raw mic_clean.wav.", exc)
        return None, {}
    finally:
        if sep is not None:
            del sep
        release_cuda_memory(logger=logger)


def _normalize_speech_rms(
    audio: Any,
    sample_rate: int = 16000,
    target_rms_db: float = -18.0,
    peak_ceiling: float = 0.95,
    max_gain_db: float = 34.0,
) -> Any:
    """Normalize quiet dialogue to target_rms_db using active speech frames + soft tanh limiter."""
    import numpy as np  # type: ignore

    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return arr

    frame_len = max(1, int(0.1 * max(1, sample_rate)))
    n_frames = arr.size // frame_len
    if n_frames >= 2:
        frames = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(np.square(frames), axis=1) + 1e-12)
        max_frame_rms = float(np.max(frame_rms))
        active = frame_rms[frame_rms >= max(1e-5, max_frame_rms * 0.12)]
        speech_rms = float(np.sqrt(np.mean(np.square(active)))) if active.size else float(np.sqrt(np.mean(np.square(arr))))
    else:
        speech_rms = float(np.sqrt(np.mean(np.square(arr))))

    if speech_rms < 1e-6:
        return arr

    cur_db = 20.0 * float(np.log10(max(speech_rms, 1e-7)))
    gain_db = min(max_gain_db, max(-12.0, target_rms_db - cur_db))
    scaled = arr * float(10.0 ** (gain_db / 20.0))

    max_abs = float(np.max(np.abs(scaled)))
    if max_abs > peak_ceiling:
        scaled = np.tanh(scaled / peak_ceiling) * peak_ceiling
    return scaled.astype(np.float32)


def _slice_and_resample_wav(
    wav_path: Path,
    start_time: float,
    end_time: float,
    target_sample_rate: int,
) -> tuple[int, Any] | None:
    """Read [start_time, end_time] mono float32 audio from wav_path and resample to target_sample_rate."""
    path = Path(wav_path)
    if not path.exists():
        return None
    c_start = max(0.0, float(start_time))
    c_end = float(end_time)
    if c_end <= c_start:
        return None

    sr, wav_audio = _read_wav_mono_float32(path)
    if sr <= 0 or getattr(wav_audio, "size", 0) == 0:
        return None

    i0 = max(0, int(c_start * sr))
    i1 = min(int(wav_audio.size), int(c_end * sr))
    if i1 <= i0:
        return None

    import numpy as np  # type: ignore

    clip_audio = np.asarray(wav_audio[i0:i1], dtype=np.float32)
    out_sr = int(target_sample_rate) if int(target_sample_rate) > 0 else sr
    if sr != out_sr:
        try:
            from math import gcd
            import scipy.signal as sps  # type: ignore

            g = gcd(sr, out_sr)
            clip_audio = sps.resample_poly(clip_audio, out_sr // g, sr // g).astype(np.float32)
        except Exception:
            n_out = max(1, int(round(clip_audio.size * (out_sr / float(sr)))))
            x_old = np.linspace(0.0, 1.0, num=clip_audio.size, endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
            clip_audio = np.interp(x_new, x_old, clip_audio).astype(np.float32)
    return out_sr, clip_audio


def extract_clip_wav_bytes(
    wav_path: Path,
    start_time: float,
    end_time: float,
    sample_rate: int = 16000,
    overlay_wav_path: Path | None = None,
    overlay_gain: float = 0.25,
) -> bytes:
    """Slice [start_time, end_time] from wav_path (plus optional soft overlay track) as mono 16-bit PCM WAV bytes."""
    sliced = _slice_and_resample_wav(wav_path, start_time, end_time, sample_rate)
    if sliced is None:
        return b""

    import numpy as np  # type: ignore

    out_sr, clip_audio = sliced
    mixed = _normalize_speech_rms(
        clip_audio,
        sample_rate=out_sr,
        target_rms_db=-18.0,
        peak_ceiling=0.95,
    )

    gain = max(0.0, float(overlay_gain))
    if overlay_wav_path is not None and gain > 0.0:
        overlay = _slice_and_resample_wav(overlay_wav_path, start_time, end_time, out_sr)
        if overlay is not None:
            _, overlay_audio = overlay
            overlay_norm = _normalize_speech_rms(
                overlay_audio,
                sample_rate=out_sr,
                target_rms_db=-18.0,
                peak_ceiling=0.95,
            )
            n = min(mixed.size, overlay_norm.size)
            if n > 0:
                mixed = mixed.copy()
                mixed[:n] = mixed[:n] + (overlay_norm[:n] * gain)
                max_abs = float(np.max(np.abs(mixed)))
                if max_abs > 0.95:
                    mixed = (np.tanh(mixed / 0.95) * 0.95).astype(np.float32)

    pcm16 = (np.clip(mixed, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(out_sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def isolate_vocals_demucs(
    wav_audio: Any,
    sample_rate: int,
    clips: list[dict[str, Any]],
    device: str = "cuda",
    model_name: str = "htdemucs",
    logger: logging.Logger | None = None,
) -> dict[int, Any]:
    """Extract clean normalized speech stems for selected clip windows via Demucs, then free VRAM."""
    if not clips or sample_rate <= 0:
        return {}
    try:
        from math import gcd
        import numpy as np  # type: ignore
        import scipy.signal as sps  # type: ignore
        import torch  # type: ignore
        import demucs.api  # type: ignore
    except Exception as exc:
        if logger:
            logger.warning("Demucs vocal isolation unavailable (%s); using raw mic audio.", exc)
        return {}

    if logger:
        logger.info("Running Demucs (%s) vocal isolation on %d clips (removing gunshots/SFX)...", model_name, len(clips))

    sep = None
    isolated: dict[int, Any] = {}
    try:
        eff_device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        sep = demucs.api.Separator(model=model_name, device=eff_device)
        g = gcd(sample_rate, sep.samplerate)
        up = sep.samplerate // g
        down = sample_rate // g

        # Gentle 90Hz highpass suppresses explosive sub-bass rumble on separated vocals
        nyq = 0.5 * sample_rate
        hp_sos = sps.butter(2, 90.0 / nyq, btype="highpass", output="sos") if sample_rate >= 8000 else None

        for idx, clip in enumerate(clips):
            c_start = max(0.0, float(clip["start_time"]))
            c_end = float(clip["end_time"])
            i0 = max(0, int(c_start * sample_rate))
            i1 = min(len(wav_audio), int(c_end * sample_rate))
            if i1 <= i0 + int(sample_rate * 0.3):
                continue

            raw_slice = wav_audio[i0:i1].astype(np.float32)
            up_mono = sps.resample_poly(raw_slice, up, down).astype(np.float32)
            stereo = torch.from_numpy(np.stack([up_mono, up_mono], axis=0))
            _, stems = sep.separate_tensor(stereo)
            vocals_up = stems["vocals"].mean(dim=0).cpu().numpy()
            vocals_sr = sps.resample_poly(vocals_up, down, up).astype(np.float32)
            if hp_sos is not None:
                vocals_sr = sps.sosfilt(hp_sos, vocals_sr).astype(np.float32)

            vocals_sr = _normalize_speech_rms(
                vocals_sr,
                sample_rate=sample_rate,
                target_rms_db=-18.0,
                peak_ceiling=0.95,
            )
            isolated[idx] = vocals_sr
    except Exception as exc:
        if logger:
            logger.warning("Demucs vocal separation failed (%s); falling back cleanly.", exc)
        return {}
    finally:
        if sep is not None:
            del sep
        release_cuda_memory(logger=logger)

    return isolated


def _build_clip_initial_prompt(
    clip: dict[str, Any],
    context_terms: list[str] | None,
) -> str:
    """Build a short Thai+English gaming prompt tuned to the current clip's visual context."""
    terms: list[str] = []
    seen: set[str] = set()
    raw_pool = list(context_terms or []) + [
        str(clip.get("category", "")).replace("_", " "),
        str(clip.get("scene_type", "")).replace("_", " "),
    ]
    for h in re.findall(r"[A-Za-z0-9\u0E00-\u0E7F]{2,}", str(clip.get("caption_and_hashtags", ""))):
        raw_pool.append(h)

    for tok in raw_pool:
        clean = str(tok).strip()
        low = clean.lower()
        if clean and low not in seen and len(clean) <= 30:
            seen.add(low)
            terms.append(clean)
        if len(terms) >= 12:
            break

    hint_tail = (", ".join(terms) + ".") if terms else ""
    return f"{_DEFAULT_BILINGUAL_INITIAL_PROMPT} {hint_tail}".strip()


def _resolve_ct2_model_arg(model_id: str) -> str:
    """Resolve nested HuggingFace CTranslate2 subdirectories (e.g. plan12345/pathumma-whisper-ct2)."""
    if "/" not in model_id or Path(model_id).exists():
        return model_id
    if "pathumma" not in model_id.lower():
        return model_id
    try:
        from huggingface_hub import snapshot_download  # type: ignore

        snap = Path(snapshot_download(model_id))
        if (snap / "model.bin").is_file():
            return str(snap)
        for sub in snap.iterdir():
            if sub.is_dir() and (sub / "model.bin").is_file():
                return str(sub)
    except Exception:
        pass
    return model_id


def attach_secondary_asr_metadata(
    primary_segments: list[dict[str, Any]],
    secondary_segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach overlapping secondary ASR hypotheses (`secondary_text`, `secondary_avg_prob`) to primary segments."""
    if not primary_segments or not secondary_segments:
        return primary_segments

    for pseg in primary_segments:
        ps = float(pseg["start"])
        pe = float(pseg["end"])
        matches: list[tuple[float, dict[str, Any]]] = []
        for sseg in secondary_segments:
            ss = float(sseg["start"])
            se = float(sseg["end"])
            inter = max(0.0, min(pe, se) - max(ps, ss))
            if inter <= 0.0:
                continue
            s_dur = max(0.05, se - ss)
            union = max(pe, se) - min(ps, ss)
            iou = inter / union if union > 0 else 0.0
            if iou >= 0.25 or (inter / s_dur) >= 0.45:
                matches.append((iou, sseg))

        if not matches:
            continue
        matches.sort(key=lambda item: float(item[1]["start"]))
        best_iou, best_seg = max(matches, key=lambda item: item[0])
        if len(matches) == 1 or best_iou >= 0.60:
            sec_text = str(best_seg.get("text", "")).strip()
            sec_prob = float(best_seg.get("avg_prob", 1.0))
        else:
            sec_text = " ".join(str(m[1].get("text", "")).strip() for m in matches if str(m[1].get("text", "")).strip()).strip()
            probs = [float(m[1].get("avg_prob", 1.0)) for m in matches]
            sec_prob = sum(probs) / float(len(probs))

        if sec_text:
            pseg["secondary_text"] = sec_text
            pseg["secondary_avg_prob"] = round(sec_prob, 3)

    return primary_segments


def _transcribe_cached_clip_chunks(
    model: Any,
    cached_clips: list[tuple[float, Any, list[tuple[int, int]], bool]],
    sample_rate: int,
    language: str,
    beam_size: int,
    min_chunk_rms: float,
    bilingual_gate: bool,
    hotwords: str,
    clip_prompts: dict[int, str],
    filter_outros: bool,
    repetition_penalty: float,
    no_repeat_ngram_size: int,
    multilingual: bool = False,
    condition_on_previous_text: bool = False,
    use_auto_language: bool = False,
    vad_filter_override: bool | None = None,
) -> list[dict[str, Any]]:
    """Run Whisper over pre-sliced clip VAD chunks (shared helper for primary & secondary Dual-ASR)."""
    out_segments: list[dict[str, Any]] = []
    for idx, (c_start, slice_audio, speech_chunks, use_vad_filter) in enumerate(cached_clips):
        clip_raw: list[dict[str, Any]] = []
        clip_prompt = clip_prompts.get(idx, "")
        eff_vad_filter = use_vad_filter if vad_filter_override is None else bool(vad_filter_override)
        for s_idx, e_idx in speech_chunks:
            sub_audio = slice_audio[s_idx:e_idx]
            sub_dur = len(sub_audio) / float(sample_rate)
            if sub_dur < 0.25:
                continue
            if hasattr(sub_audio, "shape") and len(sub_audio) > 0:
                try:
                    import numpy as np  # type: ignore

                    chunk_rms = float(np.sqrt(np.mean(sub_audio**2)))
                    if chunk_rms < min_chunk_rms:
                        continue
                except Exception:
                    pass

            chunk_offset = c_start + (s_idx / float(sample_rate))
            chosen_lang: str | None
            if use_auto_language:
                chosen_lang = None
            elif bilingual_gate:
                chosen_lang = _choose_chunk_language(model, sub_audio, sub_dur, default_language=language)
            else:
                chosen_lang = language
            kwargs: dict[str, Any] = {
                "language": chosen_lang,
                "task": "transcribe",
                "word_timestamps": True,
                "vad_filter": eff_vad_filter,
                "beam_size": beam_size,
                "multilingual": bool(multilingual),
                "condition_on_previous_text": bool(condition_on_previous_text),
                "repetition_penalty": repetition_penalty,
                "no_repeat_ngram_size": no_repeat_ngram_size,
            }
            if hotwords:
                kwargs["hotwords"] = hotwords
            if clip_prompt and (chosen_lang == "th" or use_auto_language):
                kwargs["initial_prompt"] = clip_prompt

            segs_iter, info = model.transcribe(sub_audio, **kwargs)
            seg_lang = str(chosen_lang or getattr(info, "language", None) or language)
            for seg in segs_iter:
                seg_text = str(seg.text).strip()
                seg_dur = max(0.05, float(seg.end) - float(seg.start))
                if filter_outros and _is_short_chunk_hallucination(seg_text, min(seg_dur, sub_dur)):
                    continue
                words_list = [
                    {
                        "start": round(float(w.start) + chunk_offset, 3),
                        "end": round(float(w.end) + chunk_offset, 3),
                        "word": str(w.word),
                        "probability": round(float(getattr(w, "probability", 1.0)), 3),
                    }
                    for w in (getattr(seg, "words", None) or [])
                ]
                clip_raw.append(
                    {
                        "start": round(float(seg.start) + chunk_offset, 3),
                        "end": round(float(seg.end) + chunk_offset, 3),
                        "text": seg_text,
                        "words": words_list,
                        "detected_language": seg_lang,
                    }
                )
        out_segments.extend(split_segments_on_word_gaps(clip_raw, max_gap_seconds=0.40))
    return out_segments


def retranscribe_clip_windows(
    wav_path: Path,
    clips: list[dict[str, Any]],
    whisper_cfg: dict[str, Any],
    logger: logging.Logger | None = None,
    media_info: dict[str, Any] | None = None,
    context_terms: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Run vocal-isolated, VAD-chunked Dual-ASR Whisper sequentially ONLY on final selected clips."""
    precision_model = _resolve_precision_model(whisper_cfg)
    if not precision_model or not wav_path.exists() or not clips:
        return []

    sr, wav_audio = _read_wav_mono_float32(wav_path)
    if sr <= 0 or wav_audio.size == 0:
        return []

    isolated_slices: dict[int, Any] = {}
    if _should_isolate_vocals(whisper_cfg, media_info):
        isolated_slices = isolate_vocals_demucs(
            wav_audio=wav_audio,
            sample_rate=sr,
            clips=clips,
            device=str(whisper_cfg.get("device", "cuda")),
            model_name=str(whisper_cfg.get("demucs_model", "htdemucs")),
            logger=logger,
        )

    _register_windows_cuda_dll_dirs()
    from faster_whisper import WhisperModel  # type: ignore

    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps  # type: ignore
    except ImportError:
        VadOptions = None  # type: ignore
        get_speech_timestamps = None  # type: ignore

    device = str(whisper_cfg.get("device", "cuda"))
    compute_type = str(whisper_cfg.get("compute_type", "float16"))
    language = str(whisper_cfg.get("language", "th"))
    is_thai_ft = _is_thai_finetuned_model(precision_model)
    is_turbo = _is_turbo_model(precision_model)

    if is_thai_ft and not bool(whisper_cfg.get("precision_force_bilingual_gate", False)):
        bilingual_gate = False
    else:
        bilingual_gate = bool(whisper_cfg.get("precision_multilingual", not is_thai_ft)) and language == "th"

    beam_size = int(whisper_cfg.get("precision_beam_size", 8))
    min_chunk_rms = float(whisper_cfg.get("precision_min_chunk_rms", 0.002))
    use_hotwords = bool(whisper_cfg.get("precision_use_hotwords", False))
    use_clip_prompt = bool(whisper_cfg.get("precision_use_clip_prompt", False))
    rep_penalty = float(whisper_cfg.get("repetition_penalty", 1.08))
    no_repeat_ngram = int(whisper_cfg.get("no_repeat_ngram_size", 3))

    explicit_hotwords = str(whisper_cfg.get("hotwords") or "").strip()
    extra_ctx = " ".join(str(t).strip() for t in (context_terms or [])[:15] if str(t).strip())
    if not use_hotwords or is_thai_ft or is_turbo:
        hotwords = ""
    else:
        hotwords = " ".join(p for p in (explicit_hotwords or _DEFAULT_GAMING_HOTWORDS, extra_ctx) if p).strip()

    vad_opts = (
        VadOptions(min_silence_duration_ms=420, speech_pad_ms=200, threshold=0.35)
        if VadOptions is not None
        else None
    )

    cached_clips: list[tuple[float, Any, list[tuple[int, int]], bool]] = []
    clip_prompts: dict[int, str] = {}
    for clip_idx, clip in enumerate(clips):
        c_start = max(0.0, float(clip["start_time"]))
        c_end = float(clip["end_time"])
        i0 = max(0, int(c_start * sr))
        i1 = min(len(wav_audio), int(c_end * sr))
        if i1 <= i0 + sr * 0.3:
            continue

        slice_audio = isolated_slices.get(clip_idx)
        if slice_audio is None or len(slice_audio) == 0:
            slice_audio = _normalize_speech_rms(
                wav_audio[i0:i1],
                sample_rate=sr,
                target_rms_db=-18.0,
                peak_ceiling=0.95,
            )

        speech_chunks: list[tuple[int, int]] = []
        if get_speech_timestamps is not None and vad_opts is not None:
            try:
                raw_chunks = get_speech_timestamps(slice_audio, vad_opts, sampling_rate=sr)
                speech_chunks = [(int(ch["start"]), int(ch["end"])) for ch in raw_chunks]
            except Exception:
                speech_chunks = []

        use_vad_filter = False
        if not speech_chunks:
            speech_chunks = [(0, len(slice_audio))]
            use_vad_filter = True

        idx_out = len(cached_clips)
        cached_clips.append((c_start, slice_audio, speech_chunks, use_vad_filter))
        if use_clip_prompt and not is_thai_ft and not is_turbo:
            clip_prompts[idx_out] = _build_clip_initial_prompt(clip, context_terms)

    if not cached_clips:
        return []

    if logger:
        logger.info(
            "Running high-precision Whisper (%s, beam=%d, bilingual_gate=%s, hotwords=%s, vocal_isolated=%d/%d) on %d selected clips...",
            precision_model,
            beam_size,
            bilingual_gate,
            bool(hotwords),
            len(isolated_slices),
            len(clips),
            len(cached_clips),
        )

    model_arg = _resolve_ct2_model_arg(precision_model)
    model = WhisperModel(model_arg, device=device, compute_type=compute_type)
    refined_segments: list[dict[str, Any]] = []
    try:
        refined_segments = _transcribe_cached_clip_chunks(
            model=model,
            cached_clips=cached_clips,
            sample_rate=sr,
            language=language,
            beam_size=beam_size,
            min_chunk_rms=min_chunk_rms,
            bilingual_gate=bilingual_gate,
            hotwords=hotwords,
            clip_prompts=clip_prompts,
            filter_outros=True,
            repetition_penalty=rep_penalty,
            no_repeat_ngram_size=no_repeat_ngram,
        )
    finally:
        del model
        release_cuda_memory(logger=logger)

    secondary_model = str(whisper_cfg.get("precision_secondary_model_size") or "").strip()
    if (
        refined_segments
        and secondary_model
        and secondary_model.lower() not in {"off", "none", "false", "disabled"}
        and secondary_model != precision_model
    ):
        sec_continuous = bool(whisper_cfg.get("precision_secondary_continuous", True))
        sec_multilingual = bool(whisper_cfg.get("precision_secondary_multilingual", True))
        sec_prompt_text = str(
            whisper_cfg.get("precision_secondary_prompt")
            or "เออ bro, clutch, spike, flash, ultimate."
        ).strip()
        explicit_sec_hotwords = str(whisper_cfg.get("precision_secondary_hotwords") or "").strip()
        if explicit_sec_hotwords:
            sec_hotwords = " ".join(p for p in (explicit_sec_hotwords, extra_ctx) if p).strip()
        elif sec_continuous:
            sec_hotwords = " ".join(p for p in (explicit_hotwords or _DEFAULT_GAMING_HOTWORDS, extra_ctx) if p).strip()
        else:
            sec_hotwords = ""

        sec_cached_clips = (
            [(c_start, slice_audio, [(0, len(slice_audio))], True) for c_start, slice_audio, _chunks, _vf in cached_clips]
            if sec_continuous
            else cached_clips
        )
        sec_prompts = (
            {i: sec_prompt_text for i in range(len(sec_cached_clips))}
            if (language == "th" and sec_prompt_text)
            else {}
        )
        sec_use_auto_lang = sec_multilingual and (language == "th")
        if logger:
            logger.info(
                "Running Dual-ASR secondary Whisper (%s, beam=%d, continuous=%s, multilingual=%s, hotwords=%s) on %d clips...",
                secondary_model,
                beam_size,
                sec_continuous,
                sec_multilingual,
                bool(sec_hotwords),
                len(sec_cached_clips),
            )
        sec_model = None
        try:
            sec_model = WhisperModel(_resolve_ct2_model_arg(secondary_model), device=device, compute_type=compute_type)
            secondary_segments = _transcribe_cached_clip_chunks(
                model=sec_model,
                cached_clips=sec_cached_clips,
                sample_rate=sr,
                language=language,
                beam_size=beam_size,
                min_chunk_rms=min_chunk_rms,
                bilingual_gate=False,
                hotwords=sec_hotwords,
                clip_prompts=sec_prompts,
                filter_outros=False,
                repetition_penalty=rep_penalty,
                no_repeat_ngram_size=no_repeat_ngram,
                multilingual=sec_multilingual,
                condition_on_previous_text=sec_continuous,
                use_auto_language=sec_use_auto_lang,
                vad_filter_override=True if sec_continuous else None,
            )
            attach_secondary_asr_metadata(refined_segments, secondary_segments)
        except Exception as exc:
            if logger:
                logger.warning("Dual-ASR secondary pass failed (%s); keeping primary segments.", exc)
        finally:
            if sec_model is not None:
                del sec_model
            release_cuda_memory(logger=logger)

    return refined_segments


def merge_refined_clip_segments(
    base_segments: list[dict[str, Any]],
    refined_segments: list[dict[str, Any]],
    clips: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Replace segments inside safely re-transcribed clip windows while guarding against coverage/conf drops."""
    if not refined_segments or not clips:
        return list(base_segments)

    accepted_windows: list[tuple[float, float]] = []
    accepted_refined: list[dict[str, Any]] = []
    seen_refined_keys: set[tuple[float, float, str]] = set()

    for clip in clips:
        c_s = float(clip["start_time"])
        c_e = float(clip["end_time"])
        base_in_clip = [s for s in base_segments if float(s["end"]) > c_s and float(s["start"]) < c_e]
        ref_in_clip = [r for r in refined_segments if float(r["end"]) > c_s and float(r["start"]) < c_e]
        if not ref_in_clip:
            continue

        ref_mean_prob = sum(float(r.get("avg_prob", 1.0)) for r in ref_in_clip) / float(len(ref_in_clip))
        base_mean_prob = (
            sum(float(b.get("avg_prob", 1.0)) for b in base_in_clip) / float(len(base_in_clip))
            if base_in_clip
            else 0.0
        )

        # Coverage & confidence safety: never overwrite >2 Stage 1 lines with a degenerate <3 line
        # or ultra-low-confidence (<0.25 avg_prob) Stage 2b output.
        if len(ref_in_clip) < 3 and len(base_in_clip) > 2:
            continue
        if ref_mean_prob < 0.25 and len(base_in_clip) > 2 and base_mean_prob >= ref_mean_prob:
            continue

        accepted_windows.append((c_s, c_e))
        for r in ref_in_clip:
            key = (float(r["start"]), float(r["end"]), str(r.get("text", "")))
            if key not in seen_refined_keys:
                seen_refined_keys.add(key)
                accepted_refined.append(r)

    if not accepted_windows:
        return list(base_segments)

    kept_base = [
        seg for seg in base_segments
        if not any(float(seg["end"]) > w_s and float(seg["start"]) < w_e for w_s, w_e in accepted_windows)
    ]
    merged = kept_base + accepted_refined
    merged.sort(key=lambda s: float(s.get("start", 0.0)))
    return merged


def _max_db_in_window(
    db_series: list[float],
    window_seconds: float,
    start: float,
    end: float,
) -> float:
    if not db_series or window_seconds <= 0:
        return -30.0
    i0 = max(0, int(start // window_seconds))
    i1 = min(len(db_series), int(end // window_seconds) + 1)
    if i1 <= i0:
        return float(db_series[min(i0, len(db_series) - 1)])
    return float(max(db_series[i0:i1]))


def _overlap_ratio(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    if inter <= 0:
        return 0.0
    min_len = min(a_end - a_start, b_end - b_start)
    return inter / min_len if min_len > 0 else 0.0


def _snap_window_to_segments(
    center_start: float,
    center_end: float,
    segments: list[dict[str, Any]],
    video_duration: float,
    min_clip_sec: float,
    max_clip_sec: float,
) -> tuple[float, float]:
    """Expand/snap a raw spike cluster to natural transcript boundaries inside [min_clip_sec, max_clip_sec]."""
    target_mid = (center_start + center_end) / 2.0
    desired_half = max(min_clip_sec, min(max_clip_sec, (center_end - center_start) + 28.0)) / 2.0
    win_start = clamp(target_mid - desired_half, 0.0, max(0.0, video_duration - min_clip_sec))
    win_end = clamp(win_start + desired_half * 2.0, min(video_duration, win_start + min_clip_sec), video_duration)

    overlapping = [s for s in segments if s["end"] >= win_start and s["start"] <= win_end]
    if overlapping:
        snapped_start = max(0.0, overlapping[0]["start"] - 0.5)
        snapped_end = min(video_duration, overlapping[-1]["end"] + 0.5)
        if min_clip_sec <= (snapped_end - snapped_start) <= max_clip_sec:
            win_start, win_end = snapped_start, snapped_end
        elif (snapped_end - snapped_start) > max_clip_sec:
            # Keep the sub-range closest to target_mid
            win_start = clamp(target_mid - max_clip_sec / 2.0, 0.0, max(0.0, video_duration - max_clip_sec))
            win_end = min(video_duration, win_start + max_clip_sec)

    if (win_end - win_start) < min_clip_sec and video_duration >= min_clip_sec:
        deficit = min_clip_sec - (win_end - win_start)
        win_start = max(0.0, win_start - deficit / 2.0)
        win_end = min(video_duration, win_start + min_clip_sec)
        win_start = max(0.0, win_end - min_clip_sec)

    return round(win_start, 3), round(win_end, 3)


def expand_manual_marker_windows(
    obs_markers: list[dict[str, Any]],
    transcript_segments: list[dict[str, Any]],
    video_duration: float,
    spike_result: dict[str, Any] | None = None,
    min_clip_sec: float = 25.0,
    max_clip_sec: float = 75.0,
    game_spike_result: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Convert manual range/point markers into force-included candidate clip windows."""
    if not obs_markers:
        return []

    spike_result = spike_result or {}
    game_spike_result = game_spike_result or {}
    spikes = spike_result.get("spikes", [])
    game_spikes = game_spike_result.get("spikes", [])
    db_series = spike_result.get("db_series", [])
    window_sec = float(spike_result.get("window_seconds", 0.5))
    baseline_db = float(spike_result.get("baseline_db", -35.0))
    effective_duration = max(
        video_duration,
        max((float(s.get("end", 0.0)) for s in transcript_segments), default=0.0),
        max((float(m.get("end", m.get("time", 0.0))) for m in obs_markers), default=0.0),
    )
    if effective_duration <= 0:
        return []

    clean_segments = [s for s in transcript_segments if not _is_gibberish_transcript(str(s.get("text", "")))]
    pinned: list[dict[str, Any]] = []
    for mk in obs_markers:
        if not isinstance(mk, dict):
            continue
        kind = str(mk.get("kind", "point")).lower()
        note = str(mk.get("note", "MANUAL_MARKER")).strip() or "MANUAL_MARKER"
        if kind == "range" and mk.get("start") is not None and mk.get("end") is not None:
            start = clamp(float(mk["start"]), 0.0, max(0.0, effective_duration - 1.0))
            end = clamp(float(mk["end"]), start + 1.0, effective_duration)
        else:
            ts = clamp(float(mk.get("time", 0.0)), 0.0, effective_duration)
            raw_start = max(0.0, ts - 25.0)
            raw_end = min(effective_duration, ts + 10.0)
            if (raw_end - raw_start) < min_clip_sec and effective_duration >= min_clip_sec:
                raw_start = max(0.0, raw_end - min_clip_sec)
                raw_end = min(effective_duration, raw_start + min_clip_sec)
            overlapping = [s for s in (clean_segments or transcript_segments) if s["end"] >= raw_start and s["start"] <= raw_end]
            game_hits = [sp for sp in game_spikes if raw_start <= float(sp["time"]) <= raw_end]
            if overlapping or game_hits:
                cand_starts = [float(overlapping[0]["start"]) - 0.5] if overlapping else []
                cand_ends = [float(overlapping[-1]["end"]) + 0.5] if overlapping else []
                if game_hits:
                    cand_starts.append(float(game_hits[0]["time"]) - 2.0)
                    cand_ends.append(float(game_hits[-1]["time"]) + 1.5)
                snapped_start = max(0.0, min(cand_starts))
                snapped_end = min(effective_duration, max(cand_ends))
                if min_clip_sec <= (snapped_end - snapped_start) <= max_clip_sec:
                    start, end = snapped_start, snapped_end
                else:
                    start, end = raw_start, min(effective_duration, max(raw_end, raw_start + min_clip_sec))
            else:
                start, end = raw_start, raw_end

        start = round(start, 3)
        end = round(end, 3)
        all_segs = [s for s in transcript_segments if float(s["end"]) > start and float(s["start"]) < end]
        valid_segs = [s for s in all_segs if not _is_gibberish_transcript(str(s.get("text", "")))]
        segs_out = valid_segs or all_segs
        peak_db = _max_db_in_window(db_series, window_sec, start, end)
        matching_spikes = [sp for sp in spikes if start <= float(sp["time"]) <= end]
        matching_game_spikes = [sp for sp in game_spikes if start <= float(sp["time"]) <= end]

        pinned.append(
            {
                "start": start,
                "end": end,
                "duration": round(end - start, 3),
                "peak_db": round(peak_db, 2),
                "relative_db": round(peak_db - baseline_db, 2),
                "spike_score": 100.0,
                "spike_count": len(matching_spikes),
                "game_spike_count": len(matching_game_spikes),
                "obs_markers": [mk],
                "chat_bursts": [],
                "transcript_text": " ".join(str(s.get("text", "")) for s in segs_out).strip(),
                "segments": segs_out,
                "source": "manual_marker",
                "force_include": True,
                "marker_note": note,
                "marker_kind": kind,
            }
        )
    return pinned


def build_candidate_windows(
    transcript_segments: list[dict[str, Any]],
    spike_result: dict[str, Any],
    video_duration: float,
    obs_markers: list[dict[str, Any]] | None = None,
    chat_bursts: list[dict[str, Any]] | None = None,
    min_candidates: int = 8,
    max_candidates: int = 12,
    min_clip_sec: float = 25.0,
    max_clip_sec: float = 75.0,
    merge_gap_sec: float = 12.0,
    game_spike_result: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Cluster mic+game dB spikes, OBS markers, chat bursts, and speech into candidates, pinning manual markers."""
    obs_markers = obs_markers or []
    chat_bursts = chat_bursts or []
    game_spike_result = game_spike_result or {}
    spikes = spike_result.get("spikes", [])
    game_spikes = game_spike_result.get("spikes", [])
    db_series = spike_result.get("db_series", [])
    window_sec = float(spike_result.get("window_seconds", 0.5))
    baseline_db = float(spike_result.get("baseline_db", -35.0))

    effective_duration = max(
        video_duration,
        max((s["end"] for s in transcript_segments), default=0.0),
    )
    if effective_duration <= 0:
        return []

    manual_markers = [mk for mk in obs_markers if isinstance(mk, dict) and mk.get("force_include")]
    pinned_manual = expand_manual_marker_windows(
        obs_markers=manual_markers,
        transcript_segments=transcript_segments,
        video_duration=effective_duration,
        spike_result=spike_result,
        min_clip_sec=min_clip_sec,
        max_clip_sec=max_clip_sec,
        game_spike_result=game_spike_result,
    )

    # 1. Collect anchor events (mic spikes + Track 3 game/Discord spikes + OBS markers + chat bursts)
    anchors: list[tuple[float, float]] = []
    for sp in spikes:
        sb_ratio = float(sp.get("speech_band_ratio", 0.75))
        # Down-weight non-vocal sub-bass gunshots/explosions on Mic track so genuine reactions stand out
        weight = min(20.0, float(sp["prominence"])) * (0.45 + 0.75 * sb_ratio)
        anchors.append((float(sp["time"]), weight))
    for gsp in game_spikes:
        # Track 3 Game SFX (kills/gunfights) + Discord teammates are authentic highlight signals
        g_weight = min(18.0, max(5.5, float(gsp["prominence"]) * 0.90))
        anchors.append((float(gsp["time"]), g_weight))
    for mk in obs_markers:
        anchors.append((float(mk["time"]), 15.0))
    for ch in chat_bursts:
        anchors.append((float(ch["time"]), 10.0))

    # 2. Cluster nearby anchors
    anchors.sort(key=lambda x: x[0])
    clusters: list[tuple[float, float, float]] = []
    for ts, weight in anchors:
        if not clusters or (ts - clusters[-1][1]) > merge_gap_sec:
            clusters.append((ts, ts, weight))
        else:
            c_start, _, c_weight = clusters[-1]
            clusters[-1] = (c_start, ts, min(26.0, c_weight + weight * 0.45))

    # 3. Also generate fallback speech-density windows across the stream in case spikes are sparse
    clean_segments = [s for s in transcript_segments if not _is_gibberish_transcript(str(s.get("text", "")))]
    if clean_segments:
        step_sec = max(20.0, min_clip_sec)
        cursor = 0.0
        while cursor < effective_duration:
            w_end = min(effective_duration, cursor + min_clip_sec + 15.0)
            segs = [s for s in clean_segments if s["end"] >= cursor and s["start"] <= w_end]
            char_count = sum(len(s["text"]) for s in segs)
            if char_count >= 25:
                clusters.append((cursor, w_end, min(9.0, char_count / 30.0)))
            cursor += step_sec

    # 4. Convert clusters to snapped [start, end] candidates and score each
    raw_candidates: list[dict[str, Any]] = []
    for c_start, c_end, anchor_score in clusters:
        start, end = _snap_window_to_segments(
            c_start,
            c_end,
            clean_segments or transcript_segments,
            effective_duration,
            min_clip_sec,
            max_clip_sec,
        )
        all_segs_in_win = [s for s in transcript_segments if s["end"] > start and s["start"] < end]
        valid_segs_in_win = [s for s in all_segs_in_win if not _is_gibberish_transcript(str(s.get("text", "")))]
        matching_game_spikes = [sp for sp in game_spikes if start <= float(sp["time"]) <= end]
        if not all_segs_in_win and not spikes and not matching_game_spikes:
            continue

        peak_db = _max_db_in_window(db_series, window_sec, start, end)
        matching_spikes = [sp for sp in spikes if start <= sp["time"] <= end]
        matching_markers = [mk for mk in obs_markers if start <= mk["time"] <= end]
        matching_chat = [ch for ch in chat_bursts if start <= ch["time"] <= end]

        valid_chars = sum(len(str(s.get("text", "")).replace(" ", "")) for s in valid_segs_in_win)
        if valid_chars < 10 and not matching_markers and not matching_chat and len(matching_game_spikes) < 2:
            # Skip silent/gibberish-only windows with zero coherent dialogue and minimal game action
            continue

        word_count = sum(max(1, len(s.get("words") or s["text"].split())) for s in valid_segs_in_win)
        speech_score = min(10.0, word_count / 10.0)
        spike_bonus = min(
            12.0,
            sum(
                min(18.0, float(sp["prominence"])) * (0.45 + 0.75 * float(sp.get("speech_band_ratio", 0.75)))
                for sp in matching_spikes[:3]
            ) * 0.35,
        )
        game_spike_bonus = min(12.0, len(matching_game_spikes) * 2.8)
        marker_bonus = len(matching_markers) * 8.0
        chat_bonus = len(matching_chat) * 4.5
        gibberish_ratio = (
            1.0 - (len(valid_segs_in_win) / float(len(all_segs_in_win)))
            if all_segs_in_win
            else 0.0
        )
        base_score = min(22.0, anchor_score) + speech_score + spike_bonus + game_spike_bonus + marker_bonus + chat_bonus
        if gibberish_ratio > 0.50 and not matching_markers and len(matching_game_spikes) < 2:
            base_score *= 0.45
        total_score = round(base_score, 2)

        segs_out = valid_segs_in_win or all_segs_in_win
        source_label = "game_action" if (len(matching_game_spikes) >= 2 and not matching_spikes) else "spike_or_speech"
        raw_candidates.append(
            {
                "start": start,
                "end": end,
                "duration": round(end - start, 3),
                "peak_db": round(peak_db, 2),
                "relative_db": round(peak_db - baseline_db, 2),
                "spike_score": total_score,
                "spike_count": len(matching_spikes),
                "game_spike_count": len(matching_game_spikes),
                "obs_markers": matching_markers,
                "chat_bursts": matching_chat,
                "transcript_text": " ".join(s["text"] for s in segs_out).strip(),
                "segments": segs_out,
                "source": source_label,
                "force_include": False,
            }
        )

    # 5. Pin force_include manual markers upfront, then NMS auto-candidates
    raw_candidates.sort(key=lambda item: item["spike_score"], reverse=True)
    selected: list[dict[str, Any]] = list(pinned_manual)
    for cand in raw_candidates:
        if len(selected) >= max_candidates:
            break
        if any(_overlap_ratio(cand["start"], cand["end"], s["start"], s["end"]) > 0.40 for s in selected):
            continue
        selected.append(cand)

    # If still fewer than min_candidates (short clips), relax overlap threshold once
    if len(selected) < min_candidates:
        for cand in raw_candidates:
            if cand in selected:
                continue
            if any(_overlap_ratio(cand["start"], cand["end"], s["start"], s["end"]) > 0.75 for s in selected):
                continue
            selected.append(cand)
            if len(selected) >= min_candidates:
                break

    for idx, cand in enumerate(selected, start=1):
        cand["candidate_id"] = f"cand_{idx:02d}"

    return selected


def run_step1(
    config: dict[str, Any],
    run_dir: Path,
    skip_lock_check: bool = False,
    specific_video: Path | None = None,
    logger: logging.Logger | None = None,
    markers_path: Path | None = None,
    markers_only: bool = False,
) -> dict[str, Any] | None:
    """Execute full Step 1 ingestion, audio spike analysis, VAD-Demucs isolation, and Whisper/markers."""
    resolved_paths = config["resolved_paths"]
    paths_cfg = config.get("paths", {})
    audio_cfg = config.get("audio", {})
    whisper_cfg = config.get("whisper", {})

    ffmpeg_bin = str(paths_cfg.get("ffmpeg_bin", "ffmpeg"))
    ffprobe_bin = str(paths_cfg.get("ffprobe_bin", "ffprobe"))

    history = load_history(resolved_paths["history_file"])
    video_path = find_latest_eligible_video(
        videos_dir=resolved_paths["raw_videos_dir"],
        config=config,
        history=history,
        skip_lock_check=skip_lock_check,
        specific_video=specific_video,
        logger=logger,
    )
    if video_path is None:
        return None

    run_dir.mkdir(parents=True, exist_ok=True)
    media_info = probe_media(
        video_path,
        audio_cfg=audio_cfg,
        ffprobe_bin=ffprobe_bin,
        ffmpeg_bin=ffmpeg_bin,
        logger=logger,
    )

    mic_wav_path = run_dir / "mic_clean.wav"
    extract_mic_wav(
        video_path=video_path,
        output_wav=mic_wav_path,
        mic_audio_order=media_info["mic_audio_order"],
        sample_rate=int(audio_cfg.get("sample_rate", 16000)),
        ffmpeg_bin=ffmpeg_bin,
        logger=logger,
    )

    game_wav_path: Path | None = None
    game_spike_result: dict[str, Any] = {
        "baseline_db": -60.0,
        "window_seconds": float(audio_cfg.get("spike_window_seconds", 0.5)),
        "spikes": [],
        "active_intervals": [],
    }
    game_audio_order = media_info.get("game_audio_order")
    if game_audio_order is not None and int(game_audio_order) != int(media_info["mic_audio_order"]):
        game_wav_candidate = run_dir / "game_clean.wav"
        extract_mic_wav(
            video_path=video_path,
            output_wav=game_wav_candidate,
            mic_audio_order=int(game_audio_order),
            sample_rate=int(audio_cfg.get("sample_rate", 16000)),
            ffmpeg_bin=ffmpeg_bin,
            logger=logger,
        )
        game_wav_path = game_wav_candidate
        game_spike_result = detect_game_audio_events(
            wav_path=game_wav_path,
            window_seconds=float(audio_cfg.get("spike_window_seconds", 0.5)),
            prominence_db=float(audio_cfg.get("game_spike_prominence_db", 6.5)),
            min_distance_seconds=float(audio_cfg.get("game_min_spike_distance_seconds", 4.0)),
            logger=logger,
        )

    obs_markers = load_obs_markers(video_path, explicit_markers_path=markers_path)
    chat_bursts = load_chat_bursts(video_path)

    if markers_only:
        manual_markers = [mk for mk in obs_markers if isinstance(mk, dict) and mk.get("force_include")] or obs_markers
        if not manual_markers:
            raise ValueError(
                f"markers_only=True requested, but no manual markers were found for {video_path.name}."
            )
        spike_result = detect_audio_spikes(
            wav_path=mic_wav_path,
            window_seconds=float(audio_cfg.get("spike_window_seconds", 0.5)),
            prominence_db=float(audio_cfg.get("spike_prominence_db", 8.5)),
            min_distance_seconds=float(audio_cfg.get("min_spike_distance_seconds", 8.0)),
            logger=logger,
        )
        transcript_segments: list[dict[str, Any]] = []
        candidates = expand_manual_marker_windows(
            obs_markers=manual_markers,
            transcript_segments=[],
            video_duration=float(media_info["duration"]),
            spike_result=spike_result,
            min_clip_sec=float(whisper_cfg.get("min_clip_seconds", 25.0)),
            max_clip_sec=float(whisper_cfg.get("max_clip_seconds", 75.0)),
            game_spike_result=game_spike_result,
        )
        for idx, cand in enumerate(candidates, start=1):
            cand["candidate_id"] = f"cand_{idx:02d}"
        stage1_vocal_isolated = False
        if logger:
            logger.info("Markers-only mode: skipped full-stream Stage 1 Whisper (%d manual windows).", len(candidates))
    else:
        spike_result = detect_audio_spikes(
            wav_path=mic_wav_path,
            window_seconds=float(audio_cfg.get("spike_window_seconds", 0.5)),
            prominence_db=float(audio_cfg.get("spike_prominence_db", 8.5)),
            min_distance_seconds=float(audio_cfg.get("min_spike_distance_seconds", 8.0)),
            logger=logger,
        )

        stage1_audio: Any = None
        if _should_isolate_stage1_vocals(whisper_cfg, media_info):
            stage1_audio, _ = isolate_vocals_demucs_vad(
                wav_path=mic_wav_path,
                sample_rate=int(audio_cfg.get("sample_rate", 16000)),
                device=str(whisper_cfg.get("device", "cuda")),
                model_name=str(whisper_cfg.get("demucs_model", "htdemucs")),
                logger=logger,
            )
        stage1_vocal_isolated = stage1_audio is not None

        transcript_segments = transcribe_audio_with_whisper(
            wav_path=mic_wav_path,
            whisper_cfg=whisper_cfg,
            logger=logger,
            audio_override=stage1_audio,
        )

        candidates = build_candidate_windows(
            transcript_segments=transcript_segments,
            spike_result=spike_result,
            video_duration=float(media_info["duration"]),
            obs_markers=obs_markers,
            chat_bursts=chat_bursts,
            min_candidates=int(whisper_cfg.get("min_candidates", 8)),
            max_candidates=int(whisper_cfg.get("max_candidates", 12)),
            min_clip_sec=float(whisper_cfg.get("min_clip_seconds", 25.0)),
            max_clip_sec=float(whisper_cfg.get("max_clip_seconds", 75.0)),
            merge_gap_sec=float(whisper_cfg.get("merge_gap_seconds", 12.0)),
            game_spike_result=game_spike_result,
        )

    output_payload = {
        "run_id": run_dir.name,
        "media_info": media_info,
        "mic_wav_path": str(mic_wav_path.resolve()),
        "game_wav_path": str(game_wav_path.resolve()) if game_wav_path is not None else None,
        "baseline_db": spike_result["baseline_db"],
        "spikes": spike_result["spikes"],
        "game_baseline_db": game_spike_result["baseline_db"],
        "game_spikes": game_spike_result["spikes"],
        "game_active_intervals": game_spike_result["active_intervals"],
        "obs_markers": obs_markers,
        "chat_bursts": chat_bursts,
        "transcript_segments": transcript_segments,
        "candidates": candidates,
        "markers_only": bool(markers_only),
        "stage1_vocal_isolated": stage1_vocal_isolated,
    }

    output_json = run_dir / "step1_output.json"
    output_json.write_text(json.dumps(output_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if logger:
        logger.info("Saved Step 1 output (%d candidates) -> %s", len(candidates), output_json)
    return output_payload


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Step 1: Audio extraction, spike detection & Whisper")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--run-dir", required=True, help="Workspace directory for this run")
    parser.add_argument("--video", default=None, help="Optional explicit video file path")
    parser.add_argument("--skip-lock-check", action="store_true", help="Skip 30s OBS file lock wait")
    parser.add_argument("--markers", default=None, help="Optional path to manual marker .txt file")
    parser.add_argument("--markers-only", action="store_true", help="Skip full-stream ASR and use manual markers only")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = setup_logger("step1_audio_transcribe", cfg["resolved_paths"].get("log_dir"))
    run_step1(
        config=cfg,
        run_dir=Path(args.run_dir),
        skip_lock_check=args.skip_lock_check,
        specific_video=Path(args.video) if args.video else None,
        logger=logger,
        markers_path=Path(args.markers) if args.markers else None,
        markers_only=args.markers_only,
    )


if __name__ == "__main__":
    main()
