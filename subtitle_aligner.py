"""Forced alignment module for 100%-verbatim human-typed Thai+English subtitle scripts.

Aligns a human-provided transcript (plain text, line-separated sentences, or optional
`[MM:SS]` / `[SS.s]` timestamp anchors) onto a clip's timeline-relative audio WAV
without ever rewriting, correcting, or mutating the human's spelling or words.

Backends:
  - "stable_ts": lazy-imports `stable_whisper` and runs `.align(audio, text, language="th")`
  - "whisper": anchors human lines/words onto supplied ASR word timestamps
  - "vad_proportional": stdlib `wave` + `struct` (with optional numpy acceleration)
    RMS energy speech-island detector + proportional character-weight distribution
  - "auto": tries `stable_ts` first, falling back cleanly to `vad_proportional`
"""

from __future__ import annotations

import logging
import math
import os
import re
import struct
import tempfile
import unicodedata
import wave
from pathlib import Path
from typing import Any

from pipeline_utils import clamp

# Optional leading timestamp anchor formats:
#   [00:12] text
#   [00:12.5] text
#   [1:02:03.2] text
#   [12.5] text
#   [00:01.0-00:03.5] text
_ANCHOR_LINE_RE = re.compile(
    r"^\s*\[\s*(\d+(?::\d{1,2}){0,2}(?:\.\d+)?)\s*(?:-\s*(\d+(?::\d{1,2}){0,2}(?:\.\d+)?)\s*)?\]\s*(.+?)\s*$"
)
_ASCII_RUN_RE = re.compile(r"([A-Za-z0-9]+(?:['\-.:/][A-Za-z0-9]+)*)")
_THAI_LEADING_VOWELS = set("\u0E40\u0E41\u0E42\u0E43\u0E44")
_THAI_TRAILING_MARKS = set(
    "\u0E30\u0E31\u0E32\u0E33\u0E34\u0E35\u0E36\u0E37\u0E38\u0E39\u0E3A\u0E45\u0E46\u0E2F"
)

_PYTHAINLP_TOKENIZER: Any = None
_PYTHAINLP_LOADED: bool = False


def _parse_timestamp_token(ts_str: str) -> float | None:
    """Parse SS.s, MM:SS(.s), or H:MM:SS(.s) into seconds."""
    raw = ts_str.strip()
    if not raw:
        return None
    parts = raw.split(":")
    try:
        if len(parts) == 1:
            val = float(parts[0])
        elif len(parts) == 2:
            val = int(parts[0]) * 60.0 + float(parts[1])
        elif len(parts) == 3:
            val = int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
        else:
            return None
    except ValueError:
        return None
    return max(0.0, val)


def parse_human_script(script_text: str) -> list[dict[str, Any]]:
    """Parse human script lines and optional `[MM:SS]`/`[SS.s]` anchors verbatim.

    Never alters or rewrites the human's spelling/punctuation inside each line.
    """
    normalized = (script_text or "").replace("\r\n", "\n").replace("\r", "\n")
    entries: list[dict[str, Any]] = []
    for raw_line in normalized.split("\n"):
        stripped = raw_line.strip()
        if not stripped:
            continue
        m = _ANCHOR_LINE_RE.match(stripped)
        if m:
            start_anchor = _parse_timestamp_token(m.group(1))
            end_anchor = _parse_timestamp_token(m.group(2)) if m.group(2) else None
            text = m.group(3).strip()
            if text:
                entries.append(
                    {
                        "text": text,
                        "anchor_start": start_anchor,
                        "anchor_end": end_anchor,
                    }
                )
        else:
            entries.append(
                {
                    "text": stripped,
                    "anchor_start": None,
                    "anchor_end": None,
                }
            )
    return entries


def _visual_weight(text: str) -> float:
    """Compute speech-duration weight for a token without mutating it."""
    w = 0.0
    for ch in text:
        cat = unicodedata.category(ch)
        if cat in {"Mn", "Mc", "Cf"}:
            continue
        if ch.isspace():
            continue
        if ch in ".,!?;:-()[]{}\"'":
            w += 0.35
        else:
            w += 1.0
    return max(0.6, w)


def _get_optional_thai_tokenizer() -> Any:
    """Lazy-load PyThaiNLP tokenizer when installed; returns None cleanly offline."""
    global _PYTHAINLP_TOKENIZER, _PYTHAINLP_LOADED
    if _PYTHAINLP_LOADED:
        return _PYTHAINLP_TOKENIZER
    _PYTHAINLP_LOADED = True
    try:
        from pythainlp.tokenize import word_tokenize  # type: ignore

        _PYTHAINLP_TOKENIZER = word_tokenize
    except Exception:
        _PYTHAINLP_TOKENIZER = None
    return _PYTHAINLP_TOKENIZER


def _segment_thai_clusters(token: str) -> list[str]:
    """Split a Thai string into grapheme-safe clusters without dropping any character."""
    units: list[str] = []
    i = 0
    n = len(token)
    while i < n:
        buf = token[i]
        i += 1
        if buf in _THAI_LEADING_VOWELS and i < n:
            buf += token[i]
            i += 1
        while i < n:
            ch = token[i]
            if unicodedata.category(ch) in {"Mn", "Mc"} or ch in _THAI_TRAILING_MARKS or ch == "\uFE0F":
                buf += ch
                i += 1
            else:
                break
        units.append(buf)
    return units


def tokenize_verbatim_line(line_text: str) -> list[dict[str, str]]:
    """Tokenize a human-typed Thai+English line while preserving 100% verbatim characters.

    Rejoining returned tokens via `"".join((t["join_before"] if i else "") + t["word"] ...)`
    reconstructs the exact input `line_text` character-for-character.
    """
    if not line_text:
        return []

    # Preserve exact whitespace runs between non-whitespace chunks
    pieces = re.split(r"(\s+)", line_text)
    thai_tok = _get_optional_thai_tokenizer()
    tokens: list[dict[str, str]] = []
    pending_join = ""

    for piece in pieces:
        if not piece:
            continue
        if piece.isspace():
            pending_join += piece
            continue

        # Split Thai vs ASCII runs without inserting or dropping characters
        subparts = _ASCII_RUN_RE.split(piece)
        first_in_piece = True
        for sub in subparts:
            if not sub:
                continue
            has_thai = any("\u0E01" <= ch <= "\u0E5B" for ch in sub)
            if _ASCII_RUN_RE.fullmatch(sub) or not has_thai:
                sub_tokens = [sub]
            elif thai_tok is not None:
                raw_words = [w for w in thai_tok(sub, engine="newmm") if w]
                if "".join(raw_words) == sub:
                    sub_tokens = raw_words
                else:
                    sub_tokens = [sub]
            elif _visual_weight(sub) >= 7.0:
                clusters = _segment_thai_clusters(sub)
                if len(clusters) >= 4:
                    n_chunks = max(2, min(len(clusters) // 2, int(round(_visual_weight(sub) / 4.5))))
                    base_sz, rem = divmod(len(clusters), n_chunks)
                    sub_tokens = []
                    cur = 0
                    for idx_c in range(n_chunks):
                        take = base_sz + (1 if idx_c < rem else 0)
                        chunk = "".join(clusters[cur : cur + take])
                        cur += take
                        if chunk:
                            sub_tokens.append(chunk)
                else:
                    sub_tokens = [sub]
            else:
                sub_tokens = [sub]

            # Re-attach orphan combining marks or standalone 1-char punctuation/ๆ without changing text
            for st in sub_tokens:
                if (
                    tokens
                    and not first_in_piece
                    and (
                        all(unicodedata.category(ch) in {"Mn", "Mc"} for ch in st)
                        or st in {"!", "?", ".", ",", "ๆ"}
                    )
                ):
                    tokens[-1]["word"] += st
                else:
                    tokens.append(
                        {
                            "word": st,
                            "join_before": pending_join if (first_in_piece and tokens) else "",
                        }
                    )
                    if first_in_piece:
                        pending_join = ""
                        first_in_piece = False

    # Guarantee verbatim reconstruction even in exotic whitespace/unicode edge cases
    reconstructed = "".join(
        (t["join_before"] if i > 0 else "") + t["word"] for i, t in enumerate(tokens)
    )
    if reconstructed != line_text:
        return [{"word": line_text, "join_before": ""}]
    return tokens


def get_wav_duration(wav_path: Path) -> float | None:
    """Return WAV duration in seconds via stdlib `wave`, or None if unreadable."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            n_frames = wf.getnframes()
            sr = wf.getframerate()
            if sr <= 0:
                return None
            return float(n_frames) / float(sr)
    except Exception:
        return None


def extract_clip_timeline_wav(
    mic_wav_path: Path,
    timeline_segments: list[dict[str, Any]] | None,
    output_wav: Path,
    total_duration: float | None = None,
) -> Path | None:
    """Slice and concatenate `timeline_segments` from a full-stream WAV into a clip-synced WAV.

    Uses pure stdlib `wave` so it runs offline with zero heavy dependencies.
    """
    if not mic_wav_path or not mic_wav_path.is_file():
        return None

    try:
        with wave.open(str(mic_wav_path), "rb") as src:
            params = src.getparams()
            sr = src.getframerate()
            n_frames = src.getnframes()
            if sr <= 0 or n_frames <= 0:
                return None
            src_dur = n_frames / float(sr)

            # If no timeline segments or source WAV is already clip-length, copy/reuse directly
            if not timeline_segments or (
                total_duration is not None and total_duration > 0 and abs(src_dur - total_duration) <= 1.0
            ):
                if mic_wav_path.resolve() == output_wav.resolve():
                    return output_wav
                output_wav.parent.mkdir(parents=True, exist_ok=True)
                with wave.open(str(output_wav), "wb") as dst:
                    dst.setparams(params)
                    src.setpos(0)
                    dst.writeframes(src.readframes(n_frames))
                return output_wav

            output_wav.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(output_wav), "wb") as dst:
                dst.setparams(params)
                for seg in timeline_segments:
                    s_start = max(0.0, float(seg.get("source_start", 0.0)))
                    s_end = max(s_start, float(seg.get("source_end", s_start)))
                    start_frame = int(round(s_start * sr))
                    end_frame = min(n_frames, int(round(s_end * sr)))
                    if start_frame >= n_frames or end_frame <= start_frame:
                        continue
                    src.setpos(start_frame)
                    dst.writeframes(src.readframes(end_frame - start_frame))
            return output_wav
    except Exception:
        return None


def _read_wav_rms_envelope(
    wav_path: Path,
    timeline_segments: list[dict[str, Any]] | None = None,
    total_duration: float | None = None,
    frame_ms: float = 25.0,
) -> tuple[list[tuple[float, float, float]], float]:
    """Read PCM WAV and return ([(t_start, t_end, rms_norm), ...], audio_duration).

    Uses numpy when installed and falls back cleanly to stdlib `wave` + `struct`.
    Automatically slices `timeline_segments` when `wav_path` is a longer full-stream recording.
    """
    try:
        with wave.open(str(wav_path), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            if sr <= 0 or n_frames <= 0 or n_channels <= 0:
                return [], 0.0

            src_dur = n_frames / float(sr)
            raw_chunks: list[bytes] = []
            if (
                timeline_segments
                and total_duration is not None
                and total_duration > 0.0
                and src_dur > total_duration + 1.0
            ):
                for seg in timeline_segments:
                    s_start = max(0.0, float(seg.get("source_start", 0.0)))
                    s_end = max(s_start, float(seg.get("source_end", s_start)))
                    f0 = int(round(s_start * sr))
                    f1 = min(n_frames, int(round(s_end * sr)))
                    if f0 < n_frames and f1 > f0:
                        wf.setpos(f0)
                        raw_chunks.append(wf.readframes(f1 - f0))
                raw_bytes = b"".join(raw_chunks)
            else:
                raw_bytes = wf.readframes(n_frames)
    except Exception:
        return [], 0.0

    bytes_per_frame = sampwidth * n_channels
    total_frames = len(raw_bytes) // max(1, bytes_per_frame)
    if total_frames <= 0:
        return [], 0.0

    audio_dur = total_frames / float(sr)
    win_frames = max(1, int(round(sr * (frame_ms / 1000.0))))
    envelope: list[tuple[float, float, float]] = []

    try:
        import numpy as np  # type: ignore

        if sampwidth == 2:
            samples = np.frombuffer(raw_bytes[: total_frames * bytes_per_frame], dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 1:
            samples = (np.frombuffer(raw_bytes[: total_frames * bytes_per_frame], dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sampwidth == 4:
            samples = np.frombuffer(raw_bytes[: total_frames * bytes_per_frame], dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            samples = None

        if samples is not None:
            if n_channels > 1:
                samples = samples.reshape(-1, n_channels).mean(axis=1)
            for idx in range(0, len(samples), win_frames):
                chunk = samples[idx : idx + win_frames]
                if len(chunk) == 0:
                    continue
                rms = float(np.sqrt(np.mean(chunk * chunk)))
                envelope.append((idx / float(sr), (idx + len(chunk)) / float(sr), rms))
            return envelope, audio_dur
    except ImportError:
        pass

    # Pure-stdlib PCM RMS computation (zero third-party deps)
    for start_f in range(0, total_frames, win_frames):
        end_f = min(total_frames, start_f + win_frames)
        cnt_f = end_f - start_f
        b0 = start_f * bytes_per_frame
        b1 = end_f * bytes_per_frame
        chunk_bytes = raw_bytes[b0:b1]
        sq_sum = 0.0
        n_samples = 0

        if sampwidth == 2:
            count = cnt_f * n_channels
            vals = struct.unpack(f"<{count}h", chunk_bytes)
            if n_channels == 1:
                for v in vals:
                    fv = v / 32768.0
                    sq_sum += fv * fv
                n_samples = count
            else:
                for i in range(0, count, n_channels):
                    mono = sum(vals[i : i + n_channels]) / (n_channels * 32768.0)
                    sq_sum += mono * mono
                n_samples = cnt_f
        elif sampwidth == 1:
            for i in range(0, len(chunk_bytes), n_channels):
                mono = sum((b - 128) for b in chunk_bytes[i : i + n_channels]) / (n_channels * 128.0)
                sq_sum += mono * mono
            n_samples = cnt_f
        elif sampwidth == 3:
            for i in range(0, len(chunk_bytes), bytes_per_frame):
                acc = 0.0
                for ch_i in range(n_channels):
                    off = i + ch_i * 3
                    b = chunk_bytes[off : off + 3]
                    val = int.from_bytes(b, byteorder="little", signed=True)
                    acc += val / 8388608.0
                mono = acc / n_channels
                sq_sum += mono * mono
            n_samples = cnt_f
        elif sampwidth == 4:
            count = cnt_f * n_channels
            vals = struct.unpack(f"<{count}i", chunk_bytes)
            for i in range(0, count, n_channels):
                mono = sum(vals[i : i + n_channels]) / (n_channels * 2147483648.0)
                sq_sum += mono * mono
            n_samples = cnt_f

        rms = math.sqrt(sq_sum / max(1, n_samples))
        envelope.append((start_f / float(sr), end_f / float(sr), rms))

    return envelope, audio_dur


def detect_speech_islands(
    wav_path: Path,
    timeline_segments: list[dict[str, Any]] | None = None,
    total_duration: float | None = None,
    min_island_seconds: float = 0.07,
    bridge_gap_seconds: float = 0.18,
    pad_seconds: float = 0.04,
) -> list[tuple[float, float]]:
    """Detect voiced speech islands [(start, end), ...] in a WAV using adaptive RMS energy."""
    envelope, audio_dur = _read_wav_rms_envelope(
        wav_path=wav_path,
        timeline_segments=timeline_segments,
        total_duration=total_duration,
    )
    if not envelope:
        return []

    dur_limit = float(total_duration) if (total_duration and total_duration > 0.0) else audio_dur
    rms_vals = sorted(item[2] for item in envelope)
    n = len(rms_vals)
    p20 = rms_vals[int(0.20 * (n - 1))]
    p90 = rms_vals[int(0.90 * (n - 1))]
    peak = rms_vals[-1]

    if peak < 0.004:
        # Pure silence WAV
        return []

    # Adaptive energy threshold between noise floor and speech peak
    threshold = max(0.008, p20 + 0.18 * max(0.0, p90 - p20))
    if p90 <= p20 + 1e-5:
        threshold = max(0.008, peak * 0.25)

    active: list[list[float]] = []
    for t0, t1, rms in envelope:
        if rms >= threshold:
            if active and (t0 - active[-1][1]) <= bridge_gap_seconds:
                active[-1][1] = t1
            else:
                active.append([t0, t1])

    islands: list[tuple[float, float]] = []
    for s, e in active:
        if (e - s) < min_island_seconds:
            continue
        ps = clamp(s - pad_seconds, 0.0, dur_limit)
        pe = clamp(e + pad_seconds, 0.0, dur_limit)
        if pe <= ps + 0.03:
            continue
        if islands and ps <= islands[-1][1] + 0.03:
            islands[-1] = (islands[-1][0], max(islands[-1][1], pe))
        else:
            islands.append((round(ps, 4), round(pe, 4)))

    return islands


def _clip_intervals_to_span(
    intervals: list[tuple[float, float]],
    span_start: float,
    span_end: float,
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for s, e in intervals:
        cs = max(span_start, s)
        ce = min(span_end, e)
        if ce > cs + 0.03:
            out.append((cs, ce))
    return out


def _map_weighted_units_onto_intervals(
    weights: list[float],
    intervals: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Map N positive-weighted units sequentially onto piecewise voiced intervals."""
    if not weights or not intervals:
        return []

    total_w = max(1e-6, sum(weights))
    seg_durs = [max(1e-6, e - s) for s, e in intervals]
    total_dur = sum(seg_durs)

    # Piecewise-linear cumulative voiced time -> wall-clock timeline time
    cum_voiced: list[float] = [0.0]
    for d in seg_durs:
        cum_voiced.append(cum_voiced[-1] + d)

    def _voiced_to_time(v_pos: float) -> float:
        v = clamp(v_pos, 0.0, total_dur)
        for idx, (s, e) in enumerate(intervals):
            v0 = cum_voiced[idx]
            v1 = cum_voiced[idx + 1]
            if v <= v1 or idx == len(intervals) - 1:
                if v1 <= v0 + 1e-9:
                    return e
                return s + ((v - v0) / (v1 - v0)) * (e - s)
        return intervals[-1][1]

    spans: list[tuple[float, float]] = []
    acc_w = 0.0
    for w in weights:
        v_start = (acc_w / total_w) * total_dur
        acc_w += w
        v_end = (acc_w / total_w) * total_dur
        t_start = _voiced_to_time(v_start)
        t_end = _voiced_to_time(v_end)
        if t_end <= t_start + 0.02:
            t_end = min(intervals[-1][1], t_start + max(0.04, total_dur / max(1, len(weights))))
        spans.append((round(t_start, 3), round(max(t_start + 0.02, t_end), 3)))
    return spans


def _map_lines_onto_speech_islands(
    weights: list[float],
    intervals: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Map human script lines onto speech islands cleanly without straddling silence gaps."""
    if not weights or not intervals:
        return []

    # 1. Exact 1-to-1 line-to-island match when relative durations are reasonably compatible
    if len(weights) == len(intervals):
        total_w = max(1e-6, sum(weights))
        durs = [max(0.05, e - s) for s, e in intervals]
        total_d = max(1e-6, sum(durs))
        compatible = True
        for w, d in zip(weights, durs):
            w_frac = w / total_w
            d_frac = d / total_d
            ratio = max(w_frac / max(1e-6, d_frac), d_frac / max(1e-6, w_frac))
            if ratio > 2.5:
                compatible = False
                break
        if compatible:
            return [(round(s, 3), round(e, 3)) for s, e in intervals]

    # 2. General weighted mapping with silence-gap boundary snapping
    spans = _map_weighted_units_onto_intervals(weights, intervals)
    if len(intervals) <= 1 or len(spans) <= 1:
        return spans

    snapped: list[tuple[float, float]] = list(spans)
    for idx in range(len(snapped)):
        ls, le = snapped[idx]
        for i_idx in range(len(intervals) - 1):
            is0, ie0 = intervals[i_idx]
            is1, ie1 = intervals[i_idx + 1]
            if is0 <= ls < ie0 and le > is1 and (ie0 - ls) <= 0.25 and (ie0 - ls) < 0.30 * max(0.1, le - is1):
                ls = is1
                if idx > 0 and snapped[idx - 1][1] <= ie0 + 0.05:
                    snapped[idx - 1] = (snapped[idx - 1][0], round(ie0, 3))
                break
        snapped[idx] = (round(ls, 3), round(max(ls + 0.05, le), 3))
    return snapped


def _build_segment_with_words(
    line_text: str,
    seg_start: float,
    seg_end: float,
    voiced_intervals: list[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Distribute verbatim line tokens across `[seg_start, seg_end]` (and voiced islands if present)."""
    seg_s = round(max(0.0, seg_start), 3)
    seg_e = round(max(seg_s + 0.05, seg_end), 3)
    tok_objs = tokenize_verbatim_line(line_text)
    if not tok_objs:
        return {"start": seg_s, "end": seg_e, "text": line_text, "words": []}

    sub_intervals = _clip_intervals_to_span(voiced_intervals or [], seg_s, seg_e)
    if not sub_intervals:
        sub_intervals = [(seg_s, seg_e)]

    weights = [_visual_weight(t["word"]) for t in tok_objs]
    word_spans = _map_weighted_units_onto_intervals(weights, sub_intervals)

    words_out: list[dict[str, Any]] = []
    for idx, (tok, (ws, we)) in enumerate(zip(tok_objs, word_spans)):
        if words_out and ws < words_out[-1]["end"]:
            ws = words_out[-1]["end"]
        we = max(ws + 0.03, we)
        w_dict: dict[str, Any] = {
            "word": tok["word"],
            "start": round(ws, 3),
            "end": round(we, 3),
            "probability": 1.0,
        }
        if idx > 0 and tok.get("join_before", " ") != " ":
            w_dict["join_before"] = tok["join_before"]
        elif idx > 0:
            w_dict["join_before"] = " "
        words_out.append(w_dict)

    if words_out:
        seg_s = words_out[0]["start"]
        seg_e = max(seg_e, words_out[-1]["end"])
    return {
        "start": round(seg_s, 3),
        "end": round(seg_e, 3),
        "text": line_text,
        "words": words_out,
    }


def _align_with_vad_proportional(
    entries: list[dict[str, Any]],
    audio_path: Path | None,
    total_duration: float,
    timeline_segments: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Align parsed human lines across WAV speech islands (or proportional fallback if no WAV)."""
    islands: list[tuple[float, float]] = []
    if audio_path is not None and audio_path.is_file():
        islands = detect_speech_islands(
            wav_path=audio_path,
            timeline_segments=timeline_segments,
            total_duration=total_duration,
        )

    n = len(entries)
    if n == 0:
        return []

    # Resolve explicit [MM:SS] anchor groups so anchored lines pin boundaries while
    # unanchored spans distribute cleanly across the interval between anchors.
    has_any_anchor = any(e["anchor_start"] is not None for e in entries)
    if not has_any_anchor:
        active_spans = _clip_intervals_to_span(islands, 0.0, total_duration) or [(0.0, total_duration)]
        line_weights = [_visual_weight(e["text"]) for e in entries]
        line_spans = _map_lines_onto_speech_islands(line_weights, active_spans)
        segments = [
            _build_segment_with_words(entry["text"], ls, le, voiced_intervals=active_spans)
            for entry, (ls, le) in zip(entries, line_spans)
        ]
        return _enforce_monotonic_segments(segments, total_duration)

    # Partition entries into anchored blocks
    anchor_indices = [i for i, e in enumerate(entries) if e["anchor_start"] is not None]
    segments_out: list[dict[str, Any] | None] = [None] * n

    # 1. Leading unanchored lines before first anchor
    first_a = anchor_indices[0]
    if first_a > 0:
        first_t = clamp(float(entries[first_a]["anchor_start"]), 0.05, total_duration)
        sub_entries = entries[:first_a]
        sub_spans = _clip_intervals_to_span(islands, 0.0, first_t) or [(0.0, first_t)]
        weights = [_visual_weight(e["text"]) for e in sub_entries]
        for idx, (ls, le) in enumerate(_map_weighted_units_onto_intervals(weights, sub_spans)):
            segments_out[idx] = _build_segment_with_words(sub_entries[idx]["text"], ls, le, voiced_intervals=sub_spans)

    # 2. Each anchored block up to the next anchor (or end of clip)
    for pos, a_idx in enumerate(anchor_indices):
        next_a_idx = anchor_indices[pos + 1] if pos + 1 < len(anchor_indices) else n
        block_start = clamp(float(entries[a_idx]["anchor_start"]), 0.0, max(0.05, total_duration - 0.05))
        if pos + 1 < len(anchor_indices):
            block_end = clamp(
                float(entries[next_a_idx]["anchor_start"]),
                block_start + 0.08,
                total_duration,
            )
        else:
            block_end = max(block_start + 0.08, total_duration)

        explicit_end = entries[a_idx].get("anchor_end")
        block_entries = entries[a_idx:next_a_idx]

        if explicit_end is not None and len(block_entries) == 1:
            end_t = clamp(float(explicit_end), block_start + 0.05, total_duration)
            sub_spans = _clip_intervals_to_span(islands, block_start, end_t) or [(block_start, end_t)]
            segments_out[a_idx] = _build_segment_with_words(
                block_entries[0]["text"], block_start, end_t, voiced_intervals=sub_spans
            )
            continue

        if explicit_end is not None and len(block_entries) > 1:
            end_t = clamp(float(explicit_end), block_start + 0.05, block_end)
            sub_spans0 = _clip_intervals_to_span(islands, block_start, end_t) or [(block_start, end_t)]
            segments_out[a_idx] = _build_segment_with_words(
                block_entries[0]["text"], block_start, end_t, voiced_intervals=sub_spans0
            )
            rem_entries = block_entries[1:]
            rem_start = min(end_t, max(block_start, block_end - 0.05))
            rem_spans = _clip_intervals_to_span(islands, rem_start, block_end) or [(rem_start, block_end)]
            weights = [_visual_weight(e["text"]) for e in rem_entries]
            for offset, (ls, le) in enumerate(_map_weighted_units_onto_intervals(weights, rem_spans), start=1):
                segments_out[a_idx + offset] = _build_segment_with_words(
                    rem_entries[offset - 1]["text"], ls, le, voiced_intervals=rem_spans
                )
            continue

        sub_spans = _clip_intervals_to_span(islands, block_start, block_end) or [(block_start, block_end)]
        weights = [_visual_weight(e["text"]) for e in block_entries]
        for offset, (ls, le) in enumerate(_map_weighted_units_onto_intervals(weights, sub_spans)):
            if offset == 0:
                ls = block_start
            segments_out[a_idx + offset] = _build_segment_with_words(
                block_entries[offset]["text"], ls, le, voiced_intervals=sub_spans
            )

    final_segs = [s for s in segments_out if s is not None]
    return _enforce_monotonic_segments(final_segs, total_duration)


def _align_with_reference_words(
    entries: list[dict[str, Any]],
    reference_words: list[dict[str, Any]],
    total_duration: float,
) -> list[dict[str, Any]]:
    """Anchor verbatim human lines/tokens against existing Whisper ASR word timestamps."""
    valid_ref = [
        (clamp(float(w["start"]), 0.0, total_duration), clamp(float(w["end"]), 0.0, total_duration))
        for w in reference_words
        if float(w.get("end", 0.0)) > float(w.get("start", 0.0))
    ]
    if not valid_ref:
        return []
    valid_ref.sort(key=lambda item: item[0])

    # Merge contiguous ASR words into voiced intervals (splitting pauses > 0.28s)
    voiced: list[tuple[float, float]] = [valid_ref[0]]
    for s, e in valid_ref[1:]:
        if s - voiced[-1][1] <= 0.28:
            voiced[-1] = (voiced[-1][0], max(voiced[-1][1], e))
        else:
            voiced.append((s, e))

    line_weights = [_visual_weight(e["text"]) for e in entries]
    line_spans = _map_lines_onto_speech_islands(line_weights, voiced)
    segments = [
        _build_segment_with_words(entry["text"], ls, le, voiced_intervals=voiced)
        for entry, (ls, le) in zip(entries, line_spans)
    ]
    return _enforce_monotonic_segments(segments, total_duration)


def _align_with_stable_ts(
    entries: list[dict[str, Any]],
    audio_path: Path,
    total_duration: float,
    timeline_segments: list[dict[str, Any]] | None = None,
    logger: logging.Logger | None = None,
) -> list[dict[str, Any]] | None:
    """Attempt forced alignment via `stable_whisper` when installed, keeping human text 100% verbatim."""
    try:
        import stable_whisper  # type: ignore
    except ImportError:
        return None

    temp_wav: Path | None = None
    wav_to_align = audio_path
    try:
        src_dur = get_wav_duration(audio_path)
        if (
            timeline_segments
            and src_dur is not None
            and total_duration > 0
            and src_dur > total_duration + 1.0
        ):
            fd, tmp_name = tempfile.mkstemp(prefix="hitl_align_", suffix=".wav")
            os.close(fd)
            temp_wav = Path(tmp_name)
            extracted = extract_clip_timeline_wav(audio_path, timeline_segments, temp_wav, total_duration)
            if extracted is not None:
                wav_to_align = extracted

        model_name = os.environ.get("STABLE_TS_MODEL", "base")
        loader = getattr(stable_whisper, "load_model", None) or getattr(stable_whisper, "load_faster_whisper", None)
        if loader is None:
            return None
        model = loader(model_name)
        full_text = "\n".join(e["text"] for e in entries)
        result = model.align(str(wav_to_align), full_text, language="th")

        aligned_words: list[dict[str, Any]] = []
        raw_segs = getattr(result, "segments", None) or []
        for seg in raw_segs:
            for w in getattr(seg, "words", None) or []:
                ws = float(getattr(w, "start", 0.0))
                we = float(getattr(w, "end", ws))
                if we > ws:
                    aligned_words.append(
                        {
                            "word": str(getattr(w, "word", "")).strip(),
                            "start": clamp(ws, 0.0, total_duration),
                            "end": clamp(we, 0.0, total_duration),
                        }
                    )

        if not aligned_words:
            return None

        # Map stable_ts word timestamps strictly onto verbatim human lines & tokens
        return _map_aligned_words_to_verbatim_entries(entries, aligned_words, total_duration)
    except Exception as exc:
        if logger:
            logger.warning("stable_ts alignment failed (%s); falling back to vad_proportional.", exc)
        return None
    finally:
        if temp_wav is not None:
            try:
                temp_wav.unlink(missing_ok=True)
            except OSError:
                pass


def _map_aligned_words_to_verbatim_entries(
    entries: list[dict[str, Any]],
    aligned_words: list[dict[str, Any]],
    total_duration: float,
) -> list[dict[str, Any]]:
    """Project external word timestamps onto verbatim human entries without altering human text."""
    tokenized_lines = [tokenize_verbatim_line(e["text"]) for e in entries]
    flat_human = [tok for line_toks in tokenized_lines for tok in line_toks]
    if not flat_human or not aligned_words:
        return []

    # If token counts match, direct 1-to-1 projection; otherwise use voiced spans from aligned_words
    if len(flat_human) == len(aligned_words):
        segments: list[dict[str, Any]] = []
        cursor = 0
        for entry, line_toks in zip(entries, tokenized_lines):
            w_out: list[dict[str, Any]] = []
            for idx, tok in enumerate(line_toks):
                aw = aligned_words[cursor]
                cursor += 1
                w_dict: dict[str, Any] = {
                    "word": tok["word"],
                    "start": round(clamp(float(aw["start"]), 0.0, total_duration), 3),
                    "end": round(clamp(float(aw["end"]), 0.0, total_duration), 3),
                    "probability": 1.0,
                }
                if idx > 0:
                    w_dict["join_before"] = tok.get("join_before", " ")
                w_out.append(w_dict)
            if w_out:
                segments.append(
                    {
                        "start": w_out[0]["start"],
                        "end": max(w_out[0]["start"] + 0.05, w_out[-1]["end"]),
                        "text": entry["text"],
                        "words": w_out,
                    }
                )
        return _enforce_monotonic_segments(segments, total_duration)

    return _align_with_reference_words(entries, aligned_words, total_duration)


def _enforce_monotonic_segments(
    segments: list[dict[str, Any]],
    total_duration: float,
) -> list[dict[str, Any]]:
    """Ensure every segment and word has monotonic non-overlapping bounds inside [0, total_duration]."""
    if not segments:
        return []

    dur = max(0.1, float(total_duration))
    prev_end = 0.0
    cleaned: list[dict[str, Any]] = []
    for seg in segments:
        s_start = clamp(float(seg["start"]), prev_end, max(0.0, dur - 0.04))
        s_end = clamp(float(seg["end"]), s_start + 0.04, dur)
        words = seg.get("words") or []
        fixed_words: list[dict[str, Any]] = []
        w_prev = s_start
        for idx, w in enumerate(words):
            rem = len(words) - idx
            min_step = min(0.03, max(0.005, (s_end - w_prev) / max(1, rem)))
            ws = clamp(float(w["start"]), w_prev, max(w_prev, s_end - rem * min_step))
            we = clamp(float(w["end"]), ws + min_step, s_end)
            if idx == len(words) - 1:
                we = max(we, s_end)
            w_item = {
                "word": str(w["word"]),
                "start": round(ws, 3),
                "end": round(we, 3),
                "probability": 1.0,
            }
            if "join_before" in w:
                w_item["join_before"] = w["join_before"]
            fixed_words.append(w_item)
            w_prev = we

        if fixed_words:
            s_start = fixed_words[0]["start"]
            s_end = max(s_end, fixed_words[-1]["end"])
        prev_end = s_end
        cleaned.append(
            {
                "start": round(s_start, 3),
                "end": round(s_end, 3),
                "text": str(seg["text"]),
                "words": fixed_words,
            }
        )
    return cleaned


def align_human_script(
    script_text: str,
    audio_path: Path | None,
    total_duration: float,
    timeline_segments: list[dict[str, Any]] | None = None,
    backend: str = "auto",
    logger: logging.Logger | None = None,
    reference_words: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Align 100%-verbatim human-typed Thai+English script onto clip timeline coordinates.

    Args:
        script_text: Human-typed lines (plain text or optional `[MM:SS]`/`[SS.s]` anchors).
        audio_path: Clip mic WAV (`clip_mic.wav`) or full-stream `mic_wav_path` (sliced via `timeline_segments`).
        total_duration: Total output clip duration in seconds.
        timeline_segments: Optional Step 3 timeline segment mappings for slicing a full-stream WAV.
        backend: "auto" | "stable_ts" | "whisper" | "vad_proportional".
        logger: Optional logger instance.
        reference_words: Optional existing ASR word timestamps used by the "whisper" backend.

    Returns:
        List of timeline-relative segments:
        `[{"start": float, "end": float, "text": str, "words": [{"word": str, "start": float, "end": float, "probability": 1.0}]}]`
    """
    entries = parse_human_script(script_text)
    if not entries:
        return []

    audio_file = Path(audio_path) if audio_path is not None else None
    if audio_file is not None and not audio_file.is_file():
        audio_file = None

    eff_duration = float(total_duration or 0.0)
    if eff_duration <= 0.0:
        if audio_file is not None:
            wav_dur = get_wav_duration(audio_file)
            if wav_dur and wav_dur > 0:
                eff_duration = wav_dur
        if eff_duration <= 0.0:
            total_chars = sum(_visual_weight(e["text"]) for e in entries)
            eff_duration = max(1.0, round(total_chars * 0.14, 3))

    chosen = str(backend or "auto").strip().lower()
    if chosen not in {"auto", "stable_ts", "whisper", "vad_proportional"}:
        if logger:
            logger.warning("Unknown aligner backend %r; defaulting to 'auto'.", backend)
        chosen = "auto"

    # 1. stable_ts backend (or auto first choice)
    if chosen in {"auto", "stable_ts"} and audio_file is not None:
        res = _align_with_stable_ts(
            entries=entries,
            audio_path=audio_file,
            total_duration=eff_duration,
            timeline_segments=timeline_segments,
            logger=logger,
        )
        if res:
            if logger:
                logger.info("Aligned %d human subtitle lines using stable_ts.", len(res))
            return res
        if chosen == "stable_ts" and logger:
            logger.warning("stable_ts unavailable; falling back to vad_proportional.")

    # 2. whisper reference-word backend
    if chosen == "whisper" and reference_words:
        res = _align_with_reference_words(
            entries=entries,
            reference_words=reference_words,
            total_duration=eff_duration,
        )
        if res:
            if logger:
                logger.info("Aligned %d human subtitle lines using whisper word anchors.", len(res))
            return res

    # 3. vad_proportional backend (always works offline with or without WAV)
    res = _align_with_vad_proportional(
        entries=entries,
        audio_path=audio_file,
        total_duration=eff_duration,
        timeline_segments=timeline_segments,
    )
    if logger:
        logger.info(
            "Aligned %d human subtitle lines using vad_proportional (audio=%s).",
            len(res),
            audio_file.name if audio_file else "none",
        )
    return res
