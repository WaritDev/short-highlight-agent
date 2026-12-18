"""Step 3: DaVinci Resolve FCPXML 1.9 & Subtitle (.srt / .ass) Exporter.

Builds an editable package per curated highlight clip inside Resolve_Imports/<date>_<clip_id>/:
  - <date>_<clip_id>.fcpxml  (1080x1920 60fps, jump-cut silences > 0.35s, V1 Gameplay + V2 Webcam,
                              [HOOK] / [ZOOM_IN] / [SFX_HIT] markers, linked to raw Windows video)
  - subtitles.srt            (corrected Thai captions synced to jump-cut + teaser output timeline)
  - subtitles.ass            (styled karaoke/word-pop ASS subtitles inside TikTok/Shorts safe zone)
  - preview_burn.ass         (ASS subtitles + top hook banner for Step 4 MP4 preview burn-in)
  - clip_package.json        (timeline plan, markers, hooks, captions, paths for Step 4 & Telegram)
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
import unicodedata
import uuid
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path
from typing import Any

from pipeline_utils import clamp, load_config, setup_logger, to_windows_file_uri


def quantize_seconds(seconds: float, fps: int = 60) -> float:
    """Snap a timestamp in seconds to the nearest integer frame boundary."""
    frames = max(0, int(round(seconds * fps)))
    return frames / float(fps)


def format_fcpxml_time(seconds: float, fps: int = 60) -> str:
    """Format seconds as an exact frame-aligned rational time string for FCPXML (e.g. '150/60s')."""
    frames = max(0, int(round(seconds * fps)))
    if frames == 0:
        return "0s"
    frac = Fraction(frames, fps)
    if frac.denominator == 1:
        return f"{frac.numerator}s"
    return f"{frac.numerator}/{frac.denominator}s"


def _collect_active_intervals(
    clip: dict[str, Any],
    transcript_segments: list[dict[str, Any]],
    silence_threshold: float,
    speech_pad: float,
    fps: int,
    min_keep_seconds: float = 1.5,
    game_active_intervals: list[Any] | None = None,
    game_spikes: list[dict[str, Any]] | None = None,
    action_silence_threshold: float = 5.5,
) -> list[tuple[float, float]]:
    """Compute keep-intervals within [start_time, end_time], preserving speech, game/Discord action, and markers."""
    clip_start = float(clip["start_time"])
    clip_end = float(clip["end_time"])

    raw_spans: list[tuple[float, float]] = []
    # Use full Whisper segment spans so intra-sentence breathing pauses are never chopped
    for seg in transcript_segments:
        if seg["end"] <= clip_start or seg["start"] >= clip_end:
            continue
        ss = clamp(float(seg["start"]), clip_start, clip_end)
        se = clamp(float(seg["end"]), clip_start, clip_end)
        if se > ss:
            raw_spans.append((ss, se))

    # Fallback to LLM corrected_segments if Whisper segments weren't supplied
    if not raw_spans:
        for seg in clip.get("corrected_segments") or []:
            ss = clamp(float(seg["start"]), clip_start, clip_end)
            se = clamp(float(seg["end"]), clip_start, clip_end)
            if se > ss:
                raw_spans.append((ss, se))

    # Preserve silent-mic gameplay & Discord teammate audio intervals from Track 3
    has_game_activity = False
    for item in game_active_intervals or []:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        gs, ge = float(item[0]), float(item[1])
        if ge <= clip_start or gs >= clip_end:
            continue
        cs = clamp(gs, clip_start, clip_end)
        ce = clamp(ge, clip_start, clip_end)
        if ce > cs:
            raw_spans.append((cs, ce))
            has_game_activity = True

    for sp in game_spikes or []:
        if not isinstance(sp, dict) or sp.get("time") is None:
            continue
        st = float(sp["time"])
        if st < clip_start - 1.5 or st > clip_end + 1.5:
            continue
        cs = clamp(st - 2.0, clip_start, clip_end)
        ce = clamp(st + 1.5, clip_start, clip_end)
        if ce > cs:
            raw_spans.append((cs, ce))
            has_game_activity = True

    # Preserve moments around edit_markers (e.g. silent facial reactions / SFX hits) & OBS manual markers
    for mk in clip.get("edit_markers") or []:
        ts = clamp(float(mk["timestamp"]), clip_start, clip_end)
        raw_spans.append((max(clip_start, ts - 0.65), min(clip_end, ts + 0.65)))
    for mk in clip.get("obs_markers") or []:
        if isinstance(mk, dict) and mk.get("time") is not None:
            ts = clamp(float(mk["time"]), clip_start, clip_end)
            raw_spans.append((max(clip_start, ts - 3.0), min(clip_end, ts + 2.0)))

    if not raw_spans:
        return [(quantize_seconds(clip_start, fps), quantize_seconds(clip_end, fps))]

    # Manual-marker clutches & active Track 3 gunfights keep tactical 2-5s peeks unbroken
    effective_silence = (
        max(silence_threshold, action_silence_threshold)
        if (clip.get("force_include") or has_game_activity)
        else silence_threshold
    )

    padded = sorted(
        (max(clip_start, s - speech_pad), min(clip_end, e + speech_pad))
        for s, e in raw_spans
    )

    merged: list[list[float]] = [[padded[0][0], padded[0][1]]]
    for s, e in padded[1:]:
        if (s - merged[-1][1]) <= effective_silence:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])

    # Avoid choppy short fragments by expanding or bridging slices < min_keep_seconds
    smoothed: list[list[float]] = []
    for s, e in merged:
        if (e - s) < min_keep_seconds:
            extra = (min_keep_seconds - (e - s)) / 2.0
            s = max(clip_start, s - extra)
            e = min(clip_end, e + extra)
        if smoothed and (s - smoothed[-1][1]) <= max(0.35, effective_silence * 0.5):
            smoothed[-1][1] = max(smoothed[-1][1], e)
        else:
            smoothed.append([s, e])

    # Quantize to frames and drop degenerate/zero-frame slices
    quantized: list[tuple[float, float]] = []
    min_frame_dur = 1.0 / float(fps)
    for s, e in smoothed:
        qs = quantize_seconds(s, fps)
        qe = quantize_seconds(e, fps)
        if qe - qs >= min_frame_dur * 3:
            if quantized and qs <= quantized[-1][1]:
                quantized[-1] = (quantized[-1][0], max(quantized[-1][1], qe))
            else:
                quantized.append((qs, qe))

    return quantized or [(quantize_seconds(clip_start, fps), quantize_seconds(clip_end, fps))]


def _map_source_to_timeline(
    source_ts: float,
    timeline_segments: list[dict[str, Any]],
) -> float:
    """Map a raw video source timestamp to its exact position on the output timeline."""
    main_segs = [seg for seg in timeline_segments if not seg["is_teaser"]]
    if not main_segs:
        return 0.0

    for seg in main_segs:
        if seg["source_start"] <= source_ts <= seg["source_end"]:
            return round(seg["timeline_start"] + (source_ts - seg["source_start"]), 4)

    # Snap to nearest boundary if the source timestamp fell inside a cut silence
    best_seg = min(
        main_segs,
        key=lambda seg: min(abs(source_ts - seg["source_start"]), abs(source_ts - seg["source_end"])),
    )
    if source_ts < best_seg["source_start"]:
        return float(best_seg["timeline_start"])
    return float(best_seg["timeline_end"])


def _merge_thai_combining_tokens(tokens: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prevent splitting Thai combining vowels/tone marks across ASS karaoke override tags."""
    merged: list[dict[str, Any]] = []
    for tok in tokens:
        text = tok["text"]
        if not text:
            continue
        first_char = text.lstrip()[0] if text.lstrip() else ""
        if merged and first_char and unicodedata.category(first_char) in {"Mn", "Mc"}:
            merged[-1]["text"] += text
            merged[-1]["end"] = max(merged[-1]["end"], tok["end"])
        else:
            merged.append(dict(tok))
    return merged


def _coalesce_short_words(tokens: list[dict[str, Any]], min_dur: float = 0.14) -> list[dict[str, Any]]:
    """Group micro-duration syllable tokens cleanly while keeping multi-word karaoke cues animated."""
    if not tokens or len(tokens) <= 2:
        return [dict(tok) for tok in tokens]
    coalesced: list[dict[str, Any]] = []
    for tok in tokens:
        if (
            coalesced
            and (coalesced[-1]["end"] - coalesced[-1]["start"]) < min_dur
            and len(tokens) - len(coalesced) >= 1
        ):
            sep = tok.get("join_before", "" if (not tok["text"].isascii() or not coalesced[-1]["text"].isascii()) else " ")
            coalesced[-1]["text"] = f"{coalesced[-1]['text']}{sep}{tok['text']}".strip()
            coalesced[-1]["end"] = max(coalesced[-1]["end"], tok["end"])
        else:
            coalesced.append(dict(tok))
    return coalesced


_THAI_LEADING_VOWELS = set("\u0E40\u0E41\u0E42\u0E43\u0E44")  # เ แ โ ใ ไ
_THAI_TRAILING_MARKS = set("\u0E30\u0E31\u0E32\u0E33\u0E34\u0E35\u0E36\u0E37\u0E38\u0E39\u0E3A\u0E45\u0E46\u0E2F")


def _segment_thai_clusters(token: str) -> list[str]:
    """Split a space-less Thai/mixed string into indivisible grapheme-safe orthographic units."""
    units: list[str] = []
    i = 0
    n = len(token)
    while i < n:
        buf = token[i]
        i += 1
        # Leading vowels (เ แ โ ใ ไ) must stay bound to the following base consonant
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


def _tokenize_phrase_chunks(
    text: str,
    min_split_vis: float = 6.5,
    target_beats: int | None = None,
) -> list[dict[str, str]]:
    """Tokenize Thai/English phrase into display beats for uniform karaoke animation without bogus spaces."""
    raw_tokens = text.split()
    out: list[dict[str, str]] = []
    for raw_idx, raw_tok in enumerate(raw_tokens):
        join_before = " " if raw_idx > 0 else ""
        vis_len = _visual_char_len(raw_tok)
        has_thai = any("\u0E01" <= ch <= "\u0E5B" for ch in raw_tok)
        if has_thai and vis_len >= min_split_vis:
            units = _segment_thai_clusters(raw_tok)
            if len(units) >= 3:
                est_beats = int(round(vis_len / 4.8))
                desired = target_beats if (target_beats and target_beats >= 2 and len(raw_tokens) == 1) else est_beats
                n_beats = max(2, min(len(units) // 2, max(2, desired)))
                if n_beats >= 2:
                    base_sz, rem = divmod(len(units), n_beats)
                    cursor = 0
                    for b in range(n_beats):
                        take = base_sz + (1 if b < rem else 0)
                        piece = "".join(units[cursor : cursor + take])
                        cursor += take
                        if piece:
                            out.append({"text": piece, "join_before": join_before if b == 0 else ""})
                    continue
        out.append({"text": raw_tok, "join_before": join_before})
    return out


def _align_phrase_tokens_to_span(
    text: str,
    c_start: float,
    c_end: float,
    whisper_words: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Align tokenized Thai+English phrase chunks cleanly onto [c_start, c_end] with word timestamps."""
    whisper_words = whisper_words or []
    raw_tokens = text.split()
    if not raw_tokens:
        return []

    if len(raw_tokens) == len(whisper_words) and whisper_words:
        aligned: list[dict[str, Any]] = []
        for raw_idx, (raw_tok, w) in enumerate(zip(raw_tokens, whisper_words)):
            sub_chunks = _tokenize_phrase_chunks(raw_tok)
            base_join = " " if raw_idx > 0 else ""
            if len(sub_chunks) == 1:
                aligned.append(
                    {
                        "start": float(w["start"]),
                        "end": float(w["end"]),
                        "text": sub_chunks[0]["text"],
                        "join_before": base_join,
                    }
                )
            else:
                weights = [max(0.8, _visual_char_len(ch["text"])) for ch in sub_chunks]
                total_w = max(1.0, sum(weights))
                ws, we = float(w["start"]), float(w["end"])
                span = max(0.08, we - ws)
                cur = ws
                for sc_idx, (ch, wt) in enumerate(zip(sub_chunks, weights)):
                    dur = span * (wt / total_w)
                    aligned.append(
                        {
                            "start": cur,
                            "end": cur + dur,
                            "text": ch["text"],
                            "join_before": base_join if sc_idx == 0 else "",
                        }
                    )
                    cur += dur
        return aligned

    chunks = _tokenize_phrase_chunks(text, target_beats=len(whisper_words) or None)
    if len(chunks) == 1:
        return [{"start": c_start, "end": c_end, "text": chunks[0]["text"], "join_before": chunks[0]["join_before"]}]

    weights = [max(0.8, _visual_char_len(ch["text"])) for ch in chunks]
    total_w = max(1.0, sum(weights))
    span = max(0.08, c_end - c_start)
    cursor = c_start
    aligned = []
    for ch, wt in zip(chunks, weights):
        dur = span * (wt / total_w)
        aligned.append(
            {
                "start": cursor,
                "end": cursor + dur,
                "text": ch["text"],
                "join_before": ch["join_before"],
            }
        )
        cursor += dur
    return aligned


def _join_phrase_tokens(tokens: list[dict[str, Any]]) -> str:
    """Reconstruct natural cue text respecting explicit spaces vs intra-word Thai beat splits."""
    parts: list[str] = []
    for i, tok in enumerate(tokens):
        if i > 0:
            parts.append(str(tok.get("join_before", " ")))
        parts.append(str(tok["text"]))
    return "".join(parts).strip()


def _normalize_mixed_thai_english(text: str) -> str:
    """Normalize Unicode to NFC and ensure clean spacing at Thai <-> English word boundaries."""
    cleaned = unicodedata.normalize("NFC", text or "").strip()
    if not cleaned:
        return ""
    cleaned = re.sub(r"([\u0E01-\u0E5B])([A-Za-z])", r"\1 \2", cleaned)
    cleaned = re.sub(r"([A-Za-z])([\u0E01-\u0E5B])", r"\1 \2", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _visual_char_len(text: str) -> float:
    """Measure approximate display width, ignoring zero-width Thai combining marks."""
    width = 0.0
    for ch in text:
        cat = unicodedata.category(ch)
        if cat in {"Mn", "Mc", "Cf"}:
            continue
        if ch.isspace() or ch in ",.;:!?'-/|()[]":
            width += 0.55
        elif cat == "So" or ord(ch) >= 0x1F300:
            width += 1.45
        else:
            width += 1.0
    return width


def _is_noise_thai_char(text: str) -> bool:
    """Detect stray single-character Thai breath/vowel artifacts from Whisper."""
    stripped = text.strip()
    if not stripped or stripped.isascii():
        return False
    if len(stripped) == 1 and stripped not in {"ก็", "ณ"}:
        return True
    return all(unicodedata.category(ch) in {"Mn", "Mc"} for ch in stripped)


def _build_timeline_subtitles(
    clip: dict[str, Any],
    timeline_segments: list[dict[str, Any]],
    transcript_segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build synchronized word-level subtitle phrases in output timeline coordinates."""
    # Collect Whisper words mapped onto each timeline segment (including teaser cold open)
    mapped_words: list[dict[str, Any]] = []
    all_whisper_words: list[dict[str, Any]] = []
    for seg in transcript_segments:
        for w in seg.get("words") or []:
            all_whisper_words.append(
                {
                    "start": float(w["start"]),
                    "end": float(w["end"]),
                    "text": str(w["word"]).strip(),
                }
            )

    for tseg in timeline_segments:
        ss = tseg["source_start"]
        se = tseg["source_end"]
        tl_offset = tseg["timeline_start"] - ss
        seg_words: list[dict[str, Any]] = []
        for w in all_whisper_words:
            if w["end"] > ss and w["start"] < se and w["text"]:
                ws = max(ss, w["start"]) + tl_offset
                we = min(se, w["end"]) + tl_offset
                if we > ws:
                    seg_words.append({"start": ws, "end": we, "text": w["text"], "is_teaser": tseg["is_teaser"]})
        mapped_words.extend(_merge_thai_combining_tokens(seg_words))

    phrases: list[dict[str, Any]] = []

    # Teaser phrase: apply the exact same Thai/English beat tokenization & karaoke alignment as main cues
    teaser_seg = next((ts for ts in timeline_segments if ts.get("is_teaser")), None)
    if teaser_seg is not None:
        ts_src_s = float(teaser_seg["source_start"])
        ts_src_e = float(teaser_seg["source_end"])
        ts_dur = float(teaser_seg["timeline_end"])
        overlapping_cues = [
            str(seg.get("text", "")).strip()
            for seg in (clip.get("corrected_segments") or transcript_segments)
            if float(seg["end"]) > ts_src_s + 0.15 and float(seg["start"]) < ts_src_e - 0.15 and str(seg.get("text", "")).strip()
        ]
        if overlapping_cues:
            teaser_line = _normalize_mixed_thai_english(" ".join(overlapping_cues))
            if 3 <= _visual_char_len(teaser_line) <= 30:
                teaser_whisper = [
                    w for w in mapped_words if w.get("is_teaser")
                ]
                teaser_aligned = _align_phrase_tokens_to_span(
                    teaser_line,
                    0.0,
                    round(ts_dur, 3),
                    whisper_words=teaser_whisper,
                )
                for item in teaser_aligned:
                    item["is_teaser"] = True
                if teaser_aligned:
                    phrases.append(
                        {
                            "start": 0.0,
                            "end": round(ts_dur, 3),
                            "text": teaser_line,
                            "words": teaser_aligned,
                        }
                    )

    main_words = [w for w in mapped_words if not w.get("is_teaser")]
    corrected_segs = clip.get("corrected_segments") or []

    def _emit_phrase(bucket: list[dict[str, Any]]) -> None:
        if not bucket:
            return
        # Ensure strict monotonic non-overlapping token timestamps inside the phrase
        fixed_words: list[dict[str, Any]] = []
        for idx_b, item in enumerate(bucket):
            w = dict(item)
            if idx_b == 0:
                w["join_before"] = ""
            if fixed_words and w["start"] < fixed_words[-1]["end"]:
                w["start"] = fixed_words[-1]["end"]
            if w["end"] <= w["start"] + 0.04:
                w["end"] = w["start"] + 0.08
            fixed_words.append(w)
        phrases.append(
            {
                "start": round(fixed_words[0]["start"], 3),
                "end": round(fixed_words[-1]["end"], 3),
                "text": _join_phrase_tokens(fixed_words),
                "words": fixed_words,
            }
        )

    if corrected_segs:
        for cseg in corrected_segs:
            c_start = _map_source_to_timeline(float(cseg["start"]), timeline_segments)
            c_end = _map_source_to_timeline(float(cseg["end"]), timeline_segments)
            if c_end <= c_start + 0.08:
                continue
            c_text = _normalize_mixed_thai_english(str(cseg["text"]))
            if not c_text or _is_noise_thai_char(c_text):
                continue

            overlapping_words = [
                w for w in main_words if w["end"] > c_start - 0.04 and w["start"] < c_end + 0.04
            ]
            if overlapping_words:
                # Clamp cue strictly to actual spoken word boundaries (never show during pre-speech silence)
                c_start = max(c_start, overlapping_words[0]["start"])
                c_end = min(c_end, overlapping_words[-1]["end"])
                if c_end <= c_start + 0.08:
                    continue

            aligned = _align_phrase_tokens_to_span(c_text, c_start, c_end, whisper_words=overlapping_words)
            if not aligned:
                continue

            aligned = _coalesce_short_words(_merge_thai_combining_tokens(aligned))
            # Chunk into clean 1-2 line 9:16 subtitle bursts (<= 24 visual chars, <= 5 tokens)
            bucket: list[dict[str, Any]] = []
            bucket_vis = 0.0
            for item in aligned:
                item_vis = _visual_char_len(item["text"])
                if bucket and (bucket_vis + item_vis > 24.0 or len(bucket) >= 5):
                    _emit_phrase(bucket)
                    bucket = []
                    bucket_vis = 0.0
                bucket.append(item)
                sep_vis = 0.6 if (len(bucket) > 1 and item.get("join_before", " ") == " ") else 0.0
                bucket_vis += item_vis + sep_vis
            _emit_phrase(bucket)
    elif main_words:
        bucket = []
        bucket_vis = 0.0
        for item in main_words:
            item_vis = _visual_char_len(item["text"])
            if bucket and (bucket_vis + item_vis > 28.0 or len(bucket) >= 5):
                _emit_phrase(bucket)
                bucket = []
                bucket_vis = 0.0
            bucket.append(item)
            bucket_vis += item_vis + 0.6
        _emit_phrase(bucket)

    # Bridge tiny inter-phrase gaps (<= 0.12s) and prevent overlap so captions never flicker
    for idx in range(len(phrases) - 1):
        curr = phrases[idx]
        nxt = phrases[idx + 1]
        gap = nxt["start"] - curr["end"]
        if gap < 0 or 0 < gap <= 0.12:
            curr["end"] = nxt["start"]
            if curr["words"]:
                curr["words"][-1]["end"] = nxt["start"]

    return phrases


def build_timeline_plan(
    clip: dict[str, Any],
    transcript_segments: list[dict[str, Any]],
    resolve_cfg: dict[str, Any],
    game_active_intervals: list[Any] | None = None,
    game_spikes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the complete frame-quantized timeline edit plan (teaser + jump-cuts + markers + subs)."""
    fps = int(resolve_cfg.get("fps", 60))
    silence_threshold = float(resolve_cfg.get("silence_cut_threshold_seconds", 1.5))
    action_silence_threshold = float(resolve_cfg.get("action_silence_threshold_seconds", 5.5))
    speech_pad = float(resolve_cfg.get("speech_pad_seconds", 0.25))
    min_keep = float(resolve_cfg.get("min_keep_segment_seconds", 1.5))
    enable_teaser = bool(resolve_cfg.get("enable_teaser_cold_open", True))

    keep_intervals = _collect_active_intervals(
        clip=clip,
        transcript_segments=transcript_segments,
        silence_threshold=silence_threshold,
        speech_pad=speech_pad,
        fps=fps,
        min_keep_seconds=min_keep,
        game_active_intervals=game_active_intervals,
        game_spikes=game_spikes,
        action_silence_threshold=action_silence_threshold,
    )

    timeline_segments: list[dict[str, Any]] = []
    cursor = 0.0

    teaser = clip.get("teaser_segment") or {}
    if enable_teaser and teaser.get("start") is not None and teaser.get("end") is not None:
        t_start = quantize_seconds(float(teaser["start"]), fps)
        t_end = quantize_seconds(float(teaser["end"]), fps)
        if t_end - t_start >= 0.5:
            t_dur = round(t_end - t_start, 6)
            timeline_segments.append(
                {
                    "source_start": t_start,
                    "source_end": t_end,
                    "duration": t_dur,
                    "timeline_start": 0.0,
                    "timeline_end": t_dur,
                    "is_teaser": True,
                }
            )
            cursor = quantize_seconds(t_dur, fps)

    for s_start, s_end in keep_intervals:
        dur = round(s_end - s_start, 6)
        if dur <= 0:
            continue
        tl_start = cursor
        tl_end = quantize_seconds(cursor + dur, fps)
        timeline_segments.append(
            {
                "source_start": s_start,
                "source_end": s_end,
                "duration": round(tl_end - tl_start, 6),
                "timeline_start": tl_start,
                "timeline_end": tl_end,
                "is_teaser": False,
            }
        )
        cursor = tl_end

    # Map markers cleanly onto timeline coordinates
    hooks = clip.get("hook_options") or ["Highlight"]
    timeline_markers: list[dict[str, Any]] = [
        {
            "timeline_time": 0.0,
            "source_time": timeline_segments[0]["source_start"] if timeline_segments else float(clip["start_time"]),
            "label": "[HOOK]",
            "note": hooks[0],
        }
    ]
    for mk in clip.get("edit_markers") or []:
        mk_type = str(mk.get("type", "")).upper()
        if "ZOOM" in mk_type:
            tag = "[ZOOM_IN]"
        elif "SFX" in mk_type:
            tag = "[SFX_HIT]"
        else:
            tag = f"[{mk_type or 'EDIT'}]"

        src_ts = float(mk.get("timestamp", clip["start_time"]))
        tl_ts = _map_source_to_timeline(src_ts, timeline_segments)
        timeline_markers.append(
            {
                "timeline_time": round(tl_ts, 3),
                "source_time": round(src_ts, 3),
                "label": tag,
                "note": str(mk.get("note", "")).strip(),
            }
        )

    subtitles = _build_timeline_subtitles(clip, timeline_segments, transcript_segments)

    return {
        "clip_id": clip["clip_id"],
        "fps": fps,
        "total_duration": round(cursor, 6),
        "timeline_segments": timeline_segments,
        "timeline_markers": timeline_markers,
        "subtitles": subtitles,
        "hook_title": hooks[0],
    }


def _format_srt_ts(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    h, rem = divmod(ms_total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _format_ass_ts(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    h, rem = divmod(cs_total, 360_000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", r"\{").replace("}", r"\}")


def generate_srt_content(subtitles: list[dict[str, Any]]) -> str:
    """Format subtitle cues into standard UTF-8 SubRip (.srt)."""
    blocks: list[str] = []
    for idx, cue in enumerate(subtitles, start=1):
        start_s = _format_srt_ts(float(cue["start"]))
        end_s = _format_srt_ts(max(float(cue["start"]) + 0.1, float(cue["end"])))
        blocks.append(f"{idx}\n{start_s} --> {end_s}\n{cue['text']}\n")
    return "\n".join(blocks)


def _format_ass_cs(cs_total: int) -> str:
    cs_total = max(0, cs_total)
    h, rem = divmod(cs_total, 360_000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _choose_line_break_index(words: list[dict[str, Any]], max_single_line_vis: float = 20.0) -> int | None:
    """Return token split index for a balanced 2-line ASS wrap (preferring explicit spaces), or None for 1 line."""
    if len(words) < 2:
        return None
    sep_widths = [0.55 if words[i + 1].get("join_before", " ") == " " else 0.0 for i in range(len(words) - 1)]
    total_vis = sum(_visual_char_len(str(w["text"])) for w in words) + sum(sep_widths)
    if total_vis <= max_single_line_vis:
        return None

    has_space_breaks = any(words[i + 1].get("join_before", " ") == " " for i in range(len(words) - 1))
    best_idx = None
    best_diff = float("inf")
    prefix = 0.0
    for i in range(len(words) - 1):
        prefix += _visual_char_len(str(words[i]["text"])) + (sep_widths[i - 1] if i > 0 else 0.0)
        suffix = total_vis - prefix - sep_widths[i]
        is_space_boundary = words[i + 1].get("join_before", " ") == " "
        if has_space_breaks and not is_space_boundary:
            continue
        diff = abs(prefix - suffix)
        if diff < best_diff:
            best_diff = diff
            best_idx = i + 1
    return best_idx


def _wrap_single_cue_text(text: str, max_single_line_vis: float = 20.0) -> str:
    """Insert a balanced ASS \\N line break into a single-event phrase when wider than 1 line."""
    tokens = text.split()
    if len(tokens) < 2 or _visual_char_len(text) <= max_single_line_vis:
        return _escape_ass_text(text)
    word_objs = [{"text": t} for t in tokens]
    break_idx = _choose_line_break_index(word_objs, max_single_line_vis=max_single_line_vis)
    if break_idx is None:
        return _escape_ass_text(text)
    left = " ".join(_escape_ass_text(t) for t in tokens[:break_idx])
    right = " ".join(_escape_ass_text(t) for t in tokens[break_idx:])
    return f"{left}\\N{right}"


def _phrase_pop_tags(offset_ms: int, is_first: bool, is_last: bool, fade_out: bool) -> str:
    """Return uniform line-level ASS pop-in & fade tags continuous across word sub-events."""
    parts: list[str] = []
    if is_first and is_last:
        parts.append(rf"\fad(45,{45 if fade_out else 0})")
    elif is_first:
        parts.append(r"\fad(45,0)")
    elif is_last and fade_out:
        parts.append(r"\fad(0,45)")

    if offset_ms <= 0:
        parts.append(r"\fscx86\fscy86\t(0,85,\fscx106\fscy106)\t(85,160,\fscx100\fscy100)")
    elif offset_ms < 85:
        s0 = int(round(86 + 20 * (offset_ms / 85.0)))
        t1 = max(10, 85 - offset_ms)
        t2 = max(t1 + 10, 160 - offset_ms)
        parts.append(rf"\fscx{s0}\fscy{s0}\t(0,{t1},\fscx106\fscy106)\t({t1},{t2},\fscx100\fscy100)")
    elif offset_ms < 160:
        s0 = int(round(106 - 6 * ((offset_ms - 85) / 75.0)))
        t2 = max(10, 160 - offset_ms)
        parts.append(rf"\fscx{s0}\fscy{s0}\t(0,{t2},\fscx100\fscy100)")

    return f"{{{''.join(parts)}}}" if parts else ""


def _build_rounded_pill_drawing(width: int, height: int) -> str:
    """Return an ASS \\p1 rounded capsule path in [0..width, 0..height] for centered \\an5\\pos."""
    r = height // 2
    return (
        f"m {r} 0 l {width - r} 0 "
        f"b {width} 0 {width} {r} {width} {r} "
        f"b {width} {height} {width - r} {height} {width - r} {height} "
        f"l {r} {height} "
        f"b 0 {height} 0 {r} 0 {r} "
        f"b 0 0 {r} 0 {r} 0"
    )


def generate_ass_content(
    subtitles: list[dict[str, Any]],
    render_cfg: dict[str, Any],
    resolve_cfg: dict[str, Any],
    hook_title: str | None = None,
    total_duration: float = 0.0,
) -> str:
    """Generate clean Thai/English ASS subtitles with pro pop-in animation + Hook Pill."""
    width = int(resolve_cfg.get("width", 1080))
    height = int(resolve_cfg.get("height", 1920))
    font_name = str(render_cfg.get("font_name", "IBM Plex Sans Thai"))
    sub_size = int(render_cfg.get("subtitle_font_size", 66))
    sub_margin_v = int(render_cfg.get("subtitle_margin_v", 390))
    sub_outline = float(render_cfg.get("subtitle_outline", 4.4))
    sub_shadow = float(render_cfg.get("subtitle_shadow", 2.8))
    highlight_raw = str(render_cfg.get("subtitle_highlight_color", "&H0038D4FF&")).strip()
    highlight_style = highlight_raw.rstrip("&")
    highlight_color = f"{highlight_style}&"
    pop_anim = bool(render_cfg.get("subtitle_pop_animation", True))
    hook_size = int(render_cfg.get("hook_font_size", 46))
    hook_y = int(render_cfg.get("hook_margin_y", render_cfg.get("hook_margin_v", 195)))
    hook_dur = float(render_cfg.get("hook_duration_seconds", 3.0))

    # Bold=0 and Spacing=0 keep bundled Bold .ttf fonts crisp with zero Thai vowel/tone overlap
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: KaraokeWord,{font_name},{sub_size},&H00FFFFFF,{highlight_style},&H000D0D12,&HA8000000,"
        f"0,0,0,0,100,100,0,0,1,{sub_outline:.1f},{sub_shadow:.1f},2,70,70,{sub_margin_v},1\n"
        f"Style: HookPillBg,Arial,20,&H1A12141E,&H1A12141E,&H0038D4FF,&H88000000,"
        f"0,0,0,0,100,100,0,0,1,3.2,3,5,0,0,0,1\n"
        f"Style: HookBanner,{font_name},{hook_size},&H00FFFFFF,&H00FFFFFF,&H000C0C10,&H80000000,"
        f"0,0,0,0,100,100,0,0,1,2.0,1.5,5,40,40,0,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    events: list[str] = []
    if hook_title and total_duration > 0:
        clean_hook = _normalize_mixed_thai_english(hook_title)
        show_dur = min(float(total_duration), max(1.2, hook_dur))
        out_end_ms = int(round(show_dur * 1000))
        out_start_ms = max(350, out_end_ms - 260)
        anim_tags = (
            rf"\an5\pos({width // 2},{hook_y})\fad(120,240)"
            rf"\fscx65\fscy65\t(0,150,\fscx106\fscy106)\t(150,250,\fscx100\fscy100)"
            rf"\t({out_start_ms},{out_end_ms},\fscx90\fscy90)"
        )
        # Estimate capsule width using visual glyph width so Thai + emoji never overflow
        pill_w = max(360, min(940, int(_visual_char_len(clean_hook) * hook_size * 0.64) + 130))
        pill_h = int(hook_size * 2.05)
        pill_path = _build_rounded_pill_drawing(pill_w, pill_h)
        hook_end_ts = _format_ass_ts(show_dur)
        events.append(
            f"Dialogue: 2,0:00:00.00,{hook_end_ts},HookPillBg,,0,0,0,,"
            f"{{{anim_tags}\\p1}}{pill_path}{{\\p0}}"
        )
        events.append(
            f"Dialogue: 3,0:00:00.00,{hook_end_ts},HookBanner,,0,0,0,,"
            f"{{{anim_tags}}}{_escape_ass_text(clean_hook)}"
        )

    for cue_idx, cue in enumerate(subtitles):
        words = cue.get("words") or []
        next_start = float(subtitles[cue_idx + 1]["start"]) if cue_idx + 1 < len(subtitles) else None
        cue_end_f = max(float(cue["start"]) + 0.12, float(cue["end"]))
        fade_out = next_start is None or (next_start - cue_end_f) > 0.08

        if not words or len(words) == 1:
            s_cs = max(0, int(round(float(cue["start"]) * 100)))
            e_cs = max(s_cs + 12, int(round(cue_end_f * 100)))
            prefix_tags = _phrase_pop_tags(0, is_first=True, is_last=True, fade_out=fade_out) if pop_anim else ""
            wrapped = _wrap_single_cue_text(str(cue["text"]))
            events.append(
                f"Dialogue: 1,{_format_ass_cs(s_cs)},{_format_ass_cs(e_cs)},KaraokeWord,,0,0,0,,"
                f"{prefix_tags}{{\\c{highlight_color}}}{wrapped}{{\\c&H00FFFFFF&}}"
            )
            continue

        # Pre-compute centisecond-locked boundaries so active words never overlap or flicker
        phrase_start_cs = max(0, int(round(float(words[0]["start"]) * 100)))
        phrase_end_cs = max(phrase_start_cs + 12 * len(words), int(round(cue_end_f * 100)))
        step_cs: list[int] = [phrase_start_cs]
        for w in words[1:]:
            ws_cs = int(round(float(w["start"]) * 100))
            step_cs.append(max(step_cs[-1] + 8, ws_cs))
        if phrase_end_cs <= step_cs[-1] + 8:
            phrase_end_cs = step_cs[-1] + 10
        step_cs.append(phrase_end_cs)

        break_idx = _choose_line_break_index(words)

        # Highlight spoken chunk cleanly in Warm Gold without scaling Thai glyphs mid-line
        for active_idx in range(len(words)):
            ev_start_cs = step_cs[active_idx]
            ev_end_cs = step_cs[active_idx + 1]
            offset_ms = (ev_start_cs - phrase_start_cs) * 10
            prefix_tags = (
                _phrase_pop_tags(
                    offset_ms,
                    is_first=(active_idx == 0),
                    is_last=(active_idx == len(words) - 1),
                    fade_out=fade_out,
                )
                if pop_anim
                else ""
            )

            rendered_tokens: list[str] = []
            for j, tok in enumerate(words):
                clean_tok = _escape_ass_text(tok["text"])
                if j == active_idx:
                    token_str = rf"{{\c{highlight_color}}}{clean_tok}{{\c&H00FFFFFF&}}"
                else:
                    token_str = clean_tok
                if j > 0:
                    if break_idx is not None and j == break_idx:
                        rendered_tokens.append(r"\N")
                    else:
                        rendered_tokens.append(str(tok.get("join_before", " ")))
                rendered_tokens.append(token_str)

            line_text = prefix_tags + "".join(rendered_tokens)
            events.append(
                f"Dialogue: 1,{_format_ass_cs(ev_start_cs)},{_format_ass_cs(ev_end_cs)},KaraokeWord,,0,0,0,,{line_text}"
            )

    return header + "\n".join(events) + "\n"


def _compute_trim_percentages(
    crop: dict[str, Any],
    src_w: int,
    src_h: int,
) -> tuple[float, float, float, float]:
    """Compute FCPXML trim-rect edge percentages (left, right, top, bottom) from x/y/w/h."""
    x = float(crop.get("x", 0))
    y = float(crop.get("y", 0))
    w = float(crop.get("w", src_w))
    h = float(crop.get("h", src_h))

    left_pct = clamp((x / src_w) * 100.0, 0.0, 99.0)
    right_pct = clamp(((src_w - (x + w)) / src_w) * 100.0, 0.0, 99.0)
    top_pct = clamp((y / src_h) * 100.0, 0.0, 99.0)
    bottom_pct = clamp(((src_h - (y + h)) / src_h) * 100.0, 0.0, 99.0)
    return round(left_pct, 2), round(right_pct, 2), round(top_pct, 2), round(bottom_pct, 2)


def _attach_crop_and_transform(
    clip_elem: ET.Element,
    crop: dict[str, Any],
    src_w: int,
    src_h: int,
    pos_x: float,
    pos_y: float,
    scale_x: float,
    scale_y: float,
) -> None:
    """Attach FCPXML adjust-crop (trim) and adjust-transform elements."""
    left, right, top, bottom = _compute_trim_percentages(crop, src_w, src_h)
    ET.SubElement(
        clip_elem,
        "adjust-transform",
        {
            "position": f"{pos_x:.2f} {pos_y:.2f}",
            "scale": f"{scale_x:.4f} {scale_y:.4f}",
            "anchor": "0 0",
        },
    )
    crop_elem = ET.SubElement(clip_elem, "adjust-crop", {"mode": "trim"})
    ET.SubElement(
        crop_elem,
        "trim-rect",
        {
            "left": f"{left}",
            "right": f"{right}",
            "top": f"{top}",
            "bottom": f"{bottom}",
        },
    )


def generate_fcpxml(
    project_name: str,
    media_info: dict[str, Any],
    timeline_plan: dict[str, Any],
    obs_layout: dict[str, Any],
    resolve_cfg: dict[str, Any],
) -> str:
    """Generate a DaVinci Resolve compatible FCPXML 1.9 string (1080x1920 60fps)."""
    fps = int(resolve_cfg.get("fps", 60))
    seq_w = int(resolve_cfg.get("width", 1080))
    seq_h = int(resolve_cfg.get("height", 1920))
    src_w = int(obs_layout.get("source_width") or media_info.get("width", 1920))
    src_h = int(obs_layout.get("source_height") or media_info.get("height", 1080))
    src_duration = float(media_info.get("duration") or 3600.0)
    layout_mode = str(obs_layout.get("mode", "split_webcam"))

    audio_streams = media_info.get("audio_streams") or []
    audio_rate = int(audio_streams[0].get("sample_rate", 48000)) if audio_streams else 48000
    audio_channels = int(audio_streams[0].get("channels", 2)) if audio_streams else 2
    audio_rate_label = "48k" if audio_rate >= 48000 else "44.1k"

    video_uri = to_windows_file_uri(media_info["video_path"])
    asset_uid = str(uuid.uuid5(uuid.NAMESPACE_URL, video_uri)).upper()

    fcpxml = ET.Element("fcpxml", {"version": "1.9"})
    resources = ET.SubElement(fcpxml, "resources")

    ET.SubElement(
        resources,
        "format",
        {
            "id": "r1",
            "name": f"FFVideoFormat{seq_w}x{seq_h}p{fps}",
            "frameDuration": f"1/{fps}s",
            "width": str(seq_w),
            "height": str(seq_h),
            "colorSpace": "1-1-1 (Rec. 709)",
        },
    )
    ET.SubElement(
        resources,
        "format",
        {
            "id": "r2",
            "name": f"FFVideoFormat{src_w}x{src_h}p{fps}",
            "frameDuration": f"1/{fps}s",
            "width": str(src_w),
            "height": str(src_h),
            "colorSpace": "1-1-1 (Rec. 709)",
        },
    )

    asset_elem = ET.SubElement(
        resources,
        "asset",
        {
            "id": "r3",
            "name": media_info.get("filename", "stream_raw"),
            "uid": asset_uid,
            "start": "0s",
            "duration": format_fcpxml_time(src_duration, fps),
            "hasVideo": "1",
            "format": "r2",
            "hasAudio": "1",
            "audioSources": str(max(1, len(audio_streams))),
            "audioChannels": str(audio_channels),
            "audioRate": str(audio_rate),
        },
    )
    ET.SubElement(asset_elem, "media-rep", {"kind": "original-media", "src": video_uri})

    library = ET.SubElement(fcpxml, "library")
    event = ET.SubElement(library, "event", {"name": "AI Short Highlights"})
    project = ET.SubElement(event, "project", {"name": project_name})
    sequence = ET.SubElement(
        project,
        "sequence",
        {
            "format": "r1",
            "duration": format_fcpxml_time(timeline_plan["total_duration"], fps),
            "tcStart": "0s",
            "tcFormat": "NDF",
            "audioLayout": "stereo",
            "audioRate": audio_rate_label,
        },
    )
    spine = ET.SubElement(sequence, "spine")

    gameplay_crop = obs_layout.get("gameplay_crop") or {"x": 420, "y": 0, "w": 1080, "h": 1080}
    webcam_crop = obs_layout.get("webcam_crop") or {"x": 1420, "y": 780, "w": 480, "h": 270}
    split_top_h = float(obs_layout.get("split_top_height", 1240))
    split_bot_h = float(obs_layout.get("split_bottom_height", 680))

    # Scale factors relative to FCPXML Fit-in-1080x1920 baseline and % frame-height positions
    gp_scale = round(src_w / max(1.0, float(gameplay_crop.get("w", seq_w))), 4)
    wc_scale = round(src_w / max(1.0, float(webcam_crop.get("w", 480))), 4)
    pct_unit = seq_h / 100.0
    gp_pos_y = round((seq_h / 2.0 - split_top_h / 2.0) / pct_unit, 2) if layout_mode == "split_webcam" else 0.0
    wc_pos_y = round(-(seq_h / 2.0 - split_bot_h / 2.0) / pct_unit, 2)

    markers = timeline_plan.get("timeline_markers", [])
    used_marker_indices: set[int] = set()

    for idx, tseg in enumerate(timeline_plan["timeline_segments"], start=1):
        seg_start = tseg["source_start"]
        seg_dur = tseg["duration"]
        tl_start = tseg["timeline_start"]
        tl_end = tseg["timeline_end"]

        v1_clip = ET.SubElement(
            spine,
            "asset-clip",
            {
                "ref": "r3",
                "name": f"{'Teaser_' if tseg['is_teaser'] else ''}V1_Gameplay_{idx:02d}",
                "offset": format_fcpxml_time(tl_start, fps),
                "start": format_fcpxml_time(seg_start, fps),
                "duration": format_fcpxml_time(seg_dur, fps),
                "format": "r2",
                "tcFormat": "NDF",
                "audioRole": "dialogue",
            },
        )
        _attach_crop_and_transform(
            v1_clip,
            crop=gameplay_crop,
            src_w=src_w,
            src_h=src_h,
            pos_x=0.0,
            pos_y=gp_pos_y,
            scale_x=gp_scale if layout_mode == "split_webcam" else 1.7778,
            scale_y=gp_scale if layout_mode == "split_webcam" else 1.7778,
        )

        # V2 connected webcam track on lane="1" (muted so audio does not double)
        if layout_mode == "split_webcam":
            v2_clip = ET.SubElement(
                v1_clip,
                "asset-clip",
                {
                    "ref": "r3",
                    "lane": "1",
                    "name": f"{'Teaser_' if tseg['is_teaser'] else ''}V2_Webcam_{idx:02d}",
                    "offset": format_fcpxml_time(seg_start, fps),
                    "start": format_fcpxml_time(seg_start, fps),
                    "duration": format_fcpxml_time(seg_dur, fps),
                    "format": "r2",
                    "tcFormat": "NDF",
                },
            )
            _attach_crop_and_transform(
                v2_clip,
                crop=webcam_crop,
                src_w=src_w,
                src_h=src_h,
                pos_x=0.0,
                pos_y=wc_pos_y,
                scale_x=wc_scale,
                scale_y=wc_scale,
            )
            ET.SubElement(v2_clip, "adjust-volume", {"amount": "-96dB"})

        # Attach markers belonging to this timeline segment
        for m_idx, mk in enumerate(markers):
            if m_idx in used_marker_indices:
                continue
            mk_tl = float(mk["timeline_time"])
            if (tl_start - 0.02) <= mk_tl <= (tl_end + 0.02):
                local_offset = clamp(mk_tl - tl_start, 0.0, seg_dur)
                marker_src_start = seg_start + local_offset
                ET.SubElement(
                    v1_clip,
                    "marker",
                    {
                        "start": format_fcpxml_time(marker_src_start, fps),
                        "duration": f"1/{fps}s",
                        "value": f"{mk['label']} {mk.get('note', '')}".strip(),
                    },
                )
                used_marker_indices.add(m_idx)

    ET.indent(fcpxml, space="  ")
    xml_body = ET.tostring(fcpxml, encoding="unicode")
    full_xml = '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + xml_body + "\n"
    # Verify XML well-formedness (stripping DOCTYPE declaration for ElementTree check)
    ET.fromstring(xml_body)
    return full_xml


def run_step3(
    config: dict[str, Any],
    step1_data: dict[str, Any],
    step2_data: dict[str, Any],
    run_dir: Path,
    date_prefix: str | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Export DaVinci Resolve packages (.fcpxml, .srt, .ass) for every curated highlight clip."""
    resolved_paths = config["resolved_paths"]
    resolve_cfg = config.get("resolve_export", {})
    obs_layout = config.get("obs_layout", {})
    render_cfg = config.get("render", {})

    resolve_root = resolved_paths["resolve_imports_dir"]
    resolve_root.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    date_tag = date_prefix or dt.datetime.now().strftime("%Y-%m-%d")
    media_info = step1_data["media_info"]
    transcript_segments = step1_data.get("transcript_segments") or []
    game_active_intervals = step1_data.get("game_active_intervals") or []
    game_spikes = step1_data.get("game_spikes") or []
    selected_clips = step2_data.get("selected_clips") or []

    exported_packages: list[dict[str, Any]] = []
    for clip in selected_clips:
        clip_id = clip["clip_id"]
        package_name = f"{date_tag}_{clip_id}"
        package_dir = resolve_root / package_name
        package_dir.mkdir(parents=True, exist_ok=True)

        timeline_plan = build_timeline_plan(
            clip=clip,
            transcript_segments=transcript_segments,
            resolve_cfg=resolve_cfg,
            game_active_intervals=game_active_intervals,
            game_spikes=game_spikes,
        )

        clip_obs_layout = clip.get("obs_layout")
        if not isinstance(clip_obs_layout, dict):
            try:
                from layout_detector import detect_obs_layout_for_clip

                clip_obs_layout = detect_obs_layout_for_clip(
                    video_path=Path(media_info["video_path"]),
                    clip=clip,
                    media_info=media_info,
                    config=config,
                    sample_dir=package_dir / "layout_samples",
                    logger=logger,
                )
            except Exception as exc:
                if logger:
                    logger.warning("Dynamic layout detection failed for %s (%s); using config obs_layout.", clip_id, exc)
                clip_obs_layout = obs_layout

        fcpxml_str = generate_fcpxml(
            project_name=package_name,
            media_info=media_info,
            timeline_plan=timeline_plan,
            obs_layout=clip_obs_layout,
            resolve_cfg=resolve_cfg,
        )
        fcpxml_path = package_dir / f"{package_name}.fcpxml"
        fcpxml_path.write_text(fcpxml_str, encoding="utf-8")

        srt_path = package_dir / f"{package_name}.srt"
        srt_path.write_text(generate_srt_content(timeline_plan["subtitles"]), encoding="utf-8")

        ass_path = package_dir / f"{package_name}.ass"
        ass_path.write_text(
            generate_ass_content(
                subtitles=timeline_plan["subtitles"],
                render_cfg=render_cfg,
                resolve_cfg=resolve_cfg,
                hook_title=None,
                total_duration=timeline_plan["total_duration"],
            ),
            encoding="utf-8",
        )

        burn_ass_path = package_dir / "preview_burn.ass"
        burn_ass_path.write_text(
            generate_ass_content(
                subtitles=timeline_plan["subtitles"],
                render_cfg=render_cfg,
                resolve_cfg=resolve_cfg,
                hook_title=timeline_plan["hook_title"],
                total_duration=timeline_plan["total_duration"],
            ),
            encoding="utf-8",
        )

        pkg_meta = {
            "package_name": package_name,
            "package_dir": str(package_dir.resolve()),
            "fcpxml_path": str(fcpxml_path.resolve()),
            "srt_path": str(srt_path.resolve()),
            "ass_path": str(ass_path.resolve()),
            "burn_ass_path": str(burn_ass_path.resolve()),
            "obs_layout": clip_obs_layout,
            "clip": clip,
            "timeline_plan": timeline_plan,
        }
        (package_dir / "clip_package.json").write_text(
            json.dumps(pkg_meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        exported_packages.append(pkg_meta)

        if logger:
            logger.info(
                "Exported Resolve package %s -> %s (dur=%.2fs, %d segments, %d cues)",
                package_name,
                fcpxml_path,
                timeline_plan["total_duration"],
                len(timeline_plan["timeline_segments"]),
                len(timeline_plan["subtitles"]),
            )

    step3_summary = {
        "run_id": step1_data["run_id"],
        "date_tag": date_tag,
        "media_info": media_info,
        "packages": exported_packages,
    }
    (run_dir / "step3_output.json").write_text(
        json.dumps(step3_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return step3_summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Step 3: Export DaVinci Resolve FCPXML + SRT + ASS")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--run-dir", required=True, help="Workspace directory with step1 & step2 outputs")
    parser.add_argument("--date", default=None, help="Optional YYYY-MM-DD prefix")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = setup_logger("step3_resolve_exporter", cfg["resolved_paths"].get("log_dir"))
    run_dir = Path(args.run_dir)
    step1_data = json.loads((run_dir / "step1_output.json").read_text(encoding="utf-8"))
    step2_data = json.loads((run_dir / "step2_output.json").read_text(encoding="utf-8"))
    run_step3(config=cfg, step1_data=step1_data, step2_data=step2_data, run_dir=run_dir, date_prefix=args.date, logger=logger)


if __name__ == "__main__":
    main()
