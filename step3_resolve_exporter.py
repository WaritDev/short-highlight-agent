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
) -> list[tuple[float, float]]:
    """Compute keep-intervals within [start_time, end_time], cutting only long silences > silence_threshold."""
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

    # Preserve moments around edit_markers (e.g. silent facial reactions / SFX hits)
    for mk in clip.get("edit_markers") or []:
        ts = clamp(float(mk["timestamp"]), clip_start, clip_end)
        raw_spans.append((max(clip_start, ts - 0.65), min(clip_end, ts + 0.65)))

    if not raw_spans:
        return [(quantize_seconds(clip_start, fps), quantize_seconds(clip_end, fps))]

    padded = sorted(
        (max(clip_start, s - speech_pad), min(clip_end, e + speech_pad))
        for s, e in raw_spans
    )

    merged: list[list[float]] = [[padded[0][0], padded[0][1]]]
    for s, e in padded[1:]:
        if (s - merged[-1][1]) <= silence_threshold:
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
        if smoothed and (s - smoothed[-1][1]) <= max(0.35, silence_threshold * 0.5):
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
    """Group micro-duration Thai syllable tokens so word highlights stay smooth and readable."""
    if not tokens:
        return []
    coalesced: list[dict[str, Any]] = []
    for tok in tokens:
        if coalesced and (coalesced[-1]["end"] - coalesced[-1]["start"]) < min_dur:
            sep = "" if (not tok["text"].isascii() or not coalesced[-1]["text"].isascii()) else " "
            coalesced[-1]["text"] = f"{coalesced[-1]['text']}{sep}{tok['text']}".strip()
            coalesced[-1]["end"] = max(coalesced[-1]["end"], tok["end"])
        else:
            coalesced.append(dict(tok))
    return coalesced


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

    # Teaser phrase: prefer clean intelligible text from corrected_segments/transcript overlapping teaser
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
            teaser_line = " ".join(overlapping_cues).strip()
            if len(teaser_line) <= 32 and len(teaser_line) >= 3:
                phrases.append(
                    {
                        "start": 0.0,
                        "end": round(ts_dur, 3),
                        "text": teaser_line,
                        "words": [{"start": 0.0, "end": round(ts_dur, 3), "text": teaser_line, "is_teaser": True}],
                    }
                )

    main_words = [w for w in mapped_words if not w.get("is_teaser")]
    corrected_segs = clip.get("corrected_segments") or []

    if corrected_segs:
        for cseg in corrected_segs:
            c_start = _map_source_to_timeline(float(cseg["start"]), timeline_segments)
            c_end = _map_source_to_timeline(float(cseg["end"]), timeline_segments)
            if c_end <= c_start + 0.08:
                continue
            c_text = str(cseg["text"]).strip()
            if not c_text:
                continue
            # Filter isolated 1-char Whisper breath artifacts (e.g. stray "ะ" or punctuation)
            if len(c_text) <= 1 and not c_text.isascii():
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

            # Split corrected text into display chunks and align timings
            tokens = c_text.split()
            if not tokens:
                continue

            if len(tokens) == len(overlapping_words) and overlapping_words:
                aligned = [
                    {"start": w["start"], "end": w["end"], "text": tok}
                    for tok, w in zip(tokens, overlapping_words)
                ]
            elif len(tokens) == 1:
                aligned = [{"start": c_start, "end": c_end, "text": tokens[0]}]
            else:
                # Distribute timings proportionally across character lengths within [c_start, c_end]
                total_chars = max(1, sum(len(t) for t in tokens))
                span = c_end - c_start
                cursor = c_start
                aligned = []
                for tok in tokens:
                    dur = span * (len(tok) / total_chars)
                    aligned.append({"start": cursor, "end": cursor + dur, "text": tok})
                    cursor += dur

            aligned = _coalesce_short_words(_merge_thai_combining_tokens(aligned))
            # Chunk long lines into short readable 9:16 subtitle bursts (<= 24 chars per cue)
            bucket: list[dict[str, Any]] = []
            bucket_chars = 0
            for item in aligned:
                if bucket and (bucket_chars + len(item["text"]) > 24 or len(bucket) >= 4):
                    phrases.append(
                        {
                            "start": round(bucket[0]["start"], 3),
                            "end": round(bucket[-1]["end"], 3),
                            "text": " ".join(x["text"] for x in bucket),
                            "words": bucket,
                        }
                    )
                    bucket = []
                    bucket_chars = 0
                bucket.append(item)
                bucket_chars += len(item["text"]) + 1
            if bucket:
                phrases.append(
                    {
                        "start": round(bucket[0]["start"], 3),
                        "end": round(bucket[-1]["end"], 3),
                        "text": " ".join(x["text"] for x in bucket),
                        "words": bucket,
                    }
                )
    elif main_words:
        bucket = []
        bucket_chars = 0
        for item in main_words:
            if bucket and (bucket_chars + len(item["text"]) > 26 or len(bucket) >= 5):
                phrases.append(
                    {
                        "start": round(bucket[0]["start"], 3),
                        "end": round(bucket[-1]["end"], 3),
                        "text": " ".join(x["text"] for x in bucket),
                        "words": bucket,
                    }
                )
                bucket = []
                bucket_chars = 0
            bucket.append(item)
            bucket_chars += len(item["text"]) + 1
        if bucket:
            phrases.append(
                {
                    "start": round(bucket[0]["start"], 3),
                    "end": round(bucket[-1]["end"], 3),
                    "text": " ".join(x["text"] for x in bucket),
                    "words": bucket,
                }
            )

    return phrases


def build_timeline_plan(
    clip: dict[str, Any],
    transcript_segments: list[dict[str, Any]],
    resolve_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Build the complete frame-quantized timeline edit plan (teaser + jump-cuts + markers + subs)."""
    fps = int(resolve_cfg.get("fps", 60))
    silence_threshold = float(resolve_cfg.get("silence_cut_threshold_seconds", 1.5))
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
    """Generate clean Thai/English ASS subtitles + brief animated floating Hook Pill."""
    width = int(resolve_cfg.get("width", 1080))
    height = int(resolve_cfg.get("height", 1920))
    font_name = str(render_cfg.get("font_name", "IBM Plex Sans Thai"))
    sub_size = int(render_cfg.get("subtitle_font_size", 66))
    sub_margin_v = int(render_cfg.get("subtitle_margin_v", 390))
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
        f"Style: KaraokeWord,{font_name},{sub_size},&H00FFFFFF,&H0048D1FF,&H00121212,&H90000000,"
        f"0,0,0,0,100,100,0,0,1,3.8,2,2,70,70,{sub_margin_v},1\n"
        f"Style: HookPillBg,Arial,20,&H2014141E,&H2014141E,&H1048D1FF,&H00000000,"
        f"0,0,0,0,100,100,0,0,1,3,0,5,0,0,0,1\n"
        f"Style: HookBanner,{font_name},{hook_size},&H00FFFFFF,&H00FFFFFF,&H00101010,&H00000000,"
        f"0,0,0,0,100,100,0,0,1,1.5,1,5,40,40,0,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    events: list[str] = []
    if hook_title and total_duration > 0:
        show_dur = min(float(total_duration), max(1.2, hook_dur))
        out_end_ms = int(round(show_dur * 1000))
        out_start_ms = max(350, out_end_ms - 280)
        anim_tags = (
            rf"\an5\pos({width // 2},{hook_y})\fad(140,260)"
            rf"\fscx65\fscy65\t(0,160,\fscx106\fscy106)\t(160,260,\fscx100\fscy100)"
            rf"\t({out_start_ms},{out_end_ms},\fscx88\fscy88)"
        )
        # Estimate capsule width generously so Thai text never overflows the pill
        pill_w = max(380, min(920, int(len(hook_title) * hook_size * 0.60) + 140))
        pill_h = int(hook_size * 2.0)
        pill_path = _build_rounded_pill_drawing(pill_w, pill_h)
        hook_end_ts = _format_ass_ts(show_dur)
        events.append(
            f"Dialogue: 2,0:00:00.00,{hook_end_ts},HookPillBg,,0,0,0,,"
            f"{{{anim_tags}\\p1}}{pill_path}{{\\p0}}"
        )
        events.append(
            f"Dialogue: 3,0:00:00.00,{hook_end_ts},HookBanner,,0,0,0,,"
            f"{{{anim_tags}}}{_escape_ass_text(hook_title)}"
        )

    for cue in subtitles:
        words = cue.get("words") or []
        if not words or len(words) == 1:
            s = _format_ass_ts(float(cue["start"]))
            e = _format_ass_ts(max(float(cue["start"]) + 0.12, float(cue["end"])))
            events.append(f"Dialogue: 1,{s},{e},KaraokeWord,,0,0,0,,{_escape_ass_text(cue['text'])}")
            continue

        # Highlight spoken chunk cleanly in Warm Gold (#FFD148) without scaling Thai glyphs mid-line
        for active_idx, active_w in enumerate(words):
            w_start = float(active_w["start"])
            if active_idx + 1 < len(words):
                w_end = max(w_start + 0.08, float(words[active_idx + 1]["start"]))
            else:
                w_end = max(w_start + 0.12, float(active_w["end"]))

            rendered_tokens: list[str] = []
            for j, tok in enumerate(words):
                clean_tok = _escape_ass_text(tok["text"])
                if j == active_idx:
                    rendered_tokens.append(
                        r"{\c&H0048D1FF&}" + clean_tok + r"{\c&H00FFFFFF&}"
                    )
                else:
                    rendered_tokens.append(clean_tok)

            line_text = " ".join(rendered_tokens)
            events.append(
                f"Dialogue: 1,{_format_ass_ts(w_start)},{_format_ass_ts(w_end)},KaraokeWord,,0,0,0,,{line_text}"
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
        )

        fcpxml_str = generate_fcpxml(
            project_name=package_name,
            media_info=media_info,
            timeline_plan=timeline_plan,
            obs_layout=obs_layout,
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
