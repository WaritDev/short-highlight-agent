"""Step 2: Multimodal two-pass shot selection using Ollama (gemma4:12b).

Pass 1: Evaluates 8-12 candidate transcript + dB spike windows to pick top 3-5 viral clips,
        tighten start/end times, fix Thai gaming slang, and draft hook titles.
Pass 2: Extracts 4 keyframes per clip (0%, 35%, 70%, 95%) via FFmpeg and sends them to
        gemma4:12b vision input to verify action/reactions and assign final viral_score.
"""

from __future__ import annotations

import base64
import json
import logging
import re
from pathlib import Path
from typing import Any

from pipeline_utils import clamp, load_config, release_cuda_memory, run_command, setup_logger

DEFAULT_EDITOR_SYSTEM_PROMPT = """You are an elite short-form video editor and retention strategist for top Thai gaming and variety streamers (TikTok, YouTube Shorts, Instagram Reels). Your job is to analyze raw livestream transcripts, audio peak metrics, and extracted video keyframes to identify high-retention viral moments.

### EDITING & RETENTION RULES:
1. **The 2-Second Hook Rule:** Never start a clip with dead air, throat clearing, or slow rambling. Set `start_time` 0.3–0.5 seconds before the exact sentence or action that creates immediate curiosity, tension, or laughter.
2. **Tight Endings:** Cut `end_time` immediately after the punchline, reaction, or clutch play finishes. Never leave trailing silence.
3. **Teaser Cold Open (`teaser_segment`):** Identify the single most intense 1.5–2.0 second climax inside the clip (scream, huge laugh, final headshot) to be duplicated at `00:00` as a cold-open hook.
4. **Thai Gaming Slang Correction (Line-by-Line Fidelity):** `faster-whisper` often mishears Thai/English gaming callouts (e.g., "ฟ้าวล้าค์" -> "ฟลอว์เลส", "STEEM" -> "สตรีม", "บรู" -> "โบร", "โลวแล้ว" -> "โลว์แล้ว", "คัฟเว่อ" -> "คัฟเวอร์", "ชุบหน่อย", "ตีป้อม", "แตกหนึ่ง", "สไปค์", "คลัทช์"). In `corrected_segments`, keep EVERY spoken transcript line inside `[start_time, end_time]` with its matching `start`/`end` timestamps and fix only the typos/slang. NEVER collapse multiple spoken lines into one summary line, and NEVER invent dialogue that was not spoken.
5. **Human, Trendy, Punchy Thai Hook Titles (`hook_options`):** Write hooks like a real top Thai gaming creator — short, casual, spicy, relatable (MAX 26 characters!). NEVER use robotic AI clichés like "เมื่อ...", "จังหวะนี้คือที่สุด", "มาดูกันว่า", "ในคลิปนี้", or formal written Thai. Good examples: "เพื่อนกูไม่แผ่วเลย 💀", "ปากดีปุ๊บ โดนปั๊บ 😂", "1v4 แบบงงๆ", "เอ็งใจเย็นก่อนเพื่อน", "ช็อตนี้โคตรได้!", "โดนแกงทั้งตี้ 😭".
6. **Dynamic Pacing Markers:** Mark exact timestamps inside the clip where DaVinci Resolve should apply a `120% punch-in zoom` (on funny faces or sudden reactions) or trigger a `whoosh/boom SFX`. Avoid selecting post-match summary/lobby screens unless there is a genuine hilarious reaction.

### OUTPUT FORMAT (STRICT JSON ONLY):
Return a valid JSON object matching this exact schema. Do not include markdown fences or conversational text outside the JSON.

{
  "selected_clips": [
    {
      "clip_id": "clip_01",
      "viral_score": 8.5,
      "category": "funny_fail | intense_clutch | chat_banter | storytelling",
      "start_time": 1425.40,
      "end_time": 1468.10,
      "teaser_segment": {
        "start": 1461.00,
        "end": 1462.80
      },
      "hook_options": [
        "พาดหัวสั้น 1 บรรทัดแนวชวนสงสัย (ไม่เกิน 35 ตัวอักษร)",
        "พาดหัวแนวปั่น/ตลก (ไม่เกิน 35 ตัวอักษร)",
        "พาดหัวแนวโชว์สกิล/ตึงๆ (ไม่เกิน 35 ตัวอักษร)"
      ],
      "caption_and_hashtags": "แคปชันสั้นๆ พร้อมแฮชแท็กภาษาไทยและอังกฤษ 5-7 อัน",
      "edit_markers": [
        {"timestamp": 1432.10, "type": "ZOOM_IN_120", "note": "หน้าเหวอตอนโดนยิง"},
        {"timestamp": 1461.00, "type": "SFX_BOOM", "note": "จังหวะปิดเกม"}
      ],
      "corrected_segments": [
        {"start": 1425.40, "end": 1428.20, "text": "ข้อความที่แก้คำผิดภาษาไทยและศัพท์เกมแล้ว"}
      ]
    }
  ]
}"""

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def load_system_prompt(config: dict[str, Any]) -> str:
    """Load the Viral Shorts Editor System Prompt from file or embedded default."""
    prompt_path = config.get("resolved_paths", {}).get("system_prompt_file")
    if prompt_path and Path(prompt_path).exists():
        text = Path(prompt_path).read_text(encoding="utf-8").strip()
        if text:
            return text
    return DEFAULT_EDITOR_SYSTEM_PROMPT


def extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Robustly parse JSON returned by an LLM, stripping markdown fences or trailing commas."""
    text = raw_text.strip()
    fence_match = _JSON_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    if not text.startswith("{"):
        first_brace = text.find("{")
        last_brace = text.rfind("}")
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            text = text[first_brace : last_brace + 1]

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        cleaned = _TRAILING_COMMA_RE.sub(r"\1", text)
        parsed = json.loads(cleaned)

    if not isinstance(parsed, dict):
        raise ValueError("Expected top-level JSON object from LLM response.")
    return parsed


class OllamaClient:
    """HTTP client for Ollama's OpenAI-compatible /v1/chat/completions and VRAM unload endpoint."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434/v1",
        model: str = "gemma4:12b",
        context_length: int = 32768,
        temperature: float = 0.2,
        timeout_seconds: int = 300,
        logger: logging.Logger | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.root_url = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        self.model = model
        self.context_length = context_length
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.logger = logger

    def chat_json(
        self,
        system_prompt: str,
        user_content: str | list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Send a text or multimodal chat request to Ollama (native /api/chat with think=False)."""
        import requests  # type: ignore

        native_url = f"{self.root_url}/api/chat"
        if isinstance(user_content, list):
            text_parts: list[str] = []
            images_b64: list[str] = []
            for part in user_content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    text_parts.append(str(part.get("text", "")))
                elif part.get("type") == "image_url":
                    img_url = str((part.get("image_url") or {}).get("url", ""))
                    if "," in img_url:
                        images_b64.append(img_url.split(",", 1)[1])
            native_user: dict[str, Any] = {"role": "user", "content": "\n".join(text_parts)}
            if images_b64:
                native_user["images"] = images_b64
        else:
            native_user = {"role": "user", "content": str(user_content)}

        native_payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "think": False,
            "format": "json",
            "options": {"num_ctx": self.context_length, "temperature": self.temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                native_user,
            ],
        }
        response = requests.post(native_url, json=native_payload, timeout=self.timeout_seconds)
        if response.status_code == 200:
            body = response.json()
            msg = body.get("message") or {}
            content = str(msg.get("content", "")).strip()
            if content:
                return extract_json_payload(content)

        # Fallback to OpenAI-compatible /v1/chat/completions
        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        v1_resp = requests.post(url, json=payload, timeout=self.timeout_seconds)
        v1_resp.raise_for_status()
        body = v1_resp.json()
        choices = body.get("choices") or []
        if not choices:
            raise ValueError(f"Ollama returned no choices: {body}")

        message = choices[0].get("message") or {}
        content = message.get("content", "")
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        return extract_json_payload(str(content))

    def unload_model(self) -> None:
        """Ask Ollama to unload the model from VRAM immediately (keep_alive=0)."""
        import requests  # type: ignore

        unload_url = f"{self.root_url}/api/generate"
        try:
            resp = requests.post(
                unload_url,
                json={"model": self.model, "prompt": "", "keep_alive": 0},
                timeout=15,
            )
            if self.logger:
                self.logger.info(
                    "Sent Ollama VRAM unload request for %s (status=%s).",
                    self.model,
                    resp.status_code,
                )
        except Exception as exc:
            if self.logger:
                self.logger.warning("Could not unload Ollama model cleanly: %s", exc)


def _format_candidates_for_pass1(
    candidates: list[dict[str, Any]],
    max_pass1_clips: int,
) -> str:
    """Format candidate windows and timestamped transcript lines for Pass 1 text/pacing review."""
    blocks: list[str] = []
    for cand in candidates:
        seg_lines = [
            f"  [{seg['start']:.2f} - {seg['end']:.2f}] {seg['text']}"
            for seg in cand.get("segments", [])
            if seg.get("text")
        ]
        markers_str = (
            ", ".join(f"{m['time']:.1f}s ({m.get('note', 'OBS')})" for m in cand.get("obs_markers", []))
            or "none"
        )
        chat_str = (
            ", ".join(f"{c['time']:.1f}s ({c.get('messages', 0)} msgs)" for c in cand.get("chat_bursts", []))
            or "none"
        )
        block = (
            f"### {cand['candidate_id']} | window={cand['start']:.2f}s..{cand['end']:.2f}s "
            f"(dur={cand['duration']:.1f}s) | peak_db={cand['peak_db']} dBFS "
            f"(+{cand['relative_db']} dB) | spike_score={cand['spike_score']} | "
            f"obs_markers={markers_str} | chat_bursts={chat_str}\n"
            + "\n".join(seg_lines)
        )
        blocks.append(block)

    return (
        f"Analyze the following {len(candidates)} stream highlight candidates. "
        f"Select the top 3 to {max_pass1_clips} most viral moments, tighten start_time and end_time "
        "to remove dead air > 0.4s, fix Thai gaming slang typos in corrected_segments, "
        "identify a 1.5-2.0s teaser_segment climax, draft 3 Thai hook_options (<= 35 chars each), "
        "and generate edit_markers. Return STRICT JSON ONLY matching the schema.\n\n"
        + "\n\n".join(blocks)
    )


def extract_clip_keyframes(
    video_path: Path,
    clip_id: str,
    start_time: float,
    end_time: float,
    output_dir: Path,
    percentages: list[float] | None = None,
    width: int = 960,
    ffmpeg_bin: str = "ffmpeg",
    logger: logging.Logger | None = None,
) -> list[dict[str, Any]]:
    """Extract 4 JPEG keyframes (0%, 35%, 70%, 95%) for multimodal Pass 2 verification."""
    percentages = percentages or [0.0, 0.35, 0.70, 0.95]
    duration = max(0.5, end_time - start_time)
    output_dir.mkdir(parents=True, exist_ok=True)

    frames: list[dict[str, Any]] = []
    for idx, pct in enumerate(percentages):
        raw_ts = start_time + duration * float(pct)
        # Keep slightly inside boundaries so input-seeking always captures a valid frame
        ts = clamp(raw_ts, start_time + 0.05, max(start_time + 0.05, end_time - 0.08))
        out_jpg = output_dir / f"{clip_id}_kf_{idx}_{int(pct * 100)}.jpg"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{ts:.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            f"scale={width}:-2",
            "-q:v",
            "3",
            str(out_jpg),
        ]
        run_command(cmd, logger=logger)
        frames.append(
            {
                "percentage": float(pct),
                "timestamp": round(ts, 3),
                "path": str(out_jpg.resolve()),
            }
        )
    return frames


def _encode_image_data_uri(image_path: Path) -> str:
    raw = image_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _build_pass2_content(
    clip_draft: dict[str, Any],
    keyframes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Construct multimodal user content (text + keyframe image_url parts) for Pass 2."""
    frame_desc = ", ".join(
        f"{int(kf['percentage'] * 100)}% at {kf['timestamp']:.2f}s" for kf in keyframes
    )
    instruction = (
        "PASS 2 VISUAL VERIFICATION:\n"
        f"Inspect the {len(keyframes)} keyframes extracted across this candidate clip ({frame_desc}).\n"
        "Verify whether the visuals show genuine high-retention action (killfeeds, clutch moments, "
        "intense gameplay, funny webcam facial reactions, or strong comedic timing).\n"
        "Penalize static post-match scoreboards, setup menus, or idle screens (score below 5.0).\n"
        "Re-score `viral_score` honestly from 1 to 10 (discard-worthy clips score below 7.0), "
        "refine `edit_markers` (ZOOM_IN_120 / SFX_BOOM) to match the visual moments, "
        "keep ALL `corrected_segments` faithful line-by-line to what was actually spoken, "
        "and return STRICT JSON ONLY with a single item inside `selected_clips`.\n\n"
        "PASS 1 CLIP DRAFT:\n"
        + json.dumps(clip_draft, ensure_ascii=False, indent=2)
    )
    parts: list[dict[str, Any]] = [{"type": "text", "text": instruction}]
    for kf in keyframes:
        kf_path = Path(kf["path"])
        if kf_path.exists():
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": _encode_image_data_uri(kf_path)},
                }
            )
    return parts


def _normalize_clip(
    raw_clip: dict[str, Any],
    idx: int,
    video_duration: float,
    transcript_segments: list[dict[str, Any]],
    spikes: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Validate and sanitize an LLM-produced clip object into guaranteed schema bounds."""
    try:
        start_time = float(raw_clip.get("start_time", 0.0))
        end_time = float(raw_clip.get("end_time", 0.0))
    except (TypeError, ValueError):
        return None

    effective_max_dur = max(
        video_duration,
        max((float(s.get("end", 0.0)) for s in transcript_segments), default=0.0),
        end_time,
    )
    start_time = clamp(start_time, 0.0, max(0.0, effective_max_dur - 2.0))
    end_time = clamp(end_time, start_time + 2.0, effective_max_dur)
    if end_time - start_time < 5.0:
        return None

    try:
        viral_score = clamp(float(raw_clip.get("viral_score", 7.0)), 1.0, 10.0)
    except (TypeError, ValueError):
        viral_score = 7.0

    # Validate or synthesize teaser_segment (1.5-2.0s climax inside clip)
    teaser_raw = raw_clip.get("teaser_segment") or {}
    t_start = teaser_raw.get("start")
    t_end = teaser_raw.get("end")
    valid_teaser = False
    if t_start is not None and t_end is not None:
        try:
            ts = float(t_start)
            te = float(t_end)
            if start_time <= ts < te <= end_time and 0.8 <= (te - ts) <= 3.5:
                teaser_segment = {"start": round(ts, 3), "end": round(te, 3)}
                valid_teaser = True
        except (TypeError, ValueError):
            pass

    if not valid_teaser:
        clip_spikes = [sp for sp in spikes if start_time <= sp["time"] <= end_time]
        if clip_spikes:
            best_spike = max(clip_spikes, key=lambda s: s["prominence"])
            anchor = float(best_spike["time"])
        else:
            anchor = start_time + (end_time - start_time) * 0.75
        ts = clamp(anchor - 0.8, start_time, max(start_time, end_time - 1.8))
        te = clamp(ts + 1.8, ts + 1.0, end_time)
        teaser_segment = {"start": round(ts, 3), "end": round(te, 3)}

    hooks = [str(h).strip() for h in (raw_clip.get("hook_options") or []) if str(h).strip()]
    if not hooks:
        hooks = ["ช็อตนี้โคตรตึง ห้ามพลาด!"]

    markers_clean: list[dict[str, Any]] = []
    for mk in raw_clip.get("edit_markers") or []:
        if not isinstance(mk, dict):
            continue
        try:
            mk_ts = clamp(float(mk.get("timestamp", start_time)), start_time, end_time)
        except (TypeError, ValueError):
            continue
        markers_clean.append(
            {
                "timestamp": round(mk_ts, 3),
                "type": str(mk.get("type", "ZOOM_IN_120")).strip() or "ZOOM_IN_120",
                "note": str(mk.get("note", "")).strip(),
            }
        )
    markers_clean.sort(key=lambda m: m["timestamp"])

    llm_segments: list[dict[str, Any]] = []
    for seg in raw_clip.get("corrected_segments") or []:
        if not isinstance(seg, dict):
            continue
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        try:
            s_t = clamp(float(seg.get("start", start_time)), start_time, end_time)
            e_t = clamp(float(seg.get("end", end_time)), s_t + 0.1, end_time)
        except (TypeError, ValueError):
            continue
        llm_segments.append({"start": round(s_t, 3), "end": round(e_t, 3), "text": text})

    # Anchor on real Whisper transcript segments so no spoken lines are ever dropped by the LLM
    whisper_in_clip: list[dict[str, Any]] = []
    for seg in transcript_segments:
        if seg["end"] > start_time and seg["start"] < end_time and seg.get("text"):
            w_s = round(max(start_time, float(seg["start"])), 3)
            w_e = round(min(end_time, float(seg["end"])), 3)
            if w_e > w_s + 0.05:
                whisper_in_clip.append({"start": w_s, "end": w_e, "text": str(seg["text"]).strip()})

    if whisper_in_clip:
        corrected_clean: list[dict[str, Any]] = []
        for wseg in whisper_in_clip:
            ws, we = wseg["start"], wseg["end"]
            w_dur = max(0.2, we - ws)
            best_match = None
            best_iou = 0.0
            for lseg in llm_segments:
                ls, le = lseg["start"], lseg["end"]
                inter = max(0.0, min(we, le) - max(ws, ls))
                if inter <= 0:
                    continue
                union = max(we, le) - min(ws, ls)
                iou = inter / union if union > 0 else 0.0
                # Reject coarse multi-line summary blocks from overwriting individual Whisper lines
                l_dur = le - ls
                if l_dur > max(6.0, w_dur * 2.5) and len(whisper_in_clip) > 1:
                    continue
                if iou > best_iou:
                    best_iou = iou
                    best_match = lseg
            if best_match is not None and best_iou >= 0.45:
                corrected_clean.append({"start": ws, "end": we, "text": best_match["text"]})
            else:
                corrected_clean.append(wseg)
    else:
        corrected_clean = llm_segments
    corrected_clean.sort(key=lambda s: s["start"])

    category = str(raw_clip.get("category", "intense_clutch")).strip() or "intense_clutch"
    caption = str(raw_clip.get("caption_and_hashtags", "#ไฮไลท์เกม #สตรีมเมอร์ไทย #GamingShorts")).strip()

    return {
        "clip_id": str(raw_clip.get("clip_id") or f"clip_{idx:02d}"),
        "viral_score": round(viral_score, 2),
        "category": category,
        "start_time": round(start_time, 3),
        "end_time": round(end_time, 3),
        "teaser_segment": teaser_segment,
        "hook_options": hooks[:3],
        "caption_and_hashtags": caption,
        "edit_markers": markers_clean,
        "corrected_segments": corrected_clean,
    }


def filter_verified_clips(
    clips: list[dict[str, Any]],
    min_viral_score: float = 7.0,
    min_final_clips: int = 3,
    max_final_clips: int = 5,
    min_acceptable_score: float = 5.0,
) -> list[dict[str, Any]]:
    """Keep clips >= min_viral_score, ensuring up to min_final_clips >= min_acceptable_score remain."""
    ranked = sorted(clips, key=lambda c: float(c.get("viral_score", 0.0)), reverse=True)
    approved = [c for c in ranked if float(c.get("viral_score", 0.0)) >= min_viral_score]

    if len(approved) < min_final_clips:
        for clip in ranked:
            if clip not in approved and float(clip.get("viral_score", 0.0)) >= min_acceptable_score:
                approved.append(clip)
            if len(approved) >= min_final_clips:
                break

    if not approved and ranked:
        approved = [ranked[0]]

    final = approved[:max_final_clips]
    for idx, clip in enumerate(final, start=1):
        clip["clip_id"] = f"clip_{idx:02d}"
    return final


def _polish_clip_lines_with_llm(
    llm: OllamaClient,
    clip: dict[str, Any],
    segments: list[dict[str, Any]],
    logger: logging.Logger | None = None,
) -> None:
    """Dedicated lightweight Pass 3: repair misheard Thai/English lines and polish hook titles."""
    c_start = float(clip["start_time"])
    c_end = float(clip["end_time"])
    clip_segs = [
        {
            "id": idx,
            "start": round(max(c_start, float(s["start"])), 3),
            "end": round(min(c_end, float(s["end"])), 3),
            "text": str(s["text"]).strip(),
        }
        for idx, s in enumerate(segments)
        if s["end"] > c_start and s["start"] < c_end and str(s.get("text", "")).strip()
    ]
    if not clip_segs:
        return

    lines_text = "\n".join(
        f"[{s['id']}] ({s['start']:.2f}-{s['end']:.2f}): {s['text']}" for s in clip_segs
    )
    sys_msg = (
        "You are a Thai gaming livestream subtitle proofreader and viral TikTok hook copywriter. "
        "Return STRICT JSON ONLY: "
        '{"repairs": [{"id": 0, "text": "..."}], "hook_options": ["...", "...", "..."]}.'
    )
    user_msg = (
        "Fix ONLY obvious Thai/English speech-to-text errors in each numbered line below "
        "(e.g. 'บรู'->'โบร', 'ไอ้เก่ย'/'ไอ้เกี้ย' contextually, 'สกรน้ำ'->'สตรีม/สกรีม', English slang). "
        "Do NOT translate English lines into Thai and do NOT merge/delete lines. Return one entry per id.\n"
        "Also rewrite `hook_options` (3 options, max 24 chars each) to sound like a natural Thai gamer "
        "(casual, funny, high-impact — NO 'เมื่อ...', NO 'จังหวะนี้คือที่สุด', NO AI-sounding phrases).\n\n"
        f"Current hooks: {json.dumps(clip.get('hook_options', []), ensure_ascii=False)}\n"
        f"Lines:\n{lines_text}"
    )

    try:
        resp = llm.chat_json(system_prompt=sys_msg, user_content=user_msg)
    except Exception as exc:
        if logger:
            logger.warning("Transcript polish failed for %s (%s); keeping raw segments.", clip["clip_id"], exc)
        return

    repair_map = {}
    for item in resp.get("repairs") or []:
        if isinstance(item, dict) and "id" in item and str(item.get("text", "")).strip():
            try:
                repair_map[int(item["id"])] = str(item["text"]).strip()
            except (TypeError, ValueError):
                pass

    polished: list[dict[str, Any]] = []
    for s in clip_segs:
        polished.append(
            {
                "start": s["start"],
                "end": s["end"],
                "text": repair_map.get(s["id"], s["text"]),
            }
        )
    clip["corrected_segments"] = polished

    new_hooks = [str(h).strip() for h in (resp.get("hook_options") or []) if str(h).strip()]
    if new_hooks:
        clip["hook_options"] = new_hooks[:3]


def refine_curated_clips_transcripts(
    config: dict[str, Any],
    clips: list[dict[str, Any]],
    refined_segments: list[dict[str, Any]],
    client: OllamaClient | None = None,
    logger: logging.Logger | None = None,
) -> list[dict[str, Any]]:
    """Run focused Pass 3 line-by-line Thai/English repair on precision-transcribed clip segments."""
    if not clips or not refined_segments:
        return clips

    ollama_cfg = config.get("ollama", {})
    llm = client or OllamaClient(
        base_url=str(ollama_cfg.get("base_url", "http://127.0.0.1:11434/v1")),
        model=str(ollama_cfg.get("model", "gemma4:12b")),
        context_length=int(ollama_cfg.get("context_length", 32768)),
        temperature=0.15,
        timeout_seconds=int(ollama_cfg.get("timeout_seconds", 300)),
        logger=logger,
    )
    try:
        for clip in clips:
            _polish_clip_lines_with_llm(llm, clip, refined_segments, logger=logger)
    finally:
        if bool(ollama_cfg.get("unload_after_use", True)):
            llm.unload_model()
        release_cuda_memory(logger=logger)
    return clips


def run_step2(
    config: dict[str, Any],
    step1_data: dict[str, Any],
    run_dir: Path,
    client: OllamaClient | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Execute Two-Pass Multimodal Shot Selection via Ollama gemma4:12b."""
    ollama_cfg = config.get("ollama", {})
    paths_cfg = config.get("paths", {})
    ffmpeg_bin = str(paths_cfg.get("ffmpeg_bin", "ffmpeg"))

    candidates = step1_data.get("candidates") or []
    media_info = step1_data["media_info"]
    video_path = Path(media_info["video_path"])
    video_duration = float(media_info.get("duration", 0.0))
    transcript_segments = step1_data.get("transcript_segments") or []
    spikes = step1_data.get("spikes") or []

    if not candidates:
        raise ValueError("No candidate clips found in Step 1 output; cannot curate highlights.")

    run_dir.mkdir(parents=True, exist_ok=True)
    system_prompt = load_system_prompt(config)
    llm = client or OllamaClient(
        base_url=str(ollama_cfg.get("base_url", "http://127.0.0.1:11434/v1")),
        model=str(ollama_cfg.get("model", "gemma4:12b")),
        context_length=int(ollama_cfg.get("context_length", 32768)),
        temperature=float(ollama_cfg.get("temperature", 0.2)),
        timeout_seconds=int(ollama_cfg.get("timeout_seconds", 300)),
        logger=logger,
    )

    max_pass1 = int(ollama_cfg.get("max_pass1_clips", 5))
    keyframe_pcts = [
        float(p)
        for p in ollama_cfg.get(
            "keyframe_percentages", [0.04, 0.17, 0.31, 0.45, 0.59, 0.73, 0.87, 0.96]
        )
    ]
    keyframe_width = int(ollama_cfg.get("keyframe_width", 960))
    keyframes_root = run_dir / "keyframes"

    verified_clips: list[dict[str, Any]] = []
    try:
        # Pass 1: Text + dB pacing selection
        if logger:
            logger.info("Running Pass 1 (Text & Pacing) on %d candidates via %s...", len(candidates), llm.model)
        pass1_prompt = _format_candidates_for_pass1(candidates, max_pass1_clips=max_pass1)
        pass1_raw = llm.chat_json(system_prompt=system_prompt, user_content=pass1_prompt)
        pass1_selected_raw = pass1_raw.get("selected_clips") or []

        pass1_clips: list[dict[str, Any]] = []
        for idx, raw_clip in enumerate(pass1_selected_raw[:max_pass1], start=1):
            norm = _normalize_clip(raw_clip, idx, video_duration, transcript_segments, spikes)
            if norm is not None:
                pass1_clips.append(norm)

        if not pass1_clips:
            raise ValueError("Pass 1 returned no valid clips matching the required schema.")

        if logger:
            logger.info("Pass 1 selected %d clips. Extracting keyframes for Pass 2...", len(pass1_clips))

        # Pass 2: Extract 4 keyframes per clip and run multimodal visual verification
        for idx, draft in enumerate(pass1_clips, start=1):
            clip_id = draft["clip_id"]
            keyframes = extract_clip_keyframes(
                video_path=video_path,
                clip_id=clip_id,
                start_time=draft["start_time"],
                end_time=draft["end_time"],
                output_dir=keyframes_root / clip_id,
                percentages=keyframe_pcts,
                width=keyframe_width,
                ffmpeg_bin=ffmpeg_bin,
                logger=logger,
            )

            try:
                if logger:
                    logger.info("Running Pass 2 (Visual Verification) for %s...", clip_id)
                pass2_content = _build_pass2_content(draft, keyframes)
                pass2_raw = llm.chat_json(system_prompt=system_prompt, user_content=pass2_content)
                p2_list = pass2_raw.get("selected_clips") or []
                if p2_list:
                    verified = _normalize_clip(
                        p2_list[0], idx, video_duration, transcript_segments, spikes
                    )
                    if verified is not None:
                        verified["keyframes"] = keyframes
                        verified["pass1_score"] = draft["viral_score"]
                        verified_clips.append(verified)
                        continue
            except Exception as exc:
                if logger:
                    logger.warning("Pass 2 verification failed for %s (%s); keeping Pass 1 draft.", clip_id, exc)

            draft["keyframes"] = keyframes
            draft["pass1_score"] = draft["viral_score"]
            verified_clips.append(draft)
    finally:
        if bool(ollama_cfg.get("unload_after_use", True)):
            llm.unload_model()
        release_cuda_memory(logger=logger)

    final_clips = filter_verified_clips(
        verified_clips,
        min_viral_score=float(ollama_cfg.get("min_viral_score", 7.0)),
        min_final_clips=int(ollama_cfg.get("min_final_clips", 3)),
        max_final_clips=int(ollama_cfg.get("max_final_clips", 5)),
        min_acceptable_score=float(ollama_cfg.get("min_acceptable_score", 5.0)),
    )

    output_payload = {
        "run_id": step1_data["run_id"],
        "media_info": media_info,
        "selected_clips": final_clips,
        "all_verified_clips": verified_clips,
    }
    output_json = run_dir / "step2_output.json"
    output_json.write_text(json.dumps(output_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if logger:
        logger.info("Saved Step 2 curated output (%d final clips) -> %s", len(final_clips), output_json)
    return output_payload


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Step 2: Multimodal two-pass shot selection (gemma4:12b)")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--run-dir", required=True, help="Workspace directory containing step1_output.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = setup_logger("step2_llm_curator", cfg["resolved_paths"].get("log_dir"))
    run_dir = Path(args.run_dir)
    step1_data = json.loads((run_dir / "step1_output.json").read_text(encoding="utf-8"))
    run_step2(config=cfg, step1_data=step1_data, run_dir=run_dir, logger=logger)


if __name__ == "__main__":
    main()
