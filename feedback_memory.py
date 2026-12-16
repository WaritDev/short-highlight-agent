"""Continuous feedback & preference learning loop backed by Telegram & local JSONL memory.

Workflow (no 24/7 bot daemon required):
  1. When `main_pipeline.py` delivers preview clips via Telegram `sendVideo`, it attaches
     compact Inline Keyboard buttons (`🔥 เด็ด`, `😐 ธรรมดา`, `📝 ซับเพี้ยน`, `📷 กล้องผิด`)
     and records sent clip metadata + Telegram `message_id` in `delivered_clips.jsonl`.
  2. Before each pipeline run (02:30 AM or manual), `sync_telegram_feedback()` polls
     Telegram `/getUpdates`, saves button taps and text replies into `feedback_memory.jsonl`,
     extracts any corrected vocabulary into `personal_glossary`, and acknowledges taps.
  3. Step 1 & Step 2 read this accumulated taste memory to:
     - Inject dynamic few-shot LIKED & AVOID examples into `gemma4:12b` prompts
     - Apply bounded adaptive category score adjustments (`[-1.0, +1.0]`)
     - Merge learned personal/gaming terms into Whisper hotwords & Pass 3 glossary
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
from pathlib import Path
from typing import Any

from pipeline_utils import clamp

_GLOSSARY_PREFIX_RE = re.compile(r"^(?:แก้คำ|แก้เป็น|ศัพท์|คำ|fix|glossary)\s*[:：]\s*(.+)$", re.IGNORECASE)


def build_clip_feedback_markup(run_id: str, clip_id: str) -> str:
    """Build Telegram InlineKeyboardMarkup JSON string for one-tap morning feedback."""
    # Keep callback_data strictly <= 64 bytes (Telegram Bot API limit)
    rid = str(run_id)[-15:]
    cid = str(clip_id)[:14]
    keyboard = {
        "inline_keyboard": [
            [
                {"text": "🔥 เด็ด (ชอบ)", "callback_data": f"fb:like:{rid}:{cid}"},
                {"text": "😐 ธรรมดา", "callback_data": f"fb:boring:{rid}:{cid}"},
            ],
            [
                {"text": "📝 ซับเพี้ยน", "callback_data": f"fb:bad_sub:{rid}:{cid}"},
                {"text": "📷 กล้องผิด", "callback_data": f"fb:bad_cam:{rid}:{cid}"},
            ],
        ]
    }
    return json.dumps(keyboard, ensure_ascii=False)


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                rows.append(obj)
        except json.JSONDecodeError:
            continue
    return rows


def record_delivered_clip(
    delivered_path: Path,
    run_id: str,
    clip: dict[str, Any],
    telegram_message_id: int | None = None,
) -> None:
    """Persist metadata for a delivered clip so later Telegram reactions/replies map back cleanly."""
    hook = ""
    hooks = clip.get("hook_options") or []
    if hooks:
        hook = str(hooks[0]).strip()
    record = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "run_id": str(run_id),
        "run_id_suffix": str(run_id)[-15:],
        "clip_id": str(clip.get("clip_id", "clip_01")),
        "telegram_message_id": telegram_message_id,
        "category": str(clip.get("category", "")),
        "scene_type": str(clip.get("scene_type", "")),
        "viral_score": float(clip.get("viral_score", 0.0) or 0.0),
        "hook": hook,
        "duration": float(clip.get("duration", 0.0) or 0.0),
    }
    _append_jsonl(delivered_path, record)


def _lookup_delivered(
    delivered_rows: list[dict[str, Any]],
    run_suffix: str = "",
    clip_id: str = "",
    message_id: int | None = None,
) -> dict[str, Any] | None:
    for row in reversed(delivered_rows):
        if message_id is not None and row.get("telegram_message_id") == message_id:
            return row
        if run_suffix and clip_id:
            if row.get("run_id_suffix") == run_suffix and row.get("clip_id") == clip_id:
                return row
    return None


def _extract_glossary_terms(note_text: str) -> list[str]:
    """Extract custom words/corrections when user writes 'แก้คำ: ...' or 'ศัพท์: ...'."""
    terms: list[str] = []
    for line in str(note_text).splitlines():
        stripped = line.strip()
        m = _GLOSSARY_PREFIX_RE.match(stripped)
        if m:
            raw_items = re.split(r"[,/|;]+", m.group(1))
            for item in raw_items:
                tok = item.strip()
                if tok and len(tok) <= 60:
                    terms.append(tok)
    return terms


def _load_state(state_path: Path) -> dict[str, Any]:
    if not state_path.exists():
        return {"last_update_id": 0, "personal_glossary": []}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("last_update_id", 0)
            data.setdefault("personal_glossary", [])
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"last_update_id": 0, "personal_glossary": []}


def _save_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def sync_telegram_feedback(
    telegram_cfg: dict[str, Any],
    data_root: Path,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Poll Telegram getUpdates once for button taps & replies, storing taste feedback locally."""
    bot_token = str(telegram_cfg.get("bot_token") or "").strip()
    chat_id = str(telegram_cfg.get("chat_id") or "").strip()
    if not bool(telegram_cfg.get("enabled", True)) or not bot_token or not chat_id:
        return {"synced": 0, "glossary_added": 0}

    state_path = data_root / "feedback_state.json"
    memory_path = data_root / "feedback_memory.jsonl"
    delivered_path = data_root / "delivered_clips.jsonl"

    state = _load_state(state_path)
    last_uid = int(state.get("last_update_id", 0))
    delivered_rows = _read_jsonl(delivered_path)
    glossary: list[str] = [str(g).strip() for g in state.get("personal_glossary", []) if str(g).strip()]

    import requests  # type: ignore

    api_base = f"https://api.telegram.org/bot{bot_token}"
    try:
        resp = requests.get(
            f"{api_base}/getUpdates",
            params={"offset": last_uid + 1, "limit": 100, "timeout": 2},
            timeout=12,
        )
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        if logger:
            logger.debug("Could not sync Telegram feedback (%s); skipping.", exc)
        return {"synced": 0, "glossary_added": 0}

    updates = payload.get("result") or []
    synced = 0
    glossary_added = 0
    max_uid = last_uid

    label_th = {
        "like": "🔥 เด็ด (จำสไตล์นี้ไว้แล้ว)",
        "boring": "😐 ธรรมดา (จะลดคะแนนแนวนี้)",
        "bad_sub": "📝 ซับเพี้ยน (บันทึกไว้ปรับปรุง)",
        "bad_cam": "📷 กล้องไม่ตรง (บันทึกไว้แล้ว)",
    }

    for upd in updates:
        if not isinstance(upd, dict):
            continue
        uid = int(upd.get("update_id", 0))
        if uid > max_uid:
            max_uid = uid

        cb = upd.get("callback_query")
        if isinstance(cb, dict):
            cb_msg = cb.get("message") or {}
            cb_chat = str((cb_msg.get("chat") or {}).get("id", ""))
            if cb_chat and cb_chat != chat_id:
                continue
            data_str = str(cb.get("data", ""))
            parts = data_str.split(":")
            if len(parts) == 4 and parts[0] == "fb":
                verdict, run_suffix, clip_id = parts[1], parts[2], parts[3]
                matched = _lookup_delivered(
                    delivered_rows,
                    run_suffix=run_suffix,
                    clip_id=clip_id,
                    message_id=cb_msg.get("message_id"),
                )
                entry = {
                    "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "source": "telegram_button",
                    "verdict": verdict,
                    "run_id": (matched or {}).get("run_id", run_suffix),
                    "clip_id": clip_id,
                    "category": (matched or {}).get("category", ""),
                    "scene_type": (matched or {}).get("scene_type", ""),
                    "hook": (matched or {}).get("hook", ""),
                    "viral_score": (matched or {}).get("viral_score", 0.0),
                    "note": "",
                }
                _append_jsonl(memory_path, entry)
                synced += 1
                try:
                    requests.post(
                        f"{api_base}/answerCallbackQuery",
                        json={"callback_query_id": cb.get("id"), "text": label_th.get(verdict, "บันทึกแล้ว ✅")},
                        timeout=8,
                    )
                except Exception:
                    pass
            continue

        msg = upd.get("message")
        if isinstance(msg, dict):
            msg_chat = str((msg.get("chat") or {}).get("id", ""))
            if msg_chat and msg_chat != chat_id:
                continue
            text = str(msg.get("text") or msg.get("caption") or "").strip()
            if not text:
                continue
            reply_to = msg.get("reply_to_message") or {}
            reply_mid = reply_to.get("message_id")
            matched = _lookup_delivered(delivered_rows, message_id=reply_mid) if reply_mid else None

            new_terms = _extract_glossary_terms(text)
            for term in new_terms:
                if term not in glossary:
                    glossary.append(term)
                    glossary_added += 1

            if matched is not None or new_terms or text.startswith(("!", "/fb")):
                verdict = "note"
                lower = text.lower()
                if any(k in lower for k in ("เด็ด", "ดี", "ชอบ", "ผ่าน", "🔥")):
                    verdict = "like"
                elif any(k in lower for k in ("ธรรมดา", "น่าเบื่อ", "ไม่ดี", "ลบ", "😐")):
                    verdict = "boring"
                elif any(k in lower for k in ("ซับ", "ผิดคำ", "แก้คำ", "แก้เป็น")):
                    verdict = "bad_sub"
                elif any(k in lower for k in ("กล้อง", "webcam", "ครอป")):
                    verdict = "bad_cam"

                _append_jsonl(
                    memory_path,
                    {
                        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
                        "source": "telegram_reply",
                        "verdict": verdict,
                        "run_id": (matched or {}).get("run_id", ""),
                        "clip_id": (matched or {}).get("clip_id", ""),
                        "category": (matched or {}).get("category", ""),
                        "scene_type": (matched or {}).get("scene_type", ""),
                        "hook": (matched or {}).get("hook", ""),
                        "viral_score": (matched or {}).get("viral_score", 0.0),
                        "note": text[:300],
                    },
                )
                synced += 1

    if max_uid > last_uid or glossary_added > 0:
        state["last_update_id"] = max_uid
        state["personal_glossary"] = glossary[-80:]
        _save_state(state_path, state)

    if logger and (synced or glossary_added):
        logger.info(
            "Synced %d Telegram feedback events (%d new personal glossary terms).",
            synced,
            glossary_added,
        )
    return {"synced": synced, "glossary_added": glossary_added}


def load_personal_glossary(data_root: Path) -> list[str]:
    """Load user-taught vocabulary from Telegram corrections."""
    state = _load_state(data_root / "feedback_state.json")
    return [str(t).strip() for t in (state.get("personal_glossary") or []) if str(t).strip()]


def compute_category_adjustments(memory_path: Path) -> dict[str, float]:
    """Compute bounded per-category score adjustments [-1.0, +1.0] from historical verdicts."""
    rows = _read_jsonl(memory_path)
    counts: dict[str, dict[str, int]] = {}
    for row in rows:
        cat = str(row.get("category") or "").strip()
        verdict = str(row.get("verdict") or "").strip()
        if not cat or verdict not in {"like", "boring"}:
            continue
        bucket = counts.setdefault(cat, {"like": 0, "boring": 0})
        bucket[verdict] += 1

    adjustments: dict[str, float] = {}
    for cat, stats in counts.items():
        total = stats["like"] + stats["boring"]
        if total < 2:
            continue
        approval = (stats["like"] - stats["boring"]) / float(total)
        # Smooth ramp: full adjustment once >= 5 signals in that category
        confidence = min(1.0, total / 5.0)
        adjustments[cat] = round(clamp(approval * 0.9 * confidence, -1.0, 1.0), 2)
    return adjustments


def build_feedback_prompt_context(
    data_root: Path,
    max_good: int = 3,
    max_bad: int = 4,
) -> str:
    """Format accumulated user taste profile (LIKED vs AVOID examples) for Pass 1 & Pass 2 prompts."""
    memory_path = data_root / "feedback_memory.jsonl"
    rows = _read_jsonl(memory_path)
    if not rows:
        return ""

    liked = [r for r in rows if r.get("verdict") == "like" and (r.get("hook") or r.get("note"))]
    disliked = [
        r for r in rows
        if r.get("verdict") in {"boring", "bad_sub", "bad_cam"} and (r.get("hook") or r.get("note"))
    ]

    lines: list[str] = []
    if liked:
        lines.append("STREAMER TASTE MEMORY - MORE LIKE THESE (user clicked LIKE 🔥):")
        for r in liked[-max_good:]:
            note = f" | user_note={r['note']}" if r.get("note") else ""
            lines.append(
                f"  + [{r.get('category', 'clip')}, scene={r.get('scene_type', 'unknown')}] "
                f"hook={r.get('hook', '')!r}{note}"
            )
    if disliked:
        lines.append("STREAMER TASTE MEMORY - AVOID THESE PATTERNS:")
        for r in disliked[-max_bad:]:
            note = f" | user_note={r['note']}" if r.get("note") else ""
            lines.append(
                f"  - [{r.get('verdict')}, {r.get('category', 'clip')}, scene={r.get('scene_type', 'unknown')}] "
                f"hook={r.get('hook', '')!r}{note}"
            )

    adj = compute_category_adjustments(memory_path)
    if adj:
        adj_str = ", ".join(f"{k}: {v:+.2f}" for k, v in sorted(adj.items()))
        lines.append(f"Category preference bias learned from feedback: {adj_str}")

    return "\n".join(lines)
