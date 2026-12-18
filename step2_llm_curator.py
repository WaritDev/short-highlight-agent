"""Step 2: Multimodal two-pass shot selection using Ollama (gemma4:12b).

Pass 1: Evaluates 8-12 candidate transcript + dB spike windows to pick top 3-5 viral clips,
        tighten start/end times, fix Thai gaming slang, and draft hook titles.
Pass 2: Extracts 4 keyframes per clip (0%, 35%, 70%, 95%) via FFmpeg and sends them to
        gemma4:12b vision input to verify action/reactions and assign final viral_score.
"""

from __future__ import annotations

import base64
import inspect
import io
import json
import logging
import os
import re
import time
import unicodedata
import wave
from pathlib import Path
from typing import Any

from pipeline_utils import clamp, load_config, release_cuda_memory, run_command, setup_logger

DEFAULT_EDITOR_SYSTEM_PROMPT = """You are an elite short-form video editor and retention strategist for top Thai gaming and variety streamers (TikTok, YouTube Shorts, Instagram Reels). Your job is to analyze raw livestream transcripts, audio/speech excitement metrics, and extracted video keyframes/contact sheets to identify high-retention viral moments.

### EDITING & RETENTION RULES:
1. **The 2-Second Hook Rule:** Never start a clip with dead air, throat clearing, or slow rambling. Set `start_time` 0.3–0.5 seconds before the exact sentence or action that creates immediate curiosity, tension, or laughter.
2. **Tight Endings:** Cut `end_time` immediately after the punchline, reaction, or clutch play finishes. Never leave trailing silence.
3. **Teaser Cold Open (`teaser_segment`):** Identify the single most intense 1.5–2.0 second climax inside the clip (scream, huge laugh, final headshot) to be duplicated at `00:00` as a cold-open hook.
4. **Thai + English Gaming Slang Correction (Line-by-Line Fidelity):** `faster-whisper` / Thai Whisper fine-tunes often mishear or Thai-transliterate gaming callouts (e.g., "โรบัค"/"โลบัค" -> "Robux", "แวลอแรนต์" -> "Valorant", "ฟ้าวล้าค์" -> "ฟลอว์เลส", "STEEM" -> "สตรีม", "โอนไลฟ์" -> "ออนไลฟ์", "บรู" -> "โบร", "โลวแล้ว" -> "โลว์แล้ว", "คัฟเว่อ" -> "คัฟเวอร์", "ชุบหน่อย", "ตีป้อม", "แตกหนึ่ง", "สไปค์", "คลัทช์", "อัลติ", "แคมป์มิด"). Preserve spoken Thai particles (นะ, นะคะ, นะครับ, ครับ, ค่ะ, อ่ะ, เลย, ดิ, ว่ะ) and keep English words/sentences in English with accurate spelling and casing (e.g., Robux, Steam, YouTube, Valorant, bro, clutch, flawless, GG) — NEVER translate English lines into Thai, and NEVER invent Thai dialogue out of unintelligible low-confidence noise. In `corrected_segments`, keep EVERY spoken transcript line inside `[start_time, end_time]` 1-to-1 with its exact `start`/`end` timestamps. NEVER drop lines, NEVER merge unrelated lines into one summary line, and NEVER invent dialogue that was not spoken.
5. **Human, Trendy, Payoff-First Thai Hook Titles (`hook_options`):** Base hooks directly on the REAL punchline, fail, clutch, or reaction happening inside the clip — short, casual, spicy, relatable (MAX 26 characters!). NEVER use robotic AI clichés like "เมื่อ...", "จังหวะนี้คือที่สุด", "มาดูกันว่า", "ในคลิปนี้", "ความลับของ...", "อย่าหาทำถ้าไม่รู้", or formal written Thai. Good examples: "เพื่อนกูไม่แผ่วเลย 💀", "ปากดีปุ๊บ โดนปั๊บ 😂", "1v4 แบบงงๆ", "เอ็งใจเย็นก่อนเพื่อน", "ช็อตนี้โคตรได้!", "โดนแกงทั้งตี้ 😭".
6. **Strict Scene Classification & Quality Filter (`scene_type`, `detected_game`, `visible_context`):** Classify EVERY clip's dominant visual context accurately as one of: `clutch_or_kill`, `funny_fail_in_game`, `active_gameplay`, `irl_chatting`, `agent_select_or_menu`, `loading_or_scoreboard`. Also optionally identify `detected_game` (e.g., `"Valorant"`, `"CS2"`, `"Just Chatting"`) and `visible_context` (up to 6 concise visible UI hints like map, site, agents, weapons, score, or killfeed). Routine `agent_select_or_menu` and `loading_or_scoreboard` clips MUST be scored below `5.0` unless there is an unmistakable viral punchline or uncontrollable laughter. Prefer 1 genuinely great gameplay/reaction clip over 3 mediocre lobby/chat clips!
7. **Dynamic Pacing Markers:** Mark exact timestamps inside the clip where DaVinci Resolve and the preview renderer should apply a `120% punch-in zoom` (`ZOOM_IN_120` on funny faces or sudden reactions) or trigger an SFX (`SFX_BOOM` for heavy impacts/climax, `SFX_WHOOSH` for quick transitions).
8. **Manual Markers & Quote Highlights:** Candidates tagged `force_include=True` (`MANUAL_MARKER`) MUST ALWAYS be selected in `selected_clips` (tightening boundaries slightly only if dead air > 1.5s, never dropping them). Candidates tagged `QUOTE_MINER` are funny/storytelling moments that may have calm audio — judge them on comedic/story payoff, not dB volume.

### OUTPUT FORMAT (STRICT JSON ONLY):
Return a valid JSON object matching this exact schema. Do not include markdown fences or conversational text outside the JSON.

{
  "selected_clips": [
    {
      "clip_id": "clip_01",
      "viral_score": 8.5,
      "category": "funny_fail | intense_clutch | chat_banter | storytelling",
      "scene_type": "clutch_or_kill | funny_fail_in_game | active_gameplay | irl_chatting | agent_select_or_menu | loading_or_scoreboard",
      "detected_game": "Valorant",
      "visible_context": ["Ascent", "site A", "Jett", "Vandal"],
      "start_time": 1425.40,
      "end_time": 1468.10,
      "teaser_segment": {
        "start": 1461.00,
        "end": 1462.80
      },
      "hook_options": [
        "พาดหัวสั้นแนวชวนสงสัย (ไม่เกิน 26 ตัวอักษร)",
        "พาดหัวแนวปั่น/ตลก (ไม่เกิน 26 ตัวอักษร)",
        "พาดหัวแนวโชว์สกิล/ตึงๆ (ไม่เกิน 26 ตัวอักษร)"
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
_THAI_TO_ASCII_RE = re.compile(r"(?<=[\u0E00-\u0E7F])(?=[A-Za-z0-9])")
_ASCII_TO_THAI_RE = re.compile(r"(?<=[A-Za-z0-9])(?=[\u0E00-\u0E7F])")
_MULTI_SPACE_RE = re.compile(r"\s+")

_DEFAULT_CUSTOM_GLOSSARY = [
    "Valorant",
    "Robux",
    "Steam",
    "YouTube",
    "Twitch",
    "Discord",
    "OBS",
    "AI",
    "site A",
    "site B",
    "site C",
    "bait",
    "flank",
    "cover",
    "clutch",
    "ace",
    "mid",
    "heaven",
    "CT",
    "Vandal",
    "Phantom",
    "Operator",
    "โรบัค (Robux)",
    "แวลอแรนต์ (Valorant)",
    "ฟลอว์เลส (flawless)",
    "สตรีม (stream)",
    "คลัทช์ (clutch)",
    "สไปค์ (spike)",
    "อัลติ (ulti)",
    "โลว์แล้ว (low)",
    "คัฟเวอร์ (cover)",
    "โบร (bro)",
]
_NON_GAME_PROFILE_IDS = {"irl_chatting", "just_chatting", "irl", "none"}
_GAME_PROFILE_CACHE: dict[tuple[str, int], dict[str, Any]] = {}


def _normalize_game_id(raw_game: Any) -> str:
    """Normalize a game name or ID (e.g. 'Valorant' -> 'valorant', 'Just Chatting' -> 'just_chatting')."""
    text = str(raw_game or "").strip().lower()
    if not text:
        return ""
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")


def load_game_profile(game_id: str | None = None, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load prompts/game_profiles/<game_id>.yaml safely via yaml.safe_load with mtime caching."""
    norm_id = _normalize_game_id(game_id)
    if not norm_id or norm_id in _NON_GAME_PROFILE_IDS:
        return {}

    cfg = config or {}
    resolved = cfg.get("resolved_paths") or {}
    streamer_cfg = cfg.get("streamer") or {}
    raw_dir = resolved.get("game_profiles_dir") or streamer_cfg.get("game_profiles_dir") or "prompts/game_profiles"
    profiles_dir = Path(str(raw_dir))
    if not profiles_dir.is_absolute():
        profiles_dir = Path(__file__).resolve().parent / profiles_dir

    yaml_path = profiles_dir / f"{norm_id}.yaml"
    if not yaml_path.is_file():
        yml_path = profiles_dir / f"{norm_id}.yml"
        if not yml_path.is_file():
            return {}
        yaml_path = yml_path

    try:
        mtime_ns = yaml_path.stat().st_mtime_ns
    except OSError:
        return {}

    cache_key = (str(yaml_path.resolve()), mtime_ns)
    if cache_key in _GAME_PROFILE_CACHE:
        return dict(_GAME_PROFILE_CACHE[cache_key])

    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        profile = dict(loaded) if isinstance(loaded, dict) else {}
    except Exception:
        profile = {}

    if profile:
        _GAME_PROFILE_CACHE[cache_key] = profile
    return dict(profile)


def _resolve_clip_game_profile(clip: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Pick active game profile from clip['detected_game'] or streamer.default_game unless irl_chatting."""
    scene_type = str(clip.get("scene_type") or "").strip().lower()
    detected_norm = _normalize_game_id(clip.get("detected_game"))
    if detected_norm in _NON_GAME_PROFILE_IDS:
        return {}
    if detected_norm:
        profile = load_game_profile(detected_norm, config=config)
        if profile:
            return profile
    if scene_type != "irl_chatting":
        default_game = str(((config or {}).get("streamer") or {}).get("default_game") or "valorant").strip()
        if default_game:
            return load_game_profile(default_game, config=config)
    return {}


def _extract_game_profile_terms(profile: dict[str, Any]) -> list[str]:
    """Collect deduplicated callouts, weapons, and agent names from a loaded game profile."""
    terms: list[str] = []
    seen: set[str] = set()
    for section in ("callouts_and_tactics", "mechanics_and_weapons", "agents"):
        for item in profile.get(section) or []:
            term = str(item).strip()
            if term and term.lower() not in seen:
                seen.add(term.lower())
                terms.append(term)
    return terms


def _format_game_profile_sections(profile: dict[str, Any], clip: dict[str, Any]) -> dict[str, str]:
    """Format concise Game Context, Callout Glossary, and Phonetic Trap Hints for Pass 3 prompts."""
    visible_raw = clip.get("visible_context") or []
    visible_items = [str(v).strip() for v in visible_raw if str(v).strip()][:6] if isinstance(visible_raw, list) else []
    game_name = str(profile.get("display_name") or profile.get("game_id") or clip.get("detected_game") or "").strip()

    ctx_parts: list[str] = []
    if game_name:
        ctx_parts.append(f"Game={game_name}")
    if visible_items:
        ctx_parts.append(f"Visible UI={', '.join(visible_items)}")
    style_guidance = str(profile.get("subtitle_style_guidance") or "").strip()
    if style_guidance:
        ctx_parts.append(style_guidance)

    callout_terms = _extract_game_profile_terms(profile)
    traps = [str(t).strip() for t in (profile.get("phonetic_traps") or []) if str(t).strip()]
    return {
        "game_context": " | ".join(ctx_parts),
        "callout_glossary": ", ".join(callout_terms[:45]),
        "phonetic_traps": " ; ".join(traps[:12]),
    }
_BANNED_HOOK_PREFIXES = ("เมื่อ",)
_BANNED_HOOK_SUBSTRINGS = (
    "จังหวะนี้คือที่สุด",
    "มาดูกันว่า",
    "ในคลิปนี้",
    "ความลับของ",
    "อย่าหาทำถ้าไม่รู้",
)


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

    supports_vision: bool = True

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
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Send a text or multimodal chat request to Ollama (native /api/chat with think=False)."""
        import requests  # type: ignore

        effective_temp = self.temperature if temperature is None else float(temperature)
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
            "options": {"num_ctx": self.context_length, "temperature": effective_temp},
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
            "temperature": effective_temp,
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


class DeepSeekTextClient:
    """OpenAI-compatible text-only client for DeepSeek API (Pass 1 & Pass 3)."""

    supports_vision: bool = False

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-chat",
        temperature: float = 0.15,
        timeout_seconds: int = 60,
        disable_thinking: bool = True,
        logger: logging.Logger | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.disable_thinking = bool(disable_thinking)
        self.logger = logger

    def chat_json(
        self,
        system_prompt: str,
        user_content: str | list[dict[str, Any]],
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Send a strict text-only JSON request to DeepSeek /chat/completions."""
        import requests  # type: ignore

        if not self.api_key:
            raise ValueError("DEEPSEEK_API_KEY is not configured.")

        if isinstance(user_content, list):
            user_text = "\n".join(
                str(part.get("text", ""))
                for part in user_content
                if isinstance(part, dict) and part.get("type") == "text"
            ).strip()
        else:
            user_text = str(user_content)

        effective_temp = self.temperature if temperature is None else float(temperature)
        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": effective_temp,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
        }
        if self.disable_thinking:
            payload["thinking"] = {"type": "disabled"}
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        resp = requests.post(url, json=payload, headers=headers, timeout=self.timeout_seconds)
        resp.raise_for_status()
        body = resp.json()
        choices = body.get("choices") or []
        if not choices:
            raise ValueError(f"DeepSeek returned no choices: {body}")

        message = choices[0].get("message") or {}
        content = message.get("content", "")
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        return extract_json_payload(str(content))

    def unload_model(self) -> None:
        """Remote API uses zero local GPU VRAM; never call Ollama unload."""
        return None


class GeminiAudioClient:
    """HTTP client for Gemini Multimodal Audio+Vision JSON generation (Pass 3 subtitle verification)."""

    supports_vision: bool = True
    supports_audio: bool = True

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        fallback_model: str = "",
        temperature: float = 0.1,
        timeout_seconds: int = 90,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        logger: logging.Logger | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.model = model.strip() or "gemini-2.5-flash"
        self.fallback_model = fallback_model.strip()
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.base_url = base_url.rstrip("/")
        self.logger = logger

    def _sanitize_error(self, exc: Exception) -> str:
        msg = str(exc)
        if self.api_key:
            msg = msg.replace(self.api_key, "[REDACTED]")
        return msg

    def _post_generate(
        self,
        target_model: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        import requests  # type: ignore

        url = f"{self.base_url}/models/{target_model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        req_payload = dict(payload)
        gen_cfg = dict(req_payload.get("generationConfig") or {})
        if target_model.startswith("gemini-2.5"):
            gen_cfg.setdefault("thinkingConfig", {"thinkingBudget": 0})
        else:
            gen_cfg.pop("thinkingConfig", None)
        req_payload["generationConfig"] = gen_cfg

        transient_codes = {429, 500, 502, 503, 504}
        backoffs = (1.5, 3.0)
        req_exc_cls = getattr(requests, "RequestException", None)

        for attempt in range(len(backoffs) + 1):
            try:
                resp = requests.post(
                    url,
                    json=req_payload,
                    headers=headers,
                    timeout=self.timeout_seconds,
                )
                status = getattr(resp, "status_code", None)
                if isinstance(status, int) and status in transient_codes and attempt < len(backoffs):
                    time.sleep(backoffs[attempt])
                    continue
                resp.raise_for_status()
                body = resp.json()
                candidates = body.get("candidates") or []
                if not candidates:
                    raise ValueError(f"Gemini returned no candidates: {body}")
                parts = (candidates[0].get("content") or {}).get("parts") or []
                text_out = "".join(
                    str(p.get("text", ""))
                    for p in parts
                    if isinstance(p, dict) and not p.get("thought") and p.get("text")
                ).strip()
                if not text_out:
                    raise ValueError(f"Gemini returned empty text parts: {body}")
                return extract_json_payload(text_out)
            except Exception as exc:
                err_status = getattr(getattr(exc, "response", None), "status_code", None)
                is_transient = (
                    (isinstance(err_status, int) and err_status in transient_codes)
                    or (
                        req_exc_cls is not None
                        and isinstance(exc, req_exc_cls)
                        and not (isinstance(err_status, int) and err_status not in transient_codes)
                    )
                )
                if is_transient and attempt < len(backoffs):
                    time.sleep(backoffs[attempt])
                    continue
                sanitized = self._sanitize_error(exc)
                if isinstance(err_status, int) and err_status in (401, 403):
                    raise PermissionError(f"Gemini auth error ({err_status}, {target_model}): {sanitized}") from None
                raise RuntimeError(f"Gemini request failed ({target_model}): {sanitized}") from None

        raise RuntimeError(f"Gemini request failed ({target_model}) after retries.")

    def chat_json(
        self,
        system_prompt: str,
        user_content: str | list[dict[str, Any]],
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Send multimodal text + optional WAV audio + optional JPEG frames to Gemini generateContent."""
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is not configured.")

        gemini_parts: list[dict[str, Any]] = []
        if isinstance(user_content, list):
            for part in user_content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "text":
                    txt = str(part.get("text", ""))
                    if txt:
                        gemini_parts.append({"text": txt})
                elif ptype == "audio_wav":
                    b64 = str(part.get("audio_b64", "")).strip()
                    if b64:
                        gemini_parts.append({"inlineData": {"mimeType": "audio/wav", "data": b64}})
                elif ptype == "input_audio":
                    audio_obj = part.get("input_audio") or {}
                    b64 = str(audio_obj.get("data", "")).strip()
                    fmt = str(audio_obj.get("format", "wav")).strip().lower() or "wav"
                    if b64:
                        gemini_parts.append({"inlineData": {"mimeType": f"audio/{fmt}", "data": b64}})
                elif ptype == "image_url":
                    img_url = str((part.get("image_url") or {}).get("url", ""))
                    if "," in img_url:
                        header, b64 = img_url.split(",", 1)
                        mime = "image/jpeg"
                        if ":" in header and ";" in header:
                            mime = header.split(":", 1)[1].split(";", 1)[0] or "image/jpeg"
                        gemini_parts.append({"inlineData": {"mimeType": mime, "data": b64}})
        else:
            gemini_parts.append({"text": str(user_content)})

        effective_temp = self.temperature if temperature is None else float(temperature)
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": gemini_parts}],
            "generationConfig": {
                "temperature": effective_temp,
                "responseMimeType": "application/json",
            },
        }
        try:
            return self._post_generate(self.model, payload)
        except PermissionError:
            raise
        except Exception as exc:
            if self.fallback_model and self.fallback_model != self.model:
                if self.logger:
                    self.logger.warning(
                        "Gemini model %s failed (%s); retrying fallback model %s.",
                        self.model,
                        self._sanitize_error(exc),
                        self.fallback_model,
                    )
                return self._post_generate(self.fallback_model, payload)
            raise

    def unload_model(self) -> None:
        """Remote API uses zero local GPU VRAM; never call Ollama unload."""
        return None


def _read_wav_mono_float(
    wav_path: Path | None,
    start_time: float,
    end_time: float,
) -> tuple[Any, int] | None:
    """Read [start_time, end_time] from a 16-bit PCM WAV file into mono float32 samples [-1, 1]."""
    if wav_path is None or not Path(wav_path).exists():
        return None
    if end_time <= start_time + 0.1:
        return None
    import numpy as np  # type: ignore

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        total_frames = wf.getnframes()
        if sr <= 0 or total_frames <= 0 or sampwidth != 2:
            return None
        i0 = max(0, int(start_time * sr))
        i1 = min(total_frames, int(end_time * sr))
        if i1 <= i0 + int(sr * 0.1):
            return None
        wf.setpos(i0)
        raw_bytes = wf.readframes(i1 - i0)

    pcm = np.frombuffer(raw_bytes, dtype=np.int16)
    if pcm.size == 0:
        return None
    if n_ch > 1:
        pcm = pcm.reshape(-1, n_ch).mean(axis=1)
    return pcm.astype(np.float32) / 32768.0, sr


def _slice_clip_wav_base64(
    mic_wav_path: Path | None,
    start_time: float,
    end_time: float,
    game_wav_path: Path | None = None,
    game_ref_gain: float = 0.25,
) -> str:
    """Slice and RMS-normalize [start_time, end_time] from mic_clean.wav (+ optional soft Track 3 game ref)."""
    try:
        import numpy as np  # type: ignore

        mic_loaded = _read_wav_mono_float(mic_wav_path, start_time, end_time)
        if mic_loaded is None:
            return ""
        audio, sr = mic_loaded

        # Active-speech RMS normalization (~ -18 dBFS) so quiet streamer speech is crisp
        target_rms = 10.0 ** (-18.0 / 20.0)
        abs_a = np.abs(audio)
        active = audio[abs_a > 0.004]
        rms = float(np.sqrt(np.mean((active if active.size >= 160 else audio) ** 2)))
        if rms > 1e-4:
            gain = min(18.0, target_rms / rms)
            audio = audio * gain

        # Softly mix Track 3 Game+Discord underneath normalized mic so Gemini hears callouts & game cues
        if game_wav_path is not None and float(game_ref_gain) > 0.0:
            game_loaded = _read_wav_mono_float(game_wav_path, start_time, end_time)
            if game_loaded is not None:
                g_audio, g_sr = game_loaded
                if g_sr != sr and g_audio.size > 1 and audio.size > 1:
                    g_audio = np.interp(
                        np.linspace(0.0, float(g_audio.size - 1), num=audio.size, dtype=np.float32),
                        np.arange(g_audio.size, dtype=np.float32),
                        g_audio,
                    ).astype(np.float32)
                if g_audio.size < audio.size:
                    g_audio = np.pad(g_audio, (0, audio.size - g_audio.size))
                elif g_audio.size > audio.size:
                    g_audio = g_audio[: audio.size]
                g_active = g_audio[np.abs(g_audio) > 0.003]
                g_rms = float(np.sqrt(np.mean((g_active if g_active.size >= 160 else g_audio) ** 2)))
                if g_rms > 1e-4:
                    g_scale = min(12.0, (target_rms * float(game_ref_gain)) / g_rms)
                    audio = audio + g_audio * g_scale

        audio = np.tanh(audio * 0.85) / 0.85
        audio = np.clip(audio, -0.98, 0.98)

        out_pcm = (audio * 32767.0).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as out_wf:
            out_wf.setnchannels(1)
            out_wf.setsampwidth(2)
            out_wf.setframerate(sr)
            out_wf.writeframes(out_pcm.tobytes())
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return ""


def _format_candidates_for_pass1(
    candidates: list[dict[str, Any]],
    max_pass1_clips: int,
    feedback_context: str = "",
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
        source_tag = str(cand.get("source") or "audio_spike")
        extra_tags = [f"source={source_tag}"]
        if cand.get("game_spike_count"):
            extra_tags.append(f"game_spikes={int(cand['game_spike_count'])}")
        if cand.get("force_include"):
            extra_tags.append("MANUAL_MARKER force_include=True (MUST SELECT)")
        if cand.get("marker_note"):
            extra_tags.append(f"marker_note={json.dumps(str(cand['marker_note']), ensure_ascii=False)}")
        if cand.get("highlight_quote"):
            extra_tags.append(f"highlight_quote={json.dumps(str(cand['highlight_quote']), ensure_ascii=False)}")
        if cand.get("quote_reason"):
            extra_tags.append(f"quote_reason={json.dumps(str(cand['quote_reason']), ensure_ascii=False)}")
        block = (
            f"### {cand['candidate_id']} | window={cand['start']:.2f}s..{cand['end']:.2f}s "
            f"(dur={cand['duration']:.1f}s) | peak_db={cand['peak_db']} dBFS "
            f"(+{cand['relative_db']} dB) | spike_score={cand['spike_score']} | "
            f"{' | '.join(extra_tags)} | obs_markers={markers_str} | chat_bursts={chat_str}\n"
            + "\n".join(seg_lines)
        )
        blocks.append(block)

    fb_section = f"{feedback_context}\n\n" if feedback_context else ""
    return (
        f"Analyze the following {len(candidates)} stream highlight candidates. "
        "ALWAYS include any candidate marked `force_include=True`. "
        "Prioritize moments with clear comedic payoff, witty quotes (`QUOTE_MINER`), clutch intensity (`game_spikes`), or dramatic reaction; "
        "when `game_spikes>0` or `force_include=True`, preserve silent pre-reaction combat buildup (gunfights/multikills) inside `start_time..end_time` rather than trimming to the final reaction only. "
        "Skip routine menu/lobby chatter or incoherent Whisper fragments. "
        f"Select 1 to {max_pass1_clips} top viral moments (plus all force_include=True manual markers), tighten start_time and end_time "
        "to remove long menu dead air, identify a 1.5-2.0s teaser_segment climax, draft 3 payoff-first Thai hook_options (<= 26 chars each), "
        "and generate edit_markers. Return STRICT JSON ONLY matching the schema.\n\n"
        + fb_section
        + "\n\n".join(blocks)
    )


def build_contact_sheet_image(
    keyframes: list[dict[str, Any]],
    output_path: Path,
    cols: int = 3,
    rows: int = 3,
    tile_w: int = 426,
    tile_h: int = 240,
) -> Path | None:
    """Stitch up to 9 keyframes into a timestamp-labeled 3x3 visual contact sheet for Pass 2."""
    valid = [kf for kf in keyframes if kf.get("path") and Path(str(kf["path"])).exists()]
    if len(valid) < 4:
        return None
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
    except ImportError:
        return None

    max_tiles = cols * rows
    if len(valid) > max_tiles:
        step = (len(valid) - 1) / float(max_tiles - 1)
        picked = [valid[round(i * step)] for i in range(max_tiles)]
    else:
        picked = valid[:max_tiles]

    canvas = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)
    for idx, kf in enumerate(picked):
        img = cv2.imread(str(kf["path"]))
        if img is None:
            continue
        tile = cv2.resize(img, (tile_w, tile_h))
        label = f"#{idx + 1} {float(kf['timestamp']):.1f}s ({int(float(kf['percentage']) * 100)}%)"
        cv2.rectangle(tile, (4, 4), (210, 30), (15, 15, 22), -1)
        cv2.putText(tile, label, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 225, 255), 1, cv2.LINE_AA)
        r_idx, c_idx = divmod(idx, cols)
        y0, x0 = r_idx * tile_h, c_idx * tile_w
        canvas[y0 : y0 + tile_h, x0 : x0 + tile_w] = tile

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if cv2.imwrite(str(output_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88]):
        return output_path
    return None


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
    contact_sheet_path: Path | None = None,
    feedback_context: str = "",
) -> list[dict[str, Any]]:
    """Construct multimodal user content (contact sheet + detail keyframes) for Pass 2 visual gating."""
    frame_desc = ", ".join(
        f"{int(kf['percentage'] * 100)}% at {kf['timestamp']:.2f}s" for kf in keyframes
    )
    fb_block = f"\n{feedback_context}\n" if feedback_context else ""
    instruction = (
        "PASS 2 VISUAL VERIFICATION & SCENE FILTER:\n"
        f"Inspect the visual timeline ({len(keyframes)} moments across {frame_desc}).\n"
        "Classify `scene_type` honestly into ONE of:\n"
        "  - `clutch_or_kill`, `funny_fail_in_game`, `active_gameplay`, `irl_chatting`, "
        "`agent_select_or_menu`, `loading_or_scoreboard`.\n"
        "CRITICAL QUALITY GATES:\n"
        "1. If the frames mainly show Valorant/game Agent Select (`LOCK IN`), lobby queue, loading screen, "
        "or static post-match scoreboard (`PLAY AGAIN` summary), set `scene_type` accordingly AND score `viral_score` BELOW 5.0 "
        "(unless there is unmistakable extreme laughter or viral comedic chaos).\n"
        "2. High scores (7.5-10.0) require visible in-game action (killfeeds, gunfights, clutch, whiff/fail) "
        "or genuine strong webcam reaction + comedic timing.\n"
        "3. Also identify `detected_game` (e.g. `\"Valorant\"`, `\"CS2\"`, `\"Just Chatting\"`) and `visible_context` "
        "(up to 6 visible UI hints like map, site, agents, weapons, score, or killfeed) inside `selected_clips[0]`.\n"
        "4. Refine `edit_markers` (`ZOOM_IN_120` / `SFX_BOOM` / `SFX_WHOOSH`) to match visual events, "
        "keep ALL `corrected_segments` faithful 1-to-1, and return STRICT JSON ONLY with a single item inside `selected_clips`.\n"
        f"{fb_block}\n"
        "PASS 1 CLIP DRAFT:\n"
        + json.dumps(clip_draft, ensure_ascii=False, indent=2)
    )
    parts: list[dict[str, Any]] = [{"type": "text", "text": instruction}]
    attached_paths: list[Path] = []
    if contact_sheet_path is not None and contact_sheet_path.exists():
        attached_paths.append(contact_sheet_path)
        if keyframes:
            # Attach start, middle, and late detail keyframes alongside the 3x3 overview grid
            detail_indices = sorted({0, len(keyframes) // 2, len(keyframes) - 1})
            for di in detail_indices:
                kp = Path(keyframes[di]["path"])
                if kp.exists() and kp not in attached_paths:
                    attached_paths.append(kp)
    else:
        for kf in keyframes:
            kp = Path(kf["path"])
            if kp.exists():
                attached_paths.append(kp)

    for img_path in attached_paths:
        parts.append(
            {
                "type": "image_url",
                "image_url": {"url": _encode_image_data_uri(img_path)},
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
            matched = _match_segment_by_iou(
                wseg["start"], wseg["end"], llm_segments, len(whisper_in_clip)
            )
            corrected_clean.append(
                {
                    "start": wseg["start"],
                    "end": wseg["end"],
                    "text": matched["text"] if matched is not None else wseg["text"],
                }
            )
    else:
        corrected_clean = llm_segments
    corrected_clean.sort(key=lambda s: s["start"])

    category = str(raw_clip.get("category", "intense_clutch")).strip() or "intense_clutch"
    scene_type = str(raw_clip.get("scene_type", "")).strip().lower() or "active_gameplay"
    caption = str(raw_clip.get("caption_and_hashtags", "#ไฮไลท์เกม #สตรีมเมอร์ไทย #GamingShorts")).strip()

    # Programmatically cap scores of static menus / agent select / post-match scoreboards
    if scene_type in {"agent_select_or_menu", "loading_or_scoreboard"}:
        viral_score = min(viral_score, 4.6)

    out_clip: dict[str, Any] = {
        "clip_id": str(raw_clip.get("clip_id") or f"clip_{idx:02d}"),
        "viral_score": round(viral_score, 2),
        "category": category,
        "scene_type": scene_type,
        "start_time": round(start_time, 3),
        "end_time": round(end_time, 3),
        "teaser_segment": teaser_segment,
        "hook_options": hooks[:3],
        "caption_and_hashtags": caption,
        "edit_markers": markers_clean,
        "corrected_segments": corrected_clean,
    }
    if raw_clip.get("force_include"):
        out_clip["force_include"] = True
    detected_game = str(raw_clip.get("detected_game") or "").strip()
    if detected_game:
        out_clip["detected_game"] = detected_game
    raw_vis_ctx = raw_clip.get("visible_context")
    if isinstance(raw_vis_ctx, list):
        vis_ctx = [str(v).strip() for v in raw_vis_ctx if str(v).strip()][:6]
        if vis_ctx:
            out_clip["visible_context"] = vis_ctx
    for meta_key in ("source", "highlight_quote", "quote_reason", "marker_note"):
        if raw_clip.get(meta_key):
            out_clip[meta_key] = str(raw_clip[meta_key]).strip()
    return out_clip


def filter_verified_clips(
    clips: list[dict[str, Any]],
    min_viral_score: float = 7.0,
    min_final_clips: int = 3,
    max_final_clips: int = 5,
    min_acceptable_score: float = 5.0,
) -> list[dict[str, Any]]:
    """Keep force-included manual clips unconditionally plus top clips >= min_viral_score."""
    ranked = sorted(clips, key=lambda c: float(c.get("viral_score", 0.0)), reverse=True)
    force_clips = [c for c in ranked if bool(c.get("force_include"))]
    normal_clips = [c for c in ranked if not bool(c.get("force_include"))]

    remaining_cap = max(0, max_final_clips - len(force_clips))
    approved_normal = [c for c in normal_clips if float(c.get("viral_score", 0.0)) >= min_viral_score]

    needed_normal = max(0, min_final_clips - len(force_clips))
    if len(approved_normal) < needed_normal:
        for clip in normal_clips:
            if clip not in approved_normal and float(clip.get("viral_score", 0.0)) >= min_acceptable_score:
                approved_normal.append(clip)
            if len(approved_normal) >= needed_normal:
                break

    if not force_clips and not approved_normal and normal_clips:
        approved_normal = [normal_clips[0]]

    final = force_clips + approved_normal[:remaining_cap]
    for idx, clip in enumerate(final, start=1):
        clip["clip_id"] = f"clip_{idx:02d}"
    return final


def _match_segment_by_iou(
    ws: float,
    we: float,
    candidates: list[dict[str, Any]],
    total_anchor_lines: int,
    min_iou: float = 0.45,
) -> dict[str, Any] | None:
    """Return the best overlapping candidate segment by IoU while rejecting coarse summary blocks."""
    w_dur = max(0.2, we - ws)
    best_match: dict[str, Any] | None = None
    best_iou = 0.0
    for cand in candidates:
        ls = float(cand["start"])
        le = float(cand["end"])
        inter = max(0.0, min(we, le) - max(ws, ls))
        if inter <= 0:
            continue
        union = max(we, le) - min(ws, ls)
        iou = inter / union if union > 0 else 0.0
        if (le - ls) > max(6.0, w_dur * 2.5) and total_anchor_lines > 1:
            continue
        if iou > best_iou:
            best_iou = iou
            best_match = cand
    return best_match if best_match is not None and best_iou >= min_iou else None


def _normalize_subtitle_text(text: str) -> str:
    """Normalize Thai Unicode to NFC and enforce clean spacing between Thai and ASCII tokens."""
    cleaned = unicodedata.normalize("NFC", str(text)).strip()
    if not cleaned:
        return ""
    cleaned = _THAI_TO_ASCII_RE.sub(" ", cleaned)
    cleaned = _ASCII_TO_THAI_RE.sub(" ", cleaned)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def _is_combining_only(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    return all(unicodedata.category(ch) in {"Mn", "Mc", "Cf"} for ch in stripped)


def _is_hallucinated_expansion(raw_text: str, candidate_text: str, max_ratio: float) -> bool:
    """Reject empty/combining-only outputs or severe LLM length hallucinations."""
    if _is_combining_only(candidate_text):
        return True
    raw_len = len(raw_text.strip())
    if raw_len >= 6 and len(candidate_text.strip()) > (raw_len * max_ratio + 12.0):
        return True
    return False


def _is_unsupported_noise_guess(
    raw_text: str,
    candidate_text: str,
    avg_prob: float,
    noise_thresh: float = 0.20,
) -> bool:
    """Prevent Pass 3 from inventing Thai dialogue out of ultra-low-confidence noise (<0.20)."""
    if avg_prob >= noise_thresh:
        return False
    raw_clean = _normalize_subtitle_text(raw_text)
    cand_clean = _normalize_subtitle_text(candidate_text)
    if not cand_clean or cand_clean == raw_clean:
        return False
    # Never fabricate Thai sentences out of low-confidence English/ASCII noise tokens (e.g. "nice" -> "ไอ้สัส")
    if raw_clean.isascii() and not cand_clean.isascii():
        return True
    if len(cand_clean) > max(len(raw_clean) * 1.5 + 6.0, 18.0):
        return True
    if len(raw_clean.split()) <= 1 and len(raw_clean) <= 6 and len(cand_clean.split()) >= 2 and not cand_clean.isascii():
        return True
    return False


def _extract_segment_confidence(seg: dict[str, Any], low_thresh: float) -> dict[str, Any]:
    """Compute segment confidence metrics from Step 1 metadata or word probabilities."""
    words = seg.get("words") or []
    probs: list[float] = []
    low_words: list[str] = []
    for w in words:
        if not isinstance(w, dict):
            continue
        try:
            p = float(w.get("probability", 1.0))
        except (TypeError, ValueError):
            p = 1.0
        probs.append(p)
        word_str = str(w.get("word", "")).strip()
        if p < low_thresh and word_str and len(low_words) < 6:
            low_words.append(word_str)

    if seg.get("avg_prob") is not None:
        avg_prob = float(seg["avg_prob"])
    elif probs:
        avg_prob = sum(probs) / len(probs)
    else:
        avg_prob = 1.0

    if seg.get("min_prob") is not None:
        min_prob = float(seg["min_prob"])
    elif probs:
        min_prob = min(probs)
    else:
        min_prob = avg_prob

    is_low = bool(seg.get("low_confidence")) or (min_prob < low_thresh) or (avg_prob < low_thresh + 0.08)
    return {
        "avg_prob": round(clamp(avg_prob, 0.0, 1.0), 3),
        "min_prob": round(clamp(min_prob, 0.0, 1.0), 3),
        "low_conf": is_low,
        "low_words": low_words,
        "detected_language": str(seg.get("detected_language") or "").strip(),
    }


def _build_clip_anchor_segments(
    clip: dict[str, Any],
    transcript_segments: list[dict[str, Any]],
    low_thresh: float,
) -> list[dict[str, Any]]:
    """Build strict 1-to-1 anchored lines inside [start_time, end_time] preserving exact timestamps."""
    c_start = float(clip["start_time"])
    c_end = float(clip["end_time"])
    existing_corrected = [
        s for s in (clip.get("corrected_segments") or [])
        if isinstance(s, dict) and str(s.get("text", "")).strip()
    ]

    anchored: list[dict[str, Any]] = []
    for s in transcript_segments:
        if not isinstance(s, dict):
            continue
        raw_text = str(s.get("text", "")).strip()
        if not raw_text:
            continue
        s_start = float(s.get("start", 0.0))
        s_end = float(s.get("end", 0.0))
        if s_end <= c_start or s_start >= c_end:
            continue

        clamped_start = round(max(c_start, s_start), 3)
        clamped_end = round(min(c_end, s_end), 3)
        if clamped_end <= clamped_start:
            continue

        conf = _extract_segment_confidence(s, low_thresh)
        sec_text = str(s.get("secondary_text") or "").strip()
        sec_prob_raw = s.get("secondary_avg_prob")
        try:
            sec_prob = round(clamp(float(sec_prob_raw), 0.0, 1.0), 3) if sec_prob_raw is not None else None
        except (TypeError, ValueError):
            sec_prob = None
        eff_prob = (
            max(conf["avg_prob"], sec_prob)
            if (sec_text and sec_prob is not None)
            else conf["avg_prob"]
        )
        anchored.append(
            {
                "id": len(anchored),
                "start": clamped_start,
                "end": clamped_end,
                "raw_text": raw_text,
                "pass2_text": "",
                "secondary_text": sec_text,
                "secondary_avg_prob": sec_prob,
                "effective_prob": eff_prob,
                **conf,
            }
        )

    if anchored and existing_corrected:
        for seg in anchored:
            matched = _match_segment_by_iou(
                seg["start"], seg["end"], existing_corrected, len(anchored)
            )
            if matched is not None:
                p2_text = _normalize_subtitle_text(str(matched["text"]))
                if p2_text and p2_text != _normalize_subtitle_text(seg["raw_text"]):
                    seg["pass2_text"] = p2_text
    elif not anchored and existing_corrected:
        for s in existing_corrected:
            clamped_start = round(max(c_start, float(s.get("start", c_start))), 3)
            clamped_end = round(min(c_end, float(s.get("end", c_end))), 3)
            if clamped_end <= clamped_start:
                continue
            anchored.append(
                {
                    "id": len(anchored),
                    "start": clamped_start,
                    "end": clamped_end,
                    "raw_text": str(s["text"]).strip(),
                    "pass2_text": "",
                    "secondary_text": "",
                    "secondary_avg_prob": None,
                    "effective_prob": 1.0,
                    "avg_prob": 1.0,
                    "min_prob": 1.0,
                    "low_conf": False,
                    "low_words": [],
                    "detected_language": "",
                }
            )
    return anchored


def _call_chat_json(
    llm: OllamaClient,
    system_prompt: str,
    user_content: str | list[dict[str, Any]],
    temperature: float | None = None,
) -> dict[str, Any]:
    """Invoke llm.chat_json, falling back cleanly if a test double omits `temperature`."""
    if temperature is not None:
        try:
            sig = inspect.signature(llm.chat_json)
            if "temperature" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                return llm.chat_json(
                    system_prompt=system_prompt,
                    user_content=user_content,
                    temperature=temperature,
                )
        except (TypeError, ValueError):
            pass
    return llm.chat_json(system_prompt=system_prompt, user_content=user_content)


def _format_glossary_hint(verify_cfg: dict[str, Any], extra_terms: list[str] | None = None) -> str:
    terms = verify_cfg.get("custom_glossary")
    if isinstance(terms, list) and terms:
        clean_terms = [str(t).strip() for t in terms if str(t).strip()]
    else:
        clean_terms = list(_DEFAULT_CUSTOM_GLOSSARY)
    seen = {t.lower() for t in clean_terms}
    for term in extra_terms or []:
        t = str(term).strip()
        if t and t.lower() not in seen:
            seen.add(t.lower())
            clean_terms.append(t)
    return ", ".join(clean_terms[:80])


def _format_rel_timestamp(seconds: float) -> str:
    """Format batch-relative audio seconds cleanly as MM:SS.ss."""
    sec = max(0.0, float(seconds))
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins:02d}:{rem:05.2f}"


def _group_audio_batches(
    anchor_segs: list[dict[str, Any]],
    max_chunk_seconds: float = 20.0,
) -> list[list[dict[str, Any]]]:
    """Group consecutive anchor segments into <= max_chunk_seconds time batches."""
    if not anchor_segs:
        return []
    chunk_limit = max(5.0, float(max_chunk_seconds))
    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    batch_start = float(anchor_segs[0]["start"])
    for seg in anchor_segs:
        if cur and (float(seg["end"]) - batch_start) > chunk_limit:
            batches.append(cur)
            cur = []
            batch_start = float(seg["start"])
        cur.append(seg)
    if cur:
        batches.append(cur)
    return batches


def _select_pass3_keyframes(clip: dict[str, Any], verify_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    if not bool(verify_cfg.get("include_keyframes", False)):
        return []
    max_kf = max(0, int(verify_cfg.get("max_keyframes", 2)))
    if max_kf == 0:
        return []
    existing = [
        kf for kf in (clip.get("keyframes") or [])
        if isinstance(kf, dict) and kf.get("path") and Path(str(kf["path"])).exists()
    ]
    if len(existing) <= max_kf:
        return existing
    if max_kf == 1:
        return [existing[len(existing) // 2]]
    step = (len(existing) - 1) / float(max_kf - 1)
    return [existing[round(i * step)] for i in range(max_kf)]


def _parse_line_map(resp: dict[str, Any], keys: tuple[str, ...]) -> dict[int, str]:
    """Extract {id: cleaned_text} from the first populated list under `keys`."""
    items: list[Any] = []
    for key in keys:
        val = resp.get(key)
        if isinstance(val, list) and val:
            items = val
            break
    line_map: dict[int, str] = {}
    for item in items:
        if not isinstance(item, dict) or "id" not in item:
            continue
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        try:
            line_map[int(item["id"])] = text
        except (TypeError, ValueError):
            continue
    return line_map


def _sanitize_hook_options(
    candidates: list[str],
    fallback_hooks: list[str],
    max_chars: int = 26,
) -> list[str]:
    """Keep up to 3 concise, human-sounding Thai hooks and reject robotic AI clichés."""
    def _is_valid_hook(text: str) -> bool:
        if not text:
            return False
        if any(text.startswith(p) for p in _BANNED_HOOK_PREFIXES):
            return False
        if any(sub in text for sub in _BANNED_HOOK_SUBSTRINGS):
            return False
        return True

    seen: set[str] = set()
    clean: list[str] = []
    for raw in list(candidates) + list(fallback_hooks):
        h = _normalize_subtitle_text(str(raw))
        if not h or h in seen or not _is_valid_hook(h):
            continue
        if len(h) <= max_chars:
            seen.add(h)
            clean.append(h)
        if len(clean) >= 3:
            return clean

    # If all hooks exceeded max_chars, keep best non-cliché hooks trimmed cleanly
    if not clean:
        for raw in list(candidates) + list(fallback_hooks):
            h = _normalize_subtitle_text(str(raw))
            if h and h not in seen and _is_valid_hook(h):
                seen.add(h)
                clean.append(h[:max_chars].rstrip())
            if len(clean) >= 3:
                break
    return clean or [_normalize_subtitle_text(str(h)) for h in fallback_hooks[:3] if str(h).strip()]


def _build_pass3a_messages(
    clip: dict[str, Any],
    anchor_segs: list[dict[str, Any]],
    verify_cfg: dict[str, Any],
    allow_vision: bool = True,
    audio_wav_b64: str = "",
    audio_slice_offset: float | None = None,
    config: dict[str, Any] | None = None,
) -> tuple[str, str | list[dict[str, Any]]]:
    """Build Pass 3a prompt: Audio-first + game-profile Thai/English contextual & phonetic repair."""
    max_hook_chars = int(verify_cfg.get("max_hook_chars", 26))
    noise_thresh = float(verify_cfg.get("noise_guard_threshold", 0.20))
    profile = _resolve_clip_game_profile(clip, config=config)
    game_sections = _format_game_profile_sections(profile, clip)
    glossary_hint = _format_glossary_hint(verify_cfg, extra_terms=_extract_game_profile_terms(profile))
    has_audio = bool(audio_wav_b64)

    line_rows: list[str] = []
    has_dual_asr = any(bool(s.get("secondary_text")) for s in anchor_segs)
    for s in anchor_segs:
        eff_prob = float(s.get("effective_prob", s["avg_prob"]))
        is_audio_first = has_audio and (eff_prob < 0.80 or s["low_conf"] or eff_prob < noise_thresh)
        if has_audio and audio_slice_offset is not None:
            rel_s = max(0.0, float(s["start"]) - audio_slice_offset)
            rel_e = max(rel_s + 0.05, float(s["end"]) - audio_slice_offset)
            ts_span = f"{_format_rel_timestamp(rel_s)}-{_format_rel_timestamp(rel_e)}"
        else:
            ts_span = f"{s['start']:.2f}-{s['end']:.2f}"

        tags = [f"conf={s['avg_prob']:.2f}"]
        if s["detected_language"]:
            tags.append(f"lang={s['detected_language']}")
        if is_audio_first:
            tags.append("AUDIO_FIRST (listen fresh; whisper_phonetic_hint only — do NOT copy broken words!)")
        elif eff_prob < noise_thresh:
            tags.append("NOISE_GUARD")
        elif s["low_conf"]:
            lw = f"[{','.join(s['low_words'])}]" if s["low_words"] else ""
            tags.append(f"LOW_CONF{lw}")

        if s.get("secondary_text"):
            sec_conf = (
                f"{float(s['secondary_avg_prob']):.2f}"
                if s.get("secondary_avg_prob") is not None
                else "n/a"
            )
            p_label = "primary_th_hint" if is_audio_first else "primary_th"
            s_label = "secondary_bi_hint" if is_audio_first else "secondary_bi"
            row = (
                f"[{s['id']}] ({ts_span}, {', '.join(tags)}) "
                f"{p_label}={json.dumps(s['raw_text'], ensure_ascii=False)} | "
                f"{s_label}={json.dumps(s['secondary_text'], ensure_ascii=False)} (conf={sec_conf})"
            )
        else:
            r_label = "whisper_phonetic_hint" if is_audio_first else "raw"
            row = f"[{s['id']}] ({ts_span}, {', '.join(tags)}) {r_label}={json.dumps(s['raw_text'], ensure_ascii=False)}"
        if s["pass2_text"] and eff_prob >= noise_thresh and not is_audio_first:
            row += f" | pass2_draft={json.dumps(s['pass2_text'], ensure_ascii=False)}"
        line_rows.append(row)

    marker_notes = ", ".join(
        f"{m.get('type', '')}:{m.get('note', '')}"
        for m in (clip.get("edit_markers") or [])
        if isinstance(m, dict) and m.get("note")
    )
    audio_rule = (
        "0. LISTEN FIRST (AUDIO-NATIVE + GAME CONTEXT): You are hearing the actual normalized WAV audio "
        "(mic primary + soft Discord/game reference)! Listen directly to what is spoken at each batch-relative "
        "`MM:SS.ss-MM:SS.ss` timestamp rather than copying garbled Whisper text (`raw` / `primary_th`). "
        "For any line tagged `AUDIO_FIRST`, treat Whisper output ONLY as a rough phonetic clue — NEVER anchor on broken words! "
        "Reconstruct natural, grammatically coherent, meaningful Thai+English dialogue and gaming callouts across adjacent IDs "
        "(keeping every numbered ID non-empty 1-to-1).\n"
        if has_audio
        else ""
    )
    dual_rule = (
        "1b. Dual-ASR Fusion: When `secondary_bi` (Whisper large-v3) appears alongside `primary_th` (Thonburian), "
        "fuse both! Keep `primary_th` for Thai grammar/casual slang and use `secondary_bi` to decode English gaming callouts "
        "and alternative phonetics (e.g. '3 ลิงก์' + '3 left' -> '3 left', 'สมองผิด' + 'สมบูรณ์ปิดตัวเอง' -> 'สโมคปิดตัวเอง', "
        "'ลีลิ่งคท์' -> 'reloading', '20 โรบัค' -> '20 Robux').\n"
        if has_dual_asr
        else ""
    )
    noise_rule = (
        "2. Audio Grounding: Use the raw audio to transcribe only what is actually spoken in each timestamp span; "
        "if a timestamp span is pure silence, breath, or unintelligible gunfire, keep `raw` cleanly.\n"
        if has_audio
        else "2. NOISE_GUARD (avg_prob < 0.20): NEVER invent, guess, or fabricate Thai dialogue or profanity out of ultra-low-confidence noise "
        "(e.g. never turn 'nice' or unintelligible fragments into guessed Thai sentences). Preserve raw phrasing cleanly.\n"
    )
    sys_msg = (
        "You are a Thai+English gaming & variety livestream subtitle repair specialist (Pass 3a).\n"
        "Your job is to reconstruct natural, accurate spoken dialogue from the clip without inventing speech.\n"
        "RULES:\n"
        f"{audio_rule}"
        "1. Repair Thai-phonetic gaming loanwords & Whisper mishearings back to crisp Thai+English gaming slang "
        "(e.g. 'โรบัค'/'โลบัค'->'Robux', 'แวลอแรนต์'->'Valorant', 'ฟ้าวล้าค์'->'ฟลอว์เลส', 'STEEM'->'สตรีม', "
        "'โอนไลฟ์'->'ออนไลฟ์', 'บรู'->'โบร', 'อัตติ'->'อัลติ', 'งโหด'->'โหด', 'BRO ค'->'โบร'; keep ฟลอว์เลส/คลัทช์/สไปค์/อัลติ clean).\n"
        f"{dual_rule}"
        f"{noise_rule}"
        "3. Preserve natural Thai spoken particles (นะ, นะคะ, นะครับ, ครับ, ค่ะ, อ่ะ, เลย, เนี่ย, ดิ, ป่ะ, ว่ะ, เว้ย, โคตร, จัด).\n"
        "4. Keep English words/sentences in English with accurate spelling & casing (NEVER translate English lines into Thai).\n"
        "5. Keep strict 1-to-1 line count: NEVER drop, merge, split, or move dialogue across numbered IDs. Return one entry per ID.\n"
        f"6. Rewrite `hook_options` (3 punchy Thai gamer hooks, <= {max_hook_chars} chars each; NO 'เมื่อ...', NO 'จังหวะนี้คือที่สุด', NO AI clichés).\n"
        'Return STRICT JSON ONLY: {"repairs": [{"id": 0, "text": "..."}], "hook_options": ["...", "...", "..."]}.'
    )
    game_ctx_lines: list[str] = []
    if game_sections["game_context"]:
        game_ctx_lines.append(f"Game Context: {game_sections['game_context']}")
    if game_sections["phonetic_traps"]:
        game_ctx_lines.append(f"Phonetic Trap Hints: {game_sections['phonetic_traps']}")
    if has_audio and audio_slice_offset is not None and anchor_segs:
        b_rel_end = max(0.05, float(anchor_segs[-1]["end"]) - audio_slice_offset + 0.5)
        game_ctx_lines.append(
            f"Audio Batch Window: 00:00.00-{_format_rel_timestamp(b_rel_end)} "
            f"(clip {audio_slice_offset:.2f}s..{float(anchor_segs[-1]['end']) + 0.5:.2f}s)"
        )
    game_ctx_block = ("\n".join(game_ctx_lines) + "\n") if game_ctx_lines else ""

    user_text = (
        f"Clip: {clip.get('clip_id', 'clip')} | Category: {clip.get('category', '')}\n"
        f"Topic/Caption: {clip.get('caption_and_hashtags', '')}\n"
        f"Visual/Marker Cues: {marker_notes or 'none'}\n"
        f"{game_ctx_block}"
        f"Glossary Hints: {glossary_hint}\n"
        f"Current Hooks: {json.dumps(clip.get('hook_options', []), ensure_ascii=False)}\n\n"
        "Numbered Dialogue Lines (read full clip flow as context, repair each line 1-to-1):\n"
        + "\n".join(line_rows)
    )

    keyframes = _select_pass3_keyframes(clip, verify_cfg) if allow_vision else []
    if not has_audio and not keyframes:
        return sys_msg, user_text

    parts: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    if has_audio:
        parts.append({"type": "audio_wav", "audio_b64": audio_wav_b64})
    for kf in keyframes:
        parts.append(
            {
                "type": "image_url",
                "image_url": {"url": _encode_image_data_uri(Path(kf["path"]))},
            }
        )
    return sys_msg, parts


def _build_pass3b_messages(
    clip: dict[str, Any],
    anchor_segs: list[dict[str, Any]],
    pass3a_texts: dict[int, str],
    pass3a_hooks: list[str],
    verify_cfg: dict[str, Any],
    audio_grounded: bool = False,
    config: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Build Pass 3b prompt: Semantic coherence + game terminology check (audio-grounded) or Whisper audit."""
    high_thresh = float(verify_cfg.get("high_confidence_threshold", 0.85))
    noise_thresh = float(verify_cfg.get("noise_guard_threshold", 0.20))
    max_hook_chars = int(verify_cfg.get("max_hook_chars", 26))
    profile = _resolve_clip_game_profile(clip, config=config)
    game_sections = _format_game_profile_sections(profile, clip)
    glossary_hint = _format_glossary_hint(verify_cfg, extra_terms=_extract_game_profile_terms(profile))

    rows: list[str] = []
    for s in anchor_segs:
        cand = pass3a_texts.get(s["id"], s["raw_text"])
        eff_prob = float(s.get("effective_prob", s["avg_prob"]))
        if eff_prob < noise_thresh:
            conf_tag = "AUDIO_RESCUED" if audio_grounded else "NOISE_GUARD"
        elif s["avg_prob"] >= high_thresh and not s["low_conf"]:
            conf_tag = "HIGH_CONF"
        elif s["low_conf"]:
            conf_tag = "LOW_CONF"
        else:
            conf_tag = "MED_CONF"

        if audio_grounded:
            # Keep raw Whisper out of Pass 3b when audio-grounded so Pass 3b never regresses to Whisper noise
            rows.append(
                f"[{s['id']}] ({s['start']:.2f}-{s['end']:.2f}, {conf_tag}) "
                f"draft={json.dumps(cand, ensure_ascii=False)}"
            )
        else:
            sec_part = (
                f" | secondary_bi={json.dumps(s['secondary_text'], ensure_ascii=False)}"
                if s.get("secondary_text")
                else ""
            )
            rows.append(
                f"[{s['id']}] ({s['start']:.2f}-{s['end']:.2f}, conf={s['avg_prob']:.2f} {conf_tag}) "
                f"raw={json.dumps(s['raw_text'], ensure_ascii=False)}{sec_part} | "
                f"draft={json.dumps(cand, ensure_ascii=False)}"
            )

    if audio_grounded:
        role_desc = (
            "You are a Thai+English gaming subtitle semantic coherence & terminology proofreader (Pass 3b).\n"
            "Audit every audio-transcribed `draft` line in context:\n"
        )
        fidelity_rule = (
            "3. Semantic Coherence & Game Terminology (NO Whisper Reversion): `draft` was transcribed directly from clip audio. "
            "Check: does this sound like natural, logical Thai+English gaming conversation? Fix any lingering phonetic traps "
            "(e.g. เบสแอ->B site/bait, บ่ง->บอม/bomb, ทัช->คลัทช์, กระตอก->TikTok), never invent unrelated dialogue, and never leak text across IDs.\n"
        )
    else:
        role_desc = (
            "You are a strict Thai+English subtitle proofreader & Whisper-fidelity auditor (Pass 3b).\n"
            "Audit every `draft` line against `raw` Whisper speech and surrounding clip dialogue:\n"
        )
        fidelity_rule = (
            "3. Anti-Hallucination & NOISE_GUARD: for HIGH_CONF lines, keep faithful to `raw`. For NOISE_GUARD lines (avg_prob < 0.20), "
            "revert any guessed/invented words back to `raw` unless fixing a tiny obvious typo/casing. Never leak text from an adjacent ID.\n"
        )

    sys_msg = (
        f"{role_desc}"
        "1. Thai Spelling & Spoken Particles: fix Thai spelling/tone marks/vowels and ensure natural spoken particles "
        "(นะ, นะคะ, นะครับ, ครับ, ค่ะ, อ่ะ, เลย, ดิ, ว่ะ) without turning casual speech into stiff textbook Thai.\n"
        "2. English & Gaming Loanwords: verify English words/gaming terms (Robux, Steam, YouTube, Valorant, TikTok, AI, Spray Master, ACE, bro, clutch, flawless, spike, GG, site A/B/C, bait, flank, cover, Vandal, Phantom, Operator) "
        "are spelled & capitalized cleanly with clean spacing between Thai and English words. Never translate English to Thai.\n"
        f"{fidelity_rule}"
        "4. Keep exact 1-to-1 IDs: never drop, merge, or reorder IDs.\n"
        f"5. Audit `hook_options` (3 hooks, <= {max_hook_chars} chars each, zero AI clichés like 'เมื่อ...' or 'จังหวะนี้คือที่สุด').\n"
        'Return STRICT JSON ONLY: {"verified_lines": [{"id": 0, "text": "..."}], "hook_options": ["...", "...", "..."]}.'
    )
    game_ctx_lines: list[str] = []
    if game_sections["game_context"]:
        game_ctx_lines.append(f"Game Context: {game_sections['game_context']}")
    if game_sections["phonetic_traps"]:
        game_ctx_lines.append(f"Phonetic Trap Hints: {game_sections['phonetic_traps']}")
    game_ctx_block = ("\n".join(game_ctx_lines) + "\n") if game_ctx_lines else ""

    user_text = (
        f"Clip: {clip.get('clip_id', 'clip')} | Category: {clip.get('category', '')}\n"
        f"Topic/Caption: {clip.get('caption_and_hashtags', '')}\n"
        f"{game_ctx_block}"
        f"Glossary: {glossary_hint}\n"
        f"Draft Hooks: {json.dumps(pass3a_hooks, ensure_ascii=False)}\n\n"
        "Lines to audit:\n" + "\n".join(rows)
    )
    return sys_msg, user_text


def _is_valid_pass3_candidate(
    raw_text: str,
    candidate_text: str,
    avg_prob: float,
    max_ratio: float,
    noise_thresh: float,
    allow_audio_rescue: bool = False,
) -> bool:
    if not candidate_text:
        return False
    if _is_hallucinated_expansion(raw_text, candidate_text, max_ratio):
        return False
    if not allow_audio_rescue and _is_unsupported_noise_guess(raw_text, candidate_text, avg_prob, noise_thresh):
        return False
    return True


def _verify_single_clip_subtitles(
    llm: Any,
    clip: dict[str, Any],
    transcript_segments: list[dict[str, Any]],
    verify_cfg: dict[str, Any],
    logger: logging.Logger | None = None,
    fallback_factories: list[Any] | None = None,
    mic_wav_path: Path | None = None,
    game_wav_path: Path | None = None,
    config: dict[str, Any] | None = None,
) -> tuple[Any, bool]:
    """Run chunked Audio-First Pass 3a + Pass 3b subtitle verification on a single clip."""
    low_thresh = float(verify_cfg.get("low_confidence_threshold", 0.60))
    noise_thresh = float(verify_cfg.get("noise_guard_threshold", 0.20))
    max_ratio = float(verify_cfg.get("max_length_expansion_ratio", 2.5))
    max_hook_chars = int(verify_cfg.get("max_hook_chars", 26))
    two_step = bool(verify_cfg.get("two_step", True))
    temp_3a = float(verify_cfg.get("pass3a_temperature", 0.15))
    temp_3b = float(verify_cfg.get("pass3b_temperature", 0.05))
    audio_chunk_seconds = max(5.0, float(verify_cfg.get("audio_chunk_seconds", 20.0)))
    include_game_ref = bool(verify_cfg.get("include_game_reference_audio", True))
    game_ref_gain = float(verify_cfg.get("game_reference_audio_gain", 0.25))

    anchor_segs = _build_clip_anchor_segments(clip, transcript_segments, low_thresh=low_thresh)
    if not anchor_segs:
        return llm, False

    active_llm = llm
    used_ollama = not isinstance(active_llm, (GeminiAudioClient, DeepSeekTextClient))
    primary_auth_failed = False
    passes_run: list[str] = []
    pass3a_map: dict[int, str] = {}
    working_hooks = list(clip.get("hook_options") or [])

    has_mic_wav = mic_wav_path is not None and Path(mic_wav_path).exists()
    effective_game_wav = (
        Path(game_wav_path)
        if (include_game_ref and game_wav_path is not None and Path(game_wav_path).exists())
        else None
    )

    def _invoke_with_fallback(build_fn: Any, temp: float, has_batch_audio: bool) -> dict[str, Any]:
        nonlocal active_llm, used_ollama, primary_auth_failed
        while True:
            allow_vis = bool(getattr(active_llm, "supports_vision", True))
            allow_aud = bool(getattr(active_llm, "supports_audio", False)) and has_batch_audio
            sys_msg, usr_msg = build_fn(allow_vis, allow_aud)
            try:
                return _call_chat_json(active_llm, sys_msg, usr_msg, temperature=temp)
            except Exception as exc:
                if active_llm is llm and isinstance(exc, PermissionError):
                    primary_auth_failed = True
                if fallback_factories:
                    next_factory = fallback_factories.pop(0)
                    if logger:
                        logger.warning(
                            "Pass 3 LLM (%s) failed for %s (%s); switching to next fallback.",
                            getattr(active_llm, "model", "remote"),
                            clip.get("clip_id"),
                            exc,
                        )
                    active_llm = next_factory()
                    if not isinstance(active_llm, (GeminiAudioClient, DeepSeekTextClient)):
                        used_ollama = True
                    continue
                raise

    # Pass 3a: Chunked Audio-first (<= audio_chunk_seconds when Gemini+WAV) or single-call text repair
    if bool(getattr(active_llm, "supports_audio", False)) and has_mic_wav:
        pass3a_batches = _group_audio_batches(anchor_segs, max_chunk_seconds=audio_chunk_seconds)
    else:
        pass3a_batches = [anchor_segs]

    used_audio_in_3a = False
    collected_hooks: list[str] = []
    for batch_idx, batch_segs in enumerate(pass3a_batches):
        batch_audio_b64 = ""
        slice_start: float | None = None
        if bool(getattr(active_llm, "supports_audio", False)) and has_mic_wav:
            slice_start = max(0.0, float(batch_segs[0]["start"]) - 0.5)
            slice_end = float(batch_segs[-1]["end"]) + 0.5
            batch_audio_b64 = _slice_clip_wav_base64(
                mic_wav_path,
                slice_start,
                slice_end,
                game_wav_path=effective_game_wav,
                game_ref_gain=game_ref_gain,
            )

        batch_used_audio = False
        try:
            def _build_3a(allow_vis: bool, allow_aud: bool) -> tuple[str, str | list[dict[str, Any]]]:
                nonlocal batch_used_audio
                batch_used_audio = allow_aud
                return _build_pass3a_messages(
                    clip,
                    batch_segs,
                    verify_cfg,
                    allow_vision=allow_vis,
                    audio_wav_b64=batch_audio_b64 if allow_aud else "",
                    audio_slice_offset=slice_start if allow_aud else None,
                    config=config,
                )

            resp_3a = _invoke_with_fallback(_build_3a, temp_3a, bool(batch_audio_b64))
            if "3a" not in passes_run:
                passes_run.append("3a")
            if batch_used_audio:
                used_audio_in_3a = True
            pass3a_map.update(_parse_line_map(resp_3a, ("repairs", "verified_lines", "lines")))
            hooks_3a = [str(h).strip() for h in (resp_3a.get("hook_options") or []) if str(h).strip()]
            collected_hooks.extend(hooks_3a)
        except Exception as exc:
            if logger:
                logger.warning(
                    "Pass 3a batch %d/%d failed for %s (%s); keeping prior lines.",
                    batch_idx + 1,
                    len(pass3a_batches),
                    clip.get("clip_id"),
                    exc,
                )

    if collected_hooks:
        working_hooks = collected_hooks

    # Validate Pass 3a candidates before feeding Pass 3b (allow >= 3.0 expansion when audio-grounded)
    effective_max_ratio = max(max_ratio, 3.0) if used_audio_in_3a else max_ratio
    stage_a_texts: dict[int, str] = {}
    for s in anchor_segs:
        eff_prob = float(s.get("effective_prob", s["avg_prob"]))
        raw_norm = _normalize_subtitle_text(s["raw_text"]) or s["raw_text"]
        baseline = (
            s["pass2_text"]
            if (s["pass2_text"] and eff_prob >= noise_thresh)
            else raw_norm
        )
        cand = _normalize_subtitle_text(pass3a_map.get(s["id"], baseline))
        if not _is_valid_pass3_candidate(
            s["raw_text"],
            cand,
            eff_prob,
            effective_max_ratio,
            noise_thresh,
            allow_audio_rescue=used_audio_in_3a,
        ):
            cand = _normalize_subtitle_text(baseline) or raw_norm
        stage_a_texts[s["id"]] = cand

    # Pass 3b: Semantic coherence + game terminology (audio-grounded) or Whisper-fidelity audit
    pass3b_map: dict[int, str] = {}
    if two_step and passes_run:
        try:
            resp_3b = _invoke_with_fallback(
                lambda _allow_vis, _allow_aud: _build_pass3b_messages(
                    clip,
                    anchor_segs,
                    stage_a_texts,
                    working_hooks,
                    verify_cfg,
                    audio_grounded=used_audio_in_3a,
                    config=config,
                ),
                temp_3b,
                False,
            )
            passes_run.append("3b")
            pass3b_map = _parse_line_map(resp_3b, ("verified_lines", "repairs", "lines"))
            hooks_3b = [str(h).strip() for h in (resp_3b.get("hook_options") or []) if str(h).strip()]
            if hooks_3b:
                working_hooks = hooks_3b
        except Exception as exc:
            if logger:
                logger.warning("Pass 3b failed for %s (%s); keeping Pass 3a output.", clip.get("clip_id"), exc)

    final_segments: list[dict[str, Any]] = []
    lines_modified = 0
    for s in anchor_segs:
        eff_prob = float(s.get("effective_prob", s["avg_prob"]))
        stage_a = stage_a_texts[s["id"]]
        raw_norm = _normalize_subtitle_text(s["raw_text"]) or s["raw_text"]
        chosen = stage_a
        if s["id"] in pass3b_map:
            cand_b = _normalize_subtitle_text(pass3b_map[s["id"]])
            if _is_valid_pass3_candidate(
                s["raw_text"],
                cand_b,
                eff_prob,
                effective_max_ratio,
                noise_thresh,
                allow_audio_rescue=used_audio_in_3a,
            ):
                chosen = cand_b
        if chosen != raw_norm:
            lines_modified += 1
        final_segments.append(
            {
                "start": s["start"],
                "end": s["end"],
                "text": chosen,
            }
        )

    clip["corrected_segments"] = final_segments
    clip["hook_options"] = _sanitize_hook_options(
        working_hooks,
        fallback_hooks=list(clip.get("hook_options") or []),
        max_chars=max_hook_chars,
    )
    if isinstance(active_llm, GeminiAudioClient):
        provider_name = "gemini_audio"
    elif isinstance(active_llm, DeepSeekTextClient):
        provider_name = "deepseek"
    else:
        provider_name = "ollama"
    clip["subtitle_verification"] = {
        "enabled": True,
        "two_step": two_step,
        "provider": provider_name,
        "audio_grounded": used_audio_in_3a,
        "passes_run": passes_run,
        "lines_total": len(final_segments),
        "lines_modified": lines_modified,
        "primary_auth_failed": primary_auth_failed,
    }
    return active_llm, used_ollama


def _persist_verified_step2_output(
    run_dir: Path | None,
    clips: list[dict[str, Any]],
    logger: logging.Logger | None = None,
) -> None:
    """Update step2_output.json on disk when run_dir is provided and the file already exists."""
    if run_dir is None:
        return
    step2_json = run_dir / "step2_output.json"
    if not step2_json.exists():
        return
    try:
        payload = json.loads(step2_json.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload["selected_clips"] = clips
            step2_json.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            if logger:
                logger.info("Updated %s with verified subtitles.", step2_json)
    except Exception as exc:
        if logger:
            logger.warning("Could not persist verified subtitles to %s: %s", step2_json, exc)


def _resolve_data_root(config: dict[str, Any]) -> Path | None:
    resolved = config.get("resolved_paths") or {}
    history_file = resolved.get("history_file")
    if history_file:
        return Path(history_file).parent
    ws = resolved.get("workspace_dir")
    if ws:
        return Path(ws).parent
    return None


def _make_gemini_audio_client(
    config: dict[str, Any],
    verify_cfg: dict[str, Any],
    logger: logging.Logger | None = None,
) -> GeminiAudioClient | None:
    """Create a GeminiAudioClient when enabled, audio-Pass-3 is enabled, and GEMINI_API_KEY is present."""
    gemini_cfg = config.get("gemini") or {}
    if not bool(gemini_cfg.get("enabled", True)):
        return None
    if not bool(gemini_cfg.get("use_for_pass3_audio", True)):
        return None
    api_key = str(gemini_cfg.get("api_key") or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        return None
    return GeminiAudioClient(
        api_key=api_key,
        model=str(gemini_cfg.get("model", "gemini-2.5-flash")),
        fallback_model=str(gemini_cfg.get("fallback_model", "")),
        temperature=float(gemini_cfg.get("temperature", verify_cfg.get("pass3a_temperature", 0.1))),
        timeout_seconds=int(gemini_cfg.get("timeout_seconds", 90)),
        base_url=str(gemini_cfg.get("base_url", "https://generativelanguage.googleapis.com/v1beta")),
        logger=logger,
    )


def _make_deepseek_client(
    config: dict[str, Any],
    use_flag: str,
    default_use: bool,
    temperature: float,
    logger: logging.Logger | None = None,
) -> DeepSeekTextClient | None:
    """Create a DeepSeekTextClient when enabled, flagged for this pass, and keyed."""
    deepseek_cfg = config.get("deepseek") or {}
    if not bool(deepseek_cfg.get("enabled", True)):
        return None
    if not bool(deepseek_cfg.get(use_flag, default_use)):
        return None
    ds_key = str(deepseek_cfg.get("api_key") or os.environ.get("DEEPSEEK_API_KEY") or "").strip()
    if not ds_key:
        return None
    return DeepSeekTextClient(
        api_key=ds_key,
        base_url=str(deepseek_cfg.get("base_url", "https://api.deepseek.com/v1")),
        model=str(deepseek_cfg.get("model", "deepseek-chat")),
        temperature=temperature,
        timeout_seconds=int(deepseek_cfg.get("timeout_seconds", 60)),
        disable_thinking=bool(deepseek_cfg.get("disable_thinking", True)),
        logger=logger,
    )


def _make_ollama_pass3_client(
    ollama_cfg: dict[str, Any],
    verify_cfg: dict[str, Any],
    logger: logging.Logger | None = None,
) -> OllamaClient:
    pass3_model = str(ollama_cfg.get("pass3_model") or ollama_cfg.get("model", "gemma4:12b")).strip() or "gemma4:12b"
    return OllamaClient(
        base_url=str(ollama_cfg.get("base_url", "http://127.0.0.1:11434/v1")),
        model=pass3_model,
        context_length=int(ollama_cfg.get("context_length", 32768)),
        temperature=float(verify_cfg.get("pass3a_temperature", 0.15)),
        timeout_seconds=int(ollama_cfg.get("timeout_seconds", 300)),
        logger=logger,
    )


def verify_and_proofread_subtitles(
    config: dict[str, Any],
    clips: list[dict[str, Any]],
    transcript_segments: list[dict[str, Any]],
    client: Any | None = None,
    run_dir: Path | None = None,
    logger: logging.Logger | None = None,
    mic_wav_path: Path | None = None,
    game_wav_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Run dedicated two-step Pass 3a+3b Thai/English subtitle verification & proofreading."""
    if not clips:
        return clips

    ollama_cfg = config.get("ollama", {})
    verify_cfg = dict(ollama_cfg.get("subtitle_verification") or {})
    data_root = _resolve_data_root(config)
    if data_root is not None:
        try:
            from feedback_memory import load_personal_glossary

            personal_terms = load_personal_glossary(data_root)
            if personal_terms:
                merged_terms = list(verify_cfg.get("custom_glossary") or _DEFAULT_CUSTOM_GLOSSARY) + personal_terms
                verify_cfg["custom_glossary"] = merged_terms
        except Exception:
            pass
    if not bool(verify_cfg.get("enabled", True)):
        for clip in clips:
            clip["subtitle_verification"] = {
                "enabled": False,
                "two_step": bool(verify_cfg.get("two_step", True)),
                "passes_run": [],
                "lines_total": len(clip.get("corrected_segments") or []),
                "lines_modified": 0,
            }
        _persist_verified_step2_output(run_dir, clips, logger=logger)
        return clips

    if not transcript_segments and not any(c.get("corrected_segments") for c in clips):
        return clips

    resolved_wav = Path(mic_wav_path) if mic_wav_path is not None else None
    has_wav = resolved_wav is not None and resolved_wav.exists()
    resolved_game_wav = Path(game_wav_path) if game_wav_path is not None else None
    has_game_wav = resolved_game_wav is not None and resolved_game_wav.exists()
    fallback_factories: list[Any] = []

    if client is not None:
        primary_llm: Any = client
        used_local_ollama = not isinstance(client, (GeminiAudioClient, DeepSeekTextClient))
    else:
        gemini_client = (
            _make_gemini_audio_client(config, verify_cfg, logger=logger)
            if has_wav
            else None
        )
        ds_factory = lambda: _make_deepseek_client(
            config=config,
            use_flag="use_for_pass3",
            default_use=True,
            temperature=float(verify_cfg.get("pass3a_temperature", 0.15)),
            logger=logger,
        )
        ollama_factory = lambda: _make_ollama_pass3_client(ollama_cfg, verify_cfg, logger=logger)

        if gemini_client is not None:
            primary_llm = gemini_client
            used_local_ollama = False
            # Priority fallback chain: Gemini Audio -> DeepSeek Text (if keyed) -> Local Ollama
            ds_probe = ds_factory()
            if ds_probe is not None:
                fallback_factories.append(ds_factory)
            fallback_factories.append(ollama_factory)
            if logger:
                logger.info(
                    "Using Gemini Audio (%s) for audio-native Pass 3 subtitle verification.",
                    primary_llm.model,
                )
        else:
            ds_client = ds_factory()
            if ds_client is not None:
                primary_llm = ds_client
                fallback_factories.append(ollama_factory)
                used_local_ollama = False
                if logger:
                    logger.info("Using DeepSeek (%s) for text-only Pass 3 subtitle verification.", primary_llm.model)
            else:
                primary_llm = ollama_factory()
                used_local_ollama = True

    last_ollama_llm: Any = primary_llm if used_local_ollama else None
    primary_auth_disabled = False
    try:
        for clip in clips:
            clip_start_llm = primary_llm
            clip_fallbacks = list(fallback_factories)
            if primary_auth_disabled and clip_fallbacks:
                clip_start_llm = clip_fallbacks.pop(0)()
                if not isinstance(clip_start_llm, (GeminiAudioClient, DeepSeekTextClient)):
                    used_local_ollama = True
                    last_ollama_llm = clip_start_llm
            clip_llm, clip_used_ollama = _verify_single_clip_subtitles(
                llm=clip_start_llm,
                clip=clip,
                transcript_segments=transcript_segments,
                verify_cfg=verify_cfg,
                logger=logger,
                fallback_factories=clip_fallbacks,
                mic_wav_path=resolved_wav if has_wav else None,
                game_wav_path=resolved_game_wav if has_game_wav else None,
                config=config,
            )
            if (clip.get("subtitle_verification") or {}).pop("primary_auth_failed", False):
                primary_auth_disabled = True
            if clip_used_ollama:
                used_local_ollama = True
                last_ollama_llm = clip_llm
    finally:
        if used_local_ollama:
            if bool(ollama_cfg.get("unload_after_use", True)) and last_ollama_llm is not None:
                last_ollama_llm.unload_model()
            release_cuda_memory(logger=logger)

    _persist_verified_step2_output(run_dir, clips, logger=logger)
    return clips


def refine_curated_clips_transcripts(
    config: dict[str, Any],
    clips: list[dict[str, Any]],
    refined_segments: list[dict[str, Any]],
    client: OllamaClient | None = None,
    run_dir: Path | None = None,
    logger: logging.Logger | None = None,
    mic_wav_path: Path | None = None,
    game_wav_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Backward-compatible entrypoint delegating to two-step `verify_and_proofread_subtitles`."""
    return verify_and_proofread_subtitles(
        config=config,
        clips=clips,
        transcript_segments=refined_segments,
        client=client,
        run_dir=run_dir,
        logger=logger,
        mic_wav_path=mic_wav_path,
        game_wav_path=game_wav_path,
    )


def _interval_overlap_ratio(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    if inter <= 0.0:
        return 0.0
    min_len = min(a_end - a_start, b_end - b_start)
    return inter / min_len if min_len > 0.0 else 0.0


def _is_trivial_quote_segment(seg: dict[str, Any]) -> bool:
    text = str(seg.get("text", "")).strip()
    if not text or _is_combining_only(text):
        return True
    if len(text) <= 1 and not text.isascii():
        return True
    avg_p = seg.get("avg_prob")
    if avg_p is not None:
        try:
            if float(avg_p) < 0.08 and len(text) <= 3:
                return True
        except (TypeError, ValueError):
            pass
    return False


def _batch_transcript_for_quotes(
    segments: list[dict[str, Any]],
    batch_window_seconds: float = 900.0,
    max_segs_per_batch: int = 150,
) -> list[list[dict[str, Any]]]:
    """Group non-trivial transcript segments into contiguous time/size-bounded batches."""
    clean = [s for s in segments if isinstance(s, dict) and not _is_trivial_quote_segment(s)]
    if not clean:
        return []
    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_start = float(clean[0].get("start", 0.0))
    for seg in clean:
        s_start = float(seg.get("start", 0.0))
        if cur and (
            (s_start - cur_start) >= batch_window_seconds
            or len(cur) >= max_segs_per_batch
        ):
            batches.append(cur)
            cur = []
            cur_start = s_start
        cur.append(seg)
    if cur:
        batches.append(cur)
    return batches


def _snap_quote_window(
    q_start: float,
    q_end: float,
    segments: list[dict[str, Any]],
    video_duration: float,
    min_sec: float = 25.0,
    max_sec: float = 65.0,
) -> tuple[float, float]:
    """Snap an LLM-proposed quote span to transcript boundaries within [min_sec, max_sec]."""
    max_dur = max(
        video_duration,
        max((float(s.get("end", 0.0)) for s in segments), default=0.0),
        q_end,
    )
    if max_dur <= 5.0:
        return round(max(0.0, q_start), 3), round(max(q_start + 1.0, q_end), 3)

    mid = (q_start + q_end) / 2.0
    s0 = clamp(q_start, 0.0, max(0.0, max_dur - 5.0))
    e0 = clamp(q_end, s0 + 5.0, max_dur)
    if (e0 - s0) < min_sec:
        half = min_sec / 2.0
        s0 = clamp(mid - half, 0.0, max(0.0, max_dur - min_sec))
        e0 = clamp(s0 + min_sec, s0 + 5.0, max_dur)
    elif (e0 - s0) > max_sec:
        half = max_sec / 2.0
        s0 = clamp(mid - half, 0.0, max(0.0, max_dur - max_sec))
        e0 = clamp(s0 + max_sec, s0 + 5.0, max_dur)

    overlapping = [s for s in segments if float(s["end"]) > s0 and float(s["start"]) < e0]
    if overlapping:
        snapped_s = max(0.0, float(overlapping[0]["start"]) - 0.35)
        snapped_e = min(max_dur, float(overlapping[-1]["end"]) + 0.35)
        if 15.0 <= (snapped_e - snapped_s) <= max_sec:
            s0, e0 = snapped_s, snapped_e
    return round(s0, 3), round(e0, 3)


def mine_quote_candidates(
    config: dict[str, Any],
    step1_data: dict[str, Any],
    run_dir: Path | None = None,
    client: Any = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Scan full-stream transcripts for witty/funny/storytelling quotes outside dB spikes."""
    quote_cfg = config.get("quote_mining") or {}
    if not bool(quote_cfg.get("enabled", True)) or bool(step1_data.get("markers_only")):
        return step1_data

    transcript_segments = step1_data.get("transcript_segments") or []
    if not transcript_segments:
        return step1_data

    ollama_cfg = config.get("ollama", {})
    whisper_cfg = config.get("whisper", {})
    max_quote_cands = max(0, int(quote_cfg.get("max_quote_candidates", 8)))
    if max_quote_cands == 0:
        return step1_data

    batch_win = float(quote_cfg.get("batch_window_seconds", 900.0))
    min_sec = float(quote_cfg.get("min_clip_seconds", whisper_cfg.get("min_clip_seconds", 25.0)))
    max_sec = float(quote_cfg.get("max_clip_seconds", 65.0))
    batches = _batch_transcript_for_quotes(transcript_segments, batch_window_seconds=batch_win)
    if not batches:
        return step1_data

    fallback_factory = None
    if client is not None:
        active_llm: Any = client
        used_local_ollama = isinstance(client, OllamaClient) or not isinstance(client, DeepSeekTextClient)
    else:
        ds_client = _make_deepseek_client(
            config=config,
            use_flag="use_for_quote_mining",
            default_use=True,
            temperature=0.2,
            logger=logger,
        )
        if ds_client is not None:
            active_llm = ds_client
            fallback_factory = lambda: _make_ollama_pass3_client(ollama_cfg, {}, logger=logger)
            used_local_ollama = False
        else:
            active_llm = _make_ollama_pass3_client(ollama_cfg, {}, logger=logger)
            used_local_ollama = True

    sys_msg = (
        "You are an expert Thai gaming & variety short-form editor hunting for QUOTE/SENTENCE-DRIVEN viral moments "
        "(funny jokes, witty banter, relatable storytelling, savage roasts, absurd misunderstandings) "
        "that do NOT rely on loud screaming/dB spikes.\n"
        f"From the timestamped transcript batch, pick 1 to 2 BEST standalone {int(min_sec)}-{int(max_sec)}s quote highlights.\n"
        "Skip routine callouts ('ซ้าย', 'ขวา', 'หนึ่งตัว') or incoherent fragments.\n"
        'Return STRICT JSON ONLY: {"quote_candidates": [{"start": 100.0, "end": 140.0, "quote_score": 8.5, '
        '"category": "chat_banter | storytelling | funny_fail", "hook_quote": "short quote <= 26 chars", "reason": "why engaging"}]}.'
    )

    existing_cands = list(step1_data.get("candidates") or [])
    spikes = step1_data.get("spikes") or []
    obs_markers = step1_data.get("obs_markers") or []
    media_info = step1_data.get("media_info") or {}
    video_duration = float(media_info.get("duration", 0.0))
    baseline_db = float(step1_data.get("baseline_db", -35.0))

    raw_quotes: list[dict[str, Any]] = []
    switched_to_fallback = False
    try:
        for b_idx, batch in enumerate(batches, start=1):
            lines = "\n".join(
                f"[{float(s['start']):.2f}-{float(s['end']):.2f}] {str(s['text']).strip()}"
                for s in batch
            )
            usr_msg = (
                f"Batch {b_idx}/{len(batches)} "
                f"({float(batch[0]['start']):.1f}s..{float(batch[-1]['end']):.1f}s):\n{lines}"
            )
            try:
                resp = _call_chat_json(active_llm, sys_msg, usr_msg, temperature=0.2)
            except Exception as exc:
                if fallback_factory is not None and not switched_to_fallback:
                    if logger:
                        logger.warning("DeepSeek Quote Miner failed (%s); falling back to local Ollama.", exc)
                    active_llm = fallback_factory()
                    switched_to_fallback = True
                    used_local_ollama = True
                    try:
                        resp = _call_chat_json(active_llm, sys_msg, usr_msg, temperature=0.2)
                    except Exception as fb_exc:
                        if logger:
                            logger.warning("Quote Miner fallback batch %d failed (%s); skipping batch.", b_idx, fb_exc)
                        continue
                else:
                    if logger:
                        logger.warning("Quote Miner batch %d failed (%s); skipping batch.", b_idx, exc)
                    continue

            for item in resp.get("quote_candidates") or []:
                if not isinstance(item, dict):
                    continue
                try:
                    qs = float(item.get("start", 0.0))
                    qe = float(item.get("end", 0.0))
                    q_score = clamp(float(item.get("quote_score", 7.2)), 1.0, 10.0)
                except (TypeError, ValueError):
                    continue
                if qe <= qs:
                    continue
                snapped_s, snapped_e = _snap_quote_window(
                    qs, qe, transcript_segments, video_duration, min_sec=min_sec, max_sec=max_sec
                )
                segs_in_win = [
                    s for s in transcript_segments
                    if float(s.get("end", 0.0)) > snapped_s and float(s.get("start", 0.0)) < snapped_e and str(s.get("text", "")).strip()
                ]
                if not segs_in_win:
                    continue
                raw_quotes.append(
                    {
                        "start": snapped_s,
                        "end": snapped_e,
                        "quote_score": round(q_score, 2),
                        "hook_quote": _normalize_subtitle_text(str(item.get("hook_quote", ""))),
                        "quote_reason": str(item.get("reason", "")).strip(),
                        "category": str(item.get("category", "chat_banter")).strip(),
                        "segments": segs_in_win,
                    }
                )
    finally:
        if used_local_ollama:
            if bool(ollama_cfg.get("unload_after_use", True)):
                active_llm.unload_model()
            release_cuda_memory(logger=logger)

    raw_quotes.sort(key=lambda q: q["quote_score"], reverse=True)
    kept_quotes: list[dict[str, Any]] = []
    for q in raw_quotes:
        qs, qe = q["start"], q["end"]
        if any(_interval_overlap_ratio(qs, qe, c["start"], c["end"]) > 0.45 for c in existing_cands):
            continue
        if any(_interval_overlap_ratio(qs, qe, k["start"], k["end"]) > 0.45 for k in kept_quotes):
            continue

        matching_spikes = [sp for sp in spikes if qs <= float(sp.get("time", -1.0)) <= qe]
        matching_markers = [mk for mk in obs_markers if qs <= float(mk.get("time", -1.0)) <= qe]
        peak_db = max((float(sp.get("db", baseline_db)) for sp in matching_spikes), default=baseline_db)
        kept_quotes.append(
            {
                "start": qs,
                "end": qe,
                "duration": round(qe - qs, 3),
                "peak_db": round(peak_db, 2),
                "relative_db": round(peak_db - baseline_db, 2),
                "spike_score": round(max(12.0, q["quote_score"] * 2.2), 2),
                "spike_count": len(matching_spikes),
                "obs_markers": matching_markers,
                "chat_bursts": [],
                "transcript_text": " ".join(str(s["text"]).strip() for s in q["segments"]).strip(),
                "segments": q["segments"],
                "source": "quote_miner",
                "force_include": False,
                "highlight_quote": q["hook_quote"],
                "quote_reason": q["quote_reason"],
                "quote_score": q["quote_score"],
            }
        )
        if len(kept_quotes) >= max_quote_cands:
            break

    if kept_quotes:
        manual_cands = [c for c in existing_cands if bool(c.get("force_include"))]
        other_cands = [c for c in existing_cands if not bool(c.get("force_include"))]
        merged = manual_cands + other_cands + kept_quotes
        for idx, cand in enumerate(merged, start=1):
            cand["candidate_id"] = f"cand_{idx:02d}"
        step1_data["candidates"] = merged
        if logger:
            logger.info(
                "Quote Miner added %d deduplicated quote candidates (total=%d).",
                len(kept_quotes),
                len(merged),
            )
        if run_dir is not None:
            step1_json = run_dir / "step1_output.json"
            if step1_json.exists():
                try:
                    step1_json.write_text(
                        json.dumps(step1_data, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                except Exception as exc:
                    if logger:
                        logger.warning("Could not persist quote candidates to %s: %s", step1_json, exc)
    return step1_data


def _propagate_candidate_metadata(
    clip: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> None:
    """Attach source/force_include/quote/marker metadata from best matching Step 1 candidate."""
    cs, ce = float(clip["start_time"]), float(clip["end_time"])
    best_cand: dict[str, Any] | None = None
    best_ov = 0.0
    for cand in candidates:
        ov = _interval_overlap_ratio(cs, ce, float(cand["start"]), float(cand["end"]))
        if ov > best_ov:
            best_ov = ov
            best_cand = cand
    if best_cand is not None and best_ov >= 0.35:
        if best_cand.get("force_include"):
            clip["force_include"] = True
        for key in ("source", "highlight_quote", "quote_reason", "marker_note"):
            if not clip.get(key) and best_cand.get(key):
                clip[key] = str(best_cand[key]).strip()


def _copy_clip_metadata(src: dict[str, Any], dst: dict[str, Any]) -> None:
    """Preserve force_include, game/UI context, and provenance metadata across Pass 1 -> Pass 2 normalization."""
    if src.get("force_include"):
        dst["force_include"] = True
    if not dst.get("detected_game") and src.get("detected_game"):
        dst["detected_game"] = str(src["detected_game"]).strip()
    if not dst.get("visible_context") and isinstance(src.get("visible_context"), list):
        vis_ctx = [str(v).strip() for v in src["visible_context"] if str(v).strip()][:6]
        if vis_ctx:
            dst["visible_context"] = vis_ctx
    for key in ("source", "highlight_quote", "quote_reason", "marker_note"):
        if not dst.get(key) and src.get(key):
            dst[key] = str(src[key]).strip()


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

    max_pass1 = int(ollama_cfg.get("max_pass1_clips", 6))
    keyframe_pcts = [
        float(p)
        for p in ollama_cfg.get(
            "keyframe_percentages", [0.04, 0.16, 0.28, 0.40, 0.52, 0.64, 0.76, 0.88, 0.96]
        )
    ]
    keyframe_width = int(ollama_cfg.get("keyframe_width", 640))
    keyframes_root = run_dir / "keyframes"

    data_root = _resolve_data_root(config)
    feedback_context = ""
    category_bias: dict[str, float] = {}
    if data_root is not None:
        try:
            from feedback_memory import build_feedback_prompt_context, compute_category_adjustments

            feedback_context = build_feedback_prompt_context(data_root)
            category_bias = compute_category_adjustments(data_root / "feedback_memory.jsonl")
        except Exception:
            pass

    pass1_ds = (
        None
        if client is not None
        else _make_deepseek_client(
            config=config,
            use_flag="use_for_pass1",
            default_use=True,
            temperature=float(ollama_cfg.get("temperature", 0.2)),
            logger=logger,
        )
    )
    pass1_provider = "deepseek" if isinstance(client, DeepSeekTextClient) else "ollama"
    verified_clips: list[dict[str, Any]] = []
    used_ollama = client is not None or pass1_ds is None
    try:
        # Pass 1: Text + speech-weighted pacing selection (DeepSeek text API when configured, else Ollama)
        pass1_prompt = _format_candidates_for_pass1(
            candidates, max_pass1_clips=max_pass1, feedback_context=feedback_context
        )
        if pass1_ds is not None:
            try:
                if logger:
                    logger.info("Running Pass 1 (Text & Pacing) on %d candidates via DeepSeek (%s)...", len(candidates), pass1_ds.model)
                pass1_raw = pass1_ds.chat_json(system_prompt=system_prompt, user_content=pass1_prompt)
                pass1_provider = "deepseek"
            except Exception as exc:
                if logger:
                    logger.warning("DeepSeek Pass 1 failed (%s); falling back to local Ollama %s.", exc, llm.model)
                used_ollama = True
                pass1_raw = llm.chat_json(system_prompt=system_prompt, user_content=pass1_prompt)
                pass1_provider = "ollama"
        else:
            if logger:
                logger.info("Running Pass 1 (Text & Pacing) on %d candidates via %s...", len(candidates), llm.model)
            pass1_raw = llm.chat_json(system_prompt=system_prompt, user_content=pass1_prompt)
        pass1_selected_raw = pass1_raw.get("selected_clips") or []

        pass1_clips: list[dict[str, Any]] = []
        for idx, raw_clip in enumerate(pass1_selected_raw[:max_pass1], start=1):
            norm = _normalize_clip(raw_clip, idx, video_duration, transcript_segments, spikes)
            if norm is not None:
                _propagate_candidate_metadata(norm, candidates)
                pass1_clips.append(norm)

        # Ensure every force_include=True manual marker candidate enters Pass 2 even if omitted by Pass 1
        for cand in candidates:
            if not bool(cand.get("force_include")):
                continue
            cs, ce = float(cand["start"]), float(cand["end"])
            if any(_interval_overlap_ratio(cs, ce, float(d["start_time"]), float(d["end_time"])) >= 0.40 for d in pass1_clips):
                continue
            note_hint = str(cand.get("marker_note") or "").strip()
            synth_raw = {
                "clip_id": f"clip_{len(pass1_clips) + 1:02d}",
                "viral_score": 8.5,
                "category": "chat_banter",
                "scene_type": "active_gameplay",
                "start_time": cs,
                "end_time": ce,
                "hook_options": [note_hint[:26] if note_hint else "ช็อตนี้ห้ามพลาด!"],
                "caption_and_hashtags": f"{note_hint} #Shorts #Gaming" if note_hint else "#ไฮไลท์เกม #Shorts",
                "edit_markers": [{"timestamp": round((cs + ce) / 2.0, 3), "type": "ZOOM_IN_120", "note": note_hint or "Manual marker"}],
                "corrected_segments": cand.get("segments") or [],
                "force_include": True,
                "source": cand.get("source", "manual_marker"),
                "marker_note": note_hint,
            }
            synth_norm = _normalize_clip(
                synth_raw, len(pass1_clips) + 1, video_duration, transcript_segments, spikes
            )
            if synth_norm is not None:
                pass1_clips.append(synth_norm)

        if not pass1_clips:
            raise ValueError("Pass 1 returned no valid clips matching the required schema.")

        if logger:
            logger.info("Pass 1 selected %d clips. Extracting keyframes & contact sheets for Pass 2...", len(pass1_clips))

        # Pass 2: Extract multi-frame contact sheet + keyframes and run multimodal visual verification
        used_ollama = True
        for idx, draft in enumerate(pass1_clips, start=1):
            clip_id = draft["clip_id"]
            clip_kf_dir = keyframes_root / clip_id
            keyframes = extract_clip_keyframes(
                video_path=video_path,
                clip_id=clip_id,
                start_time=draft["start_time"],
                end_time=draft["end_time"],
                output_dir=clip_kf_dir,
                percentages=keyframe_pcts,
                width=keyframe_width,
                ffmpeg_bin=ffmpeg_bin,
                logger=logger,
            )
            contact_sheet = build_contact_sheet_image(
                keyframes=keyframes,
                output_path=clip_kf_dir / f"{clip_id}_contact_sheet.jpg",
            )

            try:
                if logger:
                    logger.info("Running Pass 2 (Visual Verification) for %s...", clip_id)
                pass2_content = _build_pass2_content(
                    draft, keyframes, contact_sheet_path=contact_sheet, feedback_context=feedback_context
                )
                pass2_raw = llm.chat_json(system_prompt=system_prompt, user_content=pass2_content)
                p2_list = pass2_raw.get("selected_clips") or []
                if p2_list:
                    verified = _normalize_clip(
                        p2_list[0], idx, video_duration, transcript_segments, spikes
                    )
                    if verified is not None:
                        _copy_clip_metadata(draft, verified)
                        bias = float(category_bias.get(verified.get("category", ""), 0.0))
                        if bias and verified.get("scene_type") not in {"agent_select_or_menu", "loading_or_scoreboard"}:
                            verified["viral_score"] = round(clamp(float(verified["viral_score"]) + bias, 1.0, 10.0), 2)
                        verified["keyframes"] = keyframes
                        if contact_sheet is not None:
                            verified["contact_sheet_path"] = str(contact_sheet.resolve())
                        verified["pass1_score"] = draft["viral_score"]
                        verified_clips.append(verified)
                        continue
            except Exception as exc:
                if logger:
                    logger.warning("Pass 2 verification failed for %s (%s); keeping Pass 1 draft.", clip_id, exc)

            draft["keyframes"] = keyframes
            if contact_sheet is not None:
                draft["contact_sheet_path"] = str(contact_sheet.resolve())
            draft["pass1_score"] = draft["viral_score"]
            verified_clips.append(draft)
    finally:
        if used_ollama:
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
        "pass1_provider": pass1_provider,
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
    step1_data = mine_quote_candidates(config=cfg, step1_data=step1_data, run_dir=run_dir, logger=logger)
    step2_out = run_step2(config=cfg, step1_data=step1_data, run_dir=run_dir, logger=logger)
    mic_wav_str = step1_data.get("mic_wav_path")
    game_wav_str = step1_data.get("game_wav_path")
    verify_and_proofread_subtitles(
        config=cfg,
        clips=step2_out.get("selected_clips") or [],
        transcript_segments=step1_data.get("transcript_segments") or [],
        run_dir=run_dir,
        logger=logger,
        mic_wav_path=Path(mic_wav_str) if mic_wav_str else None,
        game_wav_path=Path(game_wav_str) if (game_wav_str and Path(game_wav_str).exists()) else None,
    )


if __name__ == "__main__":
    main()
