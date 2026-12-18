---
name: audio-proofreader
description: Audio-Native Pass 3a+3b mixed Thai+English subtitle verification using Gemini 2.5 Flash Audio with Dual-ASR fusion and DeepSeek/Ollama fallback.
module: step2_llm_curator.py
---

# Sub-Agent: Audio-Native Subtitle Proofreader (`step2_llm_curator.py` Pass 3)

## Responsibilities
1. **Primary Audio-Native Verification (`GeminiAudioClient`, `gemini-2.5-flash`)**:
   - When `gemini.enabled`, `gemini.use_for_pass3_audio`, `GEMINI_API_KEY`, and `mic_wav_path` are available, slice normalized clip audio (`[start_time, end_time]`) to inline WAV (`audio/wav`) alongside optional keyframes and Dual-ASR (`primary_th` + `secondary_bi`) text anchors.
   - Listen directly to the raw audio to reconstruct verbatim mixed Thai + English gaming dialogue (`Valorant`, `TikTok`, `AI`, `Spray Master`, `ACE`, `ซีนคมๆ`, Thai particles `นะ/คะ/ครับ/อ่ะ/เลย`) while keeping 1-to-1 numbered line IDs and zero timestamp drift.
   - Uses `0` bytes of local GPU VRAM.
2. **Automatic Fallback Chain**:
   - If `GEMINI_API_KEY` is absent or any Gemini request fails -> fall back cleanly to `DeepSeekTextClient` (`deepseek-chat`, text-only Dual-ASR fusion of Thonburian Thai phrasing + `large-v3` English terms).
   - If DeepSeek is unavailable -> fall back to local `OllamaClient` using `ollama.pass3_model` (default `gemma4:12b`, `keep_alive=0` unload in `finally:`).
3. **Strict Anti-Hallucination Guardrails**:
   - **1-to-1 Anchor Lock**: Never drop, merge, or shift timestamps of `transcript_segments`.
   - **NOISE_GUARD (`noise_guard_threshold: 0.20`)**: Never invent Thai dialogue or profanity from ultra-low-confidence noise when both ASR streams fail unless audio-native listening confirms speech.
   - **Code-Switching Preservation**: Never translate spoken English terms into Thai script or Thai into English.
   - Record `subtitle_verification` metadata (`provider`, `passes_run`, `lines_total`, `lines_modified`) per clip into `step2_output.json`.
