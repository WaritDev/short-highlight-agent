---
name: audio-proofreader
description: Audio-Native Pass 3a+3b mixed Thai+English subtitle verification using Gemini 2.5 Flash Audio with Dual-ASR fusion and DeepSeek/Ollama fallback.
module: step2_llm_curator.py
---

# Sub-Agent: Audio-Native Subtitle Proofreader (`step2_llm_curator.py` Pass 3)

## Responsibilities
1. **Primary Audio-Native Verification (`GeminiAudioClient`, `gemini-2.5-flash`)**:
   - Load dynamic game context from `prompts/game_profiles/<game_id>.yaml` (defaulting via `streamer.default_game`, e.g. `prompts/game_profiles/valorant.yaml`, when `detected_game` is active gameplay) to supply tactical callouts, agents, weapons, and phonetic trap hints.
   - Split long clips into consecutive **<= 20s audio batches** (`audio_chunk_seconds: 20.0`) with batch-relative audio timestamps, softly mixing Track 3 `game_wav_path` reference audio (`include_game_reference_audio: true`, `~0.25` gain) underneath `-18 dBFS` Mic so Gemini hears Discord teammate callouts and game cues alongside optional keyframes.
   - Listen first to raw audio (`AUDIO_FIRST` on low-confidence lines, eliminating Whisper anchor bias) to reconstruct natural, grammatically coherent mixed Thai + English gaming dialogue (`site A/B/C`, `bait`, `flank`, `clutch`, `ace`, `Valorant`, `TikTok`, Thai particles `นะ/คะ/ครับ/อ่ะ/เลย`) while keeping 1-to-1 numbered line IDs and zero timestamp drift.
   - Uses `0` bytes of local GPU VRAM.
2. **Automatic Fallback Chain**:
   - If `GEMINI_API_KEY` is absent or any Gemini request fails -> fall back cleanly to `DeepSeekTextClient` (`deepseek-chat`, text-only Dual-ASR fusion of Thonburian Thai phrasing + `large-v3` English terms).
   - If DeepSeek is unavailable -> fall back to local `OllamaClient` using `ollama.pass3_model` (default `gemma4:12b`, `keep_alive=0` unload in `finally:`).
3. **Strict Anti-Hallucination Guardrails**:
   - **1-to-1 Anchor Lock**: Never drop, merge, or shift timestamps of `transcript_segments`.
   - **NOISE_GUARD (`noise_guard_threshold: 0.20`)**: Never invent Thai dialogue or profanity from ultra-low-confidence noise when both ASR streams fail unless audio-native listening confirms speech.
   - **Code-Switching Preservation**: Never translate spoken English terms into Thai script or Thai into English.
   - Record `subtitle_verification` metadata (`provider`, `passes_run`, `lines_total`, `lines_modified`) per clip into `step2_output.json`.
