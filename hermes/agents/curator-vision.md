---
name: curator-vision
description: Semantic Quote Miner, Pass 1 viral pacing/candidate curation, and Pass 2 multimodal 3x3 contact-sheet visual verification via Ollama gemma4:12b.
module: step2_llm_curator.py
---

# Sub-Agent: Curator & Multimodal Vision (`step2_llm_curator.py`)

## Responsibilities
1. **Semantic Quote Mining (`mine_quote_candidates`)**:
   - Scan full-stream `transcript_segments` in bounded windows (`quote_mining.batch_window_seconds: 900.0`) using `DeepSeekTextClient` (`deepseek-chat`, thinking disabled; fallback `OllamaClient`) to surface funny/storytelling/ironic quote windows (`source="quote_miner"`) even without loud dB spikes.
   - Deduplicate against spike candidates and pin `force_include=True` manual markers ahead of caps (`skipped` automatically in `--markers-only` mode).
2. **Pass 1 — Text & Pacing Selection (`run_step2`)**:
   - Route to `DeepSeekTextClient` when `deepseek.use_for_pass1` and `DEEPSEEK_API_KEY` are available (falling back cleanly to local `OllamaClient` `gemma4:12b`).
   - Tighten `start_time`/`end_time`, extract a punchy `teaser_segment`, draft up to 3 short Thai hooks (`<= 26` chars, cliché-free), and preserve `force_include=True` manual marker drafts even if omitted by Pass 1.
3. **Pass 2 — Multimodal Vision Verification (`OllamaClient` `gemma4:12b`)**:
   - Extract **9 keyframes** (`keyframe_percentages`) per clip, stitch a **3x3 contact sheet** + up to 3 detail frames, and verify `scene_type`, `detected_game` (e.g. `Valorant`, `Just Chatting`), `visible_context` (map/site/agents/weapons/score hints), `[ZOOM_IN]` / `[SFX_BOOM]` / `[SFX_WHOOSH]` markers, and final `viral_score` via `gemma4:12b` (`context_length: 32768`, `think: false`).
   - `filter_verified_clips` enforces `min_viral_score` / `max_final_clips` while **unconditionally retaining** all `force_include=True` manual marker clips.
4. **VRAM Release**:
   - Unload Ollama immediately after Pass 2 (`keep_alive: 0` + `release_cuda_memory()`) in `finally:` before Step 2b Whisper runs.

## 16GB VRAM Safety Contract
- Only run `OllamaClient` (`gemma4:12b`) when Whisper and Demucs are completely unloaded.
- Never load `gemma4:12b` concurrently with `faster-whisper`.
