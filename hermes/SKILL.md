---
name: viral-stream-highlight-editor
description: Automated 24/7 local AI pipeline that ingests raw OBS stream recordings from Windows Videos folder, detects viral highlights via Dual-ASR + Semantic Quote Mining + multimodal visual verification, verifies Thai+English subtitles with Audio-Native Gemini 2.5 Flash, exports DaVinci Resolve timelines (.fcpxml) + 9:16 NVENC previews, and delivers morning reports via Telegram.
---

# Viral Stream Highlight Editor (Modular Hermes Agent Orchestrator)

## Hardware & Memory Safety Rules (CRITICAL)
- **Target Hardware:** Windows 11 PC, NVIDIA RTX 5060 Ti (16GB VRAM), 32GB DDR5 RAM.
- **Sequential Execution Only:** NEVER run `demucs`, `faster-whisper`, and Ollama (`gemma4:12b`) simultaneously.
  1. Run audio isolation / `faster-whisper` first and explicitly release CUDA VRAM (`del model; gc.collect(); torch.cuda.empty_cache()`).
  2. Only after Whisper finishes, call Ollama (`http://127.0.0.1:11434/v1`, `gemma4:12b`, context `32768`) for Pass 2 vision (and Pass 1/3 if offline), then unload Ollama (`keep_alive=0`).
  3. Only after Ollama unloads, run Step 2b Dual-ASR (`biodatlab` -> unload -> `large-v3` -> unload) before Audio-Native Pass 3 (`gemini-2.5-flash` uses 0 local VRAM; DeepSeek/Ollama fallback runs sequentially).
  4. Run `FFmpeg` (`h264_nvenc`) and DaVinci Resolve timeline export last.

## Modular Sub-Agents (`hermes/agents/`)
Orchestrate the workflow cleanly across 4 specialized sub-agents:
1. **`agents/transcriber-asr.md`** (`step1_audio_transcribe.py`):
   - Track 2 Mic + Track 3 Game/Discord extraction & dual-spike detection.
   - Stage 1 VAD-batched `htdemucs` + full `large-v3` (non-turbo) transcription -> CUDA unload.
   - Step 2b Dual-ASR (`Vinxscribe/biodatlab-whisper-th-large-v3-faster` + continuous multilingual `large-v3` with gaming hotwords) + `extract_clip_wav_bytes` -> CUDA unload.
2. **`agents/curator-vision.md`** (`step2_llm_curator.py`):
   - Semantic Quote Miner (`mine_quote_candidates`) across full stream via `deepseek-chat` (skipped in `--markers-only`).
   - Pass 1 pacing & hook selection (`DeepSeekTextClient` / `OllamaClient` fallback) + `force_include=True` manual marker retention.
   - Pass 2 `OllamaClient` (`gemma4:12b`) 3x3 9-frame contact-sheet vision verification -> `keep_alive=0` unload.
3. **`agents/audio-proofreader.md`** (`step2_llm_curator.py` Pass 3):
   - Audio-Native `GeminiAudioClient` (`gemini-2.5-flash` using `GEMINI_API_KEY`) listening directly to sliced clip WAV + keyframes + Dual-ASR anchors for 85–95% mixed Thai+English accuracy.
   - Automatic fallback chain: `GeminiAudioClient` -> `DeepSeekTextClient` -> local `OllamaClient` (`ollama.pass3_model`, `gemma4:12b`) + unload.
4. **`agents/editor-resolve-render.md`** (`step3_resolve_exporter.py` + `step4_preview_render.py` + `main_pipeline.py`):
   - Dynamic webcam/gameplay layout (`obs_layout.mode: "auto"`), action-aware jump-cuts (`5.5s` / `1.5s`), FCPXML 1.9 + `.srt` + consistent Thai+English `.ass` karaoke (pop-in animation, 2-line wrap, 3s Hook Pill).
   - `h264_nvenc` render with `[ZOOM_IN]` raised-cosine punch-ins, `-14 LUFS` Mic + `-20 LUFS` Track 3 Game/Discord gunfight/banter balance, ducked BGM + SFX hits, Telegram delivery (with `[Manual: ...]` / `[Quote: ...]` badges), and 7-day cleanup across both raw streams and generated highlight clips/artifacts (`Output_Shorts`, `Resolve_Imports`, `Workspace`).

## Directory & Input/Output Paths
- **Raw Stream Input (Windows):** `C:\Users\<USERNAME>\Videos` (mapped in WSL2 as `/mnt/c/Users/<USERNAME>/Videos`; `auto` in `config.yaml`)
- **Workspace & Temp:** `./streams_data/Workspace/`
- **DaVinci Resolve Project Imports:** `./streams_data/Resolve_Imports/`
- **Final 9:16 Previews & Subtitles:** `./streams_data/Output_Shorts/`

## Execution Command (Recommended Orchestrator)
```bash
python main_pipeline.py --config config.yaml
```

Useful flags:
- `--video <path>`: process a specific recording manually
- `--markers <path>`: supply a manual marker `.txt` file (`HH:MM:SS` or `HH:MM:SS-HH:MM:SS`)
- `--markers-only`: skip full-stream 2h Stage 1 Whisper & Quote Miner; process only manual marker windows
- `--skip-lock-check`: bypass the 30s OBS file-lock stability check
- `--skip-render`: export `.fcpxml`/`.srt`/`.ass` only without `.mp4` rendering
- `--dry-run`: simulate without sending Telegram messages or deleting old videos
