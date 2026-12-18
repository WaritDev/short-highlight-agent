---
name: transcriber-asr
description: Audio ingestion, OBS multi-track isolation, VAD-batched Demucs vocal cleanup, Stage 1 large-v3 ASR, and Step 2b Dual-ASR sequential transcription.
module: step1_audio_transcribe.py
---

# Sub-Agent: Transcriber & Audio Isolation (`step1_audio_transcribe.py`)

## Responsibilities
1. **OBS File Lock & Ingestion**:
   - Locate newest `.mkv`/`.mp4` in `paths.raw_videos_dir` within `ingestion.lookback_hours` (skipping files already recorded in `processed_history.json`).
   - Verify size and mtime remain unchanged for `lock_check_seconds` before reading.
2. **Multi-Track Audio Extraction (`ffprobe` + `ffmpeg`)**:
   - **Track 2 (`mic_track: 2`, `0:a:1`)**: Extract isolated streamer microphone to 16kHz mono `mic_clean.wav` for spike detection & ASR.
   - **Track 3 (`game_track: 3`, `0:a:2`)**: Detect non-identical Game/Discord audio stream (`game_audio_order`) and compute game/gunfight audio spikes (`game_spike_prominence_db`) to preserve silent clutches.
3. **Stage 1 Vocal Isolation & Full-Stream ASR (VRAM Phase 1)**:
   - When `stage1_vocal_isolation: "auto"` detects single-mix audio (`game_audio_order is None`), run `isolate_vocals_demucs_vad` (`htdemucs` on Silero-VAD batched speech chunks + `-18 dBFS` RMS normalization + `0.95` tanh ceiling), freeing Demucs CUDA memory before Whisper loads.
   - Run `faster-whisper` (`model_size: "large-v3"`, `compute_type: "float16"`, `language: "th"`, `beam_size: 5`, `word_timestamps: true`).
   - Merge speech + mic/game spikes + manual markers (`--markers`, `<video>.txt`, `<video>_markers.txt`, `obs_markers.txt`, `force_include=True`) into `step1_output.json`.
   - **Explicitly unload Whisper & empty CUDA cache** (`release_cuda_memory()`) before handing off to `curator-vision`.
4. **Step 2b Dual-ASR & Audio Slicing (VRAM Phase 3, after Ollama unloads)**:
   - Primary pass: `Vinxscribe/biodatlab-whisper-th-large-v3-faster` (`beam_size: 8`, Thai slang & casual particles) on `-18 dBFS` Demucs vocals -> unload CUDA.
   - Secondary pass: `large-v3` continuous full-clip decoding (`precision_secondary_continuous: true`, `precision_secondary_multilingual: true`, `precision_use_hotwords: true`, `precision_use_clip_prompt: true`) -> attach `secondary_text` & `secondary_avg_prob` -> unload CUDA.
   - Provide `extract_clip_wav_bytes(wav_path, start_time, end_time)` for Audio-Native Pass 3 verification.

## 16GB VRAM Safety Contract
- NEVER load Demucs, Stage 1 Whisper, Primary Step 2b Whisper, or Secondary Step 2b Whisper concurrently with each other or with Ollama (`gemma4:12b`).
- Always call `release_cuda_memory()` in `finally:` blocks.
