---
name: viral-stream-highlight-editor
description: Automated 24/7 local AI pipeline that ingests raw stream recordings from Windows Videos folder, detects high-retention viral moments using audio spikes and multimodal visual verification, generates DaVinci Resolve timelines (.fcpxml/.edl) + 9:16 vertical preview renders, and delivers morning reports via Telegram.
---

# Viral Stream Highlight Editor (Local RTX 5060 Ti + DaVinci Resolve Pipeline)

## Hardware & Memory Safety Rules (CRITICAL)
- **Target Hardware:** Windows 11 PC, NVIDIA RTX 5060 Ti (16GB VRAM), 32GB DDR5 RAM.
- **Sequential Execution Only:** NEVER run `faster-whisper` and Ollama (`gemma4:12b`) simultaneously.
  1. Run audio/speech extraction (`faster-whisper`) first and explicitly release CUDA VRAM (`del model; gc.collect(); torch.cuda.empty_cache()`).
  2. Only after Whisper finishes, call Ollama (`http://127.0.0.1:11434/v1`, model: `gemma4:12b`, context: `32768`) for shot selection and Thai gaming slang correction, then unload Ollama (`keep_alive=0`).
  3. Run `FFmpeg` (`h264_nvenc`) and DaVinci Resolve timeline generation last.

## Directory & Input/Output Paths
- **Raw Stream Input (Windows):** `C:\Users\<USERNAME>\Videos` (mapped in WSL2 as `/mnt/c/Users/<USERNAME>/Videos`; `auto` in `config.yaml`)
- **Workspace & Temp:** `./streams_data/Workspace/` (or custom path in `config.yaml`, e.g. `D:\Streams\Workspace\`)
- **DaVinci Resolve Project Imports:** `./streams_data/Resolve_Imports/` (or `D:\Streams\Resolve_Imports\`)
- **Final 9:16 Previews & Subtitles:** `./streams_data/Output_Shorts/` (or `D:\Streams\Output_Shorts\`)

## Execution Command (Recommended Orchestrator)
Run the sequential orchestrator inside the project directory:

```bash
python main_pipeline.py --config config.yaml
```

Useful flags:
- `--video <path>`: process a specific recording manually
- `--skip-lock-check`: bypass the 30s OBS file-lock stability check
- `--skip-render`: export `.fcpxml`/`.srt`/`.ass` only without `.mp4` rendering
- `--dry-run`: simulate without sending Telegram messages or deleting old videos

## Execution Pipeline (Step-by-Step)

### Step 1: Ingestion & Multi-Track Audio Extraction (`step1_audio_transcribe.py`)
1. Scan `Videos` folder for the newest `.mkv` or `.mp4` file created within the last 18 hours (wait 30s to confirm file size & mtime are stable so active OBS recordings are skipped).
2. Inspect audio tracks using `ffprobe`:
   - Multi-track: extract **Track 2** (`0:a:1`, Isolated Microphone) as `mic_clean.wav` (16kHz mono) for speech/spike analysis, and keep **Track 1** or **Track 3** (Game Audio) for final mixing.
   - Single-track: extract Track 1 (`0:a:0`) as `mic_clean.wav`.

### Step 2: Candidate Detection & Word-Level Transcription (`step1_audio_transcribe.py`)
1. Run `numpy`/`scipy` audio analysis on `mic_clean.wav` to detect dB spikes (laughter, shouting, intense callouts) and cross-reference with optional OBS hotkey markers (`.txt`) or chat velocity logs (`.jsonl`).
2. Run `faster-whisper` (`large-v3-turbo`, `compute_type="float16"`, `word_timestamps=True`, `language="th"`).
3. **Unload Whisper from VRAM immediately** before proceeding to Step 3.
4. Filter and merge speech segments around peak windows into **8 to 12 candidate clips** (25–75s).

### Step 3: Multimodal Two-Pass Shot Selection (`step2_llm_curator.py`)
1. **Pass 1 (Text & Pacing):** Send candidate transcripts + dB peak scores to `gemma4:12b` using `prompts/gemma4_editor_system.txt` to pick the **top 3 to 5 viral candidates**, tighten `start_time`/`end_time`, fix Thai gaming slang typos, identify a `1.5–2.0s` `teaser_segment`, and draft 3 hook titles per clip.
2. **Pass 2 (Visual Verification):** Extract **4 keyframes** via `FFmpeg` (at 0%, 35%, 70%, 95%) per clip and send them to `gemma4:12b` (vision input) to verify visual action/reactions and assign a final `viral_score` (1–10). Discard any clip scoring below 7 unless fewer than 3 clips remain.
3. Unload `gemma4:12b` (`keep_alive=0`) before FFmpeg rendering.

### Step 4: DaVinci Resolve Integration & Preview Rendering (`step3_resolve_exporter.py` & `step4_preview_render.py`)
For every approved highlight clip, generate BOTH:
1. **DaVinci Resolve Editable Package (`Resolve_Imports/<date>_<clip_id>/`):**
   - **FCPXML 1.9 (`.fcpxml`)** for **1080x1920 (9:16), 60fps** linked to the original raw Windows video file, pre-sliced with teaser cold open + jump-cuts (removing silences > 0.35s), dual-layer crop tracks (`V1` Gameplay, `V2` Webcam), and markers (`[HOOK]`, `[ZOOM_IN]`, `[SFX_HIT]`).
   - Synchronized **`.srt`** and styled karaoke/word-pop **`.ass`** files.
2. **Ready-to-Watch 9:16 Preview MP4 (`Output_Shorts/`):**
   - Render with `FFmpeg` + `h264_nvenc` (`-cq 23 -preset p5`), applying mic mastering (`highpass=f=80`, `acompressor`, `loudnorm=I=-14:TP=-1.5:LRA=11`) and burned-in top hook banner + safe-zone `.ass` word-highlighted subtitles.

### Step 5: Morning Delivery & Cleanup (`main_pipeline.py`)
1. Send a structured morning summary + rendered 9:16 `.mp4` preview clips + `.fcpxml` import path via **Telegram**.
2. Enforce 7-day storage hygiene: delete raw `.mkv`/`.mp4` files in `Videos` older than **7 days** ONLY if verified as completed in `processed_history.json`.
