# Viral Stream Highlight Editor (RTX 5060 Ti 16GB + Hermes Agent + DaVinci Resolve)

Automated 24/7 local AI pipeline for Thai gaming & variety streamers that ingests raw OBS stream recordings, detects viral highlights via audio dB spikes + `faster-whisper` + multimodal `gemma4:12b`, exports editable **DaVinci Resolve FCPXML 1.9 + `.srt` + `.ass`** timelines, renders ready-to-post **9:16 vertical `.mp4` previews** using `h264_nvenc`, and delivers morning reports via **Telegram**.

---

## Project Structure

```text
short-highlight-agent/
├── config.yaml                      # Paths, OBS crop layout, Ollama/Whisper/NVENC/cleanup settings
├── .env.example                     # Telegram bot token & chat ID environment template
├── requirements.txt                 # Python dependencies
├── pipeline_utils.py                # Cross-platform Windows/WSL2 paths, logging, history, VRAM cleanup
├── step1_audio_transcribe.py        # OBS lock check, ffprobe, mic extract, dB spikes, faster-whisper
├── step2_llm_curator.py             # Pass 1 text/pacing + 4-frame Pass 2 vision curation (gemma4:12b)
├── step3_resolve_exporter.py        # DaVinci Resolve FCPXML 1.9 + jump-cuts + .srt + karaoke .ass
├── step4_preview_render.py          # FFmpeg h264_nvenc 9:16 vertical render + -14 LUFS mastering
├── main_pipeline.py                 # Sequential orchestrator + Telegram delivery + 7-day cleanup
├── prompts/
│   └── gemma4_editor_system.txt     # System prompt for gemma4:12b (strict JSON + Thai slang rules)
├── hermes/
│   └── SKILL.md                     # Hermes Agent skill definition (viral-stream-highlight-editor)
├── scripts/
│   ├── setup_hermes_cron.sh         # Install SKILL.md & register 02:30 AM daily cron job (WSL2/Linux)
│   ├── setup_windows_scheduler.ps1  # Native Windows 11 Task Scheduler setup for 02:30 AM daily
│   └── calc_webcam_crop.py          # Helper to calculate obs_layout.webcam_crop x/y/w/h
└── tests/
    └── test_pipeline.py             # Automated unit & end-to-end mocked pipeline tests
```

---

## 1. Prerequisites & Installation

### System Dependencies
- **Python 3.11 or 3.12**
- **FFmpeg & FFprobe** (with `h264_nvenc` and `libass` enabled — e.g. `winget install Gyan.FFmpeg` on Windows or `sudo apt install ffmpeg` in WSL2)
- **Ollama** running locally (`http://127.0.0.1:11434`) with `gemma4:12b` pulled:
  ```bash
  ollama pull gemma4:12b
  ```
- **NVIDIA GPU Driver + CUDA** (for `faster-whisper` `float16` & `h264_nvenc`)

### Python Environment Setup
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# WSL2 / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
# Install CUDA-enabled PyTorch for RTX 5060 Ti (CUDA 13.0 / cu128):
# pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu130
```

### Credentials & Configuration
1. Copy `.env.example` to `.env` and fill in `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`.
2. Review `config.yaml`:
   - `paths.raw_videos_dir: "auto"` automatically locates `C:\Users\<USER>\Videos` (or `/mnt/c/Users/<USER>/Videos` under WSL2). You can also point `workspace_dir`, `resolve_imports_dir`, and `output_shorts_dir` to `D:\Streams\...` if desired.
   - `obs_layout`: adjust `gameplay_crop` and `webcam_crop` using `python scripts/calc_webcam_crop.py --corner bottom-right --cam-w 480 --cam-h 270`.
   - **OBS Multi-Track Audio Recommendation:** Set OBS to record Track 1 (Mixed/VOD), **Track 2 (Isolated Mic)**, and **Track 3 (Game/Desktop Audio)** in `.mkv` format.

---

## 2. Running the Pipeline Manually

```bash
# Auto-pick newest stream recording from the last 18h (with 30s OBS lock protection)
python main_pipeline.py --config config.yaml

# Test on a specific file right now without waiting 30s
python main_pipeline.py --config config.yaml --video "C:\Users\warit\Videos\stream_test.mkv" --skip-lock-check

# Dry-run without sending Telegram or deleting files
python main_pipeline.py --config config.yaml --dry-run
```

---

## 3. Hermes Agent Skill & 02:30 AM Daily Cron Job

### Install `SKILL.md` into Hermes Agent
```bash
mkdir -p ~/hermes-agents/agent-video-editor
cp hermes/SKILL.md ~/hermes-agents/agent-video-editor/SKILL.md
```

### Setup Daily 02:30 AM Cron Job (`30 2 * * *`)
**Option A: Via Hermes Agent CLI**
```bash
hermes cron add \
  --name "viral-stream-highlight-0230" \
  --schedule "30 2 * * *" \
  --skill "viral-stream-highlight-editor" \
  --command "cd $(pwd) && OLLAMA_CONTEXT_LENGTH=32768 python3 main_pipeline.py --config config.yaml >> logs/cron_0230.log 2>&1"
```

**Option B: Automated Script (WSL2 / Linux Crontab or Hermes)**
```bash
chmod +x scripts/setup_hermes_cron.sh
./scripts/setup_hermes_cron.sh
```

**Option C: Native Windows 11 Task Scheduler (02:30 AM)**
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup_windows_scheduler.ps1
```

---

## 4. Importing into DaVinci Resolve

1. Open **DaVinci Resolve**.
2. Right-click inside the **Media Pool** → **Timelines → Import → AAF / EDL / XML...**
3. Select `<date>_clip_01.fcpxml` from `streams_data/Resolve_Imports/<date>_clip_01/` (or your configured `Resolve_Imports` folder).
4. The **1080×1920 (9:16), 60fps** timeline opens pre-sliced with teaser cold open, silence jump-cuts (`> 0.35s` removed), `V1` Gameplay + `V2` Webcam tracks, and `[HOOK]`, `[ZOOM_IN]`, `[SFX_HIT]` timeline markers.
5. Drag the companion `.srt` file onto a subtitle track if you want editable native Resolve captions.

---

## 5. Running Tests

```bash
python -m unittest discover -s tests -v
```
