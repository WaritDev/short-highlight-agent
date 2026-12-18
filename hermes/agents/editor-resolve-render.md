---
name: editor-resolve-render
description: DaVinci Resolve FCPXML 1.9 export, consistent Thai+English ASS karaoke subtitles, dynamic [ZOOM_IN] punch-ins, balanced Mic+Game/Discord NVENC render, and Telegram delivery.
module: step3_resolve_exporter.py, step4_preview_render.py, main_pipeline.py
---

# Sub-Agent: Resolve Timeline & NVENC Renderer (`step3` + `step4` + `main_pipeline`)

## Responsibilities
1. **Timeline & Resolve FCPXML 1.9 (`step3_resolve_exporter.py`)**:
   - Build frame-quantized 1080×1920 60fps timeline (`teaser_segment` cold open + silence jump-cuts: `silence_cut_threshold_seconds: 1.5`, extended `action_silence_threshold_seconds: 5.5` around clutches/markers so gunfights stay intact).
   - Use `layout_detector` (`obs_layout.mode: "auto"`) to frame `V1` Gameplay + `V2` Webcam (falling back cleanly to `gameplay_only` when webcam is off).
   - Export `<date>_<clip_id>.fcpxml`, `.srt`, clean `.ass`, and `preview_burn.ass` with:
     - NFC-normalized mixed Thai+English spacing (`_normalize_mixed_thai_english`).
     - Balanced 1–2 line wrapping, centisecond-locked active-word gold spotlight (`&H0038D4FF&`) with zero flicker, `IBM Plex Sans Thai` (`Bold=0`, `Spacing=0`, zero vowel/tone overlap), phrase pop-in (`86% -> 106% -> 100%`), and animated 3s Hook Pill.
2. **Pro-Channel 9:16 Preview Render (`step4_preview_render.py`)**:
   - Microsecond `trim`/`atrim` (`:.6f`) + per-segment `fps=60` lock for zero A/V sync drift.
   - Apply smooth raised-cosine `[ZOOM_IN]` punch-in zoom (`116%` webcam upper-center / `114%` gameplay / `106%` companion) and 4px split divider.
   - Master Mic to `-14 LUFS` (`highpass=f=80`, `acompressor`, `equalizer=f=3200`, `loudnorm=I=-14:TP=-1.5:LRA=11`) and preserve Track 3 Game/Discord gunfights & teammate banter balanced around `-20 LUFS` (`game_target_lufs: -20.0`, `game_mix_volume: 0.85`), plus sidechain-ducked BGM and `[SFX_BOOM]`/`[SFX_WHOOSH]` + teaser-transition hits.
   - Encode via `h264_nvenc` (`preset: p5`, `cq: 26`, `max_bitrate: 5M`).
3. **Morning Delivery & Storage Hygiene (`main_pipeline.py`)**:
   - Send HTML report (with `[Manual: ...]` / `[Quote: ...]` badges and feedback buttons) + rendered MP4s via Telegram, update `processed_history.json`, and run 7-day retention cleanup across both processed raw streams (`Videos`) and generated highlight clips/artifacts (`Output_Shorts`, `Resolve_Imports`, `Workspace`), preserving history/feedback logs and the active run directory.
