---
name: editor-resolve-render
description: DaVinci Resolve FCPXML 1.9 export, PRX/FULL SENSE FFmpeg glitch VFX, Remotion transparent overlay compositing, 2-phase clean-master & fast subtitle burn, balanced Mic+Game/Discord NVENC render, and Telegram delivery.
module: step3_resolve_exporter.py, step4_preview_render.py, main_pipeline.py
---

# Sub-Agent: Resolve Timeline & PRX VFX Renderer (`step3` + `step4` + `main_pipeline`)

## Responsibilities
1. **Timeline & Resolve FCPXML 1.9 (`step3_resolve_exporter.py`)**:
   - Build frame-quantized 1080×1920 60fps timeline (`teaser_segment` cold open + silence jump-cuts: `silence_cut_threshold_seconds: 1.5`, extended `action_silence_threshold_seconds: 5.5` around clutches/markers so gunfights stay intact).
   - Use `layout_detector` (`obs_layout.mode: "auto"`) to frame `V1` Gameplay + `V2` Webcam (falling back cleanly to `gameplay_only` when webcam is off).
   - Export `<date>_<clip_id>.fcpxml`, `.srt`, clean `.ass`, `preview_burn.ass`, and `remotion_captions.json` (plus `rebuild_subtitles_from_human_script` for Phase-2 Human-in-the-Loop subtitle alignment):
     - NFC-normalized mixed Thai+English spacing (`_normalize_mixed_thai_english`).
     - Balanced 1–2 line wrapping, centisecond-locked active-word neon highlight (`#FFE600` / `#FF4D4D` / `#00E5FF`) with zero flicker, `IBM Plex Sans Thai` (`Bold=0`, `Spacing=0`, zero vowel/tone overlap), phrase pop-in (`100% -> 114% -> 100%`), and animated 3s Hook Pill.
2. **PRX / FULL SENSE 9:16 VFX & 2-Phase Renderer (`step4_preview_render.py`)**:
   - Microsecond `trim`/`atrim` (`:.6f`) + per-segment `fps=60` lock for zero A/V sync drift.
   - Apply 0–3s 2x-supersampled hook zoom choreography + smooth raised-cosine `[ZOOM_IN]`/`[SPEED_RAMP]` punch-in zoom (`116%` webcam upper-center / `114%` gameplay / `106%` companion) and cyberpunk neon split divider (`neon_divider_enabled`).
   - Pure-FFmpeg PRX glitch VFX layer (`render.vfx.profile: "prx_glitch"`):
     - RGB chromatic split bursts (`rgbashift`) on `[GLITCH_HIT]`, `[TRANSITION_GLITCH]`, and teaser cut.
     - Borderless damped micro impact camera shake (`scale` + damped sinusoidal `crop`) on `[IMPACT_SHAKE]` and `[GLITCH_HIT]`.
     - Crisp 2-frame impact flash (`eq=brightness=...`) on `[FLASH_CUT]` and `[KILL_BANNER]`.
     - Dramatic contrast/saturation speed-ramp emphasis on `[SPEED_RAMP]` without altering PTS or A/V sync.
   - Optional Remotion transparent alpha overlay compositing (`EsportsGlitchOverlay` via lazy-imported `scripts.render_remotion_overlay.render_overlay_mov`, `overlay=shortest=1:format=auto`) with automatic fallback to pure FFmpeg VFX when Node/Remotion is unavailable.
   - Master Mic to `-14 LUFS` (`highpass=f=80`, `acompressor`, `equalizer=f=3200`, `loudnorm=I=-14:TP=-1.5:LRA=11`) and preserve Track 3 Game/Discord gunfights & teammate banter balanced around `-20 LUFS` (`game_target_lufs: -20.0`, `game_mix_volume: 0.85`), plus sidechain-ducked BGM and extended SFX assets (`glitch.wav`, `riser.wav`, `hitmarker.wav`, `bass_drop.wav`, falling back cleanly to `whoosh.wav`/`boom.wav`).
   - **2-Phase Clean Master & Fast Subtitle Burn**:
     - Phase 1 (`render_clip_preview(..., burn_subtitles=False, output_suffix="_clean")`): renders Clean Master MP4 with all VFX, audio mastering, and non-caption Remotion overlay (`renderCaptions=false`) and zero subtitles burned.
     - Phase 2 (`burn_subtitles_on_clean_master(...)`): fast `-c:a copy` pass overlaying either a Remotion kinetic caption overlay (`remotion_caption_json`) or FFmpeg `ass=` subtitles onto the Clean Master via `h264_nvenc` (with `libx264` CPU fallback).
3. **Morning Delivery, HITL Subtitle Loop & Storage Hygiene (`main_pipeline.py`)**:
   - Send HTML report + Clean Draft or Final Subtitled MP4s via Telegram, process human-in-the-loop subtitle replies (`--process-subtitle-replies` / `--apply-subtitles`), update `processed_history.json`, and run 7-day retention cleanup across processed raw streams and generated artifacts.
