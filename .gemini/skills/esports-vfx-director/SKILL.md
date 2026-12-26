---
name: esports-vfx-director
description: PRX / FULL SENSE esports short-form editing grammar, VFX cue timing, hybrid FFmpeg + Remotion overlay compositing, 9:16 safe zones, audio hit-sync, and 2-phase clean-master / subtitle burn rules for short-highlight-agent.
---

# Esports VFX Director (PRX / FULL SENSE Style)

Use this skill when designing, tuning, reviewing, or debugging short-form gaming highlight edits, LLM VFX marker prompts, FFmpeg filtergraphs, or Remotion transparent overlays in `short-highlight-agent`.

## 1. Visual Identity & Editing Grammar

Inspired by **Paper Rex (PRX)** and **FULL SENSE** Valorant / FPS social edits:
- **Snappy 0–3s Hook:** Start directly on action/speech onset (trim leading dead air), snap into the focal anchor (crosshair on clutches, facecam on banter/fails) with `exp_ease_out` 2x-supersampled zoom choreography, subtle 2–4 frame peak flash, and a `-16 dB` low-mix opening whoosh.
- **High-Contrast Kinetic Impact:** Pair crisp kills, whiffs, jumpscares, and clutch reveals with brief (8–16 frame @ 60fps) RGB chromatic split bursts, borderless damped camera shake, and 2-frame brightness flashes.
- **Cyber Split-Screen Framing:** In `split_webcam` mode (`1080x1920`), separate top gameplay (`1080x1260`) and bottom webcam (`1080x660`) with a dark bezel backing bar plus a glowing electric cyan (`#00E5FF`) / neon magenta (`#FF2E93`) cyber divider.
- **Restraint ("Punch, Don't Spam"):** Limit each 30–60s clip to **2–5 total VFX markers**, spaced **at least 1.5s apart** (renderer deduplicates bursts within `0.45s` and SFX within `0.65s`). Overusing effects makes clips unreadable and fatigues viewers.

## 2. Structured VFX Cue Vocabulary & Timing

| Marker (`edit_markers.type` -> timeline label) | Trigger Moment | FFmpeg VFX Layer (`step4_preview_render.py`) | Remotion Layer (`EsportsGlitchOverlay`) | SFX Asset (+ Fallback) | Target Duration @ 60fps |
|---|---|---|---|---|---|
| `ZOOM_IN_120` -> `[ZOOM_IN]` | Shock face, funny reaction, aim focus | Raised-cosine dynamic pane punch-in (`116%` cam / `114%` gameplay) | — | `whoosh.wav` | 1.65s (~99f) |
| `GLITCH_HIT` -> `[GLITCH_HIT]` | Cracked headshot, flick, sudden chaos | `rgbashift` RGB split + damped overscan camera shake | `ImpactGlitchBurst` (RGB slice/scanlines) | `glitch.wav` -> `whoosh.wav` -> `boom.wav` | 0.18s–0.26s (11–16f) |
| `IMPACT_SHAKE` -> `[IMPACT_SHAKE]` | Explosion, desk slam, final clutch kill | Borderless damped sinusoidal `scale`+`crop` shake | `ImpactGlitchBurst` pulse | `bass_drop.wav` -> `boom.wav` -> `whoosh.wav` | 0.26s (~16f) |
| `FLASH_CUT` -> `[FLASH_CUT]` | Reveal cut, whiff punchline, multi-kill beat | Gaussian `eq=brightness` flash pop | `ImpactGlitchBurst` flash | `hitmarker.wav` -> `glitch.wav` -> `whoosh.wav` | 0.16s (~10f) |
| `SPEED_RAMP` -> `[SPEED_RAMP]` | Dramatic beat before clutch shot / dodge | Frame-locked zoom push + `eq=contrast:saturation` emphasis (zero PTS drift!) | Optional motion accent | `riser.wav` (-150ms pre-roll) -> `whoosh.wav` | 0.50s (~30f) |
| `KILL_BANNER` -> `[KILL_BANNER]` | Multi-kill, ace, clutch, iconic whiff (`note` = 2–4 word label) | Crisp impact flash pop | `KillBannerHUD` callout badge | `hitmarker.wav` -> `boom.wav` -> `whoosh.wav` | 1.2s HUD / 0.16s flash |
| `TRANSITION_GLITCH` -> `[TRANSITION_GLITCH]` | Teaser-to-main cut or major scene pivot | `rgbashift` RGB chromatic split burst | `ImpactGlitchBurst` wipe | `glitch.wav` -> `whoosh.wav` | 0.18s (~11f) |
| `SFX_BOOM` / `SFX_WHOOSH` -> `[SFX_HIT]` / `[WHOOSH]` | Pure audio punctuation | — | — | `boom.wav` / `whoosh.wav` | Instant |

### Sync Invariant (Critical)
- **Never alter video PTS with `setpts` speed changes in Step 4** unless audio and subtitle timelines are simultaneously re-timed — doing so breaks frame-locked A/V sync and shifts burned `.ass` / Remotion captions off-beat.
- All FFmpeg VFX (`scale`+`crop` shake, `rgbashift`, `eq=brightness`, `eq=contrast:saturation`) are strictly **timestamp-gated (`between(t,t0,t1)`) and zero-drift**.

## 3. Hybrid FFmpeg + Remotion Overlay Architecture

Render order inside `step4_preview_render.py` (`build_ffmpeg_filtergraph`):
1. **Jump-cut & CFR lock:** microsecond `trim`/`atrim` (`:.6f`) + `fps=60` + `setpts=PTS-STARTPTS`.
2. **9:16 Layout & Zoom:** Gameplay + Webcam crops, 0–3s 2x-supersampled hook `zoompan`, marker punch-ins, and dark + neon cyber divider (`[vcomp]`).
3. **Pure-FFmpeg PRX VFX:** Impact shake -> RGB chromatic split -> Impact flash -> Speed-ramp contrast/saturation grade (`[vvfx]`).
4. **Optional Remotion Alpha Overlay:** Lazy-import `scripts.render_remotion_overlay.render_overlay_mov` to render `EsportsGlitchOverlay` (`1080x1920 @ 60fps`, ProRes 4444 `yuva444p10le` `.mov` or VP9 `.webm`) and composite via:
   `[vvfx][vrem_ov]overlay=shortest=1:format=auto[vlayout]`
   - Always set `setpts=PTS-STARTPTS` on the Remotion input stream so `-ss ... -copyts` pre-seeking on Input 0 never shifts overlay timing.
   - If Node, `remotion/node_modules`, or the bridge is missing and `render.remotion.fallback_to_ffmpeg: true`, log a warning and continue cleanly with pure-FFmpeg VFX.
5. **Subtitles Last (`[vlayout]` -> `[vout]`):** Lock `setsar=1,fps=60` and apply `ass=` ONLY after all VFX and non-caption overlays so captions stay razor sharp and are never shaken or color-shifted.

## 4. 2-Phase Clean Master & Fast Subtitle Burn

To eliminate wasted GPU/LLM cycles and deliver 100%-accurate human-verified Thai+English captions:
- **Phase 1 — Clean Master (`burn_subtitles=False`, `output_suffix="_clean"`):**
  - Renders `<package_name>_clean.mp4` with ALL jump-cuts, PRX FFmpeg VFX, mastered audio, BGM/SFX, and non-caption Remotion overlay (`renderCaptions: false`).
  - Omits `ass=` completely from `build_ffmpeg_filtergraph`.
- **Phase 2 — Fast Subtitle Burn (`burn_subtitles_on_clean_master`):**
  - Copies mastered audio untouched (`-c:a copy`) for maximum speed.
  - If `remotion_caption_json` is provided and `render.remotion.enabled: true`, attempts Remotion `KineticCaptions` transparent overlay compositing; otherwise (or on fallback) burns `preview_burn.ass` / `subtitles.ass` via FFmpeg `ass=` with `h264_nvenc` (falling back to `libx264` when `allow_cpu_fallback: true`).

## 5. 9:16 Safe Zones (`1080x1920`)

- **Top Status Bar Clearance:** Keep `y < 140` clear of titles/HUDs.
- **Opening Hook Pill / `GlitchTitle`:** `y = 140..280`, centered horizontally with `>= 64px` left/right margin.
- **Gameplay Pane (`split_webcam`):** `y = 0..1260` (neon divider centered at `y = 1260`).
- **Kill Banner HUD (`KillBannerHUD`):** Upper-left or upper-center (`y = 290..390`, `x = 64..920`) so it never collides with TikTok/Reels right-rail buttons (`x > 940`) or subtitles.
- **Subtitle Safe Zone:** `y ≈ 62–66%` (`y ≈ 1190..1270`), centered, `margin_l = margin_r = 64`, max 2 lines (`IBM Plex Sans Thai`). Hype colors: base `#FFFFFF`, active neon yellow `#FFE600`, danger coral `#FF4D4D`, play cyan `#00E5FF`.
- **Webcam Pane:** `y = 1260..1920` (keep lower `y > 1540` free of critical text for TikTok/Shorts descriptions).

## 6. Audio Mastering & Hit-Sync Rules

- **Mic Track (OBS Track 2):** `highpass=f=80`, `acompressor` (`-18dB`, `3.5:1`), `equalizer=f=3200:g=1.5`, `loudnorm=I=-14:TP=-1.5:LRA=11`, `48kHz` stereo.
- **Game / Discord Track (OBS Track 3):** `highpass=f=60`, `acompressor`, `loudnorm=I=-20.0:TP=-2.0:LRA=11`, `volume=0.85`.
- **BGM:** `highpass=f=120`, fade in/out, sidechain-ducked under voice (`sidechaincompress`).
- **SFX Hit-Sync:**
  - Opening hook whoosh pre-rolls onset by `~180ms` at `-16 dB` (`hook_zoom.sfx_gain_db`).
  - `[SPEED_RAMP]` `riser.wav` pre-rolls by `~150ms` to build into the beat.
  - Deduplicate SFX within `0.65s` and cap at `6` hits per clip; master bus ends with `alimiter=limit=-1.0dB`.

## 7. Config Contract (`config.yaml` under `render:`)

```yaml
render:
  vfx:
    profile: "prx_glitch"         # "prx_glitch" | "standard"
    rgb_glitch_enabled: true
    rgb_glitch_shift_px: 10
    impact_shake_enabled: true
    impact_shake_px: 14
    flash_cut_enabled: true
    flash_strength: 0.14
    speed_ramp_enabled: true
    speed_ramp_slow_factor: 0.65
    neon_divider_enabled: true
  remotion:
    enabled: true
    project_dir: "./remotion"
    composition_id: "EsportsGlitchOverlay"
    fps: 60
    codec: "prores"               # "prores" (.mov alpha) | "vp9" (.webm alpha)
    timeout_seconds: 180
    fallback_to_ffmpeg: true
```
