# Remotion Esports Motion Graphics Overlay (`short-highlight-agent`)

Self-contained **Remotion 4 + TypeScript** overlay project that renders transparent-alpha (`ProRes 4444` `.mov` or `VP9` `.webm`) **1080×1920 @ 60fps** Valorant esports motion graphics inspired by **Paper Rex (PRX)** and **FULL SENSE** editing styles.

## Components (`src/`)

| File | Responsibility |
| --- | --- |
| `src/compositions/EsportsGlitchOverlay.tsx` | Main transparent 9:16 composition (`EsportsGlitchOverlay`) |
| `src/components/GlitchTitle.tsx` | 0–3s PRX/FULL SENSE chromatic glitch kinetic hook banner |
| `src/components/ImpactGlitchBurst.tsx` | RGB split, scanline/slice tear, shockwave & flash bursts synced to `[GLITCH_HIT]`, `[IMPACT_SHAKE]`, `[FLASH_CUT]`, `[TRANSITION_GLITCH]` |
| `src/components/KillBannerHUD.tsx` | Esports kill/clutch HUD callout badge synced to `[KILL_BANNER]` markers |
| `src/components/NeonDivider.tsx` | Animated glowing cyber divider at `y = splitTopHeight` (`1260`) between gameplay & webcam |
| `src/components/KineticCaptions.tsx` | Spring-pop Thai+English word-by-word captions (`#FFE600`, `#FF4D4D`, `#00E5FF`) — rendered **only** when `renderCaptions: true` |

---

## Setup on WARIT-PC (Windows 11 / PowerShell)

### 1. Install Node.js 20+ LTS
```powershell
winget install OpenJS.NodeJS.LTS
# Re-open PowerShell and verify:
node -v
npx -v
```

### 2. Install Project Dependencies
From the repository root on WARIT-PC:
```powershell
cd remotion
npm install
npm run typecheck
```

> **Thai Font Support:** Install the bundled `.ttf` fonts from `..\fonts\` (`IBMPlexSansThai-Bold.ttf`, `Kanit-ExtraBold.ttf`, `Prompt-Bold.ttf`) into Windows Fonts (right-click -> **Install for all users**) so Headless Chromium renders crisp Thai vowels and tone marks.

### 3. Install the Official Remotion Agent Skill
Install Remotion's official best-practices agent skill so AI coding agents follow Remotion 4 idioms when iterating on compositions:
```powershell
npx skills add remotion-dev/skills
```

### 4. Interactive Preview in Remotion Studio
```powershell
cd remotion
npm run studio
```

### 5. Test Transparent Alpha Overlay Render
```powershell
# ProRes 4444 with 10-bit alpha (.mov) — default for FFmpeg compositing
npm run render:sample:prores

# Or VP9 with alpha (.webm) — smaller files
npm run render:sample:vp9
```

---

## Python Bridge Usage (`scripts/render_remotion_overlay.py`)

`step4_preview_render.py` calls `render_overlay_mov(...)` automatically when `render.remotion.enabled: true` in `config.yaml`. If Node.js or `remotion/node_modules` is missing and `fallback_to_ffmpeg: true` (default), it logs a warning and degrades cleanly to pure-FFmpeg VFX without crashing.

Manual CLI render from a JSON props file:
```powershell
python scripts\render_remotion_overlay.py `
  --props .\streams_data\Resolve_Imports\2026-01-01_clip_01\remotion_props.json `
  --output .\streams_data\Resolve_Imports\2026-01-01_clip_01\overlay.mov `
  --codec prores
```

Generate props JSON from an exported `clip_package.json`:
```powershell
python scripts\render_remotion_overlay.py `
  --package .\streams_data\Resolve_Imports\2026-01-01_clip_01\clip_package.json `
  --config .\config.yaml `
  --write-props .\streams_data\Resolve_Imports\2026-01-01_clip_01\remotion_props.json
```

---

## Props Schema (`src/types.ts`)

```json
{
  "width": 1080,
  "height": 1920,
  "fps": 60,
  "durationInFrames": 360,
  "hookTitle": "คลัทช์ 1v4 Site A โคตรตึง!",
  "category": "intense_clutch",
  "theme": "prx",
  "splitTopHeight": 1260,
  "showNeonDivider": true,
  "renderCaptions": false,
  "markers": [
    { "time": 1.6, "label": "[GLITCH_HIT]", "note": "First tap" },
    { "time": 1.65, "label": "[KILL_BANNER]", "note": "HEADSHOT // 1v3" }
  ],
  "captions": []
}
```
