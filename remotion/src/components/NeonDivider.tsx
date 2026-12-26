import React from "react";
import { useCurrentFrame, useVideoConfig } from "remotion";
import { MONO_FONT_STACK, getThemePalette } from "../theme";
import type { OverlayMarker, OverlayTheme } from "../types";

export type NeonDividerProps = {
  splitTopHeight: number;
  theme: OverlayTheme;
  markers: OverlayMarker[];
};

export const NeonDivider: React.FC<NeonDividerProps> = ({
  splitTopHeight,
  theme,
  markers,
}) => {
  const frame = useCurrentFrame();
  const { fps, width, height } = useVideoConfig();

  if (splitTopHeight <= 0 || splitTopHeight >= height) {
    return null;
  }

  const palette = getThemePalette(theme);

  // Subtle ambient pulse + reactive surge when an impact/kill marker fires
  const ambientPulse = 0.72 + 0.28 * Math.sin((frame / Math.max(1, fps)) * Math.PI * 2.2);
  let impactSurge = 0;
  for (const mk of markers || []) {
    const dt = Math.abs(frame / Math.max(1, fps) - mk.time);
    if (dt < 0.28) {
      impactSurge = Math.max(impactSurge, 1 - dt / 0.28);
    }
  }

  // Traveling neon scanner glint looping smoothly every ~2.6s
  const cycleFrames = Math.max(60, Math.round(2.6 * fps));
  const sweepPct = ((frame % cycleFrames) / cycleFrames) * 130 - 15;
  const beamHeight = 4 + Math.round(impactSurge * 3);
  const glowSpread = Math.round(12 + ambientPulse * 8 + impactSurge * 14);

  return (
    <div
      style={{
        position: "absolute",
        left: 0,
        top: splitTopHeight - 16,
        width,
        height: 32,
        pointerEvents: "none",
        display: "flex",
        alignItems: "center",
      }}
    >
      {/* Dark separation core for crisp seam contrast */}
      <div
        style={{
          position: "absolute",
          left: 0,
          right: 0,
          height: beamHeight + 6,
          backgroundColor: "rgba(6, 8, 14, 0.85)",
        }}
      />

      {/* Glowing dual-tone cyber energy rail */}
      <div
        style={{
          position: "relative",
          width: "100%",
          height: beamHeight,
          background: `linear-gradient(90deg, ${palette.primary} 0%, ${palette.secondary} 38%, ${palette.accent} 50%, ${palette.secondary} 62%, ${palette.primary} 100%)`,
          boxShadow: `0 0 ${glowSpread}px ${palette.secondary}cc, 0 0 ${Math.round(glowSpread * 0.7)}px ${palette.primary}aa`,
          opacity: Math.min(1, 0.82 + impactSurge * 0.18),
          overflow: "hidden",
        }}
      >
        {/* High-energy traveling scanner glint */}
        <div
          style={{
            position: "absolute",
            top: 0,
            bottom: 0,
            left: `${sweepPct.toFixed(1)}%`,
            width: 190,
            background: "linear-gradient(90deg, transparent, #FFFFFF, transparent)",
            opacity: 0.9,
          }}
        />
      </div>

      {/* Left corner tactical tick */}
      <div
        style={{
          position: "absolute",
          left: 24,
          padding: "2px 10px",
          backgroundColor: palette.surface,
          border: `1.5px solid ${palette.secondary}`,
          fontFamily: MONO_FONT_STACK,
          fontSize: 13,
          fontWeight: 800,
          letterSpacing: "0.14em",
          color: palette.secondary,
          clipPath: "polygon(6px 0, 100% 0, calc(100% - 6px) 100%, 0 100%)",
        }}
      >
        {palette.tag}
      </div>

      {/* Right corner frame telemetry badge */}
      <div
        style={{
          position: "absolute",
          right: 24,
          padding: "2px 10px",
          backgroundColor: palette.surface,
          border: `1.5px solid ${palette.primary}`,
          fontFamily: MONO_FONT_STACK,
          fontSize: 13,
          fontWeight: 800,
          letterSpacing: "0.14em",
          color: palette.accent,
          clipPath: "polygon(6px 0, 100% 0, calc(100% - 6px) 100%, 0 100%)",
        }}
      >
        {fps}FPS
      </div>
    </div>
  );
};
