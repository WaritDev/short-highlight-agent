import React from "react";
import { Easing, interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";
import { FONT_STACK, MONO_FONT_STACK, getThemePalette, seededSignedNoise } from "../theme";
import type { OverlayMarker, OverlayTheme } from "../types";

export type KillBannerHUDProps = {
  markers: OverlayMarker[];
  theme: OverlayTheme;
  hasHookTitle: boolean;
};

function isKillBannerMarker(marker: OverlayMarker): boolean {
  const upper = (marker.label || "").toUpperCase();
  return upper.includes("KILL_BANNER") || upper === "[KILL]" || upper.includes("ACE_BANNER");
}

export const KillBannerHUD: React.FC<KillBannerHUDProps> = ({
  markers,
  theme,
  hasHookTitle,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  if (!markers || markers.length === 0) {
    return null;
  }

  const palette = getThemePalette(theme);
  const bannerDurationFrames = Math.max(36, Math.round(1.65 * fps));
  const exitFrames = Math.min(bannerDurationFrames - 2, Math.max(8, Math.round(0.22 * fps)));

  const killMarkers = markers.filter(isKillBannerMarker);
  if (killMarkers.length === 0) {
    return null;
  }

  // Show the most recently triggered active kill banner so overlapping kills stay crisp
  let active: { marker: OverlayMarker; relFrame: number; index: number } | null = null;
  for (let i = 0; i < killMarkers.length; i++) {
    const mk = killMarkers[i];
    const startFrame = Math.round(Math.max(0, mk.time) * fps);
    const relFrame = frame - startFrame;
    if (relFrame >= 0 && relFrame < bannerDurationFrames) {
      active = { marker: mk, relFrame, index: i };
    }
  }

  if (!active) {
    return null;
  }

  const { marker, relFrame } = active;
  const enter = spring({
    frame: relFrame,
    fps,
    config: { damping: 14, stiffness: 320, mass: 0.6 },
  });

  const exitStart = bannerDurationFrames - exitFrames;
  const exitProgress =
    relFrame >= exitStart
      ? interpolate(relFrame, [exitStart, bannerDurationFrames - 1], [0, 1], {
          extrapolateLeft: "clamp",
          extrapolateRight: "clamp",
          easing: Easing.in(Easing.cubic),
        })
      : 0;

  const glitchFactor = relFrame < 8 ? (8 - relFrame) / 8 : exitProgress;
  const jitterX = glitchFactor > 0 ? seededSignedNoise(frame * 7.3 + 41) * 12 * glitchFactor : 0;
  const slideX = interpolate(enter, [0, 1], [140, 0]) + exitProgress * 120 + jitterX;
  const opacity =
    interpolate(relFrame, [0, 3], [0, 1], {
      extrapolateLeft: "clamp",
      extrapolateRight: "clamp",
    }) *
    (1 - exitProgress);

  const labelText = (marker.note || "").trim() || "ELIMINATION // CLUTCH";
  // Avoid overlapping GlitchTitle during opening 0-3s
  const topOffset = hasHookTitle && frame < Math.round(3.1 * fps) ? 332 : 164;

  const meterWidth = interpolate(relFrame, [0, bannerDurationFrames], [100, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  return (
    <div
      style={{
        position: "absolute",
        top: topOffset,
        right: 48,
        pointerEvents: "none",
        opacity,
        transform: `translate3d(${slideX.toFixed(1)}px, 0, 0)`,
      }}
    >
      <div
        style={{
          position: "relative",
          display: "flex",
          alignItems: "center",
          gap: 18,
          minWidth: 340,
          maxWidth: 740,
          padding: "14px 28px 16px 22px",
          background: palette.surface,
          borderLeft: `6px solid ${palette.primary}`,
          borderTop: `2px solid ${palette.secondary}aa`,
          borderBottom: `2px solid ${palette.primary}aa`,
          clipPath: "polygon(0 0, 100% 0, calc(100% - 18px) 100%, 0 100%)",
          boxShadow: `0 10px 30px rgba(0,0,0,0.68), 0 0 22px ${palette.primary}55`,
          overflow: "hidden",
        }}
      >
        {/* Valorant-style diamond reticle emblem */}
        <div
          style={{
            width: 44,
            height: 44,
            flexShrink: 0,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            position: "relative",
          }}
        >
          <div
            style={{
              width: 30,
              height: 30,
              transform: "rotate(45deg)",
              border: `3px solid ${palette.accent}`,
              backgroundColor: `${palette.primary}33`,
              boxShadow: `0 0 14px ${palette.primary}`,
            }}
          />
          <div
            style={{
              position: "absolute",
              width: 10,
              height: 10,
              transform: "rotate(45deg)",
              backgroundColor: palette.secondary,
            }}
          />
        </div>

        {/* Kill / clutch text payload */}
        <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
          <div
            style={{
              fontFamily: MONO_FONT_STACK,
              fontSize: 16,
              fontWeight: 800,
              letterSpacing: "0.18em",
              color: palette.secondary,
            }}
          >
            KILL FEED // LOCKED
          </div>
          <div
            style={{
              fontFamily: FONT_STACK,
              fontSize: 32,
              fontWeight: 800,
              lineHeight: 1.18,
              color: "#FFFFFF",
              textShadow: `2px 0 0 ${palette.glitchRight}, -2px 0 0 ${palette.glitchLeft}, 0 2px 8px rgba(0,0,0,0.95)`,
            }}
          >
            {labelText}
          </div>
        </div>

        {/* Animated countdown energy bar */}
        <div
          style={{
            position: "absolute",
            left: 0,
            bottom: 0,
            height: 4,
            width: `${meterWidth.toFixed(1)}%`,
            background: `linear-gradient(90deg, ${palette.secondary}, ${palette.accent}, ${palette.primary})`,
          }}
        />
      </div>
    </div>
  );
};
