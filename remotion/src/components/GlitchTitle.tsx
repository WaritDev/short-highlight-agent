import React from "react";
import { Easing, interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";
import {
  FONT_STACK,
  MONO_FONT_STACK,
  formatCategoryLabel,
  getThemePalette,
  seededSignedNoise,
  seededUnitNoise,
} from "../theme";
import type { OverlayTheme } from "../types";

export type GlitchTitleProps = {
  hookTitle: string;
  category: string;
  theme: OverlayTheme;
  durationSeconds?: number;
};

export const GlitchTitle: React.FC<GlitchTitleProps> = ({
  hookTitle,
  category,
  theme,
  durationSeconds = 3.0,
}) => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();

  const text = (hookTitle || "").trim();
  if (!text) {
    return null;
  }

  const totalShowFrames = Math.min(durationInFrames, Math.max(2, Math.round(durationSeconds * fps)));
  if (frame < 0 || frame >= totalShowFrames) {
    return null;
  }

  const palette = getThemePalette(theme);
  const exitFrames = Math.min(16, Math.max(1, Math.min(totalShowFrames - 1, Math.round(0.24 * fps))));
  const exitStart = Math.max(0, totalShowFrames - exitFrames);

  // Kinetic slam-in spring
  const enterSpring = spring({
    frame,
    fps,
    config: {
      damping: 13,
      stiffness: 280,
      mass: 0.65,
    },
  });

  const exitProgress =
    frame >= exitStart && exitStart < totalShowFrames - 1
      ? interpolate(frame, [exitStart, totalShowFrames - 1], [0, 1], {
          extrapolateLeft: "clamp",
          extrapolateRight: "clamp",
          easing: Easing.in(Easing.cubic),
        })
      : 0;

  // Entry glitch burst (0..18f), mid micro-pulse (~1.45s), and exit glitch tear
  const entryGlitchEnd = Math.max(1, Math.round(0.32 * fps));
  const midPulseCenter = Math.round(totalShowFrames * 0.48);
  const inEntryGlitch = frame < entryGlitchEnd;
  const inMidGlitch = Math.abs(frame - midPulseCenter) <= 3;
  const inExitGlitch = frame >= exitStart;

  let glitchIntensity = 0;
  if (inEntryGlitch) {
    glitchIntensity = interpolate(frame, [0, entryGlitchEnd], [1.0, 0.0], {
      extrapolateLeft: "clamp",
      extrapolateRight: "clamp",
    });
  } else if (inMidGlitch) {
    glitchIntensity = 0.55;
  } else if (inExitGlitch) {
    glitchIntensity = 0.35 + exitProgress * 0.9;
  }

  const jitterX = glitchIntensity > 0 ? seededSignedNoise(frame * 3.7 + 11) * 14 * glitchIntensity : 0;
  const jitterY = glitchIntensity > 0 ? seededSignedNoise(frame * 5.3 + 29) * 4 * glitchIntensity : 0;
  const rgbShift = 2.5 + glitchIntensity * 11;
  const scale = interpolate(enterSpring, [0, 1], [0.76, 1.0]) * (1 - exitProgress * 0.12);
  const translateY = interpolate(enterSpring, [0, 1], [-48, 0]) - exitProgress * 26 + jitterY;
  const opacity =
    interpolate(frame, [0, 4], [0, 1], {
      extrapolateLeft: "clamp",
      extrapolateRight: "clamp",
    }) *
    (1 - exitProgress);

  const scanEnd = Math.max(1, Math.round(0.55 * fps));
  const scanProgress = interpolate(frame, [0, scanEnd], [-20, 120], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  const sliceVisible = glitchIntensity > 0.25 && seededUnitNoise(frame * 9.1) > 0.35;
  const sliceShift = seededSignedNoise(frame * 13.7) * 28 * glitchIntensity;
  const categoryBadge = formatCategoryLabel(category);

  // Adaptive font size for long Thai/English hook headlines
  const charCount = Array.from(text).length;
  const fontSize = charCount > 24 ? 40 : charCount > 18 ? 44 : 48;

  return (
    <div
      style={{
        position: "absolute",
        top: 148,
        left: 56,
        right: 56,
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        pointerEvents: "none",
        opacity,
        transform: `translate3d(${jitterX.toFixed(1)}px, ${translateY.toFixed(1)}px, 0) scale(${scale.toFixed(4)})`,
      }}
    >
      {/* Top esports telemetry strip */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: 10,
          marginBottom: 8,
          padding: "4px 16px",
          backgroundColor: palette.primary,
          color: "#FFFFFF",
          fontFamily: MONO_FONT_STACK,
          fontSize: 18,
          fontWeight: 800,
          letterSpacing: "0.14em",
          clipPath: "polygon(10px 0, 100% 0, calc(100% - 10px) 100%, 0 100%)",
          boxShadow: `0 0 18px ${palette.primary}88`,
        }}
      >
        <span>{palette.tag}</span>
        <span style={{ opacity: 0.65 }}>|</span>
        <span style={{ color: palette.accent }}>{categoryBadge}</span>
      </div>

      {/* Main chamfered PRX glitch banner plate */}
      <div
        style={{
          position: "relative",
          maxWidth: 940,
          minWidth: 440,
          padding: "20px 44px 22px 44px",
          background: palette.surface,
          borderTop: `3px solid ${palette.secondary}`,
          borderBottom: `3px solid ${palette.primary}`,
          clipPath:
            "polygon(22px 0, 100% 0, 100% calc(100% - 22px), calc(100% - 22px) 100%, 0 100%, 0 22px)",
          boxShadow: `0 12px 38px rgba(0, 0, 0, 0.65), 0 0 24px ${palette.secondary}44`,
          overflow: "hidden",
        }}
      >
        {/* Left & right vertical cyber accent bars */}
        <div
          style={{
            position: "absolute",
            left: 0,
            top: 0,
            bottom: 0,
            width: 8,
            background: `linear-gradient(180deg, ${palette.secondary}, ${palette.primary})`,
          }}
        />
        <div
          style={{
            position: "absolute",
            right: 0,
            top: 0,
            bottom: 0,
            width: 8,
            background: `linear-gradient(180deg, ${palette.primary}, ${palette.accent})`,
          }}
        />

        {/* Diagonal metallic sheen sweep */}
        <div
          style={{
            position: "absolute",
            top: -20,
            bottom: -20,
            left: `${scanProgress}%`,
            width: 90,
            background: "linear-gradient(90deg, transparent, rgba(255,255,255,0.22), transparent)",
            transform: "skewX(-24deg)",
          }}
        />

        {/* Subtle CRT scanline texture */}
        <div
          style={{
            position: "absolute",
            inset: 0,
            backgroundImage:
              "repeating-linear-gradient(0deg, rgba(255,255,255,0.04) 0px, rgba(255,255,255,0.04) 2px, transparent 2px, transparent 6px)",
            pointerEvents: "none",
          }}
        />

        {/* 3-Layer RGB Chromatic Split Typography */}
        <div
          style={{
            position: "relative",
            textAlign: "center",
            fontFamily: FONT_STACK,
            fontSize,
            fontWeight: 800,
            lineHeight: 1.24,
            letterSpacing: "0.01em",
            whiteSpace: "pre-wrap",
            wordBreak: "keep-all",
          }}
        >
          {/* Cyan chromatic ghost */}
          <div
            aria-hidden="true"
            style={{
              position: "absolute",
              inset: 0,
              color: palette.glitchLeft,
              opacity: 0.72,
              transform: `translate3d(${(-rgbShift).toFixed(1)}px, ${(glitchIntensity * -2).toFixed(1)}px, 0)`,
              mixBlendMode: "screen",
            }}
          >
            {text}
          </div>

          {/* Magenta/Red chromatic ghost */}
          <div
            aria-hidden="true"
            style={{
              position: "absolute",
              inset: 0,
              color: palette.glitchRight,
              opacity: 0.76,
              transform: `translate3d(${rgbShift.toFixed(1)}px, ${(glitchIntensity * 2).toFixed(1)}px, 0)`,
              mixBlendMode: "screen",
            }}
          >
            {text}
          </div>

          {/* Primary crisp foreground text */}
          <div
            style={{
              position: "relative",
              color: palette.textPrimary,
              textShadow: "0 3px 10px rgba(0,0,0,0.92), 0 0 2px rgba(0,0,0,1)",
            }}
          >
            {text}
          </div>

          {/* Displaced horizontal glitch slice during hit frames */}
          {sliceVisible ? (
            <div
              aria-hidden="true"
              style={{
                position: "absolute",
                inset: 0,
                color: palette.accent,
                clipPath: "inset(34% 0 38% 0)",
                transform: `translate3d(${sliceShift.toFixed(1)}px, 0, 0)`,
                opacity: 0.9,
              }}
            >
              {text}
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
};
