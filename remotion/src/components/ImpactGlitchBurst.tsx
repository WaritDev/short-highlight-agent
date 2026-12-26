import React from "react";
import { AbsoluteFill, interpolate, useCurrentFrame, useVideoConfig } from "remotion";
import { getThemePalette, seededSignedNoise, seededUnitNoise } from "../theme";
import type { OverlayMarker, OverlayTheme } from "../types";

export type ImpactGlitchBurstProps = {
  markers: OverlayMarker[];
  theme: OverlayTheme;
  splitTopHeight: number;
};

type BurstKind = "glitch_hit" | "impact_shake" | "flash_cut" | "transition_glitch";

function classifyBurst(label: string): BurstKind | null {
  const upper = (label || "").toUpperCase();
  if (upper.includes("TRANSITION_GLITCH")) return "transition_glitch";
  if (upper.includes("GLITCH_HIT") || upper.includes("GLITCH")) return "glitch_hit";
  if (upper.includes("IMPACT_SHAKE") || upper.includes("SHAKE")) return "impact_shake";
  if (upper.includes("FLASH_CUT") || upper.includes("FLASH")) return "flash_cut";
  return null;
}

function getBurstDurationFrames(kind: BurstKind, fps: number): number {
  switch (kind) {
    case "flash_cut":
      return Math.max(6, Math.round(0.14 * fps));
    case "impact_shake":
      return Math.max(10, Math.round(0.24 * fps));
    case "transition_glitch":
      return Math.max(14, Math.round(0.30 * fps));
    case "glitch_hit":
    default:
      return Math.max(12, Math.round(0.26 * fps));
  }
}

export const ImpactGlitchBurst: React.FC<ImpactGlitchBurstProps> = ({
  markers,
  theme,
  splitTopHeight,
}) => {
  const frame = useCurrentFrame();
  const { fps, width, height } = useVideoConfig();

  if (!markers || markers.length === 0) {
    return null;
  }

  const palette = getThemePalette(theme);

  const activeBursts = markers
    .map((marker, idx) => {
      const kind = classifyBurst(marker.label);
      if (!kind) return null;
      const startFrame = Math.round(Math.max(0, marker.time) * fps);
      const dur = getBurstDurationFrames(kind, fps);
      const relFrame = frame - startFrame;
      if (relFrame < 0 || relFrame >= dur) return null;
      return { marker, kind, idx, relFrame, dur };
    })
    .filter((item): item is NonNullable<typeof item> => item !== null);

  if (activeBursts.length === 0) {
    return null;
  }

  const focalY = splitTopHeight > 200 && splitTopHeight < height ? Math.round(splitTopHeight * 0.48) : Math.round(height * 0.45);

  return (
    <AbsoluteFill style={{ pointerEvents: "none" }}>
      {activeBursts.map(({ kind, idx, relFrame, dur }) => {
        const progress = relFrame / Math.max(1, dur - 1);
        const decay = Math.pow(1 - progress, 1.85);
        const seedBase = frame * 17 + idx * 97;

        if (kind === "flash_cut") {
          const flashOpacity = interpolate(progress, [0, 0.15, 1], [0.52, 0.36, 0], {
            extrapolateLeft: "clamp",
            extrapolateRight: "clamp",
          });
          const streakHeight = Math.round(14 + decay * 28);
          return (
            <AbsoluteFill key={`flash-${idx}`}>
              {/* Clean additive impact flash */}
              <div
                style={{
                  position: "absolute",
                  inset: 0,
                  background: `radial-gradient(circle at 50% ${Math.round((focalY / height) * 100)}%, rgba(255,255,255,${flashOpacity.toFixed(3)}), ${palette.secondary}${Math.round(flashOpacity * 90)
                    .toString(16)
                    .padStart(2, "0")} 55%, transparent 100%)`,
                }}
              />
              {/* Anamorphic cyan/white optical lens streak */}
              <div
                style={{
                  position: "absolute",
                  left: 0,
                  right: 0,
                  top: focalY - streakHeight / 2,
                  height: streakHeight,
                  background: `linear-gradient(90deg, transparent, ${palette.secondary}, #FFFFFF, ${palette.primary}, transparent)`,
                  opacity: decay * 0.85,
                  filter: "blur(3px)",
                }}
              />
            </AbsoluteFill>
          );
        }

        if (kind === "impact_shake") {
          const ringScale = interpolate(progress, [0, 1], [0.25, 1.55], {
            extrapolateLeft: "clamp",
            extrapolateRight: "clamp",
          });
          const ringOpacity = decay * 0.82;
          const borderThickness = Math.max(4, Math.round(16 * decay));
          const cornerJitterX = seededSignedNoise(seedBase + 1) * 14 * decay;
          const cornerJitterY = seededSignedNoise(seedBase + 2) * 14 * decay;

          return (
            <AbsoluteFill
              key={`shake-${idx}`}
              style={{
                transform: `translate3d(${cornerJitterX.toFixed(1)}px, ${cornerJitterY.toFixed(1)}px, 0)`,
              }}
            >
              {/* Expanding tactical shockwave ring */}
              <div
                style={{
                  position: "absolute",
                  left: width / 2 - 220,
                  top: focalY - 220,
                  width: 440,
                  height: 440,
                  borderRadius: "50%",
                  border: `6px solid ${palette.accent}`,
                  boxShadow: `0 0 28px ${palette.primary}, inset 0 0 24px ${palette.secondary}`,
                  transform: `scale(${ringScale.toFixed(3)})`,
                  opacity: ringOpacity,
                }}
              />
              {/* Chromatic edge impact borders */}
              <div
                style={{
                  position: "absolute",
                  inset: 0,
                  boxShadow: `inset ${borderThickness}px 0 0 ${palette.glitchLeft}aa, inset ${-borderThickness}px 0 0 ${palette.glitchRight}aa`,
                  opacity: decay * 0.78,
                }}
              />
            </AbsoluteFill>
          );
        }

        // glitch_hit or transition_glitch: RGB chromatic bars + displaced glitch slices + scanline flicker
        const sliceCount = kind === "transition_glitch" ? 11 : 7;
        const slices = Array.from({ length: sliceCount }, (_, sIdx) => {
          const sSeed = seedBase + sIdx * 31;
          const yPct = seededUnitNoise(sSeed + 3) * 92;
          const hPx =
            kind === "transition_glitch"
              ? Math.round(18 + seededUnitNoise(sSeed + 7) * 86)
              : Math.round(8 + seededUnitNoise(sSeed + 7) * 44);
          const xOffset = seededSignedNoise(sSeed + 13) * (kind === "transition_glitch" ? 180 : 120) * decay;
          const wPct = 35 + seededUnitNoise(sSeed + 19) * 65;
          const leftPct = seededUnitNoise(sSeed + 23) * (100 - wPct);
          const colorChoice = sIdx % 3 === 0 ? palette.glitchLeft : sIdx % 3 === 1 ? palette.glitchRight : palette.accent;
          const sliceOpacity = (0.28 + seededUnitNoise(sSeed + 29) * 0.52) * decay;
          return { yPct, hPx, xOffset, wPct, leftPct, colorChoice, sliceOpacity };
        });

        const edgeShift = Math.round((kind === "transition_glitch" ? 22 : 14) * decay);

        return (
          <AbsoluteFill key={`${kind}-${idx}`}>
            {/* Full-frame subtle CRT scanline strobe */}
            <div
              style={{
                position: "absolute",
                inset: 0,
                backgroundImage:
                  "repeating-linear-gradient(0deg, rgba(255,255,255,0.12) 0px, rgba(255,255,255,0.12) 2px, transparent 2px, transparent 8px)",
                opacity: decay * (kind === "transition_glitch" ? 0.55 : 0.35),
              }}
            />

            {/* RGB split chromatic side rails */}
            <div
              style={{
                position: "absolute",
                inset: 0,
                boxShadow: `inset ${edgeShift}px 0 18px ${palette.glitchLeft}cc, inset ${-edgeShift}px 0 18px ${palette.glitchRight}cc`,
                opacity: decay * 0.85,
              }}
            />

            {/* Horizontal RGB tear slices */}
            {slices.map((sl, sIdx) => (
              <div
                key={`sl-${idx}-${sIdx}`}
                style={{
                  position: "absolute",
                  top: `${sl.yPct.toFixed(2)}%`,
                  left: `${sl.leftPct.toFixed(2)}%`,
                  width: `${sl.wPct.toFixed(2)}%`,
                  height: sl.hPx,
                  backgroundColor: sl.colorChoice,
                  opacity: sl.sliceOpacity,
                  transform: `translate3d(${sl.xOffset.toFixed(1)}px, 0, 0)`,
                  mixBlendMode: "screen",
                }}
              />
            ))}
          </AbsoluteFill>
        );
      })}
    </AbsoluteFill>
  );
};
