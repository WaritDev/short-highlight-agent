import type { CaptionHype, OverlayTheme } from "./types";

export type ThemePalette = {
  id: OverlayTheme;
  tag: string;
  primary: string;
  secondary: string;
  accent: string;
  danger: string;
  play: string;
  glitchLeft: string;
  glitchRight: string;
  surface: string;
  surfaceBorder: string;
  textPrimary: string;
};

export const FONT_STACK =
  '"IBM Plex Sans Thai", "Kanit", "Prompt", "Noto Sans Thai", "Inter", "Segoe UI", system-ui, sans-serif';

export const MONO_FONT_STACK =
  '"JetBrains Mono", "Cascadia Mono", "Consolas", "SFMono-Regular", monospace';

export const HYPE_COLORS: Record<CaptionHype, string> = {
  normal: "#FFE600",
  danger: "#FF4D4D",
  play: "#00E5FF",
};

export const THEME_PALETTES: Record<OverlayTheme, ThemePalette> = {
  prx: {
    id: "prx",
    tag: "PRX // GLITCH",
    primary: "#FF2E88",
    secondary: "#00E5FF",
    accent: "#FFE600",
    danger: "#FF4D4D",
    play: "#00E5FF",
    glitchLeft: "#00E5FF",
    glitchRight: "#FF2E88",
    surface: "rgba(9, 11, 20, 0.88)",
    surfaceBorder: "rgba(0, 229, 255, 0.72)",
    textPrimary: "#FFFFFF",
  },
  fullsense: {
    id: "fullsense",
    tag: "FS // VALORANT",
    primary: "#E62020",
    secondary: "#FFB800",
    accent: "#FFE600",
    danger: "#FF4D4D",
    play: "#00E5FF",
    glitchLeft: "#00E5FF",
    glitchRight: "#E62020",
    surface: "rgba(15, 10, 12, 0.90)",
    surfaceBorder: "rgba(255, 184, 0, 0.75)",
    textPrimary: "#FFFFFF",
  },
};

export function getThemePalette(theme: OverlayTheme | string | undefined): ThemePalette {
  return theme === "fullsense" ? THEME_PALETTES.fullsense : THEME_PALETTES.prx;
}

/**
 * Deterministic pseudo-random helper in [-1, 1] for frame-locked Remotion renders.
 * Avoids Math.random() so multi-worker headless rendering produces identical frames.
 */
export function seededSignedNoise(seed: number): number {
  const x = Math.sin(seed * 12.9898 + 78.233) * 43758.5453123;
  return (x - Math.floor(x)) * 2 - 1;
}

export function seededUnitNoise(seed: number): number {
  return (seededSignedNoise(seed) + 1) * 0.5;
}

export function formatCategoryLabel(category: string): string {
  const cleaned = (category || "HIGHLIGHT").trim().replace(/[_-]+/g, " ");
  return cleaned ? cleaned.toUpperCase() : "VALORANT HIGHLIGHT";
}
