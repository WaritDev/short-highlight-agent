import React from "react";
import { Composition, type CalculateMetadataFunction } from "remotion";
import { EsportsGlitchOverlay } from "./compositions/EsportsGlitchOverlay";
import type { EsportsGlitchOverlayProps } from "./types";

export const DEFAULT_OVERLAY_PROPS: EsportsGlitchOverlayProps = {
  width: 1080,
  height: 1920,
  fps: 60,
  durationInFrames: 360,
  hookTitle: "คลัทช์ 1v4 Site A โคตรตึง!",
  category: "intense_clutch",
  theme: "prx",
  splitTopHeight: 1260,
  showNeonDivider: true,
  renderCaptions: true,
  markers: [
    { time: 0.45, label: "[TRANSITION_GLITCH]", note: "Cold open smash" },
    { time: 1.6, label: "[GLITCH_HIT]", note: "First tap" },
    { time: 1.65, label: "[KILL_BANNER]", note: "HEADSHOT // 1v3" },
    { time: 3.1, label: "[IMPACT_SHAKE]", note: "Flick shot" },
    { time: 3.15, label: "[FLASH_CUT]", note: "Clutch flash" },
    { time: 3.25, label: "[KILL_BANNER]", note: "CLUTCH ACE!" },
  ],
  captions: [
    {
      start: 0.4,
      end: 1.5,
      text: "เฮ้ย! ใจเย็นๆ คลัทช์ได้!",
      words: [
        { word: "เฮ้ย!", start: 0.4, end: 0.72, hype: "danger" },
        { word: "ใจเย็นๆ", start: 0.72, end: 1.1, hype: "normal" },
        { word: "คลัทช์ได้!", start: 1.1, end: 1.5, hype: "play" },
      ],
    },
    {
      start: 1.65,
      end: 2.95,
      text: "สวยจัด! แตกไปอีกหนึ่ง",
      words: [
        { word: "สวยจัด!", start: 1.65, end: 2.15, hype: "play" },
        { word: "แตกไป", start: 2.15, end: 2.55, hype: "danger" },
        { word: "อีกหนึ่ง", start: 2.55, end: 2.95, hype: "normal" },
      ],
    },
  ],
};

const calculateOverlayMetadata: CalculateMetadataFunction<EsportsGlitchOverlayProps> = ({
  props,
}) => {
  const fps = Math.max(1, Math.round(Number(props.fps) || 60));
  const width = Math.max(16, Math.round(Number(props.width) || 1080));
  const height = Math.max(16, Math.round(Number(props.height) || 1920));
  const durationInFrames = Math.max(1, Math.round(Number(props.durationInFrames) || fps * 3));
  return {
    width,
    height,
    fps,
    durationInFrames,
  };
};

export const RemotionRoot: React.FC = () => {
  return (
    <Composition
      id="EsportsGlitchOverlay"
      component={EsportsGlitchOverlay}
      width={DEFAULT_OVERLAY_PROPS.width}
      height={DEFAULT_OVERLAY_PROPS.height}
      fps={DEFAULT_OVERLAY_PROPS.fps}
      durationInFrames={DEFAULT_OVERLAY_PROPS.durationInFrames}
      defaultProps={DEFAULT_OVERLAY_PROPS}
      calculateMetadata={calculateOverlayMetadata}
    />
  );
};
