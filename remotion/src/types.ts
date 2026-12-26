export type OverlayTheme = "prx" | "fullsense";

export type CaptionHype = "normal" | "danger" | "play";

export type OverlayMarker = {
  time: number;
  label: string;
  note?: string;
};

export type CaptionWord = {
  word: string;
  start: number;
  end: number;
  hype?: CaptionHype;
};

export type CaptionCue = {
  start: number;
  end: number;
  text: string;
  words?: CaptionWord[];
};

export type EsportsGlitchOverlayProps = {
  width: number;
  height: number;
  fps: number;
  durationInFrames: number;
  hookTitle: string;
  category: string;
  theme: OverlayTheme;
  splitTopHeight: number;
  showNeonDivider: boolean;
  renderCaptions: boolean;
  markers: OverlayMarker[];
  captions: CaptionCue[];
};
