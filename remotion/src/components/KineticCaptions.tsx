import React from "react";
import { interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";
import { FONT_STACK, HYPE_COLORS } from "../theme";
import type { CaptionCue, CaptionHype, CaptionWord } from "../types";

export type KineticCaptionsProps = {
  captions: CaptionCue[];
  splitTopHeight: number;
};

const THAI_CHAR_RE = /[\u0E00-\u0E7F]/;

function buildCrispOutlineShadow(glowColor?: string): string {
  // 8-direction thick outline via textShadow avoids WebKit stroke overlap on Thai upper vowels & tone marks
  const offsets = [
    [-4, -4],
    [0, -5],
    [4, -4],
    [-5, 0],
    [5, 0],
    [-4, 4],
    [0, 5],
    [4, 4],
    [-3, -2],
    [3, -2],
    [-3, 2],
    [3, 2],
  ];
  const outline = offsets.map(([x, y]) => `${x}px ${y}px 0 #0A0A0A`).join(", ");
  const drop = "0 7px 14px rgba(0, 0, 0, 0.88)";
  if (glowColor) {
    return `${outline}, 0 0 18px ${glowColor}88, ${drop}`;
  }
  return `${outline}, ${drop}`;
}

function resolveHypeColor(hype: CaptionHype | undefined): string {
  if (hype === "danger") return HYPE_COLORS.danger;
  if (hype === "play") return HYPE_COLORS.play;
  return HYPE_COLORS.normal;
}

function shouldInsertSpace(prevWord: string, nextWord: string): boolean {
  if (!prevWord || !nextWord) return false;
  if (/^[!?.,]/.test(nextWord)) return false;
  const prevEndsThai = THAI_CHAR_RE.test(prevWord[prevWord.length - 1] || "");
  const nextStartsThai = THAI_CHAR_RE.test(nextWord[0] || "");
  // Keep natural spacing for English / mixed Thai+English tokens and distinct Thai word beats
  return !(prevEndsThai && nextStartsThai && prevWord.length <= 2 && nextWord.length <= 2);
}

export const KineticCaptions: React.FC<KineticCaptionsProps> = ({
  captions,
  splitTopHeight,
}) => {
  const frame = useCurrentFrame();
  const { fps, height } = useVideoConfig();

  if (!captions || captions.length === 0) {
    return null;
  }

  const nowSec = frame / Math.max(1, fps);

  // Locate active cue (slightly anticipates onset by 35ms for snappy human rhythm)
  const cueIdx = captions.findIndex(
    (c) => nowSec >= Math.max(0, c.start - 0.035) && nowSec <= c.end + 0.02
  );
  if (cueIdx < 0) {
    return null;
  }

  const cue = captions[cueIdx];
  const cueStartFrame = Math.max(0, Math.round((cue.start - 0.035) * fps));
  const cueRelFrame = Math.max(0, frame - cueStartFrame);

  // Snappy phrase pop-in (100% -> 114% -> 100% feel via damped spring)
  const phraseSpring = spring({
    frame: cueRelFrame,
    fps,
    config: { damping: 12, stiffness: 360, mass: 0.55 },
  });
  const phraseScale = interpolate(phraseSpring, [0, 1], [0.84, 1.0]);
  const phraseOpacity = interpolate(cueRelFrame, [0, 3], [0.25, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  // Align bottom edge inside TikTok/Shorts safe zone (~64% down, cleanly above webcam/divider)
  const safeBottomAnchor =
    splitTopHeight > 400 && splitTopHeight < height
      ? Math.min(splitTopHeight - 28, Math.round(height * 0.64))
      : Math.round(height * 0.64);
  const bottomPx = Math.max(260, height - safeBottomAnchor);

  const words: CaptionWord[] = Array.isArray(cue.words) && cue.words.length > 0 ? cue.words : [];

  let activeWordIdx = -1;
  for (let i = 0; i < words.length; i++) {
    if (nowSec >= words[i].start - 0.035) {
      activeWordIdx = i;
    }
  }
  if (words.length > 0 && activeWordIdx < 0) {
    activeWordIdx = 0;
  }

  return (
    <div
      style={{
        position: "absolute",
        left: 64,
        right: 64,
        bottom: bottomPx,
        display: "flex",
        justifyContent: "center",
        alignItems: "flex-end",
        pointerEvents: "none",
        opacity: phraseOpacity,
        transform: `scale(${phraseScale.toFixed(4)})`,
        transformOrigin: "50% 100%",
      }}
    >
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "center",
          alignItems: "baseline",
          rowGap: 6,
          maxWidth: 952,
          textAlign: "center",
          fontFamily: FONT_STACK,
          fontSize: 68,
          fontWeight: 800,
          lineHeight: 1.26,
          letterSpacing: "0.005em",
        }}
      >
        {words.length > 0 ? (
          words.map((w, idx) => {
            const wStart = w.start - 0.035;
            const isActive = idx === activeWordIdx;
            const wordStartFrame = Math.max(0, Math.round(wStart * fps));
            const wordRel = Math.max(0, frame - wordStartFrame);
            const popSpring = isActive
              ? spring({
                  frame: wordRel,
                  fps,
                  config: { damping: 11, stiffness: 420, mass: 0.45 },
                })
              : 0;

            const activeColor = resolveHypeColor(w.hype);
            const wordScale = isActive ? 1 + popSpring * 0.14 : 1.0;
            const wordTranslateY = isActive ? -popSpring * 5 : 0;
            const addLeadingSpace = idx > 0 && shouldInsertSpace(words[idx - 1].word, w.word);

            return (
              <span
                key={`${cueIdx}-${idx}-${w.word}`}
                style={{
                  display: "inline-block",
                  marginLeft: addLeadingSpace ? 14 : 2,
                  color: isActive ? activeColor : "#FFFFFF",
                  textShadow: buildCrispOutlineShadow(isActive ? activeColor : undefined),
                  transform: `translate3d(0, ${wordTranslateY.toFixed(1)}px, 0) scale(${wordScale.toFixed(4)})`,
                  transformOrigin: "50% 75%",
                  whiteSpace: "pre",
                }}
              >
                {w.word}
              </span>
            );
          })
        ) : (
          <span
            style={{
              display: "inline-block",
              color: HYPE_COLORS.normal,
              textShadow: buildCrispOutlineShadow(HYPE_COLORS.normal),
            }}
          >
            {cue.text}
          </span>
        )}
      </div>
    </div>
  );
};
