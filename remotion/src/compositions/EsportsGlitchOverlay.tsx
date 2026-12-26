import React from "react";
import { AbsoluteFill } from "remotion";
import { GlitchTitle } from "../components/GlitchTitle";
import { ImpactGlitchBurst } from "../components/ImpactGlitchBurst";
import { KillBannerHUD } from "../components/KillBannerHUD";
import { KineticCaptions } from "../components/KineticCaptions";
import { NeonDivider } from "../components/NeonDivider";
import type { EsportsGlitchOverlayProps } from "../types";

export const EsportsGlitchOverlay: React.FC<EsportsGlitchOverlayProps> = ({
  hookTitle,
  category,
  theme,
  splitTopHeight,
  showNeonDivider,
  renderCaptions,
  markers,
  captions,
}) => {
  const safeTheme = theme === "fullsense" ? "fullsense" : "prx";
  const safeMarkers = Array.isArray(markers) ? markers : [];
  const safeCaptions = Array.isArray(captions) ? captions : [];
  const hasHookTitle = Boolean((hookTitle || "").trim());

  return (
    <AbsoluteFill
      style={{
        backgroundColor: "transparent",
        overflow: "hidden",
      }}
    >
      {/* 1. Animated glowing cyber divider between gameplay & webcam */}
      {showNeonDivider ? (
        <NeonDivider
          splitTopHeight={splitTopHeight}
          theme={safeTheme}
          markers={safeMarkers}
        />
      ) : null}

      {/* 2. RGB split + scanline/slice bursts synced to VFX markers */}
      <ImpactGlitchBurst
        markers={safeMarkers}
        theme={safeTheme}
        splitTopHeight={splitTopHeight}
      />

      {/* 3. Opening 0-3s PRX / FULL SENSE chromatic glitch hook banner */}
      {hasHookTitle ? (
        <GlitchTitle
          hookTitle={hookTitle}
          category={category}
          theme={safeTheme}
        />
      ) : null}

      {/* 4. Esports kill / clutch HUD callout badge on [KILL_BANNER] markers */}
      <KillBannerHUD
        markers={safeMarkers}
        theme={safeTheme}
        hasHookTitle={hasHookTitle}
      />

      {/* 5. High-energy kinetic captions (ONLY when renderCaptions === true) */}
      {renderCaptions ? (
        <KineticCaptions
          captions={safeCaptions}
          splitTopHeight={splitTopHeight}
        />
      ) : null}
    </AbsoluteFill>
  );
};
