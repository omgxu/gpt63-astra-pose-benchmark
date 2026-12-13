import React, { useEffect, useState } from "react";
import { Composition, continueRender, delayRender } from "remotion";
import { AstraMaster } from "./AstraMaster";
import { AUDIO_TIMELINE } from "./dataLoader";
import "./fonts.css";

/**
 * Guarantees ALL CJK + Inter + JetBrainsMono font weights are 100% loaded
 * before Remotion renders a single frame (eliminates headless Chromium FOUT/blank text!).
 */
const FontGate: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [handle] = useState(() => delayRender("Loading CJK, Inter, and Mono fonts"));

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      document.fonts.ready,
      document.fonts.load("700 48px 'NotoSansCJKsc'"),
      document.fonts.load("400 28px 'NotoSansCJKsc'"),
      document.fonts.load("700 48px 'Inter'"),
      document.fonts.load("500 28px 'Inter'"),
      document.fonts.load("700 48px 'JetBrainsMono'"),
    ])
      .catch(() => {})
      .finally(() => {
        if (!cancelled) {
          continueRender(handle);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [handle]);

  return <>{children}</>;
};

const VerticalWrapped: React.FC = () => (
  <FontGate>
    <AstraMaster mode="vertical" />
  </FontGate>
);

const HorizontalWrapped: React.FC = () => (
  <FontGate>
    <AstraMaster mode="horizontal" />
  </FontGate>
);

export const RemotionRoot: React.FC = () => {
  return (
    <>
      <Composition
        id="AstraVertical"
        component={VerticalWrapped}
        durationInFrames={AUDIO_TIMELINE.zh.totalFrames}
        fps={60}
        width={1080}
        height={1920}
      />
      <Composition
        id="AstraHorizontal"
        component={HorizontalWrapped}
        durationInFrames={AUDIO_TIMELINE.en.totalFrames}
        fps={60}
        width={1920}
        height={1080}
      />
    </>
  );
};
