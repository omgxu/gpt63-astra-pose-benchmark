import React from "react";
import {
  AbsoluteFill,
  Audio,
  interpolate,
  Sequence,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import { AUDIO_TIMELINE } from "./dataLoader";
import { Atmosphere } from "./components/Atmosphere";
import { CinemaCaptionBar, TopProgressRail } from "./components/GlassUI";
import { Scene1Hook } from "./scenes/Scene1Hook";
import { Scene2Compare2D } from "./scenes/Scene2Compare2D";
import { Scene3Breakdance } from "./scenes/Scene3Breakdance";
import { Scene4Studio3D } from "./scenes/Scene4Studio3D";
import { Scene5Limits } from "./scenes/Scene5Limits";
import { Scene6Outro } from "./scenes/Scene6Outro";
import { FormatMode } from "./types";

const SceneFadeWrapper: React.FC<{
  durationFrames: number;
  children: React.ReactNode;
  skipFadeIn?: boolean;
}> = ({ durationFrames, children, skipFadeIn = false }) => {
  const f = useCurrentFrame();
  const fadeIn = skipFadeIn
    ? 1
    : interpolate(f, [0, 10], [0, 1], { extrapolateRight: "clamp" });
  const fadeOut = interpolate(f, [durationFrames - 10, durationFrames], [1, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  return <AbsoluteFill style={{ opacity: Math.min(fadeIn, fadeOut) }}>{children}</AbsoluteFill>;
};

export const AstraMaster: React.FC<{ mode: FormatMode }> = ({ mode }) => {
  const frame = useCurrentFrame();
  const { durationInFrames } = useVideoConfig();
  const track = mode === "vertical" ? AUDIO_TIMELINE.zh : AUDIO_TIMELINE.en;

  // Flatten all synced caption spans
  const allCaptions = track.segments.flatMap((s) => s.captions);

  // Determine active atmosphere mood smoothly
  const activeSeg =
    track.segments.find((s) => frame >= s.startFrame && frame < s.endFrame) ||
    track.segments[track.segments.length - 1];
  const mood =
    activeSeg.id === "limits"
      ? "danger"
      : activeSeg.id === "studio3d"
      ? "studio3d"
      : activeSeg.id === "outro"
      ? "outro"
      : "default";

  return (
    <AbsoluteFill style={{ backgroundColor: "#04060B" }}>
      <Atmosphere mood={mood} />

      {/* Mastered Studio Voiceover + Sidechain-Ducked BGM + Precision SFX */}
      <Audio src={staticFile(track.audioFile)} volume={1.0} />

      {track.segments.map((seg) => {
        const dur = Math.max(1, seg.durationFrames);
        return (
          <Sequence key={seg.id} from={seg.startFrame} durationInFrames={dur}>
            <SceneFadeWrapper durationFrames={dur} skipFadeIn={seg.id === "hook"}>
              {seg.id === "hook" && <Scene1Hook mode={mode} durationFrames={dur} />}
              {seg.id === "compare2d" && <Scene2Compare2D mode={mode} durationFrames={dur} />}
              {seg.id === "breakdance" && <Scene3Breakdance mode={mode} durationFrames={dur} />}
              {seg.id === "studio3d" && <Scene4Studio3D mode={mode} durationFrames={dur} />}
              {seg.id === "limits" && <Scene5Limits mode={mode} durationFrames={dur} />}
              {seg.id === "outro" && <Scene6Outro mode={mode} durationFrames={dur} />}
            </SceneFadeWrapper>
          </Sequence>
        );
      })}

      {/* Voice-Synced Platform-Safe Captions */}
      <CinemaCaptionBar captions={allCaptions} globalFrame={frame} mode={mode} />

      {/* Ultra-fine top timeline progress rail */}
      <TopProgressRail progress={frame / Math.max(1, durationInFrames)} />
    </AbsoluteFill>
  );
};
