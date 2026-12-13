import React from "react";
import {
  AbsoluteFill,
  Easing,
  Img,
  interpolate,
  spring,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import { STUDIO_DATA } from "../dataLoader";
import { SkeletonOverlay } from "../components/SkeletonOverlay";
import { StatusPill } from "../components/GlassUI";
import { THEME } from "../theme";
import { FormatMode } from "../types";

/**
 * Scene 1 — High-Impact 3-Beat Visual Montage Hook (v2)
 * - Breaks single-clip fatigue immediately: Krump Dance (with glowing laser scan!) ->
 *   Breakdance Floor-Work (f00-f04, L/R colored!) -> Outdoor Optical MoCap Jump!
 * - Zero text/video overlap on both 9:16 (symmetrical 992px grid) and 16:9 (strict 2-col flex)!
 */
export const Scene1Hook: React.FC<{ mode: FormatMode; durationFrames: number }> = ({
  mode,
  durationFrames,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const isVert = mode === "vertical";

  // 3-beat rapid montage across the hook so thumbs stop instantly!
  const b1 = Math.round(durationFrames * 0.42);
  const b2 = Math.round(durationFrames * 0.72);

  let clipKey: string;
  let frIdx: number;
  let lrMode = false;
  let isBrightStudio = false;
  let stageTag: string;

  if (frame < b1) {
    clipKey = "aist_krump_fast";
    frIdx = (Math.floor(frame / 4) + 6) % 24;
    isBrightStudio = true;
    stageTag = isVert ? "高动态 Krump · 实时扫描" : "EXPLOSIVE KRUMP · LIVE LOCK";
  } else if (frame < b2) {
    clipKey = "aist_breakdance_inv";
    // Showcase the dramatic deep floor-touching crouch frames (f00..f05)!
    frIdx = Math.floor((frame - b1) / 5) % 6;
    lrMode = true;
    isBrightStudio = true;
    stageTag = isVert ? "低身地板霹雳舞 · 0% 左右反转" : "FLOOR BREAKDANCE · 0% L/R FLIPS";
  } else {
    clipKey = "aspset_outdoor_jump";
    frIdx = (Math.floor((frame - b2) / 4) + 10) % 24;
    stageTag = isVert ? "户外光学动捕 · 正面打平 YOLO11x" : "OPTICAL MOCAP · TIES YOLO11x";
  }

  const fr = STUDIO_DATA.clips[clipKey].frames[frIdx];

  // Crisp glowing laser scanline sweeps cleanly across Beat 1 (frames 6..b1-6)
  const scanProg =
    frame < b1
      ? interpolate(frame, [4, Math.max(24, b1 - 4)], [0.06, 1.0], {
          extrapolateLeft: "clamp",
          extrapolateRight: "clamp",
          easing: Easing.bezier(0.22, 1, 0.36, 1),
        })
      : 1.0;

  const pushScale = interpolate(frame, [0, durationFrames], [1.01, 1.07], {
    extrapolateRight: "clamp",
  });

  const titleSpring = spring({
    frame: Math.max(0, frame - 6),
    fps,
    config: { damping: 18, stiffness: 180, mass: 0.85 },
  });
  const subSpring = spring({
    frame: Math.max(0, frame - 18),
    fps,
    config: { damping: 20, stiffness: 165, mass: 0.9 },
  });

  const VideoCard = (size: number) => (
    <div
      style={{
        position: "relative",
        width: size,
        height: size,
        flexShrink: 0,
        borderRadius: 30,
        overflow: "hidden",
        border: "1.5px solid rgba(255,255,255,0.18)",
        boxShadow: "0 36px 100px rgba(0,0,0,0.78), 0 0 42px rgba(255,122,24,0.16)",
      }}
    >
      <div
        style={{
          width: "100%",
          height: "100%",
          transform: `scale(${pushScale})`,
          filter: isBrightStudio ? "brightness(0.90) contrast(1.06)" : undefined,
        }}
      >
        <Img
          src={staticFile(fr.image)}
          style={{ width: "100%", height: "100%", display: "block" }}
        />
        <SkeletonOverlay
          pts={fr.joints_2d.astra}
          gtGhost={fr.joints_2d.gt}
          color={THEME.astra}
          scanProgress={scanProg}
          lrHighlight={lrMode}
          darkCasing={isBrightStudio}
          strokeScale={1.08}
          uid="hook-as"
        />
      </div>

      {/* Subtle studio inner vignette to eliminate white glare */}
      <div
        style={{
          position: "absolute",
          inset: 0,
          boxShadow: isBrightStudio
            ? "inset 0 0 110px rgba(6, 9, 16, 0.38)"
            : "inset 0 0 80px rgba(4, 6, 11, 0.35)",
          pointerEvents: "none",
        }}
      />

      {/* Crisp Dark Floating Clip Telemetry Tag */}
      <div
        style={{
          position: "absolute",
          top: 22,
          left: 22,
          padding: "9px 18px",
          borderRadius: 12,
          backgroundColor: "rgba(6, 9, 16, 0.88)",
          backdropFilter: "blur(12px)",
          border: `1.5px solid ${THEME.astra}99`,
          fontFamily: THEME.fontMono,
          fontSize: isVert ? 19 : 17,
          fontWeight: 700,
          color: "#FFFFFF",
          letterSpacing: "0.04em",
        }}
      >
        ● {stageTag}
      </div>
    </div>
  );

  if (isVert) {
    return (
      <AbsoluteFill
        style={{
          padding: "118px 44px 450px",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "flex-start",
          gap: 32,
        }}
      >
        {/* Symmetrical Centered Headline Block (ZERO collision with video card!) */}
        <div style={{ width: 992, textAlign: "center" }}>
          <div style={{ marginBottom: 20, opacity: titleSpring }}>
            <StatusPill
              text="GPT-6.3 ASTRA · 0 工具 · 真实光学动捕盲测"
              color={THEME.astra}
              fontSize={22}
            />
          </div>
          <div
            style={{
              fontFamily: THEME.fontSans,
              fontSize: 82,
              fontWeight: 700,
              lineHeight: 1.08,
              letterSpacing: "-0.03em",
              color: "#FFFFFF",
              opacity: titleSpring,
              transform: `translateY(${(1 - titleSpring) * 26}px)`,
            }}
          >
            0 工具纯看图
          </div>
          <div
            style={{
              marginTop: 10,
              fontFamily: THEME.fontSans,
              fontSize: 58,
              fontWeight: 700,
              lineHeight: 1.12,
              color: THEME.astra,
              opacity: subSpring,
              transform: `translateY(${(1 - subSpring) * 20}px)`,
            }}
          >
            大模型硬刚 YOLO？
          </div>
        </div>

        {/* Centered 920x920 Hero Stage */}
        {VideoCard(920)}
      </AbsoluteFill>
    );
  }

  // Horizontal 16:9: Strict 2-column Flex (ZERO text overlap + ZERO dead black void on right!)
  return (
    <AbsoluteFill
      style={{
        padding: "46px 72px 104px",
        display: "flex",
        flexDirection: "row",
        alignItems: "center",
        justifyContent: "space-between",
        gap: 60,
      }}
    >
      <div
        style={{
          width: 820,
          flexShrink: 0,
          display: "flex",
          flexDirection: "column",
          justifyContent: "center",
        }}
      >
        <div style={{ marginBottom: 28, opacity: titleSpring }}>
          <StatusPill
            text="GPT-6.3 ASTRA · 0 TOOLS · NATIVE 15 FPS RAW"
            color={THEME.astra}
            fontSize={18}
          />
        </div>
        <div
          style={{
            fontFamily: THEME.fontSans,
            fontSize: 88,
            fontWeight: 700,
            lineHeight: 1.04,
            letterSpacing: "-0.035em",
            color: "#FFFFFF",
            opacity: titleSpring,
            transform: `translateY(${(1 - titleSpring) * 28}px)`,
          }}
        >
          Zero Tools.
          <br />
          <span style={{ color: THEME.astra }}>Can an LLM</span>
          <br />
          Beat YOLO?
        </div>
        <div
          style={{
            marginTop: 26,
            fontFamily: THEME.fontSans,
            fontSize: 30,
            fontWeight: 500,
            lineHeight: 1.4,
            color: THEME.textSecondary,
            maxWidth: 680,
            opacity: subSpring,
            transform: `translateY(${(1 - subSpring) * 20}px)`,
          }}
        >
          Benchmarked zero-shot against ViTPose-Huge, YOLO11x & NLF-Large on real optical MoCap.
        </div>
      </div>

      {VideoCard(860)}
    </AbsoluteFill>
  );
};
