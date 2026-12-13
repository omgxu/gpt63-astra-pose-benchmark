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
import { MagnifierLoupe } from "../components/MagnifierLoupe";
import { GlassCard, MetricBar, StatusPill } from "../components/GlassUI";
import { THEME } from "../theme";
import { FormatMode, Vec2 } from "../types";

/**
 * Scene 2 — 2D Precision Wipe Curtain + Dual-Skeleton 2.7x Magnifier Loupe (v2)
 * - Clean 3-number cognitive hierarchy (no conflicting live px clutter!)
 * - Magnifier loupe overlays BOTH Astra (Amber) + ViTPose-Huge (Cyan) + MoCap GT (Emerald)
 * - Unambiguous "72F Avg Δ 2.0 px" / "72帧均差 2.0px" label
 * - Symmetrical centered 992px grid in Vertical 9:16!
 */
export const Scene2Compare2D: React.FC<{ mode: FormatMode; durationFrames: number }> = ({
  mode,
  durationFrames,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const isVert = mode === "vertical";

  const clip = STUDIO_DATA.clips["aspset_outdoor_jump"];
  const idx = Math.floor(frame / 4) % clip.frames.length;
  const fr = clip.frames[idx];
  const hl = STUDIO_DATA.headline;

  const entry = spring({
    frame,
    fps,
    config: { damping: 20, stiffness: 155, mass: 0.9 },
  });

  // Smooth interactive wipe sweeping 28% -> 74% -> 46% -> 52%
  const wipePct = interpolate(
    frame,
    [18, durationFrames * 0.42, durationFrames * 0.76, durationFrames],
    [28, 74, 46, 52],
    {
      extrapolateLeft: "clamp",
      extrapolateRight: "clamp",
      easing: Easing.inOut(Easing.cubic),
    }
  );

  const loupeEnter = spring({
    frame: Math.max(0, frame - Math.round(durationFrames * 0.28)),
    fps,
    config: { damping: 16, stiffness: 155, mass: 0.85 },
  });

  // Track midpoint of athlete's knees & ankles so BOTH legs & both skeletons pop inside the lens!
  const knee = fr.joints_2d.gt[9];
  const ankle = fr.joints_2d.gt[11];
  const loupeTarget: Vec2 = [
    (knee[0] + ankle[0]) * 0.5,
    (knee[1] + ankle[1]) * 0.5,
  ];

  const stageSize = isVert ? 820 : 810;

  const WipeStage = (
    <div
      style={{
        position: "relative",
        width: stageSize,
        height: stageSize,
        flexShrink: 0,
        borderRadius: 28,
        overflow: "hidden",
        border: "1.5px solid rgba(255,255,255,0.16)",
        boxShadow: "0 30px 80px rgba(0,0,0,0.68)",
        transform: `scale(${0.97 + 0.03 * entry})`,
        opacity: entry,
      }}
    >
      {/* Base Layer: ViTPose-Huge (Cyan) */}
      <Img
        src={staticFile(fr.image)}
        style={{ width: "100%", height: "100%", display: "block" }}
      />
      <SkeletonOverlay
        pts={fr.joints_2d.vitpose}
        gtGhost={fr.joints_2d.gt}
        color={THEME.vitpose}
        strokeScale={1.0}
        uid="s2-vp"
      />

      {/* Clipped Left Layer: GPT-6.3 Astra (Amber) */}
      <div
        style={{
          position: "absolute",
          inset: 0,
          clipPath: `inset(0 ${100 - wipePct}% 0 0)`,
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
          strokeScale={1.0}
          uid="s2-as"
        />
      </div>

      {/* Luminous Frosted Wipe Handle */}
      <div
        style={{
          position: "absolute",
          top: 0,
          bottom: 0,
          left: `${wipePct}%`,
          width: 3,
          background:
            "linear-gradient(180deg, rgba(255,255,255,0.2) 0%, #FFFFFF 50%, rgba(255,255,255,0.2) 100%)",
          boxShadow: "0 0 18px rgba(255,255,255,0.85)",
          transform: "translateX(-50%)",
        }}
      >
        <div
          style={{
            position: "absolute",
            top: "36%",
            left: "50%",
            transform: "translate(-50%, -50%)",
            width: 44,
            height: 44,
            borderRadius: "50%",
            backgroundColor: "rgba(6, 10, 18, 0.90)",
            border: "2px solid #FFFFFF",
            boxShadow: "0 8px 24px rgba(0,0,0,0.65)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            fontFamily: THEME.fontMono,
            fontSize: 16,
            fontWeight: 700,
            color: "#FFFFFF",
          }}
        >
          ⇄
        </div>
      </div>

      {/* Clean Model Identity Corner Badges (Zero conflicting per-frame noise!) */}
      <div
        style={{
          position: "absolute",
          top: 20,
          left: 20,
          padding: "9px 18px",
          borderRadius: 12,
          backgroundColor: "rgba(6, 9, 16, 0.88)",
          backdropFilter: "blur(12px)",
          border: `1.5px solid ${THEME.astra}`,
          fontFamily: THEME.fontSans,
          fontSize: 20,
          fontWeight: 700,
          color: THEME.astra,
        }}
      >
        GPT-6.3 Astra · 0 Tools
      </div>
      <div
        style={{
          position: "absolute",
          top: 20,
          right: 20,
          padding: "9px 18px",
          borderRadius: 12,
          backgroundColor: "rgba(6, 9, 16, 0.88)",
          backdropFilter: "blur(12px)",
          border: `1.5px solid ${THEME.vitpose}`,
          fontFamily: THEME.fontSans,
          fontSize: 20,
          fontWeight: 700,
          color: THEME.vitpose,
        }}
      >
        ViTPose-Huge · SOTA
      </div>

      {/* Bottom Legend Strip */}
      <div
        style={{
          position: "absolute",
          bottom: 18,
          left: 20,
          padding: "8px 16px",
          borderRadius: 10,
          backgroundColor: "rgba(6, 9, 16, 0.86)",
          border: `1px solid ${THEME.gt}77`,
          fontFamily: THEME.fontMono,
          fontSize: 16,
          fontWeight: 600,
          color: THEME.gt,
        }}
      >
        {isVert ? "虚线绿 = 真实光学动捕真值" : "Dashed Emerald = Optical MoCap GT"}
      </div>

      {/* Dual-Skeleton 2.7x Circular Magnifier Loupe */}
      <div
        style={{
          position: "absolute",
          right: 24,
          bottom: 34,
          zIndex: 15,
        }}
      >
        <MagnifierLoupe
          image={fr.image}
          targetNorm={loupeTarget}
          gtPts={fr.joints_2d.gt}
          astraPts={fr.joints_2d.astra}
          vitposePts={fr.joints_2d.vitpose}
          size={isVert ? 236 : 244}
          zoom={2.65}
          label={isVert ? "72帧均差 2.0px" : "72F Avg Δ 2.0 px"}
          accentColor={THEME.astra}
          opacity={loupeEnter}
          scale={0.72 + 0.28 * loupeEnter}
        />
      </div>
    </div>
  );

  const StatsCard = (
    <GlassCard
      accent={THEME.astra}
      style={{
        padding: isVert ? "24px 30px 12px" : "34px 38px 22px",
        width: isVert ? 992 : 890,
      }}
    >
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          marginBottom: isVert ? 16 : 24,
        }}
      >
        <div
          style={{
            fontFamily: THEME.fontSans,
            fontSize: isVert ? 25 : 26,
            fontWeight: 700,
            color: "#FFFFFF",
          }}
        >
          {isVert ? "72 帧 15fps 零插值实测（OKS ↑）" : "72-Frame Native 15fps Benchmark (OKS ↑)"}
        </div>
        <div
          style={{
            fontFamily: THEME.fontMono,
            fontSize: 18,
            fontWeight: 700,
            color: THEME.astra,
            padding: "5px 14px",
            borderRadius: 8,
            backgroundColor: `${THEME.astra}1F`,
            border: `1px solid ${THEME.astra}55`,
          }}
        >
          {isVert ? "均差仅 2.0 px" : "Δ 2.0 px vs SOTA"}
        </div>
      </div>

      <MetricBar
        label="ViTPose-Huge (2D SOTA)"
        value={hl.dense72_vitpose_oks}
        displayValue={`${hl.dense72_vitpose_oks}`}
        subValue={`${hl.dense72_vitpose_px} px`}
        color={THEME.vitpose}
        delayFrames={8}
        compact={isVert}
      />
      <MetricBar
        label={isVert ? "GPT-6.3 Astra (0 工具纯视觉)" : "GPT-6.3 Astra (0 Tools)"}
        value={hl.dense72_astra_oks}
        displayValue={`${hl.dense72_astra_oks}`}
        subValue={`${hl.dense72_astra_px} px`}
        color={THEME.astra}
        delayFrames={18}
        highlight
        compact={isVert}
      />
      <MetricBar
        label="YOLO11x-Pose (Real-Time)"
        value={hl.dense72_yolo_oks}
        displayValue={`${hl.dense72_yolo_oks}`}
        subValue={`${hl.dense72_yolo_px} px`}
        color={THEME.yolo}
        delayFrames={28}
        compact={isVert}
      />
    </GlassCard>
  );

  if (isVert) {
    return (
      <AbsoluteFill
        style={{
          padding: "118px 44px 450px",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          gap: 22,
        }}
      >
        <div style={{ width: 992 }}>
          <StatusPill text="01 · 2D 精度实测 · 光学动捕真值" color={THEME.astra} fontSize={20} />
          <div
            style={{
              marginTop: 12,
              fontFamily: THEME.fontSans,
              fontSize: 54,
              fontWeight: 700,
              color: "#FFFFFF",
              letterSpacing: "-0.025em",
              lineHeight: 1.1,
            }}
          >
            正面打平 YOLO11x，仅差 2.0px
          </div>
        </div>
        {WipeStage}
        {StatsCard}
      </AbsoluteFill>
    );
  }

  return (
    <AbsoluteFill
      style={{
        padding: "48px 68px 104px",
        display: "flex",
        flexDirection: "row",
        alignItems: "center",
        justifyContent: "space-between",
        gap: 52,
      }}
    >
      {WipeStage}
      <div style={{ flex: 1, display: "flex", flexDirection: "column", gap: 28 }}>
        <div>
          <StatusPill text="01 · 2D PRECISION · OPTICAL MOCAP GT" color={THEME.astra} fontSize={17} />
          <div
            style={{
              marginTop: 18,
              fontFamily: THEME.fontSans,
              fontSize: 58,
              fontWeight: 700,
              lineHeight: 1.08,
              letterSpacing: "-0.03em",
              color: "#FFFFFF",
            }}
          >
            Ties YOLO11x.
            <br />
            <span style={{ color: THEME.astra }}>2.0 px from SOTA.</span>
          </div>
        </div>
        {StatsCard}
      </div>
    </AbsoluteFill>
  );
};
