import React from "react";
import {
  AbsoluteFill,
  Img,
  interpolate,
  spring,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import { STUDIO_DATA } from "../dataLoader";
import { SkeletonOverlay } from "../components/SkeletonOverlay";
import { GlassCard, StatusPill } from "../components/GlassUI";
import { THEME } from "../theme";
import { FormatMode } from "../types";

/**
 * Scene 3 — Extreme Dynamics: Explosive Krump -> Deep Floor-Work & Fast Breakdance (v2)
 * - 100% truthful visual labeling (deep floor-touching crouch f00..f05 + rapid cross-step breakdance)
 * - Tamed white-studio glare (0.89 brightness + dark vignette + dark bone casing stroke)
 * - High-contrast dark-glass pills (eliminates unreadable mint-on-white OKS badge)
 * - Symmetrical centered 992px grid in Vertical 9:16; enriched visual bars in Horizontal 16:9!
 */
export const Scene3Breakdance: React.FC<{ mode: FormatMode; durationFrames: number }> = ({
  mode,
  durationFrames,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const isVert = mode === "vertical";

  const splitFrame = Math.round(durationFrames * 0.36);
  const isBreakdance = frame >= splitFrame;

  const clip = isBreakdance
    ? STUDIO_DATA.clips["aist_breakdance_inv"]
    : STUDIO_DATA.clips["aist_krump_fast"];

  const localF = isBreakdance ? frame - splitFrame : frame;
  // Breakdance opens on f00..f05 (dramatic low floor-touching bend!) and glides cleanly through fast cross-steps
  const idx = isBreakdance
    ? Math.floor(localF / 5) % clip.frames.length
    : (Math.floor(localF / 4) + 8) % clip.frames.length;
  const fr = clip.frames[idx];

  const zoom = isBreakdance
    ? interpolate(localF, [0, Math.max(1, durationFrames - splitFrame)], [1.02, 1.10], {
        extrapolateRight: "clamp",
      })
    : 1.03;

  const badgePop = spring({
    frame: Math.max(0, isBreakdance ? localF - 4 : frame - 4),
    fps,
    config: { damping: 16, stiffness: 175, mass: 0.85 },
  });

  const hl = STUDIO_DATA.headline;
  const stageSize = isVert ? 820 : 810;

  const HeroFrame = (
    <div
      style={{
        position: "relative",
        width: stageSize,
        height: stageSize,
        flexShrink: 0,
        borderRadius: 28,
        overflow: "hidden",
        border: `1.5px solid ${isBreakdance ? `${THEME.gt}88` : "rgba(255,255,255,0.18)"}`,
        boxShadow: isBreakdance
          ? `0 30px 90px rgba(0,0,0,0.72), 0 0 42px ${THEME.gt}22`
          : "0 30px 80px rgba(0,0,0,0.68)",
      }}
    >
      <div
        style={{
          width: "100%",
          height: "100%",
          transform: `scale(${zoom})`,
          transformOrigin: "50% 56%",
          // Tame harsh pure-white AIST++ studio background so dark UI & neon bones look ultra-refined!
          filter: "brightness(0.89) contrast(1.07)",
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
          lrHighlight={isBreakdance}
          darkCasing
          strokeScale={1.08}
          uid={isBreakdance ? "s3-bd" : "s3-kr"}
        />
      </div>

      {/* Subtle inner studio vignette */}
      <div
        style={{
          position: "absolute",
          inset: 0,
          boxShadow: "inset 0 0 110px rgba(6, 9, 16, 0.38)",
          pointerEvents: "none",
        }}
      />

      {/* Top Clip Mode Pill (100% truthful to actual dance pose!) */}
      <div
        style={{
          position: "absolute",
          top: 20,
          left: 20,
          padding: "9px 18px",
          borderRadius: 12,
          backgroundColor: "rgba(6, 9, 16, 0.90)",
          backdropFilter: "blur(12px)",
          border: `1.5px solid ${isBreakdance ? THEME.gt : THEME.astra}99`,
          fontFamily: THEME.fontSans,
          fontSize: 20,
          fontWeight: 700,
          color: "#FFFFFF",
        }}
      >
        {isBreakdance
          ? isVert
            ? "低身探地 & 交叉步霹雳舞 · 慢放核验"
            : "Breakdance Floor-Work & Cross-Step · Slow-Mo"
          : isVert
          ? "高动态 Krump 街舞 · 斜角机位"
          : "Explosive Krump · Oblique View"}
      </div>

      {/* Bottom High-Contrast Dark-Glass L/R Legend + Zero-Conflict Lock Badge */}
      <div
        style={{
          position: "absolute",
          bottom: 20,
          left: 20,
          right: 20,
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
        }}
      >
        <div
          style={{
            display: "flex",
            gap: 16,
            padding: "9px 18px",
            borderRadius: 12,
            backgroundColor: "rgba(6, 9, 16, 0.90)",
            border: "1px solid rgba(255,255,255,0.18)",
            fontFamily: THEME.fontSans,
            fontSize: 18,
            fontWeight: 700,
          }}
        >
          <span style={{ color: THEME.astra }}>● {isVert ? "左侧肢体" : "Left Side"}</span>
          <span style={{ color: THEME.vitpose }}>● {isVert ? "右侧肢体" : "Right Side"}</span>
        </div>
        <div
          style={{
            padding: "9px 18px",
            borderRadius: 12,
            backgroundColor: "rgba(6, 12, 16, 0.90)",
            border: `1.5px solid ${THEME.gt}AA`,
            fontFamily: THEME.fontMono,
            fontSize: 18,
            fontWeight: 700,
            color: THEME.gt,
          }}
        >
          {isVert ? "● 0% 左右错位" : "● 0.0% L/R FLIPS"}
        </div>
      </div>
    </div>
  );

  const KPIPanel = (
    <div
      style={{
        display: "flex",
        flexDirection: isVert ? "row" : "column",
        gap: 20,
        width: isVert ? 992 : 890,
      }}
    >
      <GlassCard
        accent={THEME.gt}
        style={{
          flex: 1,
          padding: isVert ? "24px 28px" : "30px 36px",
          transform: `scale(${0.95 + 0.05 * badgePop})`,
        }}
      >
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <div
            style={{
              fontFamily: THEME.fontMono,
              fontSize: 17,
              color: THEME.gt,
              letterSpacing: "0.08em",
              textTransform: "uppercase",
            }}
          >
            {isVert ? "左右肢体反转率" : "LEFT / RIGHT SWAP RATE"}
          </div>
          {!isVert && (
            <div
              style={{
                padding: "5px 12px",
                borderRadius: 999,
                backgroundColor: `${THEME.gt}1F`,
                border: `1px solid ${THEME.gt}66`,
                fontFamily: THEME.fontMono,
                fontSize: 15,
                fontWeight: 700,
                color: THEME.gt,
              }}
            >
              72 / 72 FRAMES LOCKED
            </div>
          )}
        </div>
        <div
          style={{
            marginTop: 8,
            fontFamily: THEME.fontMono,
            fontSize: isVert ? 74 : 88,
            fontWeight: 700,
            color: "#FFFFFF",
            lineHeight: 1.0,
            letterSpacing: "-0.04em",
          }}
        >
          0.0<span style={{ color: THEME.gt, fontSize: isVert ? 46 : 54 }}>%</span>
        </div>
        <div
          style={{
            marginTop: 10,
            fontFamily: THEME.fontSans,
            fontSize: 21,
            color: THEME.textSecondary,
          }}
        >
          {isVert ? "72 帧 15fps 高动态实测全程零错位" : "Zero anatomical swaps across 72 dense 15fps frames"}
        </div>
      </GlassCard>

      <GlassCard
        accent={THEME.astra}
        style={{
          flex: 1,
          padding: isVert ? "24px 28px" : "30px 36px",
        }}
      >
        <div
          style={{
            fontFamily: THEME.fontMono,
            fontSize: 17,
            color: THEME.astra,
            letterSpacing: "0.08em",
            textTransform: "uppercase",
          }}
        >
          {isVert ? "霹雳舞 24 帧正面反超" : "BREAKDANCE 24F OKS"}
        </div>
        <div style={{ marginTop: 8, display: "flex", alignItems: "baseline", gap: 16 }}>
          <span
            style={{
              fontFamily: THEME.fontMono,
              fontSize: isVert ? 66 : 78,
              fontWeight: 700,
              color: THEME.astra,
              lineHeight: 1.0,
            }}
          >
            {hl.breakdance_astra_oks}
          </span>
          <span
            style={{
              fontFamily: THEME.fontMono,
              fontSize: isVert ? 26 : 30,
              color: "#94A3B8",
            }}
          >
            vs {hl.breakdance_yolo_oks}
          </span>
        </div>

        {/* Mini Comparison Bars (fills horizontal card void cleanly!) */}
        {!isVert && (
          <div style={{ marginTop: 18, display: "flex", flexDirection: "column", gap: 10 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
              <span style={{ width: 140, fontFamily: THEME.fontSans, fontSize: 18, fontWeight: 700, color: THEME.astra }}>
                Astra (0 Tools)
              </span>
              <div style={{ flex: 1, height: 10, borderRadius: 999, backgroundColor: "rgba(255,255,255,0.08)" }}>
                <div style={{ width: "91.4%", height: "100%", borderRadius: 999, backgroundColor: THEME.astra }} />
              </div>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
              <span style={{ width: 140, fontFamily: THEME.fontSans, fontSize: 18, color: THEME.textSecondary }}>
                YOLO11x-Pose
              </span>
              <div style={{ flex: 1, height: 10, borderRadius: 999, backgroundColor: "rgba(255,255,255,0.08)" }}>
                <div style={{ width: "90.6%", height: "100%", borderRadius: 999, backgroundColor: THEME.yolo }} />
              </div>
            </div>
          </div>
        )}

        <div
          style={{
            marginTop: 10,
            fontFamily: THEME.fontSans,
            fontSize: 21,
            color: THEME.textSecondary,
          }}
        >
          {isVert ? "GPT-6.3 Astra 反超 YOLO11x-Pose" : "GPT-6.3 Astra outperforms YOLO11x-Pose"}
        </div>
      </GlassCard>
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
          gap: 22,
        }}
      >
        <div style={{ width: 992 }}>
          <StatusPill text="02 · 极限动作压测 · AIST++ 多视角真值" color={THEME.gt} fontSize={20} />
          <div
            style={{
              marginTop: 12,
              fontFamily: THEME.fontSans,
              fontSize: 54,
              fontWeight: 700,
              color: "#FFFFFF",
              letterSpacing: "-0.025em",
            }}
          >
            极限街舞 & 霹雳舞，左右不乱
          </div>
        </div>
        {HeroFrame}
        {KPIPanel}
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
      {HeroFrame}
      <div style={{ flex: 1, display: "flex", flexDirection: "column", gap: 26 }}>
        <div>
          <StatusPill text="02 · EXTREME DYNAMICS · AIST++ MULTI-VIEW GT" color={THEME.gt} fontSize={17} />
          <div
            style={{
              marginTop: 16,
              fontFamily: THEME.fontSans,
              fontSize: 56,
              fontWeight: 700,
              lineHeight: 1.08,
              letterSpacing: "-0.03em",
              color: "#FFFFFF",
            }}
          >
            Extreme Moves.
            <br />
            <span style={{ color: THEME.gt }}>Zero Flips.</span>
          </div>
        </div>
        {KPIPanel}
      </div>
    </AbsoluteFill>
  );
};
