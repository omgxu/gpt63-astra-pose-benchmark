import React from "react";
import {
  AbsoluteFill,
  Img,
  spring,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import { ArrowDown } from "lucide-react";
import { STUDIO_DATA } from "../dataLoader";
import { SkeletonOverlay } from "../components/SkeletonOverlay";
import { GlassCard, StatusPill } from "../components/GlassUI";
import { THEME } from "../theme";
import { FormatMode } from "../types";

/**
 * Scene 6 — Apple / Linear Ultra-Minimal Bento Finale (v2)
 * - ZERO raw Unicode emojis (replaces tofu box with crisp SVG ArrowDown icon!)
 * - Full-width 3-column horizontal Bento card in BOTH Vertical (992px) and Horizontal!
 * - Sleek 3-frame visual callback strip for premium continuity
 * - High-conversion debate CTA & truthful "GT Benchmark Frames" (82 frames = 60 MoCap + 10 anti-contam + 12 COCO-Hard)!
 */
export const Scene6Outro: React.FC<{ mode: FormatMode; durationFrames: number }> = ({
  mode,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const isVert = mode === "vertical";

  const s1 = spring({ frame, fps, config: { damping: 20, stiffness: 165, mass: 0.9 } });
  const s2 = spring({ frame: Math.max(0, frame - 10), fps, config: { damping: 20, stiffness: 155, mass: 0.9 } });
  const s3 = spring({ frame: Math.max(0, frame - 20), fps, config: { damping: 22, stiffness: 145, mass: 0.9 } });

  const cb1 = STUDIO_DATA.clips["aspset_outdoor_jump"].frames[14];
  const cb2 = STUDIO_DATA.clips["aist_krump_fast"].frames[12];
  const cb3 = STUDIO_DATA.clips["aist_breakdance_inv"].frames[2];

  const thumbSize = isVert ? 196 : 164;

  const CallbackStrip = (
    <div
      style={{
        display: "flex",
        gap: isVert ? 20 : 22,
        opacity: s1 * 0.92,
        transform: `translateY(${(1 - s1) * 18}px)`,
      }}
    >
      {[
        { fr: cb1, col: THEME.astra, tag: "2D · 95.5 OKS", bright: false },
        { fr: cb2, col: THEME.gt, tag: "3D · 87.9% DOA", bright: true },
        { fr: cb3, col: THEME.vitpose, tag: "0.0% L/R FLIPS", bright: true },
      ].map((c, idx) => (
        <div
          key={c.tag}
          style={{
            position: "relative",
            width: thumbSize,
            height: thumbSize,
            borderRadius: 20,
            overflow: "hidden",
            border: `1.5px solid ${c.col}66`,
            boxShadow: "0 16px 40px rgba(0,0,0,0.65)",
          }}
        >
          <div style={{ width: "100%", height: "100%", filter: c.bright ? "brightness(0.88) contrast(1.06)" : undefined }}>
            <Img src={staticFile(c.fr.image)} style={{ width: "100%", height: "100%", display: "block" }} />
            <SkeletonOverlay pts={c.fr.joints_2d.astra} color={c.col} darkCasing={c.bright} strokeScale={1.25} uid={`out-cb-${idx}`} />
          </div>
          <div
            style={{
              position: "absolute",
              bottom: 8,
              left: 8,
              right: 8,
              padding: "4px 8px",
              borderRadius: 8,
              backgroundColor: "rgba(5,8,15,0.88)",
              fontFamily: THEME.fontMono,
              fontSize: isVert ? 15 : 14,
              fontWeight: 700,
              color: c.col,
              textAlign: "center",
            }}
          >
            {c.tag}
          </div>
        </div>
      ))}
    </div>
  );

  const metrics = [
    { k: isVert ? "真值评测集" : "GT Benchmark Frames", v: "82 Frames", c: THEME.gt },
    { k: isVert ? "工具调用审计" : "Tool Call Audit", v: "0 Tools", c: THEME.astra },
    { k: isVert ? "原生输出帧率" : "Raw Motion Output", v: "15 FPS Raw", c: THEME.vitpose },
  ];

  return (
    <AbsoluteFill
      style={{
        padding: isVert ? "140px 44px 390px" : "48px 100px 56px",
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        justifyContent: "center",
        textAlign: "center",
      }}
    >
      {CallbackStrip}

      <div style={{ marginTop: isVert ? 36 : 26, opacity: s1, transform: `translateY(${(1 - s1) * 16}px)` }}>
        <StatusPill
          text={isVert ? "GPT-6.3 ASTRA · 硬核实测结论" : "GPT-6.3 ASTRA · BENCHMARK VERDICT"}
          color={THEME.gt}
          fontSize={isVert ? 21 : 18}
        />
      </div>

      <div
        style={{
          marginTop: isVert ? 26 : 20,
          fontFamily: THEME.fontSans,
          fontSize: isVert ? 74 : 76,
          fontWeight: 700,
          lineHeight: 1.1,
          letterSpacing: "-0.035em",
          color: "#FFFFFF",
          opacity: s2,
          transform: `translateY(${(1 - s2) * 24}px)`,
          maxWidth: isVert ? 980 : 1380,
        }}
      >
        {isVert ? (
          <>
            通用大模型 2D 视觉
            <br />
            <span
              style={{
                background: `linear-gradient(90deg, ${THEME.astra} 0%, ${THEME.gt} 100%)`,
                WebkitBackgroundClip: "text",
                WebkitTextFillColor: "transparent",
              }}
            >
              已正式跨过玩具期
            </span>
          </>
        ) : (
          <>
            Frontier VLMs Crossed
            <br />
            <span
              style={{
                background: `linear-gradient(90deg, ${THEME.astra} 0%, ${THEME.gt} 100%)`,
                WebkitBackgroundClip: "text",
                WebkitTextFillColor: "transparent",
              }}
            >
              the 2D Spatial Threshold.
            </span>
          </>
        )}
      </div>

      {/* Full-Width 3-Column Horizontal Bento Card (in BOTH 9:16 and 16:9!) */}
      <GlassCard
        style={{
          marginTop: isVert ? 38 : 30,
          width: isVert ? 960 : 1120,
          padding: isVert ? "26px 20px" : "26px 40px",
          display: "flex",
          flexDirection: "row",
          justifyContent: "space-around",
          alignItems: "center",
          opacity: s3,
          transform: `translateY(${(1 - s3) * 18}px)`,
        }}
      >
        {metrics.map((item, idx) => (
          <React.Fragment key={item.k}>
            {idx > 0 && (
              <div style={{ width: 1, height: 64, backgroundColor: "rgba(255,255,255,0.12)" }} />
            )}
            <div style={{ flex: 1, textAlign: "center" }}>
              <div
                style={{
                  fontFamily: THEME.fontMono,
                  fontSize: isVert ? 38 : 42,
                  fontWeight: 700,
                  color: item.c,
                }}
              >
                {item.v}
              </div>
              <div
                style={{
                  marginTop: 6,
                  fontFamily: THEME.fontSans,
                  fontSize: isVert ? 20 : 19,
                  fontWeight: 600,
                  color: "#94A3B8",
                }}
              >
                {item.k}
              </div>
            </div>
          </React.Fragment>
        ))}
      </GlassCard>

      {/* High-Conversion Debate Prompt + Clean SVG Arrow CTA (ZERO Emoji Tofu!) */}
      <div
        style={{
          marginTop: isVert ? 36 : 28,
          opacity: s3,
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          gap: 14,
        }}
      >
        <div
          style={{
            fontFamily: THEME.fontSans,
            fontSize: isVert ? 34 : 30,
            fontWeight: 700,
            color: "#FFFFFF",
          }}
        >
          {isVert
            ? "你觉得 2 年内，通用大模型会取代 YOLO 吗？"
            : "Will general VLMs replace dedicated CV models within 2 years?"}
        </div>
        <div
          style={{
            display: "inline-flex",
            alignItems: "center",
            gap: 10,
            padding: "11px 24px",
            borderRadius: 999,
            backgroundColor: "rgba(255, 122, 24, 0.14)",
            border: `1.5px solid ${THEME.astra}88`,
            fontFamily: THEME.fontSans,
            fontSize: isVert ? 24 : 22,
            fontWeight: 700,
            color: THEME.astra,
          }}
        >
          <span>
            {isVert
              ? "完整 82 帧实测榜单与消融数据，见置顶评论"
              : "Full 82-frame GT tables & anti-memorization audit below"}
          </span>
          <ArrowDown size={22} strokeWidth={2.8} color={THEME.astra} />
        </div>
      </div>
    </AbsoluteFill>
  );
};
