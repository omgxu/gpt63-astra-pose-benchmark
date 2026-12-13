import React from "react";
import {
  AbsoluteFill,
  Img,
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
 * Scene 5 — Honest Limitations (v2 — Bulletproof Math, Zero Clutter, Symmetrical Grid!)
 * - Fixes arithmetic consistency: 44 ms / frame vs 14.4 s / frame = ~325× slower!
 * - Explicitly names baseline on COCO-Hard: OKS 35.9 vs ViTPose 47.5
 * - Opaque zIndex:25 failure badge (dashed bbox NEVER cuts through text!) + crimson callout ring
 * - Symmetrical centered 992px grid in Vertical 9:16 with balanced vertical spacing!
 */
export const Scene5Limits: React.FC<{ mode: FormatMode; durationFrames: number }> = ({
  mode,
  durationFrames,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const isVert = mode === "vertical";

  const b1 = Math.round(durationFrames * 0.34);
  const b2 = Math.round(durationFrames * 0.64);
  const activeBeat = frame < b1 ? 0 : frame < b2 ? 1 : 2;
  const beatStart = activeBeat === 0 ? 0 : activeBeat === 1 ? b1 : b2;
  const localF = frame - beatStart;

  const pop = spring({
    frame: localF,
    fps,
    config: { damping: 18, stiffness: 175, mass: 0.85 },
  });

  const hl = STUDIO_DATA.headline;
  const fail = STUDIO_DATA.failure;

  const StepIndicator = (
    <div style={{ display: "flex", gap: 14, marginTop: 18 }}>
      {[
        isVert ? "01 速度慢 325×" : "01 · ~325× Slower",
        isVert ? "02 3D 差 2.5×" : "02 · 2.5× 3D Gap",
        isVert ? "03 重遮挡翻车" : "03 · Crowd Drift",
      ].map((lbl, i) => {
        const on = i === activeBeat;
        return (
          <div
            key={lbl}
            style={{
              padding: isVert ? "10px 22px" : "10px 24px",
              borderRadius: 12,
              backgroundColor: on ? `${THEME.danger}2E` : "rgba(255,255,255,0.06)",
              border: `1.5px solid ${on ? THEME.danger : "rgba(255,255,255,0.12)"}`,
              fontFamily: THEME.fontSans,
              fontSize: isVert ? 21 : 19,
              fontWeight: 700,
              color: on ? "#FFFFFF" : "#94A3B8",
            }}
          >
            {lbl}
          </div>
        );
      })}
    </div>
  );

  const renderBeatContent = () => {
    if (activeBeat === 0) {
      return (
        <GlassCard
          accent={THEME.danger}
          style={{
            width: isVert ? 992 : 1280,
            padding: isVert ? "52px 48px" : "50px 60px",
            transform: `scale(${0.95 + 0.05 * pop})`,
            opacity: pop,
          }}
        >
          <div style={{ fontFamily: THEME.fontMono, fontSize: 22, color: THEME.danger, letterSpacing: "0.1em", fontWeight: 700 }}>
            {isVert ? "LIMITATION 01 · 无法实时推理" : "LIMITATION 01 · INFERENCE LATENCY"}
          </div>
          <div
            style={{
              marginTop: 18,
              fontFamily: THEME.fontMono,
              fontSize: isVert ? 128 : 144,
              fontWeight: 700,
              color: "#FFFFFF",
              lineHeight: 0.95,
              letterSpacing: "-0.04em",
            }}
          >
            ~325<span style={{ color: THEME.danger }}>×</span>
            <span style={{ fontSize: isVert ? 54 : 60, marginLeft: 18, color: THEME.textSecondary }}>
              {isVert ? "更慢" : "SLOWER"}
            </span>
          </div>

          <div style={{ marginTop: 48, display: "flex", flexDirection: "column", gap: 30 }}>
            <div>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 10 }}>
                <span style={{ fontFamily: THEME.fontSans, fontSize: 27, fontWeight: 700, color: THEME.gt }}>
                  YOLO11x-Pose (Real-Time)
                </span>
                <span style={{ fontFamily: THEME.fontMono, fontSize: 28, fontWeight: 700, color: THEME.gt }}>
                  44 ms / frame
                </span>
              </div>
              <div style={{ height: 18, borderRadius: 999, backgroundColor: "rgba(255,255,255,0.08)" }}>
                <div style={{ width: "2.2%", height: "100%", borderRadius: 999, backgroundColor: THEME.gt, boxShadow: `0 0 14px ${THEME.gt}` }} />
              </div>
            </div>

            <div>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 10 }}>
                <span style={{ fontFamily: THEME.fontSans, fontSize: 27, fontWeight: 700, color: THEME.danger }}>
                  GPT-6.3 Astra (6-Frame Batch)
                </span>
                <span style={{ fontFamily: THEME.fontMono, fontSize: 28, fontWeight: 700, color: THEME.danger }}>
                  14.4 s / frame
                </span>
              </div>
              <div style={{ height: 18, borderRadius: 999, backgroundColor: "rgba(255,255,255,0.08)" }}>
                <div
                  style={{
                    width: `${96 * pop}%`,
                    height: "100%",
                    borderRadius: 999,
                    background: `linear-gradient(90deg, ${THEME.astra} 0%, ${THEME.danger} 100%)`,
                    boxShadow: `0 0 22px ${THEME.danger}88`,
                  }}
                />
              </div>
            </div>
          </div>

          <div style={{ marginTop: 40, fontFamily: THEME.fontSans, fontSize: 27, fontWeight: 500, color: THEME.textSecondary, lineHeight: 1.45 }}>
            {isVert
              ? "适合离线视频精析与自动标注，无法替代端侧 60FPS 实时追踪。"
              : "Built for offline deep analysis & auto-labeling — not 60 FPS edge tracking."}
          </div>
        </GlassCard>
      );
    }

    if (activeBeat === 1) {
      return (
        <GlassCard
          accent={THEME.astra}
          style={{
            width: isVert ? 992 : 1280,
            padding: isVert ? "52px 48px" : "50px 60px",
            transform: `scale(${0.95 + 0.05 * pop})`,
            opacity: pop,
          }}
        >
          <div style={{ fontFamily: THEME.fontMono, fontSize: 22, color: THEME.astra, letterSpacing: "0.1em", fontWeight: 700 }}>
            {isVert ? "LIMITATION 02 · 3D 毫米级精度代差" : "LIMITATION 02 · METRIC 3D PRECISION GAP"}
          </div>
          <div
            style={{
              marginTop: 18,
              fontFamily: THEME.fontMono,
              fontSize: isVert ? 128 : 144,
              fontWeight: 700,
              color: "#FFFFFF",
              lineHeight: 0.95,
              letterSpacing: "-0.04em",
            }}
          >
            2.5<span style={{ color: THEME.astra }}>×</span>
            <span style={{ fontSize: isVert ? 54 : 60, marginLeft: 18, color: THEME.textSecondary }}>
              {isVert ? "误差差距" : "3D ERROR GAP"}
            </span>
          </div>

          <div style={{ marginTop: 48, display: "flex", gap: 28 }}>
            <div
              style={{
                flex: 1,
                padding: "28px 30px",
                borderRadius: 20,
                backgroundColor: `${THEME.nlf}16`,
                border: `1.5px solid ${THEME.nlf}66`,
              }}
            >
              <div style={{ fontFamily: THEME.fontSans, fontSize: 23, color: THEME.nlf, fontWeight: 700 }}>
                NLF-Large (3D SOTA)
              </div>
              <div style={{ marginTop: 12, fontFamily: THEME.fontMono, fontSize: 66, fontWeight: 700, color: "#FFFFFF" }}>
                {hl.full60_nlf_pa_mm}
                <span style={{ fontSize: 28, color: THEME.nlf }}> mm</span>
              </div>
              <div style={{ marginTop: 6, fontFamily: THEME.fontMono, fontSize: 18, color: "#94A3B8" }}>
                PA-MPJPE (60F Avg)
              </div>
            </div>

            <div
              style={{
                flex: 1,
                padding: "28px 30px",
                borderRadius: 20,
                backgroundColor: `${THEME.astra}16`,
                border: `1.5px solid ${THEME.astra}66`,
              }}
            >
              <div style={{ fontFamily: THEME.fontSans, fontSize: 23, color: THEME.astra, fontWeight: 700 }}>
                GPT-6.3 Astra (0 Tools)
              </div>
              <div style={{ marginTop: 12, fontFamily: THEME.fontMono, fontSize: 66, fontWeight: 700, color: "#FFFFFF" }}>
                {hl.full60_astra_pa_mm}
                <span style={{ fontSize: 28, color: THEME.astra }}> mm</span>
              </div>
              <div style={{ marginTop: 6, fontFamily: THEME.fontMono, fontSize: 18, color: "#94A3B8" }}>
                PA-MPJPE (60F Avg)
              </div>
            </div>
          </div>

          <div style={{ marginTop: 38, fontFamily: THEME.fontSans, fontSize: 27, color: THEME.textSecondary, lineHeight: 1.45 }}>
            {isVert
              ? "懂三维前后关系，但离工业动捕级毫米精度仍有明显代差。"
              : "Strong qualitative depth order, but far from MoCap-grade millimeter precision."}
          </div>
        </GlassCard>
      );
    }

    // Beat 2: Real COCO-Hard failure case photo with opaque zIndex:25 badge + pulsing drift reticle!
    const imgSize = isVert ? 660 : 510;
    const [bx1, by1, bx2, by2] = fail.bbox_norm;
    return (
      <GlassCard
        accent={THEME.danger}
        style={{
          width: isVert ? 992 : 1360,
          padding: isVert ? "28px 34px" : "34px 42px",
          display: "flex",
          flexDirection: isVert ? "column" : "row",
          alignItems: "center",
          gap: isVert ? 22 : 44,
          transform: `scale(${0.95 + 0.05 * pop})`,
          opacity: pop,
        }}
      >
        <div
          style={{
            position: "relative",
            width: imgSize,
            height: imgSize,
            flexShrink: 0,
            borderRadius: 22,
            overflow: "hidden",
            border: `2px solid ${THEME.danger}`,
            boxShadow: `0 20px 60px rgba(0,0,0,0.68), 0 0 32px ${THEME.danger}33`,
          }}
        >
          <Img src={staticFile(fail.image)} style={{ width: "100%", height: "100%", display: "block" }} />
          <SkeletonOverlay
            pts={fail.joints_2d.astra}
            gtGhost={fail.joints_2d.gt}
            color={THEME.danger}
            strokeScale={1.05}
            uid="s5-fail"
          />
          {/* Target BBox + Crimson Drift Callout Reticle */}
          <svg
            viewBox="0 0 1000 1000"
            style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none", zIndex: 10 }}
          >
            <rect
              x={bx1}
              y={by1}
              width={bx2 - bx1}
              height={by2 - by1}
              fill="none"
              stroke={THEME.danger}
              strokeWidth="5.5"
              strokeDasharray="18 10"
            />
            {/* Highlight drifted mother-shoulder area */}
            <circle
              cx="655"
              cy="430"
              r="95"
              fill="rgba(255,77,106,0.14)"
              stroke={THEME.danger}
              strokeWidth="4.5"
            />
          </svg>
          {/* Opaque Pill strictly ABOVE SVG overlay (zIndex: 25 — dashed line never cuts through!) */}
          <div
            style={{
              position: "absolute",
              top: 16,
              left: 16,
              zIndex: 25,
              padding: "8px 16px",
              borderRadius: 10,
              backgroundColor: "rgba(12, 6, 10, 0.96)",
              border: `1.5px solid ${THEME.danger}`,
              boxShadow: "0 8px 24px rgba(0,0,0,0.7)",
              fontFamily: THEME.fontMono,
              fontSize: 17,
              fontWeight: 700,
              color: THEME.danger,
            }}
          >
            REAL FAILURE · COCO-HARD
          </div>
        </div>

        <div style={{ flex: 1, width: "100%" }}>
          <div style={{ fontFamily: THEME.fontMono, fontSize: 20, color: THEME.danger, letterSpacing: "0.08em", fontWeight: 700 }}>
            {isVert ? "LIMITATION 03 · 极端多人交叠漂移" : "LIMITATION 03 · CROWD OVERLAP DRIFT"}
          </div>
          <div
            style={{
              marginTop: 12,
              fontFamily: THEME.fontMono,
              fontSize: isVert ? 66 : 78,
              fontWeight: 700,
              color: "#FFFFFF",
              lineHeight: 1.0,
            }}
          >
            OKS <span style={{ color: THEME.danger }}>{hl.coco_hard_astra_oks}</span>
            <span style={{ fontSize: isVert ? 26 : 28, color: "#94A3B8", marginLeft: 14 }}>
              vs ViTPose {hl.coco_hard_vitpose_oks}
            </span>
          </div>
          <div
            style={{
              marginTop: 16,
              fontFamily: THEME.fontSans,
              fontSize: isVert ? 27 : 28,
              fontWeight: 600,
              lineHeight: 1.4,
              color: THEME.textSecondary,
            }}
          >
            {isVert
              ? "母子紧贴重遮挡 → 易把旁边人的肢体错认成目标"
              : "Tight parent-child overlap → latches onto surrounding person's limbs"}
          </div>
        </div>
      </GlassCard>
    );
  };

  return (
    <AbsoluteFill
      style={{
        padding: isVert ? "118px 44px 450px" : "44px 72px 112px",
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        justifyContent: "space-between",
      }}
    >
      <div style={{ width: isVert ? 992 : 1360 }}>
        <StatusPill
          text={isVert ? "04 · 如实报告 · 不吹不黑" : "04 · HONEST REALITY CHECK"}
          color={THEME.danger}
          fontSize={isVert ? 20 : 17}
        />
        <div
          style={{
            marginTop: 12,
            fontFamily: THEME.fontSans,
            fontSize: isVert ? 52 : 52,
            fontWeight: 700,
            color: "#FFFFFF",
            letterSpacing: "-0.025em",
          }}
        >
          {isVert ? "别只看惊艳，三大硬伤同样真实" : "Don't Buy the Hype Blindly — 3 Real Limits"}
        </div>
        {StepIndicator}
      </div>

      <div style={{ flex: 1, display: "flex", alignItems: "center", justifyContent: "center", width: "100%" }}>
        {renderBeatContent()}
      </div>
    </AbsoluteFill>
  );
};
