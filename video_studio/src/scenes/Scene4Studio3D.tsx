import React from "react";
import {
  AbsoluteFill,
  Img,
  interpolate,
  staticFile,
  useCurrentFrame,
} from "remotion";
import { STUDIO_DATA } from "../dataLoader";
import { Studio3DStage } from "../components/Studio3DStage";
import { SkeletonOverlay } from "../components/SkeletonOverlay";
import { GlassCard, StatusPill } from "../components/GlassUI";
import { THEME } from "../theme";
import { FormatMode } from "../types";

/**
 * Scene 4 — TRUE Three.js 60fps Volumetric 3D Studio Reveal (v2)
 * - Auto-fit bounding-sphere camera guarantees ZERO clipped hands/arms on EVERY frame!
 * - Dramatic 35°->75° oblique 3D orbital angle showcasing Krump depth reach + Breakdance floor-work!
 * - Symmetrical centered 992px grid in Vertical 9:16 (INPUT 2D PiP flush-right with 3D card!)
 * - Generous 42px breathing gap above bottom caption in Horizontal 16:9!
 */
export const Scene4Studio3D: React.FC<{ mode: FormatMode; durationFrames: number }> = ({
  mode,
  durationFrames,
}) => {
  const frame = useCurrentFrame();
  const isVert = mode === "vertical";

  // Showcase dynamic Krump (rich front/back arm depth!) -> Breakdance floor-work!
  const switchF = Math.round(durationFrames * 0.54);
  const clipKey = frame < switchF ? "aist_krump_fast" : "aist_breakdance_inv";
  const clip = STUDIO_DATA.clips[clipKey];
  const localF = frame < switchF ? frame : frame - switchF;
  const idx = Math.floor(localF / 4) % clip.frames.length;
  const fr = clip.frames[idx];
  const hl = STUDIO_DATA.headline;

  // Dramatic oblique 3D orbit (from -52° through +65°) so viewers VISCERALLY feel 3D depth separation!
  const azim = interpolate(frame, [0, durationFrames], [-0.90, 1.15]);
  const elev = 0.28 + 0.07 * Math.sin((frame / durationFrames) * Math.PI * 2);

  if (isVert) {
    const cardW = 486;
    const canvasH = 650;
    return (
      <AbsoluteFill
        style={{
          padding: "118px 44px 450px",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          gap: 20,
        }}
      >
        {/* Header Row: Strictly aligned to 992px right edge! */}
        <div
          style={{
            width: 992,
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 20,
          }}
        >
          <div>
            <StatusPill text="03 · 单目 3D 空间重建 · 实景环绕" color={THEME.gt} fontSize={20} />
            <div
              style={{
                marginTop: 12,
                fontFamily: THEME.fontSans,
                fontSize: 50,
                fontWeight: 700,
                color: "#FFFFFF",
                letterSpacing: "-0.025em",
                lineHeight: 1.12,
              }}
            >
              纯看 2D，真懂三维？
            </div>
            <div
              style={{
                marginTop: 8,
                fontFamily: THEME.fontSans,
                fontSize: 21,
                fontWeight: 600,
                color: THEME.gt,
              }}
            >
              ● 绿色 = 真实 3D 动捕真值
            </div>
          </div>

          {/* Crisp Floating Input 2D PIP flush with right edge of 992px grid */}
          <div
            style={{
              position: "relative",
              width: 196,
              height: 196,
              flexShrink: 0,
              borderRadius: 20,
              overflow: "hidden",
              border: "1.5px solid rgba(255,255,255,0.22)",
              boxShadow: "0 16px 42px rgba(0,0,0,0.68)",
            }}
          >
            <div style={{ width: "100%", height: "100%", filter: "brightness(0.90) contrast(1.06)" }}>
              <Img src={staticFile(fr.image)} style={{ width: "100%", height: "100%", display: "block" }} />
              <SkeletonOverlay pts={fr.joints_2d.astra} color={THEME.astra} darkCasing strokeScale={1.3} uid="s4-pip-v" />
            </div>
            <div
              style={{
                position: "absolute",
                bottom: 8,
                left: 8,
                padding: "3px 9px",
                borderRadius: 6,
                backgroundColor: "rgba(4,6,11,0.88)",
                fontFamily: THEME.fontMono,
                fontSize: 13,
                fontWeight: 700,
                color: "#FFFFFF",
              }}
            >
              INPUT 2D
            </div>
          </div>
        </div>

        {/* Dual Volumetric 3D Studios (992px total = 486 + 20 + 486, ZERO clipped hands!) */}
        <div style={{ display: "flex", gap: 20, width: 992 }}>
          <GlassCard accent={THEME.astra} style={{ width: cardW, padding: 0 }}>
            <div
              style={{
                padding: "14px 18px 10px",
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
              }}
            >
              <span style={{ fontFamily: THEME.fontSans, fontSize: 22, fontWeight: 700, color: THEME.astra }}>
                GPT-6.3 Astra 3D
              </span>
              <span style={{ fontFamily: THEME.fontMono, fontSize: 16, color: "#94A3B8" }}>0 Tools</span>
            </div>
            <Studio3DStage
              width={cardW}
              height={canvasH}
              gtPts={fr.joints_3d.gt}
              predPts={fr.joints_3d.astra}
              predColor={THEME.astra}
              azimuthRad={azim}
              elevationRad={elev}
            />
            <div
              style={{
                padding: "12px 18px 14px",
                fontFamily: THEME.fontMono,
                fontSize: 19,
                fontWeight: 700,
                color: "#FFFFFF",
                display: "flex",
                justifyContent: "space-between",
              }}
            >
              <span>误差 {fr.metrics.astra_pa_mm.toFixed(0)} mm</span>
              <span style={{ color: THEME.gt }}>深度 {fr.metrics.astra_doa.toFixed(0)}%</span>
            </div>
          </GlassCard>

          <GlassCard accent={THEME.nlf} style={{ width: cardW, padding: 0 }}>
            <div
              style={{
                padding: "14px 18px 10px",
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
              }}
            >
              <span style={{ fontFamily: THEME.fontSans, fontSize: 22, fontWeight: 700, color: THEME.nlf }}>
                NLF-Large 3D
              </span>
              <span style={{ fontFamily: THEME.fontMono, fontSize: 16, color: "#94A3B8" }}>SOTA</span>
            </div>
            <Studio3DStage
              width={cardW}
              height={canvasH}
              gtPts={fr.joints_3d.gt}
              predPts={fr.joints_3d.nlf}
              predColor={THEME.nlf}
              azimuthRad={azim}
              elevationRad={elev}
            />
            <div
              style={{
                padding: "12px 18px 14px",
                fontFamily: THEME.fontMono,
                fontSize: 19,
                fontWeight: 700,
                color: "#FFFFFF",
                display: "flex",
                justifyContent: "space-between",
              }}
            >
              <span>误差 {fr.metrics.nlf_pa_mm.toFixed(0)} mm</span>
              <span style={{ color: THEME.nlf }}>深度 {fr.metrics.nlf_doa.toFixed(0)}%</span>
            </div>
          </GlassCard>
        </div>

        {/* Clean High-Contrast 3D Summary Strip */}
        <GlassCard accent={THEME.gt} style={{ width: 992, padding: "22px 30px" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <div>
              <div style={{ fontFamily: THEME.fontSans, fontSize: 21, color: THEME.textSecondary }}>
                60 帧全量 3D 深度前后排序正确率
              </div>
              <div style={{ marginTop: 4, display: "flex", alignItems: "baseline", gap: 18 }}>
                <span style={{ fontFamily: THEME.fontMono, fontSize: 56, fontWeight: 700, color: THEME.astra }}>
                  {hl.full60_astra_doa}%
                </span>
                <span style={{ fontFamily: THEME.fontSans, fontSize: 25, fontWeight: 700, color: THEME.gt }}>
                  峰值 {hl.peak_3d_doa}%
                </span>
              </div>
            </div>
            <div style={{ textAlign: "right" }}>
              <div style={{ fontFamily: THEME.fontSans, fontSize: 18, color: "#94A3B8" }}>
                3D 空间误差（60 帧均值）
              </div>
              <div style={{ marginTop: 6, fontFamily: THEME.fontMono, fontSize: 26, fontWeight: 700, color: "#FFFFFF" }}>
                <span style={{ color: THEME.astra }}>{hl.full60_astra_pa_mm}mm</span>
                <span style={{ color: "#94A3B8" }}> vs </span>
                <span style={{ color: THEME.nlf }}>{hl.full60_nlf_pa_mm}mm</span>
              </div>
            </div>
          </div>
        </GlassCard>
      </AbsoluteFill>
    );
  }

  // Horizontal 16:9 Widescreen 3-Column Cinema Studio (42px+ clean clearance above bottom caption!)
  const stageW = 588;
  const stageH = 496;
  return (
    <AbsoluteFill
      style={{
        padding: "36px 64px 118px",
        display: "flex",
        flexDirection: "column",
        justifyContent: "space-between",
      }}
    >
      {/* Top Title Row */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-end" }}>
        <div>
          <StatusPill text="03 · MONOCULAR 3D GEOMETRY · LIVE 15 FPS RAW" color={THEME.gt} fontSize={16} />
          <div
            style={{
              marginTop: 10,
              fontFamily: THEME.fontSans,
              fontSize: 46,
              fontWeight: 700,
              color: "#FFFFFF",
              letterSpacing: "-0.03em",
            }}
          >
            Real 3D Spatial Intuition — From 2D RGB Alone
          </div>
        </div>
        <div
          style={{
            display: "flex",
            gap: 18,
            alignItems: "center",
            padding: "11px 22px",
            borderRadius: 14,
            backgroundColor: "rgba(10,15,26,0.88)",
            border: `1px solid ${THEME.gt}55`,
          }}
        >
          <span style={{ fontFamily: THEME.fontMono, fontSize: 17, color: THEME.gt, fontWeight: 700 }}>
            ● Emerald = 3D MoCap GT
          </span>
          <span style={{ width: 1, height: 18, backgroundColor: "rgba(255,255,255,0.22)" }} />
          <span style={{ fontFamily: THEME.fontMono, fontSize: 18, color: THEME.astra, fontWeight: 700 }}>
            60F Avg DOA: {hl.full60_astra_doa}% (Peak {hl.peak_3d_doa}%)
          </span>
        </div>
      </div>

      {/* 3-Column Stage */}
      <div style={{ display: "flex", gap: 28, alignItems: "stretch" }}>
        {/* Left: Stabilized RGB + 2D Skeleton */}
        <GlassCard style={{ width: 556, padding: 0 }}>
          <div style={{ padding: "12px 20px", fontFamily: THEME.fontSans, fontSize: 19, fontWeight: 700, color: "#FFFFFF" }}>
            INPUT MONOCULAR RGB
          </div>
          <div style={{ position: "relative", width: 556, height: stageH, overflow: "hidden" }}>
            <div style={{ width: 556, height: 556, marginTop: -30, filter: "brightness(0.90) contrast(1.06)" }}>
              <Img src={staticFile(fr.image)} style={{ width: "100%", height: "100%", display: "block" }} />
              <SkeletonOverlay pts={fr.joints_2d.astra} gtGhost={fr.joints_2d.gt} color={THEME.astra} darkCasing strokeScale={1.0} uid="s4-rgb-h" />
            </div>
          </div>
          <div style={{ padding: "12px 20px", fontFamily: THEME.fontMono, fontSize: 17, color: THEME.textSecondary }}>
            Orbit {(azim * 57.3).toFixed(0)}° · Frame {idx + 1}/24
          </div>
        </GlassCard>

        {/* Center: Astra 3D Volumetric Studio */}
        <GlassCard accent={THEME.astra} style={{ width: stageW, padding: 0 }}>
          <div style={{ padding: "12px 22px", display: "flex", justifyContent: "space-between" }}>
            <span style={{ fontFamily: THEME.fontSans, fontSize: 21, fontWeight: 700, color: THEME.astra }}>
              GPT-6.3 ASTRA 3D (Zero Tools)
            </span>
            <span style={{ fontFamily: THEME.fontMono, fontSize: 17, color: THEME.gt, fontWeight: 700 }}>
              DOA {fr.metrics.astra_doa.toFixed(0)}%
            </span>
          </div>
          <Studio3DStage
            width={stageW}
            height={stageH}
            gtPts={fr.joints_3d.gt}
            predPts={fr.joints_3d.astra}
            predColor={THEME.astra}
            azimuthRad={azim}
            elevationRad={elev}
          />
          <div style={{ padding: "12px 22px", fontFamily: THEME.fontMono, fontSize: 18, fontWeight: 700, color: "#FFFFFF" }}>
            PA-MPJPE: <span style={{ color: THEME.astra }}>{fr.metrics.astra_pa_mm.toFixed(1)} mm</span>{" "}
            <span style={{ color: "#94A3B8", fontWeight: 500 }}>· 60F Avg {hl.full60_astra_pa_mm}mm</span>
          </div>
        </GlassCard>

        {/* Right: NLF-Large 3D SOTA Studio */}
        <GlassCard accent={THEME.nlf} style={{ width: stageW, padding: 0 }}>
          <div style={{ padding: "12px 22px", display: "flex", justifyContent: "space-between" }}>
            <span style={{ fontFamily: THEME.fontSans, fontSize: 21, fontWeight: 700, color: THEME.nlf }}>
              NLF-Large (NeurIPS'24 3D SOTA)
            </span>
            <span style={{ fontFamily: THEME.fontMono, fontSize: 17, color: THEME.nlf, fontWeight: 700 }}>
              DOA {fr.metrics.nlf_doa.toFixed(0)}%
            </span>
          </div>
          <Studio3DStage
            width={stageW}
            height={stageH}
            gtPts={fr.joints_3d.gt}
            predPts={fr.joints_3d.nlf}
            predColor={THEME.nlf}
            azimuthRad={azim}
            elevationRad={elev}
          />
          <div style={{ padding: "12px 22px", fontFamily: THEME.fontMono, fontSize: 18, fontWeight: 700, color: "#FFFFFF" }}>
            PA-MPJPE: <span style={{ color: THEME.nlf }}>{fr.metrics.nlf_pa_mm.toFixed(1)} mm</span>{" "}
            <span style={{ color: "#94A3B8", fontWeight: 500 }}>· 60F Avg {hl.full60_nlf_pa_mm}mm</span>
          </div>
        </GlassCard>
      </div>
    </AbsoluteFill>
  );
};
