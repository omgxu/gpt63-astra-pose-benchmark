import React from "react";
import { interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";
import { THEME } from "../theme";
import { CaptionSpan, FormatMode } from "../types";

export const GlassCard: React.FC<{
  children: React.ReactNode;
  style?: React.CSSProperties;
  accent?: string;
}> = ({ children, style, accent }) => (
  <div
    style={{
      position: "relative",
      background:
        "linear-gradient(155deg, rgba(18, 24, 39, 0.80) 0%, rgba(9, 13, 24, 0.90) 100%)",
      backdropFilter: "blur(22px)",
      WebkitBackdropFilter: "blur(22px)",
      borderRadius: 24,
      border: `1px solid ${accent ? `${accent}55` : THEME.border}`,
      boxShadow:
        "0 24px 64px rgba(0, 0, 0, 0.58), inset 0 1px 0 rgba(255, 255, 255, 0.12)",
      overflow: "hidden",
      ...style,
    }}
  >
    {accent && (
      <div
        style={{
          position: "absolute",
          top: 0,
          left: 0,
          right: 0,
          height: 3,
          background: `linear-gradient(90deg, transparent 0%, ${accent} 30%, ${accent} 70%, transparent 100%)`,
        }}
      />
    )}
    {children}
  </div>
);

export const StatusPill: React.FC<{
  text: string;
  color?: string;
  dot?: boolean;
  fontSize?: number;
}> = ({ text, color = THEME.astra, dot = true, fontSize = 19 }) => (
  <div
    style={{
      display: "inline-flex",
      alignItems: "center",
      gap: 10,
      padding: "9px 20px",
      borderRadius: 999,
      background: `linear-gradient(135deg, ${color}26 0%, rgba(12, 16, 28, 0.88) 100%)`,
      border: `1px solid ${color}66`,
      boxShadow: `0 8px 24px rgba(0,0,0,0.45), 0 0 18px ${color}22`,
      fontFamily: THEME.fontSans,
      fontSize,
      fontWeight: 700,
      color: "#FFFFFF",
      letterSpacing: "0.04em",
      whiteSpace: "nowrap",
    }}
  >
    {dot && (
      <span
        style={{
          width: 9,
          height: 9,
          borderRadius: "50%",
          backgroundColor: color,
          boxShadow: `0 0 10px ${color}`,
        }}
      />
    )}
    <span>{text}</span>
  </div>
);

export const MetricBar: React.FC<{
  label: string;
  value: number;
  maxValue?: number;
  displayValue: string;
  subValue?: string;
  color: string;
  delayFrames?: number;
  highlight?: boolean;
  compact?: boolean;
}> = ({
  label,
  value,
  maxValue = 100,
  displayValue,
  subValue,
  color,
  delayFrames = 0,
  highlight = false,
  compact = false,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const prog = spring({
    frame: Math.max(0, frame - delayFrames),
    fps,
    config: { damping: 20, stiffness: 135, mass: 0.9 },
  });
  const pct = Math.min(100, Math.max(0, (value / maxValue) * 100 * prog));

  return (
    <div style={{ marginBottom: compact ? 15 : 22 }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "baseline",
          marginBottom: compact ? 6 : 8,
        }}
      >
        <div
          style={{
            fontFamily: THEME.fontSans,
            fontSize: compact ? 23 : 24,
            fontWeight: highlight ? 700 : 600,
            color: highlight ? "#FFFFFF" : THEME.textSecondary,
            display: "flex",
            alignItems: "center",
            gap: 10,
          }}
        >
          <span
            style={{
              width: 10,
              height: 10,
              borderRadius: "50%",
              backgroundColor: color,
              boxShadow: highlight ? `0 0 12px ${color}` : undefined,
            }}
          />
          {label}
        </div>
        <div style={{ display: "flex", alignItems: "baseline", gap: 12 }}>
          <span
            style={{
              fontFamily: THEME.fontMono,
              fontSize: compact ? 28 : 30,
              fontWeight: 700,
              color: highlight ? color : "#FFFFFF",
              fontVariantNumeric: "tabular-nums",
            }}
          >
            {displayValue}
          </span>
          {subValue && (
            <span
              style={{
                fontFamily: THEME.fontMono,
                fontSize: compact ? 19 : 19,
                fontWeight: 600,
                color: "#94A3B8",
                fontVariantNumeric: "tabular-nums",
              }}
            >
              {subValue}
            </span>
          )}
        </div>
      </div>
      <div
        style={{
          width: "100%",
          height: compact ? 12 : 14,
          borderRadius: 999,
          backgroundColor: "rgba(255,255,255,0.08)",
          overflow: "hidden",
        }}
      >
        <div
          style={{
            width: `${pct}%`,
            height: "100%",
            borderRadius: 999,
            background: `linear-gradient(90deg, ${color}BB 0%, ${color} 100%)`,
            boxShadow: highlight ? `0 0 18px ${color}88` : undefined,
          }}
        />
      </div>
    </div>
  );
};

/**
 * Symmetrically Centered, Platform-Safe Cinema Captions (v2):
 * - Vertical (9:16 XHS): Symmetrically centered at X=540px, maxWidth=820px, bottom=392px (~75% height):
 *   100% clear of XHS bottom 21% title/hashtag zone AND clear of right 110px icon bar!
 * - Horizontal (16:9 X): Symmetrically centered globally at bottom=30px across ALL scenes!
 * - Snappy 4-frame fade so captions hold at pure 100% white opacity for >92% of active span.
 */
export const CinemaCaptionBar: React.FC<{
  captions: CaptionSpan[];
  globalFrame: number;
  mode: FormatMode;
}> = ({ captions, globalFrame, mode }) => {
  const active = captions.find(
    (c) => globalFrame >= c.startFrame && globalFrame <= c.endFrame
  );
  if (!active) return null;

  const localIn = globalFrame - active.startFrame;
  const localOut = active.endFrame - globalFrame;
  const opacity = Math.min(
    interpolate(localIn, [0, 4], [0, 1], { extrapolateRight: "clamp" }),
    interpolate(localOut, [0, 4], [0, 1], { extrapolateRight: "clamp" })
  );
  const translateY = interpolate(localIn, [0, 5], [8, 0], {
    extrapolateRight: "clamp",
  });

  const isVert = mode === "vertical";
  return (
    <div
      style={{
        position: "absolute",
        left: "50%",
        bottom: isVert ? 392 : 28,
        transform: `translateX(-50%) translateY(${translateY}px)`,
        width: isVert ? 820 : 1200,
        display: "flex",
        justifyContent: "center",
        pointerEvents: "none",
        zIndex: 50,
        opacity,
      }}
    >
      <div
        style={{
          padding: isVert ? "14px 28px" : "11px 28px",
          borderRadius: 18,
          backgroundColor: "rgba(8, 11, 18, 0.90)",
          backdropFilter: "blur(18px)",
          WebkitBackdropFilter: "blur(18px)",
          border: "1px solid rgba(255, 255, 255, 0.16)",
          boxShadow: "0 14px 40px rgba(0,0,0,0.72)",
          fontFamily: THEME.fontSans,
          fontSize: isVert ? 31 : 27,
          fontWeight: 700,
          color: "#FFFFFF",
          textAlign: "center",
          lineHeight: 1.3,
          letterSpacing: isVert ? "0.01em" : "-0.01em",
          whiteSpace: "nowrap",
        }}
      >
        {active.text}
      </div>
    </div>
  );
};

export const TopProgressRail: React.FC<{ progress: number }> = ({ progress }) => (
  <div
    style={{
      position: "absolute",
      top: 0,
      left: 0,
      right: 0,
      height: 4,
      backgroundColor: "rgba(255,255,255,0.06)",
      zIndex: 60,
    }}
  >
    <div
      style={{
        width: `${Math.min(100, Math.max(0, progress * 100))}%`,
        height: "100%",
        background: `linear-gradient(90deg, ${THEME.astra} 0%, ${THEME.gt} 55%, ${THEME.vitpose} 100%)`,
        boxShadow: `0 0 12px ${THEME.astra}99`,
      }}
    />
  </div>
);
