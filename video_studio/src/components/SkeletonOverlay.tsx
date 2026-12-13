import React from "react";
import { BODY12_EDGES, LEFT_JOINTS, THEME } from "../theme";
import { MaybeVec2, Vec2 } from "../types";

interface SkeletonOverlayProps {
  pts: Array<Vec2 | MaybeVec2>;
  color: string;
  gtGhost?: Array<Vec2 | MaybeVec2>;
  strokeScale?: number;
  opacity?: number;
  scanProgress?: number;
  lrHighlight?: boolean;
  /** Add subtle dark casing behind bright bones so skeletons pop sharply off bright/white studios */
  darkCasing?: boolean;
  uid?: string;
}

export const SkeletonOverlay: React.FC<SkeletonOverlayProps> = ({
  pts,
  color,
  gtGhost,
  strokeScale = 1.0,
  opacity = 1.0,
  scanProgress = 1.0,
  lrHighlight = false,
  darkCasing = false,
  uid = "skel",
}) => {
  const filterId = `glow-${uid}`;
  const clipId = `scan-${uid}`;
  const scanY = Math.max(0, Math.min(1000, scanProgress * 1000));

  const valid = (p: Vec2 | MaybeVec2 | undefined): p is Vec2 =>
    Array.isArray(p) && p.length === 2 && Number.isFinite(p[0]) && Number.isFinite(p[1]);

  return (
    <svg
      viewBox="0 0 1000 1000"
      style={{
        position: "absolute",
        inset: 0,
        width: "100%",
        height: "100%",
        overflow: "visible",
        pointerEvents: "none",
        opacity,
      }}
    >
      <defs>
        <filter id={filterId} x="-40%" y="-40%" width="180%" height="180%">
          <feGaussianBlur stdDeviation="6.5" result="blur" />
          <feMerge>
            <feMergeNode in="blur" />
            <feMergeNode in="SourceGraphic" />
          </feMerge>
        </filter>
        <clipPath id={clipId}>
          <rect x="0" y="0" width="1000" height={scanY} />
        </clipPath>
        <linearGradient id={`grad-${uid}`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity="0" />
          <stop offset="100%" stopColor={color} stopOpacity="0.6" />
        </linearGradient>
      </defs>

      <g clipPath={scanProgress < 0.999 ? `url(#${clipId})` : undefined}>
        {/* Translucent Holographic Emerald GT Reference Ghost */}
        {gtGhost && (
          <g opacity={0.55}>
            {BODY12_EDGES.map(([a, b, w], i) => {
              const pa = gtGhost[a];
              const pb = gtGhost[b];
              if (!valid(pa) || !valid(pb)) return null;
              return (
                <line
                  key={`gt-e-${i}`}
                  x1={pa[0]}
                  y1={pa[1]}
                  x2={pb[0]}
                  y2={pb[1]}
                  stroke={THEME.gt}
                  strokeWidth={5.2 * w * strokeScale}
                  strokeLinecap="round"
                  strokeDasharray="10 8"
                />
              );
            })}
            {gtGhost.map((p, i) => {
              if (!valid(p)) return null;
              return (
                <circle
                  key={`gt-j-${i}`}
                  cx={p[0]}
                  cy={p[1]}
                  r={6.5 * strokeScale}
                  fill="none"
                  stroke={THEME.gt}
                  strokeWidth={2.5 * strokeScale}
                />
              );
            })}
          </g>
        )}

        {/* Optional dark casing behind bones for high contrast on white studio backgrounds */}
        {darkCasing && (
          <g opacity={0.62}>
            {BODY12_EDGES.map(([a, b, w], i) => {
              const pa = pts[a];
              const pb = pts[b];
              if (!valid(pa) || !valid(pb)) return null;
              return (
                <line
                  key={`dc-${i}`}
                  x1={pa[0]}
                  y1={pa[1]}
                  x2={pb[0]}
                  y2={pb[1]}
                  stroke="#05070D"
                  strokeWidth={11.5 * w * strokeScale}
                  strokeLinecap="round"
                />
              );
            })}
          </g>
        )}

        {/* Primary Glowing Volumetric Skeleton */}
        <g filter={`url(#${filterId})`}>
          {BODY12_EDGES.map(([a, b, w], i) => {
            const pa = pts[a];
            const pb = pts[b];
            if (!valid(pa) || !valid(pb)) return null;
            const limbCol = lrHighlight
              ? LEFT_JOINTS.has(a) && LEFT_JOINTS.has(b)
                ? THEME.astra
                : !LEFT_JOINTS.has(a) && !LEFT_JOINTS.has(b)
                ? THEME.vitpose
                : "#F8FAFC"
              : color;
            return (
              <g key={`e-${i}`}>
                <line
                  x1={pa[0]}
                  y1={pa[1]}
                  x2={pb[0]}
                  y2={pb[1]}
                  stroke={limbCol}
                  strokeWidth={12.5 * w * strokeScale}
                  strokeLinecap="round"
                  opacity={0.26}
                />
                <line
                  x1={pa[0]}
                  y1={pa[1]}
                  x2={pb[0]}
                  y2={pb[1]}
                  stroke={limbCol}
                  strokeWidth={6.5 * w * strokeScale}
                  strokeLinecap="round"
                />
                <line
                  x1={pa[0]}
                  y1={pa[1]}
                  x2={pb[0]}
                  y2={pb[1]}
                  stroke="#FFFFFF"
                  strokeWidth={1.8 * w * strokeScale}
                  strokeLinecap="round"
                  opacity={0.65}
                />
              </g>
            );
          })}

          {pts.map((p, i) => {
            if (!valid(p)) return null;
            const jCol = lrHighlight
              ? LEFT_JOINTS.has(i)
                ? THEME.astra
                : THEME.vitpose
              : color;
            const isExtremity = i === 4 || i === 5 || i === 10 || i === 11;
            return (
              <g key={`j-${i}`}>
                {isExtremity && (
                  <circle
                    cx={p[0]}
                    cy={p[1]}
                    r={16 * strokeScale}
                    fill="none"
                    stroke={jCol}
                    strokeWidth={2.0 * strokeScale}
                    opacity={0.6}
                  />
                )}
                <circle
                  cx={p[0]}
                  cy={p[1]}
                  r={9.5 * strokeScale}
                  fill="#05070D"
                  stroke={jCol}
                  strokeWidth={3.5 * strokeScale}
                />
                <circle
                  cx={p[0]}
                  cy={p[1]}
                  r={3.8 * strokeScale}
                  fill="#FFFFFF"
                />
              </g>
            );
          })}
        </g>
      </g>

      {/* Crisp Luminous Laser Scanline Bar when scanning */}
      {scanProgress > 0.01 && scanProgress < 0.99 && (
        <g>
          <rect
            x="0"
            y={scanY - 72}
            width="1000"
            height="72"
            fill={`url(#grad-${uid})`}
          />
          <line
            x1="0"
            y1={scanY}
            x2="1000"
            y2={scanY}
            stroke="#FFFFFF"
            strokeWidth="4.5"
            filter={`url(#${filterId})`}
          />
          <line
            x1="0"
            y1={scanY}
            x2="1000"
            y2={scanY}
            stroke={color}
            strokeWidth="12"
            opacity={0.45}
            filter={`url(#${filterId})`}
          />
        </g>
      )}
    </svg>
  );
};
