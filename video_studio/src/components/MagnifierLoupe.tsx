import React from "react";
import { Img, staticFile } from "remotion";
import { SkeletonOverlay } from "./SkeletonOverlay";
import { THEME } from "../theme";
import { Vec2 } from "../types";

interface MagnifierLoupeProps {
  image: string;
  targetNorm: Vec2;
  gtPts: Vec2[];
  astraPts: Vec2[];
  vitposePts?: Vec2[];
  size: number;
  zoom?: number;
  label: string;
  accentColor?: string;
  opacity?: number;
  scale?: number;
}

/**
 * Geekerwan-style 2.7x Precision Circular Magnifier Loupe (v2):
 * Clearly renders BOTH Astra (Amber) and ViTPose-Huge (Cyan) + Emerald MoCap GT
 * simultaneously so viewers immediately SEE the tight 2.0px alignment!
 */
export const MagnifierLoupe: React.FC<MagnifierLoupeProps> = ({
  image,
  targetNorm,
  gtPts,
  astraPts,
  vitposePts,
  size,
  zoom = 2.7,
  label,
  accentColor = THEME.astra,
  opacity = 1,
  scale = 1,
}) => {
  const innerSize = size * zoom;
  const offsetX = size / 2 - (targetNorm[0] / 1000) * innerSize;
  const offsetY = size / 2 - (targetNorm[1] / 1000) * innerSize;

  return (
    <div
      style={{
        position: "relative",
        width: size,
        height: size,
        opacity,
        transform: `scale(${scale})`,
      }}
    >
      <div
        style={{
          position: "relative",
          width: size,
          height: size,
          borderRadius: "50%",
          overflow: "hidden",
          border: `2.5px solid ${accentColor}`,
          boxShadow: `0 22px 60px rgba(0,0,0,0.78), 0 0 30px ${accentColor}48, inset 0 0 26px rgba(255,255,255,0.14)`,
          backgroundColor: "#04060B",
        }}
      >
        <div
          style={{
            position: "absolute",
            left: offsetX,
            top: offsetY,
            width: innerSize,
            height: innerSize,
          }}
        >
          <Img
            src={staticFile(image)}
            style={{ width: "100%", height: "100%", display: "block" }}
          />
          {/* Both ViTPose-Huge (Cyan) AND Astra (Amber) + MoCap GT (Emerald) clearly visible! */}
          {vitposePts && (
            <SkeletonOverlay
              pts={vitposePts}
              color={THEME.vitpose}
              strokeScale={0.78}
              opacity={0.92}
              uid="loupe-vp"
            />
          )}
          <SkeletonOverlay
            pts={astraPts}
            gtGhost={gtPts}
            color={THEME.astra}
            strokeScale={0.58}
            opacity={0.96}
            uid="loupe-as"
          />
        </div>

        {/* Optical crosshair reticle */}
        <svg
          viewBox="0 0 100 100"
          style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }}
        >
          <circle cx="50" cy="50" r="48" fill="none" stroke="rgba(255,255,255,0.28)" strokeWidth="0.7" />
          <line x1="50" y1="6" x2="50" y2="16" stroke="rgba(255,255,255,0.6)" strokeWidth="1" />
          <line x1="50" y1="84" x2="50" y2="94" stroke="rgba(255,255,255,0.6)" strokeWidth="1" />
          <line x1="6" y1="50" x2="16" y2="50" stroke="rgba(255,255,255,0.6)" strokeWidth="1" />
          <line x1="84" y1="50" x2="94" y2="50" stroke="rgba(255,255,255,0.6)" strokeWidth="1" />
        </svg>
      </div>

      {/* Crisp Floating Callout Pill */}
      <div
        style={{
          position: "absolute",
          left: "50%",
          bottom: -18,
          transform: "translateX(-50%)",
          padding: "8px 18px",
          borderRadius: 999,
          backgroundColor: "rgba(6, 9, 16, 0.94)",
          border: `1.5px solid ${accentColor}`,
          boxShadow: "0 10px 28px rgba(0,0,0,0.7)",
          whiteSpace: "nowrap",
          fontFamily: THEME.fontMono,
          fontSize: 18,
          fontWeight: 700,
          color: "#FFFFFF",
          letterSpacing: "0.02em",
        }}
      >
        {label}
      </div>
    </div>
  );
};
