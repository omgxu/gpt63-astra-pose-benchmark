import React from "react";
import { AbsoluteFill, useCurrentFrame } from "remotion";
import { THEME } from "../theme";

interface AtmosphereProps {
  mood?: "default" | "studio3d" | "danger" | "outro";
}

/**
 * Midnight Obsidian Studio Backdrop (Apple / Linear / Vercel aesthetic):
 * - Layered slowly breathing radial ambient lights
 * - Ultra-fine architectural dot/hairline grid
 * - Subtle organic vignette (zero flat #0d1117 programmer UI!)
 */
export const Atmosphere: React.FC<AtmosphereProps> = ({ mood = "default" }) => {
  const frame = useCurrentFrame();
  const driftX = Math.sin(frame * 0.014) * 5;
  const driftY = Math.cos(frame * 0.011) * 4;

  const primaryGlow =
    mood === "danger"
      ? "rgba(255, 77, 106, 0.17)"
      : mood === "studio3d"
      ? "rgba(16, 229, 160, 0.13)"
      : "rgba(255, 122, 24, 0.15)";

  const secondaryGlow =
    mood === "danger"
      ? "rgba(99, 102, 241, 0.10)"
      : mood === "outro"
      ? "rgba(56, 189, 248, 0.16)"
      : "rgba(56, 189, 248, 0.12)";

  return (
    <AbsoluteFill
      style={{
        backgroundColor: THEME.bg,
        overflow: "hidden",
      }}
    >
      {/* Primary warm/mood spotlight */}
      <div
        style={{
          position: "absolute",
          inset: "-15%",
          background: `radial-gradient(circle at ${28 + driftX}% ${20 + driftY}%, ${primaryGlow} 0%, transparent 52%), radial-gradient(circle at ${78 - driftX}% ${78 - driftY}%, ${secondaryGlow} 0%, transparent 50%)`,
        }}
      />

      {/* Ultra-fine subtle architectural dot grid */}
      <div
        style={{
          position: "absolute",
          inset: 0,
          backgroundImage:
            "radial-gradient(rgba(255,255,255,0.065) 1px, transparent 1px)",
          backgroundSize: "38px 38px",
          maskImage:
            "radial-gradient(ellipse 85% 80% at 50% 45%, black 35%, transparent 100%)",
          WebkitMaskImage:
            "radial-gradient(ellipse 85% 80% at 50% 45%, black 35%, transparent 100%)",
        }}
      />

      {/* Deep cinema vignette */}
      <div
        style={{
          position: "absolute",
          inset: 0,
          background:
            "radial-gradient(ellipse 92% 92% at 50% 50%, transparent 55%, rgba(2, 3, 7, 0.72) 100%)",
        }}
      />
    </AbsoluteFill>
  );
};
