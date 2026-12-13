export const THEME = {
  bg: "#04060B",
  bgElevated: "#0A0E18",
  glass: "rgba(12, 16, 28, 0.72)",
  glassStrong: "rgba(9, 12, 22, 0.84)",
  border: "rgba(255, 255, 255, 0.12)",
  borderStrong: "rgba(255, 255, 255, 0.22)",
  textMain: "#F8FAFC",
  textSecondary: "#CBD5E1",
  textMuted: "#8B98B0",

  // Semantic model palette
  gt: "#10E5A0",       // Holographic Emerald
  astra: "#FF7A18",    // Radiant Amber-Orange
  astraGlow: "#FF9F43",
  vitpose: "#38BDF8",  // Ice Cyan
  yolo: "#A78BFA",     // Soft Violet
  nlf: "#38BDF8",      // Electric Sky
  danger: "#FF4D6A",   // Editorial Crimson

  fontSans: "'Inter', 'NotoSansCJKsc', -apple-system, BlinkMacSystemFont, sans-serif",
  fontMono: "'JetBrainsMono', 'Inter', monospace",
};

// BODY12 joint topology
// 0:L_sho, 1:R_sho, 2:L_elb, 3:R_elb, 4:L_wri, 5:R_wri,
// 6:L_hip, 7:R_hip, 8:L_kne, 9:R_kne, 10:L_ank, 11:R_ank
export const BODY12_EDGES: Array<[number, number, number]> = [
  // [a, b, thicknessWeight]
  [0, 1, 1.15], [0, 6, 1.1], [1, 7, 1.1], [6, 7, 1.15], // torso
  [0, 2, 0.95], [2, 4, 0.82],                           // left arm
  [1, 3, 0.95], [3, 5, 0.82],                           // right arm
  [6, 8, 1.10], [8, 10, 0.92],                          // left leg
  [7, 9, 1.10], [9, 11, 0.92],                          // right leg
];

export const LEFT_JOINTS = new Set([0, 2, 4, 6, 8, 10]);
export const RIGHT_JOINTS = new Set([1, 3, 5, 7, 9, 11]);
