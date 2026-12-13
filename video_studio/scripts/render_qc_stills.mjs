#!/usr/bin/env node
/**
 * Fast batch keyframe renderer: bundles Remotion ONCE and renders 8 representative
 * high-res stills for AstraVertical (9:16) and 8 for AstraHorizontal (16:9)
 * across every scene & beat for multi-agent visual/rigor critique!
 */
import path from "path";
import fs from "fs";
import { bundle } from "@remotion/bundler";
import { renderStill, selectComposition } from "@remotion/renderer";

const outDir = process.argv[2];
const glMode = process.argv[3] || "swiftshader";
const onlyMode = process.argv[4] || "both";
if (!outDir) {
  console.error("Usage: node render_qc_stills.mjs <outDir> [glMode]");
  process.exit(1);
}
fs.mkdirSync(outDir, { recursive: true });

const root = path.resolve(process.cwd());
const browserExe = path.join(
  root,
  "node_modules/.remotion/chrome-headless-shell/linux64/chrome-headless-shell-linux64/chrome-headless-shell"
);
const timeline = JSON.parse(
  fs.readFileSync(path.join(root, "public/data/audio_timeline.json"), "utf-8")
);

function pickFrames(track) {
  const byId = Object.fromEntries(track.segments.map((s) => [s.id, s]));
  const mid = (id, frac = 0.5) =>
    Math.round(byId[id].startFrame + byId[id].durationFrames * frac);
  return [
    { name: "01_hook_scan", frame: mid("hook", 0.22) },
    { name: "01_hook_title", frame: mid("hook", 0.80) },
    { name: "02_compare2d_loupe", frame: mid("compare2d", 0.62) },
    { name: "03_breakdance", frame: mid("breakdance", 0.44) },
    { name: "04_studio3d_krump", frame: mid("studio3d", 0.28) },
    { name: "04_studio3d_break", frame: mid("studio3d", 0.78) },
    { name: "05_limits_speed", frame: mid("limits", 0.18) },
    { name: "05_limits_coco", frame: mid("limits", 0.82) },
    { name: "06_outro", frame: mid("outro", 0.65) },
  ];
}

console.log("Bundling Remotion studio once...");
const bundled = await bundle({
  entryPoint: path.join(root, "src/index.ts"),
});

const targets = [
  ["AstraVertical", "zh", "v", "vertical"],
  ["AstraHorizontal", "en", "h", "horizontal"],
].filter((t) => onlyMode === "both" || onlyMode === t[3]);

for (const [compId, langKey, prefix] of targets) {
  const comp = await selectComposition({
    serveUrl: bundled,
    id: compId,
    browserExecutable: browserExe,
    chromiumOptions: { gl: glMode },
  });
  const picks = pickFrames(timeline[langKey]);
  for (const p of picks) {
    const outPath = path.join(outDir, `${prefix}_${p.name}.jpg`);
    await renderStill({
      composition: comp,
      serveUrl: bundled,
      output: outPath,
      frame: p.frame,
      imageFormat: "jpeg",
      jpegQuality: 92,
      browserExecutable: browserExe,
      chromiumOptions: { gl: glMode },
    });
    console.log(`Rendered ${outPath} (frame ${p.frame})`);
  }
}

console.log("ALL QC STILLS RENDERED!");
