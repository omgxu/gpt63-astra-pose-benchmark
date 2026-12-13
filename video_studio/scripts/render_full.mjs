#!/usr/bin/env node
/**
 * Production 60fps H.264 Broadcast Video Renderer for both:
 *   - AstraVertical   (1080x1920, 60fps, Chinese VO + BGM + SFX) -> visuals/xhs_astra_flagship_9x16.mp4
 *   - AstraHorizontal (1920x1080, 60fps, English VO + BGM + SFX) -> visuals/x_astra_flagship_16x9.mp4
 */
import path from "path";
import { bundle } from "@remotion/bundler";
import { renderMedia, selectComposition } from "@remotion/renderer";

const target = process.argv[2] || "both"; // "vertical" | "horizontal" | "both"
const glMode = process.argv[3] || "swiftshader";

const root = path.resolve(process.cwd());
const browserExe = path.join(
  root,
  "node_modules/.remotion/chrome-headless-shell/linux64/chrome-headless-shell-linux64/chrome-headless-shell"
);

console.log(`Bundling Remotion studio (gl=${glMode})...`);
const bundled = await bundle({
  entryPoint: path.join(root, "src/index.ts"),
});

const jobs = [];
if (target === "vertical" || target === "both") {
  jobs.push({
    id: "AstraVertical",
    out: path.resolve(root, "../visuals/xhs_astra_flagship_9x16.mp4"),
  });
}
if (target === "horizontal" || target === "both") {
  jobs.push({
    id: "AstraHorizontal",
    out: path.resolve(root, "../visuals/x_astra_flagship_16x9.mp4"),
  });
}

for (const job of jobs) {
  console.log(`\n=== Rendering ${job.id} -> ${job.out} ===`);
  const comp = await selectComposition({
    serveUrl: bundled,
    id: job.id,
    browserExecutable: browserExe,
    chromiumOptions: { gl: glMode },
  });
  let lastPct = -1;
  await renderMedia({
    composition: comp,
    serveUrl: bundled,
    codec: "h264",
    crf: 17,
    pixelFormat: "yuv420p",
    audioCodec: "aac",
    audioBitrate: "256k",
    outputLocation: job.out,
    browserExecutable: browserExe,
    concurrency: 20,
    chromiumOptions: { gl: glMode },
    onProgress: ({ progress }) => {
      const pct = Math.floor(progress * 100);
      if (pct >= lastPct + 10) {
        lastPct = pct;
        console.log(`  [${job.id}] ${pct}%`);
      }
    },
  });
  console.log(`DONE: ${job.out}`);
}
