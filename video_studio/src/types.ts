export type Vec2 = [number, number];
export type Vec3 = [number, number, number];
export type MaybeVec2 = Vec2 | null;

export interface FrameData {
  idx: number;
  sample_id: string;
  timestamp_s: number;
  image: string;
  joints_2d: {
    gt: Vec2[];
    astra: Vec2[];
    vitpose: Vec2[];
    yolo: Vec2[];
  };
  joints_3d: {
    gt: Vec3[];
    astra: Vec3[];
    nlf: Vec3[];
  };
  metrics: {
    astra_oks: number;
    astra_px: number;
    vitpose_oks: number;
    vitpose_px: number;
    yolo_oks: number;
    yolo_px: number;
    astra_pa_mm: number;
    astra_doa: number;
    nlf_pa_mm: number;
    nlf_doa: number;
  };
}

export interface ClipData {
  clip_id: string;
  summary_2d: {
    astra: { oks: number; mean_px: number; pck10: number; lr_swap: number };
    vitpose: { oks: number; mean_px: number; pck10: number; lr_swap: number };
    yolo: { oks: number; mean_px: number; pck10: number; lr_swap: number };
  };
  summary_3d: {
    astra: { mpjpe: number; pa_mpjpe: number; doa: number };
    nlf: { mpjpe: number; pa_mpjpe: number; doa: number };
  };
  frames: FrameData[];
}

export interface FailureData {
  sample_id: string;
  image: string;
  bbox_norm: [number, number, number, number];
  joints_2d: {
    gt: MaybeVec2[];
    astra: MaybeVec2[];
    vitpose: MaybeVec2[];
  };
}

export interface StudioData {
  clips: Record<string, ClipData>;
  failure: FailureData;
  headline: {
    dense72_astra_oks: number;
    dense72_astra_px: number;
    dense72_astra_pck10: number;
    dense72_yolo_oks: number;
    dense72_yolo_px: number;
    dense72_vitpose_oks: number;
    dense72_vitpose_px: number;
    breakdance_astra_oks: number;
    breakdance_yolo_oks: number;
    full60_astra_pa_mm: number;
    full60_nlf_pa_mm: number;
    full60_astra_doa: number;
    full60_nlf_doa: number;
    peak_3d_doa: number;
    coco_hard_astra_oks: number;
    coco_hard_vitpose_oks: number;
    latency_yolo_s: number;
    latency_vitpose_s: number;
    latency_astra_video_s: number;
  };
}

export interface CaptionSpan {
  text: string;
  startFrame: number;
  endFrame: number;
}

export interface SegmentInfo {
  id: "hook" | "compare2d" | "breakdance" | "studio3d" | "limits" | "outro";
  startSec: number;
  endSec: number;
  durationSec: number;
  startFrame: number;
  endFrame: number;
  durationFrames: number;
  captions: CaptionSpan[];
}

export interface TimelineTrack {
  lang: "zh" | "en";
  audioFile: string;
  fps: number;
  durationSec: number;
  totalFrames: number;
  segments: SegmentInfo[];
}

export type FormatMode = "vertical" | "horizontal";
