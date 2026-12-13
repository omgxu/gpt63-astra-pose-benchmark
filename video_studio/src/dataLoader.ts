import studioDataJson from "../public/data/studio_data.json";
import audioTimelineJson from "../public/data/audio_timeline.json";
import { StudioData, TimelineTrack } from "./types";

export const STUDIO_DATA = studioDataJson as unknown as StudioData;
export const AUDIO_TIMELINE = audioTimelineJson as unknown as {
  zh: TimelineTrack;
  en: TimelineTrack;
};
