import { FLOOR_TOP_Y, SPAWN_Y } from "@suika/core";
import { CanvasMapping } from "@suika/extractor";
import { DropAdvice } from "./drop-advisor";

/** A vertical guide from the release height to the container floor at the advised column. */
export interface GuideFrame {
  readonly x: number;
  readonly top: number;
  readonly bottom: number;
}

/** Pure translation of advice into screen space; drawing lives in the renderer. */
export function buildGuide(advice: DropAdvice, mapping: CanvasMapping): GuideFrame {
  const top = mapping.toScreen({ x: advice.x, y: SPAWN_Y });
  const bottom = mapping.toScreen({ x: advice.x, y: FLOOR_TOP_Y });
  return { x: top.x, top: top.y, bottom: bottom.y };
}
