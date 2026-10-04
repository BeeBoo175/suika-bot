import { FLOOR_TOP_Y, FruitType, getFruitSpec, SPAWN_Y } from "@suika/core";
import { CanvasMapping, Point } from "@suika/extractor";
import { DropAdvice } from "./drop-advisor";

export interface GuideTrajectory {
  readonly points: readonly Point[];
  readonly endsInMerge: boolean;
}

export interface GuideGhost {
  readonly x: number;
  readonly y: number;
  readonly radius: number;
  readonly endsInMerge: boolean;
}

/** Vertical drop guide plus optional simulated trajectory and ghost landing circle, in screen space. */
export interface GuideFrame {
  readonly x: number;
  readonly top: number;
  readonly bottom: number;
  readonly trajectory?: GuideTrajectory;
  readonly ghost?: GuideGhost;
}

/** Pure translation of advice into screen space; drawing lives in the renderer. */
export function buildGuide(advice: DropAdvice, mapping: CanvasMapping, held?: FruitType): GuideFrame {
  const top = mapping.toScreen({ x: advice.x, y: SPAWN_Y });
  const bottomY = advice.trajectory ? advice.trajectory.landingY : FLOOR_TOP_Y;
  const bottom = mapping.toScreen({ x: advice.x, y: bottomY });
  if (!advice.trajectory) {
    return { x: top.x, top: top.y, bottom: bottom.y };
  }
  const end = mapping.toScreen(advice.trajectory.end);
  const ghost: GuideGhost | undefined =
    held !== undefined
      ? {
          x: end.x,
          y: end.y,
          radius: getFruitSpec(held).radius * mapping.pixelsPerWorldUnit,
          endsInMerge: advice.trajectory.endsInMerge,
        }
      : undefined;
  return {
    x: top.x,
    top: top.y,
    bottom: bottom.y,
    trajectory: {
      points: advice.trajectory.points.map((point) => mapping.toScreen(point)),
      endsInMerge: advice.trajectory.endsInMerge,
    },
    ...(ghost ? { ghost } : {}),
  };
}
