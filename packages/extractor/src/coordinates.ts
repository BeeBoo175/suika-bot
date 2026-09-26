import { STAGE_UNITS_PER_WORLD_UNIT, STAGE_WIDTH_UNITS, ValidationError } from "@suika/core";

/** Position and width of the game canvas in CSS pixels (height follows from width). */
export interface CanvasRect {
  readonly left: number;
  readonly top: number;
  readonly width: number;
}

export interface Point {
  readonly x: number;
  readonly y: number;
}

/**
 * Converts between physics world units and viewport pixels. The game scales its
 * stage by `4500 * canvasWidth / 1335` and anchors world (0, 0) at the canvas corner.
 */
export interface CanvasMapping {
  readonly pixelsPerWorldUnit: number;
  toScreen(world: Point): Point;
  toWorld(screen: Point): Point;
}

export function createCanvasMapping(rect: CanvasRect): CanvasMapping {
  if (!(rect.width > 0)) {
    throw new ValidationError(`Canvas width must be positive, received ${rect.width}`);
  }
  const pixelsPerWorldUnit = (STAGE_UNITS_PER_WORLD_UNIT * rect.width) / STAGE_WIDTH_UNITS;
  return {
    pixelsPerWorldUnit,
    toScreen: (world) => ({
      x: rect.left + world.x * pixelsPerWorldUnit,
      y: rect.top + world.y * pixelsPerWorldUnit,
    }),
    toWorld: (screen) => ({
      x: (screen.x - rect.left) / pixelsPerWorldUnit,
      y: (screen.y - rect.top) / pixelsPerWorldUnit,
    }),
  };
}
