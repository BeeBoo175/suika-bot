import { DROP_WALL_MARGIN, FLOOR_TOP_Y, LEFT_WALL_INNER_X, RIGHT_WALL_INNER_X } from "./constants";
import { FruitType, getFruitSpec } from "./fruits";

/** Legal horizontal release positions for a fruit: the game keeps it clear of the walls. */
export function getDropRange(type: FruitType): readonly [number, number] {
  const { radius } = getFruitSpec(type);
  const margin = radius + DROP_WALL_MARGIN;
  return [LEFT_WALL_INNER_X + margin, RIGHT_WALL_INNER_X - margin];
}

/** Evenly spaced candidate columns across the legal range, always inside it. */
export function sampleDropColumns(type: FruitType, count: number): number[] {
  const [minX, maxX] = getDropRange(type);
  if (count <= 1) {
    return [(minX + maxX) / 2];
  }
  // Clamp: float rounding can push the last column a hair past the legal maximum.
  return Array.from({ length: count }, (_, i) => Math.min(minX + ((maxX - minX) * i) / (count - 1), maxX));
}

/** The y of a fruit's centre when it rests on the container floor (y points down). */
export function floorRestingY(type: number): number {
  return FLOOR_TOP_Y - getFruitSpec(type).radius;
}
