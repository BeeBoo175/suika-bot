import { floorRestingY, FruitType } from "@suika/core";
import type { ExactState } from "@suika/engine";
import { createCanvasMapping, GameObservation, ObservedFruit } from "@suika/extractor";

/** A placeholder exact state: overlay tests never run physics, they only pass it along. */
export const EXACT_STATE: ExactState = {
  world: new Uint8Array([0]),
  fruitTypes: [],
  floorHandle: 0,
  fallingHandle: null,
  overflowTicks: 0,
};

const RESTING = { vx: 0, vy: 0, angle: 0, angularVelocity: 0 };

/** A readable live game with one grape on the floor, unless other fruit are given. */
export function observation(
  fruits: readonly Omit<ObservedFruit, "motion">[] = [
    { type: FruitType.Grape, x: 0.12, y: floorRestingY(FruitType.Grape) },
  ],
): GameObservation {
  return {
    fruits: fruits.map((fruit) => ({ ...fruit, motion: RESTING })),
    held: FruitType.Cherry,
    next: FruitType.Grape,
    heldX: 0.15,
    score: 120,
    mapping: createCanvasMapping({ left: 100, top: 40, width: 1335 }),
    rapierUrl: "rapier.js",
    capture: () => EXACT_STATE,
  };
}
