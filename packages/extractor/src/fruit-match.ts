import { FRUIT_SPECS, FruitSpec, FruitType } from "@suika/core";

/** Allow only tiny float noise around a fruit's radius. */
const MAX_RELATIVE_RADIUS_ERROR = 0.001;

/**
 * Identifies a fruit from its collider radius; null when nothing matches closely enough.
 * Rotten fruit only appear in multiplayer, which the overlay does not support, and several
 * share a regular fruit's radius to the last float digit, so only regular fruit are candidates:
 * letting a rotten twin win would silently turn a persimmon into a fruit that merges for nothing.
 */
export function matchFruitByRadius(radius: number): FruitType | null {
  let best: FruitSpec | null = null;
  let bestError = Infinity;
  for (const spec of FRUIT_SPECS) {
    if (spec.rotten) {
      continue;
    }
    const error = Math.abs(spec.radius - radius) / spec.radius;
    if (error < bestError) {
      best = spec;
      bestError = error;
    }
  }
  return best && bestError <= MAX_RELATIVE_RADIUS_ERROR ? best.type : null;
}

/** Identifies a fruit from its display name, e.g. the alt text of the next-fruit image. */
export function matchFruitByName(name: string): FruitType | null {
  const normalised = name.trim().toLowerCase();
  const spec = FRUIT_SPECS.find((candidate) => candidate.name.toLowerCase() === normalised);
  return spec ? spec.type : null;
}
