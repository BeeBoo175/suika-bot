import { FruitType } from "@suika/core";
import type { ExactState } from "@suika/engine";
import { captureExactState, ObservedFruit, readFruits } from "./board-reader";
import { CanvasMapping, createCanvasMapping } from "./coordinates";
import { DocumentLike, readCanvasRect, readNextFruit, readScore } from "./page";
import { RapierProbe } from "./rapier-hook";

export interface GameObservation {
  /** Raw observed fruit; plain data for change detection and drawing. */
  readonly fruits: readonly ObservedFruit[];
  readonly held: FruitType;
  readonly next: FruitType | null;
  readonly heldX: number | null;
  /** The score the game displays; null when the page does not show one. */
  readonly score: number | null;
  readonly mapping: CanvasMapping;
  /** Where the game's own Rapier chunk lives, so a worker can load the same engine. */
  readonly rapierUrl: string;
  /** Takes an exact copy of the live world; costs a snapshot, so call it only when searching. */
  capture(): ExactState;
}

/**
 * The game frees its physics world when it leaves the game screen, and the probe keeps pointing
 * at that dead world until a new game creates another; reading it fails, which means "no game".
 */
function readWorldFruits(world: Parameters<typeof readFruits>[0]) {
  try {
    return readFruits(world);
  } catch {
    return null;
  }
}

/** Combines the physics probe and page DOM into one snapshot; null until everything is readable. */
export function observeGame(probe: RapierProbe, document: DocumentLike): GameObservation | null {
  const rect = readCanvasRect(document);
  const world = probe.world;
  if (!world || !probe.heldFruit || !rect) {
    return null;
  }
  const fruits = readWorldFruits(world);
  if (!fruits) {
    return null;
  }
  return {
    fruits,
    held: probe.heldFruit,
    next: readNextFruit(document),
    heldX: probe.heldX,
    score: readScore(document),
    mapping: createCanvasMapping(rect),
    rapierUrl: probe.rapierUrl,
    capture: () => captureExactState(world),
  };
}
