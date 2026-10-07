import { atRest, RealGame } from "@suika/engine";
import type { ExactState, FruitState } from "@suika/engine";
import type { GameObservation } from "@suika/extractor";

/**
 * A board the lookahead searches from. The exact copy of the physics world keeps every fruit's
 * speed, spin and contact state, as training's searches do; the fruit at rest is the fallback when
 * no copy can be taken or restored, and differs from the live game in a few percent of drops.
 */
export interface SimSource {
  readonly exact: ExactState | null;
  readonly resting: readonly FruitState[];
}

function tryCapture(capture: () => ExactState): ExactState | null {
  try {
    return capture();
  } catch {
    return null;
  }
}

/** A source with no exact copy: simulations start from the fruit at rest. */
export function sourceAtRest(fruits: readonly FruitState[]): SimSource {
  return { exact: null, resting: atRest(fruits) };
}

export function sourceFromObservation(observation: Pick<GameObservation, "capture" | "fruits">): SimSource {
  return { exact: tryCapture(() => observation.capture()), resting: atRest(observation.fruits) };
}

/** The board a simulated game ended on, taken before the game is disposed. */
export function sourceFromGame(game: RealGame, fruits: readonly FruitState[]): SimSource {
  return { exact: tryCapture(() => game.capture()), resting: atRest(fruits) };
}

export interface OpenedSim {
  readonly game: RealGame;
  /** True when the game continues from the exact copy rather than from fruit at rest. */
  readonly exact: boolean;
}

/** Opens a game on the source, falling back to fruit at rest when the exact copy cannot be restored. */
export function openSim(source: SimSource): OpenedSim {
  if (source.exact) {
    try {
      return { game: new RealGame(source.exact), exact: true };
    } catch {
      // A copy that cannot be restored is treated like none: search from the fruit at rest.
    }
  }
  return { game: new RealGame(source.resting), exact: false };
}
