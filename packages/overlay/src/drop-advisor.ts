import type { GameObservation } from "@suika/extractor";

/** Where the advisor would release the held fruit, in world units. */
export interface DropAdvice {
  readonly x: number;
  /** Optional board signature identifying which settled board this advice was computed for. */
  readonly signature?: string;
}

/**
 * The seam a playing model plugs into: the overlay asks it about every observed board and draws
 * its answer. The overlay also runs without one, and then only shows the live game.
 */
export interface DropAdvisor {
  /** Advice for this board, or null while the advisor has none for it yet. */
  advise(observation: GameObservation): DropAdvice | null;
  /** True once a model is loaded and ready; undefined for stateless advisors. */
  readonly modelLoaded?: boolean;
  dispose(): void;
}
