import type { GameObservation } from "@suika/extractor";
import type { BoardFruit } from "./board-compare";

export interface DropCandidateSummary {
  readonly x: number;
  readonly score: number;
  readonly gain: number;
}

export interface WorldPoint {
  readonly x: number;
  readonly y: number;
}

/** Simulated path of the dropped fruit from release to rest or merge, in world units. */
export interface DropTrajectory {
  readonly points: readonly WorldPoint[];
  readonly end: WorldPoint;
  readonly landingY: number;
  readonly endsInMerge: boolean;
}

/** Where the advisor would release the held fruit, in world units. */
export interface DropAdvice {
  readonly x: number;
  /** Optional board signature identifying which settled board this advice was computed for. */
  readonly signature?: string;
  /** Predicted merge score gain from the advisor's physics lookahead, when available. */
  readonly predictedGain?: number;
  /** Expected afterstate value estimated by the model, when available. */
  readonly value?: number;
  /** Wall-clock milliseconds spent computing this advice. */
  readonly thinkMs?: number;
  /** Number of 1-ply candidate columns evaluated with physics lookahead. */
  readonly branches?: number;
  /** Top candidate columns ranked by total evaluation score. */
  readonly best?: readonly DropCandidateSummary[];
  /** Simulated trajectory and resting/merge point of the dropped fruit, when available. */
  readonly trajectory?: DropTrajectory;
  /** The advised drop's simulated settled board, compared with the live board after the drop. */
  readonly afterFruits?: readonly BoardFruit[];
}

/** Something the advisor wants in the development log, such as a failed evaluation. */
export interface AdvisorEvent {
  readonly event: string;
  readonly message: string;
}

/** The fruit that keeps a board from counting as calm, and why. */
export interface RestlessFruit {
  readonly reason: "spawn-band" | "speed" | "spin";
  readonly type: number;
  readonly x: number;
  readonly y: number;
  readonly vx: number;
  readonly vy: number;
  readonly angularVelocity: number;
}

/** What the advisor is doing right now, attached to stall reports. */
export interface AdvisorStatus {
  readonly modelLoaded: boolean;
  readonly evaluating: boolean;
  readonly evaluatingMs: number;
  readonly stableTicks: number;
  readonly hasAdvice: boolean;
  /** Whether the last observed board counted as calm, how many fruit it held, and what kept it unsettled. */
  readonly calm: boolean;
  readonly fruitCount: number;
  /** True when the board has not moved for several ticks, so its small speeds are ignored. */
  readonly pinned: boolean;
  readonly restless: RestlessFruit | null;
}

/**
 * The seam a playing model plugs into: the overlay asks it about every observed board and draws
 * its answer. The overlay also runs without one, and then only shows the live game.
 */
export interface DropAdvisor {
  /** Advice for this board, or null while the advisor has none for it yet. */
  advise(observation: GameObservation): DropAdvice | null;
  /** Diagnostics raised since the last call, for the overlay to log. */
  drainEvents?(): readonly AdvisorEvent[];
  status?(): AdvisorStatus;
  /** True once a model is loaded and ready; undefined for stateless advisors. */
  readonly modelLoaded?: boolean;
  /** True when fetching or starting the model failed, so no advice will come. */
  readonly modelFailed?: boolean;
  dispose(): void;
}
