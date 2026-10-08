import { FruitType, getFruitSpec } from "@suika/core";
import type { GameObservation } from "@suika/extractor";
import { compareBoards } from "./board-compare";
import type { BoardComparison, BoardFruit } from "./board-compare";
import type { DropAdvice, DropCandidateSummary } from "./drop-advisor";

const COORDINATE_ROUNDING = 100_000;
/**
 * A sent drop whose fruit has not appeared after this long is taken as ignored by the game, so the
 * turn is closed instead of waiting for a fruit that is not coming.
 */
const LOST_DROP_MS = 3000;

export interface PileSummary {
  readonly total: number;
  readonly byType: Record<string, number>;
}

export interface DropTiming {
  readonly dropAfterAdviceMs?: number;
  readonly nextAdviceAfterDropMs?: number;
}

/** How the live board ended up against the advisor's simulated one for an autoplayed drop. */
export interface LandingReport extends BoardComparison {
  /**
   * The board before the drop and both boards after it, in full, only when they diverge, so
   * ordinary lines stay small. The first is what a replay in the simulator starts from.
   */
  readonly before?: readonly BoardFruit[];
  readonly predicted?: readonly BoardFruit[];
  readonly actual?: readonly BoardFruit[];
}

export interface DropLogEntry {
  readonly id: number;
  readonly game: string;
  readonly held: string;
  readonly next: string;
  readonly x: number;
  readonly predictedGain: number;
  readonly value?: number;
  readonly thinkMs?: number;
  readonly branches?: number;
  readonly best?: readonly DropCandidateSummary[];
  readonly scoreBefore: number;
  readonly actualGain: number;
  readonly pile: PileSummary;
  readonly pileAfter?: PileSummary;
  readonly auto: boolean;
  readonly droppedX?: number;
  /** Where the live game actually spawned the dropped fruit, read from its physics world. */
  readonly releasedX?: number;
  readonly landing?: LandingReport;
  readonly timing?: DropTiming;
}

interface PendingTurn {
  key: string;
  readonly advisedAt: number;
  readonly held: string;
  readonly heldType: FruitType;
  readonly next: string;
  advice: DropAdvice;
  readonly scoreBefore: number;
  readonly pile: PileSummary;
  /** The settled board the advice was computed for. */
  readonly board: readonly BoardFruit[];
  auto: boolean;
  droppedX?: number;
  droppedAt?: number;
  releasedX?: number;
}

function roundTo(value: number): number {
  return Math.round(value * COORDINATE_ROUNDING) / COORDINATE_ROUNDING;
}

function roundBoard(fruits: readonly BoardFruit[]): BoardFruit[] {
  return fruits.map(({ type, x, y }) => ({ type, x: roundTo(x), y: roundTo(y) }));
}

function describeLanding(
  before: readonly BoardFruit[],
  predicted: readonly BoardFruit[],
  actual: readonly BoardFruit[],
): LandingReport {
  const comparison = compareBoards(predicted, actual);
  const rounded = {
    ...comparison,
    meanError: roundTo(comparison.meanError),
    maxError: roundTo(comparison.maxError),
  };
  if (!comparison.divergent) {
    return rounded;
  }
  return { ...rounded, before, predicted: roundBoard(predicted), actual: roundBoard(actual) };
}

function fruitName(type: FruitType | null): string {
  return type === null ? "unknown" : getFruitSpec(type).name;
}

function summarizePile(fruits: readonly { readonly type: FruitType }[]): PileSummary {
  const byType: Record<string, number> = {};
  for (const fruit of fruits) {
    const name = getFruitSpec(fruit.type).name;
    byType[name] = (byType[name] ?? 0) + 1;
  }
  return { total: fruits.length, byType };
}

function adviceKey(advice: DropAdvice, observation: GameObservation): string {
  if (advice.signature) {
    return advice.signature;
  }
  return `${observation.held}|${observation.next ?? 0}|${observation.fruits.length}|${Math.round(advice.x * 1000)}`;
}

/**
 * Pairs each advised turn with the settled board that follows it so the dev server logs
 * one structured JSONL record per drop (predicted vs actual score gain, pile, and timing).
 */
export class DropLogger {
  private gameId = "";
  private nextId = 1;
  private pending: PendingTurn | null = null;

  reset(gameId: string): void {
    this.gameId = gameId;
    this.nextId = 1;
    this.pending = null;
  }

  observeAdvice(observation: GameObservation, advice: DropAdvice | null, now: number): DropLogEntry | null {
    if (!advice) {
      return null;
    }
    const key = adviceKey(advice, observation);
    if (this.pending && this.pending.key === key) {
      return null;
    }
    // The game spawns the dropped fruit a moment after the release, and a fresh advice for the
    // unchanged board can arrive in between; closing the turn then would log a board without it.
    if (this.pending && this.awaitsRelease(this.pending, now)) {
      return null;
    }
    const held = fruitName(observation.held);
    const score = observation.score ?? 0;
    if (
      this.pending &&
      !this.pending.auto &&
      this.pending.held === held &&
      this.pending.pile.total === observation.fruits.length &&
      this.pending.scoreBefore === score
    ) {
      this.pending.key = key;
      this.pending.advice = advice;
      return null;
    }
    const completed = this.pending ? this.buildEntry(this.pending, observation, now) : null;
    this.pending = {
      key,
      advisedAt: now,
      held,
      heldType: observation.held,
      next: fruitName(observation.next),
      advice,
      scoreBefore: score,
      pile: summarizePile(observation.fruits),
      board: roundBoard(observation.fruits),
      auto: false,
    };
    return completed;
  }

  recordAutoDrop(worldX: number, now: number): void {
    if (!this.pending || this.pending.droppedAt !== undefined) {
      return;
    }
    this.pending.auto = true;
    this.pending.droppedX = worldX;
    this.pending.droppedAt = now;
  }

  private awaitsRelease(turn: PendingTurn, now: number): boolean {
    return turn.droppedAt !== undefined && turn.releasedX === undefined && now - turn.droppedAt < LOST_DROP_MS;
  }

  /**
   * Notes where the live game spawned the fruit just dropped: the first board holding more fruit
   * than before the drop has it as its highest fruit of the held type.
   */
  observeRelease(observation: GameObservation): void {
    const turn = this.pending;
    if (!turn || turn.droppedAt === undefined || turn.releasedX !== undefined) {
      return;
    }
    if (observation.fruits.length <= turn.pile.total) {
      return;
    }
    const sameType = observation.fruits.filter((fruit) => fruit.type === turn.heldType);
    const highest = sameType.reduce<(typeof sameType)[number] | null>(
      (top, fruit) => (top === null || fruit.y < top.y ? fruit : top),
      null,
    );
    if (highest) {
      turn.releasedX = highest.x;
    }
  }

  finish(observation: GameObservation | null, now: number): DropLogEntry | null {
    if (!this.pending) {
      return null;
    }
    const entry = this.buildEntry(this.pending, observation, now);
    this.pending = null;
    return entry;
  }

  private buildEntry(turn: PendingTurn, after: GameObservation | null, now: number): DropLogEntry {
    const id = this.nextId;
    this.nextId += 1;
    const scoreAfter = after?.score ?? turn.scoreBefore;
    const timing: { dropAfterAdviceMs?: number; nextAdviceAfterDropMs?: number } = {};
    if (turn.droppedAt !== undefined) {
      timing.dropAfterAdviceMs = Math.round(turn.droppedAt - turn.advisedAt);
      timing.nextAdviceAfterDropMs = Math.round(now - turn.droppedAt);
    }
    const hasTiming = Object.keys(timing).length > 0;
    // A manual drop leaves the advised column, so only autoplayed drops have a prediction to check.
    const predicted = turn.advice.afterFruits;
    const landing = turn.auto && predicted && after ? describeLanding(turn.board, predicted, after.fruits) : null;
    return {
      id,
      game: this.gameId,
      held: turn.held,
      next: turn.next,
      x: turn.advice.x,
      predictedGain: turn.advice.predictedGain ?? 0,
      ...(turn.advice.value !== undefined ? { value: Math.round(turn.advice.value * 1000) / 1000 } : {}),
      ...(turn.advice.thinkMs !== undefined ? { thinkMs: turn.advice.thinkMs } : {}),
      ...(turn.advice.branches !== undefined ? { branches: turn.advice.branches } : {}),
      ...(turn.advice.best && turn.advice.best.length > 0 ? { best: turn.advice.best } : {}),
      scoreBefore: turn.scoreBefore,
      actualGain: Math.max(scoreAfter - turn.scoreBefore, 0),
      pile: turn.pile,
      ...(after ? { pileAfter: summarizePile(after.fruits) } : {}),
      auto: turn.auto,
      ...(turn.droppedX !== undefined ? { droppedX: turn.droppedX } : {}),
      ...(turn.releasedX !== undefined ? { releasedX: turn.releasedX } : {}),
      ...(landing ? { landing } : {}),
      ...(hasTiming ? { timing } : {}),
    };
  }
}
