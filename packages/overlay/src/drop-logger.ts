import { FruitType, getFruitSpec } from "@suika/core";
import type { GameObservation } from "@suika/extractor";
import type { DropAdvice, DropCandidateSummary } from "./drop-advisor";

export interface PileSummary {
  readonly total: number;
  readonly byType: Record<string, number>;
}

export interface DropTiming {
  readonly dropAfterAdviceMs?: number;
  readonly nextAdviceAfterDropMs?: number;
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
  readonly timing?: DropTiming;
}

interface PendingTurn {
  key: string;
  readonly advisedAt: number;
  readonly held: string;
  readonly next: string;
  advice: DropAdvice;
  readonly scoreBefore: number;
  readonly pile: PileSummary;
  auto: boolean;
  droppedX?: number;
  droppedAt?: number;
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
      next: fruitName(observation.next),
      advice,
      scoreBefore: score,
      pile: summarizePile(observation.fruits),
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
      ...(hasTiming ? { timing } : {}),
    };
  }
}
