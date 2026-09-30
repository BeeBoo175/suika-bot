import { FruitType, getDropRange, sampleDropColumns } from "@suika/core";
import { atRest, RealGame } from "@suika/engine";
import { BAG_TYPES, FruitQueue } from "./fruit-queue";

/** Fruit slots in an observation; boards past this many fruit are long dead in practice. */
export const MAX_FRUITS = 64;
/** Values per fruit slot: type (0 marks an empty slot), x, y in world units. */
export const FRUIT_FIELDS = 3;
/** Fruit slots, then the held and next fruit, then what is left of the current bag. */
export const OBSERVATION_SIZE = MAX_FRUITS * FRUIT_FIELDS + 2 + BAG_TYPES;

/** The live overlay's quiet test: no fruit faster than these limits for `CALM_QUIET_STEPS` steps. */
const CALM_LINEAR_LIMIT = 0.02;
const CALM_ANGULAR_LIMIT = 4;
const CALM_QUIET_STEPS = 30;
/** Lookahead probes stop slightly sooner once calm (0.2s still) to skip redundant idle physics ticks. */
const PROBE_QUIET_STEPS = 12;
const CALM_MAX_STEPS = 600;

/** A board to start from: fruit at rest at these positions. */
export type StartBoard = readonly { readonly type: number; readonly x: number; readonly y: number }[];

/** What one drop did; the learner turns it into a reward. */
export interface StepResult {
  readonly scoreGain: number;
  readonly died: boolean;
  /** Drops played since the last reset. */
  readonly drops: number;
  /** Fruit on the board after the drop; above `MAX_FRUITS` the observation drops the excess. */
  readonly fruitCount: number;
}

/** Non-destructive lookahead result for a single candidate column drop. */
export interface ProbeResult {
  readonly observation: number[];
  readonly scoreGain: number;
  readonly died: boolean;
  readonly fruitCount: number;
}

/** One ply-1 column paired with its ply-2 follow-up candidate columns for the known next fruit. */
export interface Probe2Branch {
  readonly col1: number;
  readonly col2s: readonly number[];
}

/**
 * The one observation layout, for practice games and recorded expert games alike: fruit slots
 * sorted bottom first, then the held and next fruit, then how many of each small fruit (cherry
 * first) the current bag still holds after the next fruit was dealt.
 */
export function encodeObservation(
  fruits: readonly { readonly type: number; readonly x: number; readonly y: number }[],
  held: number,
  next: number,
  bagRemaining: readonly number[],
): number[] {
  if (bagRemaining.length !== BAG_TYPES) {
    throw new Error(`bag counts need ${BAG_TYPES} entries, not ${bagRemaining.length}`);
  }
  const values = new Array<number>(OBSERVATION_SIZE).fill(0);
  [...fruits]
    .sort((first, second) => second.y - first.y)
    .slice(0, MAX_FRUITS)
    .forEach((fruit, slot) => {
      values[slot * FRUIT_FIELDS] = fruit.type;
      values[slot * FRUIT_FIELDS + 1] = fruit.x;
      values[slot * FRUIT_FIELDS + 2] = fruit.y;
    });
  const tail = MAX_FRUITS * FRUIT_FIELDS;
  values[tail] = held;
  values[tail + 1] = next;
  bagRemaining.forEach((count, index) => {
    values[tail + 2 + index] = count;
  });
  return values;
}

/** The column of `columns` evenly spaced ones across the held fruit's range nearest to `x`. */
export function nearestColumn(type: number, x: number, columns: number): number {
  const [minX, maxX] = getDropRange(type as FruitType);
  const index = Math.round(((x - minX) / (maxX - minX)) * (columns - 1));
  return Math.min(Math.max(index, 0), columns - 1);
}

/**
 * Steps the game until the pile has gone quiet, as the live overlay waits before each drop, so
 * training sees the same settled boards the overlay will.
 */
export function stepUntilCalm(game: RealGame, quietSteps = CALM_QUIET_STEPS): number {
  let quiet = 0;
  let steps = 0;
  for (; steps < CALM_MAX_STEPS && quiet < quietSteps && !game.isDead; steps++) {
    game.step();
    quiet = game.isCalm(CALM_LINEAR_LIMIT, CALM_ANGULAR_LIMIT) ? quiet + 1 : 0;
  }
  return steps;
}

/**
 * One game for training: a drop is a column index into evenly spaced columns across the held
 * fruit's legal range, and each drop runs the exact engine until the pile is calm.
 */
export class SuikaEnv {
  private game: RealGame | null = null;
  private queue: FruitQueue | null = null;
  private held = FruitType.Cherry;
  private next = FruitType.Cherry;
  private drops = 0;
  private ply1Cache = new Map<number, { rest: ReturnType<typeof atRest> | null; dead: boolean }>();

  constructor(readonly columns: number) {
    if (!Number.isInteger(columns) || columns < 2) {
      throw new Error(`SuikaEnv needs at least two whole columns, not ${columns}`);
    }
  }

  /** Starts a new game with this seed's fruit, from an empty container or from `start`. */
  reset(seed: number, start: StartBoard | null = null): number[] {
    this.ply1Cache.clear();
    this.game?.dispose();
    this.game = new RealGame(start ? atRest(start) : []);
    if (start) {
      stepUntilCalm(this.game);
    }
    this.queue = new FruitQueue(seed);
    this.held = this.queue.next();
    this.next = this.queue.next();
    this.drops = 0;
    return this.observation();
  }

  /** True once the game has ended (or before the first reset); `step` then needs a reset first. */
  get isOver(): boolean {
    return this.game === null || this.game.isDead;
  }

  /** Throws unless `column` is a whole column index this environment offers. */
  checkColumn(column: number): void {
    if (!Number.isInteger(column) || column < 0 || column >= this.columns) {
      throw new Error(`column must be a whole number from 0 to ${this.columns - 1}, not ${column}`);
    }
  }

  /** Drops the held fruit at `column` and plays the physics until the pile is calm. */
  step(column: number): StepResult {
    const game = this.requireGame();
    this.checkColumn(column);
    if (game.isDead) {
      throw new Error("the game is over; reset before stepping again");
    }
    this.ply1Cache.clear();
    const before = game.score;
    game.drop(this.held, sampleDropColumns(this.held, this.columns)[column]!);
    stepUntilCalm(game);
    this.drops++;
    this.held = this.next;
    this.next = this.queue!.next();
    return {
      scoreGain: game.score - before,
      died: game.isDead,
      drops: this.drops,
      fruitCount: game.snapshot().length,
    };
  }

  /**
   * Simulates each candidate column on a temporary clone of the current board without mutating
   * game state or peeking at hidden future fruits in the RNG queue.
   */
  probe(candidates: readonly number[]): ProbeResult[] {
    const game = this.requireGame();
    if (game.isDead) {
      throw new Error("the game is over; reset before probing");
    }
    const snapshot = game.snapshot();
    const dropXs = sampleDropColumns(this.held, this.columns);
    const bagRemaining = this.queue!.remaining();
    const settledRest = atRest(snapshot);
    const results: ProbeResult[] = [];
    this.ply1Cache.clear();
    for (const column of candidates) {
      this.checkColumn(column);
      const sim = new RealGame(settledRest);
      try {
        sim.drop(this.held, dropXs[column]!);
        stepUntilCalm(sim, PROBE_QUIET_STEPS);
        const after = sim.snapshot();
        this.ply1Cache.set(column, {
          rest: sim.isDead ? null : atRest(after),
          dead: sim.isDead,
        });
        results.push({
          observation: encodeObservation(after, this.next, FruitType.Cherry, bagRemaining),
          scoreGain: sim.score,
          died: sim.isDead,
          fruitCount: after.length,
        });
      } finally {
        sim.dispose();
      }
    }
    return results;
  }

  /**
   * Non-destructive 2-ply lookahead: for each ply-1 column `col1` (held fruit), simulates every
   * ply-2 follow-up column in `col2s` (known next fruit). Dead ply-1 branches short-circuit.
   */
  probe2(branches: readonly Probe2Branch[]): ProbeResult[][] {
    const game = this.requireGame();
    if (game.isDead) {
      throw new Error("the game is over; reset before probing");
    }
    const snapshot = game.snapshot();
    const dropXs1 = sampleDropColumns(this.held, this.columns);
    const dropXs2 = sampleDropColumns(this.next, this.columns);
    const bagRemaining = this.queue!.remaining();
    const settledRest = atRest(snapshot);
    const emptyObs = new Array<number>(OBSERVATION_SIZE).fill(0);
    const out: ProbeResult[][] = [];

    for (const branch of branches) {
      this.checkColumn(branch.col1);
      const cached = this.ply1Cache.get(branch.col1);
      let after1Rest: ReturnType<typeof atRest> | null = null;
      let dead1 = false;
      if (cached) {
        after1Rest = cached.rest;
        dead1 = cached.dead;
      } else {
        const sim1 = new RealGame(settledRest);
        try {
          sim1.drop(this.held, dropXs1[branch.col1]!);
          stepUntilCalm(sim1, PROBE_QUIET_STEPS);
          dead1 = sim1.isDead;
          if (!dead1) {
            after1Rest = atRest(sim1.snapshot());
          }
        } finally {
          sim1.dispose();
        }
      }

      if (dead1 || !after1Rest) {
        out.push(
          branch.col2s.map(() => ({
            observation: emptyObs,
            scoreGain: 0,
            died: true,
            fruitCount: MAX_FRUITS,
          })),
        );
        continue;
      }

      const branchResults: ProbeResult[] = [];
      for (const col2 of branch.col2s) {
        this.checkColumn(col2);
        const sim2 = new RealGame(after1Rest);
        try {
          sim2.drop(this.next, dropXs2[col2]!);
          stepUntilCalm(sim2, PROBE_QUIET_STEPS);
          const after2 = sim2.snapshot();
          branchResults.push({
            observation: encodeObservation(after2, FruitType.Cherry, FruitType.Cherry, bagRemaining),
            scoreGain: sim2.score,
            died: sim2.isDead,
            fruitCount: after2.length,
          });
        } finally {
          sim2.dispose();
        }
      }
      out.push(branchResults);
    }
    return out;
  }

  /** The current board, held and next fruit and bag, encoded by `encodeObservation`. */
  observation(): number[] {
    return encodeObservation(this.requireGame().snapshot(), this.held, this.next, this.queue!.remaining());
  }

  dispose(): void {
    this.game?.dispose();
    this.game = null;
  }

  private requireGame(): RealGame {
    if (!this.game) {
      throw new Error("reset the environment before using it");
    }
    return this.game;
  }
}
