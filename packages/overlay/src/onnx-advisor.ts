import { FruitType, sampleDropColumns, SPAWN_Y } from "@suika/core";
import type { FruitState, RealGame } from "@suika/engine";
import type { GameObservation, ObservedFruit } from "@suika/extractor";
import { BAG_TYPES, BagTracker } from "./bag-tracker";
import type { BoardFruit } from "./board-compare";
import { PinnedBoardTracker } from "./board-pinning";
import type {
  DropAdvice,
  DropAdvisor,
  DropCandidateSummary,
  DropTrajectory,
  RestlessFruit,
  WorldPoint,
} from "./drop-advisor";
import { blendedDrawValue } from "./draw-value";
import { EvaluationGuard } from "./evaluation-guard";
import { openSim, type SimSource, sourceAtRest, sourceFromGame, sourceFromObservation } from "./sim-source";

export const MAX_FRUITS = 64;
export const FRUIT_FIELDS = 3;
export const OBSERVATION_SIZE = MAX_FRUITS * FRUIT_FIELDS + 2 + BAG_TYPES;
export const DEFAULT_COLUMNS = 32;

const CALM_LINEAR_LIMIT = 0.02;
const CALM_ANGULAR_LIMIT = 4;
const LIVE_CALM_LINEAR_LIMIT = 0.015;
const LIVE_CALM_ANGULAR_LIMIT = 4;
const SPAWN_RELEASE_BAND = 0.005;
const CALM_QUIET_STEPS = 30;
const CALM_MAX_STEPS = 420;
export const STABLE_TICKS_REQUIRED = 3;
const QUANTIZE_SCALE = 80;
const DEAD_SCORE = -1e6;

// Must equal learner/src/suika_learner/rollout.py RewardConfig and search.py SearchConfig, or the
// browser ranks columns on a different scale than the value head was trained on.
const SCORE_WEIGHT = 0.025;
const CLUTTER_THRESHOLD = 12;
const CLUTTER_PENALTY = 0.015;
const REWARD_SCALE = 0.01;
const DISCOUNT = 0.997;
const PRIOR_WEIGHT = 0.02;
// Share of the worst next-fruit answer mixed into a move's value. Simulator runs (exact planning, 512
// holdout games) with 0.3 raised the 10th-percentile score and the share of games over 3k at no cost
// to the mean; 0.6 gave up mean score. The Python search's default is 0 so training is unchanged.
export const DEFAULT_RISK_AVERSION = 0.3;
const DEFAULT_ORT_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

export interface OnnxInferenceSession {
  run(observation: Float32Array, batch: number): Promise<{ logits: Float32Array; values: Float32Array }>;
  dispose(): void;
}

export interface OnnxAdvisorOptions {
  /** Number of top policy columns to verify with in-browser Rapier ply-1 lookahead (0 = pure 0-ply). */
  readonly searchTopK?: number;
  /** Number of top policy columns to expand at ply-2 for the known next fruit (0 = 1-ply only). */
  readonly searchPly2K?: number;
  /** Share of the worst next-fruit answer mixed into each move's value (0 = plain expectation). */
  readonly riskAversion?: number;
  readonly columns?: number;
  /** Optional URL the .onnx model file is fetched from at startup. */
  readonly modelUrl?: string;
  /** Optional base URL for onnxruntime-web .wasm assets; defaults to jsDelivr CDN. */
  readonly wasmPaths?: string;
  /** Injected session factory for unit tests. */
  readonly createSession?: (bytes: Uint8Array) => Promise<OnnxInferenceSession>;
  /** Injected clock (milliseconds) for unit tests; defaults to `performance.now`. */
  readonly now?: () => number;
}

export interface OnnxDropAdvisor extends DropAdvisor {
  loadModelBytes(bytes: Uint8Array): Promise<void>;
  readonly modelLoaded: boolean;
}

export function encodeObservation(
  fruits: readonly { readonly type: number; readonly x: number; readonly y: number }[],
  held: number,
  next: number,
  bag: readonly number[],
): Float32Array {
  const row = new Float32Array(OBSERVATION_SIZE);
  const sorted = [...fruits].sort((a, b) => b.y - a.y).slice(0, MAX_FRUITS);
  for (let i = 0; i < sorted.length; i += 1) {
    const f = sorted[i]!;
    row[i * FRUIT_FIELDS] = f.type;
    row[i * FRUIT_FIELDS + 1] = f.x;
    row[i * FRUIT_FIELDS + 2] = f.y;
  }
  const tail = MAX_FRUITS * FRUIT_FIELDS;
  row[tail] = held;
  row[tail + 1] = next;
  for (let i = 0; i < BAG_TYPES; i += 1) {
    row[tail + 2 + i] = bag[i] ?? 0;
  }
  return row;
}

interface NextFruitDraw {
  readonly fruit: number;
  readonly weight: number;
  readonly bagAfter: readonly number[];
}

/**
 * The fruit that may be dealt as the new next one, weighted by what the bag holds, each with the
 * bag left after drawing it. An empty bag is refilled before the draw, which training scores as an
 * even draw over the five fruit with the counts left at zero (search.py `_bag_expected_values`).
 */
export function nextFruitDraws(bag: readonly number[]): NextFruitDraw[] {
  const total = bag.reduce((sum, count) => sum + count, 0);
  const draws: NextFruitDraw[] = [];
  for (let index = 0; index < BAG_TYPES; index += 1) {
    const count = bag[index] ?? 0;
    const weight = total > 0 ? count / total : 1 / BAG_TYPES;
    if (weight <= 0) {
      continue;
    }
    const bagAfter = [...bag];
    bagAfter[index] = Math.max(count - 1, 0);
    draws.push({ fruit: index + 1, weight, bagAfter });
  }
  return draws;
}

function restlessReason(fruit: ObservedFruit, ignoreMotion: boolean): RestlessFruit["reason"] | null {
  if (fruit.y <= SPAWN_Y + SPAWN_RELEASE_BAND) {
    return "spawn-band";
  }
  if (ignoreMotion) {
    return null;
  }
  if (Math.hypot(fruit.motion.vx, fruit.motion.vy) >= LIVE_CALM_LINEAR_LIMIT) {
    return "speed";
  }
  return Math.abs(fruit.motion.angularVelocity) >= LIVE_CALM_ANGULAR_LIMIT ? "spin" : null;
}

function roundForLog(value: number): number {
  return Math.round(value * 10_000) / 10_000;
}

/**
 * The first fruit that is freshly released or still falling or rolling, or null on a calm board.
 * `ignoreMotion` skips the speed checks for a board known to be pinned in place; a fruit at the
 * spawn point still counts, since it has only just been released.
 */
export function findRestlessFruit(
  observation: Pick<GameObservation, "fruits">,
  ignoreMotion = false,
): RestlessFruit | null {
  for (const fruit of observation.fruits) {
    const reason = restlessReason(fruit, ignoreMotion);
    if (reason) {
      return {
        reason,
        type: fruit.type,
        x: roundForLog(fruit.x),
        y: roundForLog(fruit.y),
        vx: roundForLog(fruit.motion.vx),
        vy: roundForLog(fruit.motion.vy),
        angularVelocity: roundForLog(fruit.motion.angularVelocity),
      };
    }
  }
  return null;
}

/** True only when no fruit is freshly released or still falling/rolling across the board. */
export function isBoardCalm(observation: Pick<GameObservation, "fruits">): boolean {
  return findRestlessFruit(observation) === null;
}

function boardFingerprint(observation: GameObservation): string {
  const parts = observation.fruits
    .map((fruit) => `${fruit.type}:${Math.round(fruit.x * QUANTIZE_SCALE)},${Math.round(fruit.y * QUANTIZE_SCALE)}`)
    .sort();
  return `${observation.held}|${observation.next ?? 0}|${parts.join(";")}`;
}

function topKIndices(logits: Float32Array, k: number): number[] {
  const indices = Array.from({ length: logits.length }, (_, i) => i);
  indices.sort((a, b) => logits[b]! - logits[a]!);
  return indices.slice(0, Math.max(1, Math.min(k, logits.length)));
}

function logSoftmax(logits: Float32Array): Float32Array {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i += 1) {
    if (logits[i]! > max) {
      max = logits[i]!;
    }
  }
  let sumExp = 0;
  for (let i = 0; i < logits.length; i += 1) {
    sumExp += Math.exp(logits[i]! - max);
  }
  const logZ = max + Math.log(Math.max(sumExp, 1e-12));
  const out = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i += 1) {
    out[i] = logits[i]! - logZ;
  }
  return out;
}

const TRAJECTORY_MIN_STEP_SQ = 0.004 * 0.004;

function stepUntilCalm(game: RealGame, handle: number, dropX: number): DropTrajectory {
  const points: WorldPoint[] = [{ x: dropX, y: SPAWN_Y }];
  let lastPoint: WorldPoint = points[0]!;
  let lastPos: WorldPoint = lastPoint;
  let firstTouchY: number | null = null;
  let endsInMerge = false;
  let tracking = true;
  let quiet = 0;

  for (let steps = 0; steps < CALM_MAX_STEPS && quiet < CALM_QUIET_STEPS && !game.isDead; steps += 1) {
    game.step();
    if (tracking) {
      if (firstTouchY === null && !game.hasFallingFruit) {
        firstTouchY = lastPos.y;
      }
      const pos = game.positionOf(handle);
      if (pos === null) {
        endsInMerge = true;
        tracking = false;
      } else {
        lastPos = pos;
        const dx = pos.x - lastPoint.x;
        const dy = pos.y - lastPoint.y;
        if (dx * dx + dy * dy >= TRAJECTORY_MIN_STEP_SQ) {
          points.push(pos);
          lastPoint = pos;
        }
      }
    }
    quiet = game.isCalm(CALM_LINEAR_LIMIT, CALM_ANGULAR_LIMIT) ? quiet + 1 : 0;
  }

  if (lastPoint.x !== lastPos.x || lastPoint.y !== lastPos.y) {
    points.push(lastPos);
  }
  return {
    points,
    end: lastPos,
    landingY: firstTouchY ?? lastPos.y,
    endsInMerge,
  };
}

function stepUntilCalmSilent(game: RealGame): void {
  let quiet = 0;
  for (let steps = 0; steps < CALM_MAX_STEPS && quiet < CALM_QUIET_STEPS && !game.isDead; steps += 1) {
    game.step();
    quiet = game.isCalm(CALM_LINEAR_LIMIT, CALM_ANGULAR_LIMIT) ? quiet + 1 : 0;
  }
}

function stepReward(scoreGain: number, fruitCount: number): number {
  const clutter = Math.max(fruitCount - CLUTTER_THRESHOLD, 0) * CLUTTER_PENALTY;
  return (1.0 + SCORE_WEIGHT * scoreGain - clutter) * REWARD_SCALE;
}

/** Most likely remaining fruit type (1-based), matching numpy `rem.argmax() + 1` in search.py. */
function modeFruit(bag: readonly number[]): number {
  let bestIndex = 0;
  let bestCount = bag[0] ?? 0;
  for (let i = 1; i < BAG_TYPES; i += 1) {
    const count = bag[i] ?? 0;
    if (count > bestCount) {
      bestCount = count;
      bestIndex = i;
    }
  }
  return bestIndex + 1;
}

interface OrtGlobal {
  readonly env: { wasm: { wasmPaths: string; numThreads: number } };
  readonly Tensor: new (type: string, data: Float32Array, dims: readonly number[]) => unknown;
  readonly InferenceSession: {
    create(
      bytes: Uint8Array,
      options: { executionProviders: readonly string[] },
    ): Promise<{
      run(feeds: Record<string, unknown>): Promise<Record<string, { data: Float32Array }>>;
      release(): Promise<void>;
    }>;
  };
}

function loadOrtScript(wasmPaths: string): Promise<OrtGlobal> {
  const win = window as unknown as { ort?: OrtGlobal };
  if (win.ort) {
    return Promise.resolve(win.ort);
  }
  return new Promise((resolve, reject) => {
    const script = window.document.createElement("script");
    script.src = `${wasmPaths}ort.min.js`;
    script.onload = () => {
      if (win.ort) {
        resolve(win.ort);
      } else {
        reject(new Error("onnxruntime-web loaded without global ort"));
      }
    };
    script.onerror = () => reject(new Error(`failed to load ${script.src}`));
    window.document.head.appendChild(script);
  });
}

async function createOrtSession(bytes: Uint8Array, wasmPaths: string): Promise<OnnxInferenceSession> {
  const ort = await loadOrtScript(wasmPaths);
  ort.env.wasm.wasmPaths = wasmPaths;
  ort.env.wasm.numThreads = 1;
  let session: Awaited<ReturnType<OrtGlobal["InferenceSession"]["create"]>>;
  try {
    session = await ort.InferenceSession.create(bytes, {
      executionProviders: ["webgpu", "wasm"],
    });
  } catch {
    session = await ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
    });
  }
  return {
    async run(observation: Float32Array, batch: number) {
      const tensor = new ort.Tensor("float32", observation, [batch, OBSERVATION_SIZE]);
      const outputs = await session.run({ observation: tensor });
      const logits = outputs["logits"]!.data;
      const values = outputs["value"]!.data;
      return { logits, values };
    },
    dispose() {
      void session.release();
    },
  };
}

export interface BrowserChoice {
  readonly col: number;
  readonly predictedGain: number;
  readonly value: number;
  readonly branches: number;
  readonly best: readonly DropCandidateSummary[];
  readonly candidates?: readonly { readonly col: number; readonly q: number }[];
  readonly trajectory?: DropTrajectory;
  readonly afterFruits?: readonly BoardFruit[];
  /** False when some simulation had to start from fruit at rest instead of an exact world copy. */
  readonly usedExactState?: boolean;
}

interface Ply1Sim {
  readonly col: number;
  readonly dead: boolean;
  readonly scoreGain: number;
  readonly fruitCount: number;
  readonly afterFruits: readonly BoardFruit[];
  /** The board after this drop, for the second drop's simulations to continue from. */
  readonly source: SimSource;
  readonly trajectory: DropTrajectory;
}

interface RankedCandidate {
  readonly col: number;
  readonly x: number;
  readonly score: number;
  readonly value: number;
  readonly gain: number;
  readonly trajectory: DropTrajectory;
  readonly afterFruits: readonly BoardFruit[];
}

/**
 * Where the second drop's simulations start: the world as the first drop left it when the first
 * drop itself ran from an exact copy, else the fruit at rest, as before exact copies were used.
 */
function secondDropSource(
  searchPly2K: number,
  firstDropExact: boolean,
  game: RealGame,
  afterFruits: readonly FruitState[],
): SimSource {
  if (searchPly2K <= 0) {
    return sourceAtRest([]);
  }
  return firstDropExact ? sourceFromGame(game, afterFruits) : sourceAtRest(afterFruits);
}

async function scoreTwoPlyCandidates(
  session: OnnxInferenceSession,
  sims: readonly Ply1Sim[],
  aliveIndices: readonly number[],
  next: FruitType,
  columns: number,
  searchPly2K: number,
  bag: readonly number[],
  dropXs: readonly number[],
  logProbs: Float32Array,
  riskAversion: number,
): Promise<{ readonly ranked: RankedCandidate[]; readonly branches: number; readonly exact: boolean }> {
  const ply1Obs = new Float32Array(aliveIndices.length * OBSERVATION_SIZE);
  for (let idx = 0; idx < aliveIndices.length; idx += 1) {
    const sim = sims[aliveIndices[idx]!]!;
    const row = encodeObservation(sim.afterFruits, next, FruitType.Cherry, bag);
    ply1Obs.set(row, idx * OBSERVATION_SIZE);
  }
  const { logits: ply1Logits } = await session.run(ply1Obs, aliveIndices.length);
  const dropXs2 = sampleDropColumns(next, columns);

  interface Ply2Leaf {
    readonly simIndex: number;
    readonly dead: boolean;
    readonly scoreGain: number;
    readonly fruitCount: number;
    readonly afterFruits: readonly { readonly type: number; readonly x: number; readonly y: number }[];
  }

  const leavesBySim = new Map<number, Ply2Leaf[]>();
  const aliveLeaves: Ply2Leaf[] = [];
  let ply2SimCount = 0;
  let allExact = true;

  for (let idx = 0; idx < aliveIndices.length; idx += 1) {
    const simIndex = aliveIndices[idx]!;
    const sim = sims[simIndex]!;
    const slice = ply1Logits.subarray(idx * columns, (idx + 1) * columns);
    const cols2 = topKIndices(slice, searchPly2K);
    const leaves: Ply2Leaf[] = [];
    for (const col2 of cols2) {
      const { game: sim2, exact } = openSim(sim.source);
      allExact = allExact && exact;
      try {
        sim2.drop(next, dropXs2[col2]!);
        stepUntilCalmSilent(sim2);
        const afterFruits = sim2.snapshot();
        const leaf: Ply2Leaf = {
          simIndex,
          dead: sim2.isDead,
          scoreGain: sim2.score,
          fruitCount: afterFruits.length,
          afterFruits,
        };
        leaves.push(leaf);
        ply2SimCount += 1;
        if (!leaf.dead) {
          aliveLeaves.push(leaf);
        }
      } finally {
        sim2.dispose();
      }
    }
    leavesBySim.set(simIndex, leaves);
  }

  const draws = nextFruitDraws(bag);
  const expectedByLeaf = new Map<Ply2Leaf, number>();
  if (aliveLeaves.length > 0) {
    const batchCount = aliveLeaves.length * draws.length;
    const batchObs = new Float32Array(batchCount * OBSERVATION_SIZE);
    for (let leafIdx = 0; leafIdx < aliveLeaves.length; leafIdx += 1) {
      const leaf = aliveLeaves[leafIdx]!;
      draws.forEach((draw, drawIdx) => {
        const nextMode = modeFruit(draw.bagAfter);
        const row = encodeObservation(leaf.afterFruits, draw.fruit, nextMode, draw.bagAfter);
        batchObs.set(row, (leafIdx * draws.length + drawIdx) * OBSERVATION_SIZE);
      });
    }
    const { values } = await session.run(batchObs, batchCount);
    for (let leafIdx = 0; leafIdx < aliveLeaves.length; leafIdx += 1) {
      const expectedVal = blendedDrawValue(draws, values, leafIdx * draws.length, riskAversion);
      expectedByLeaf.set(aliveLeaves[leafIdx]!, expectedVal);
    }
  }

  const ranked: RankedCandidate[] = [];
  for (let simIndex = 0; simIndex < sims.length; simIndex += 1) {
    const sim = sims[simIndex]!;
    const priorTerm = PRIOR_WEIGHT * logProbs[sim.col]!;
    if (sim.dead) {
      ranked.push({
        col: sim.col,
        x: dropXs[sim.col]!,
        score: DEAD_SCORE + priorTerm,
        value: DEAD_SCORE,
        gain: sim.scoreGain,
        trajectory: sim.trajectory,
        afterFruits: sim.afterFruits,
      });
      continue;
    }
    const r1 = stepReward(sim.scoreGain, sim.fruitCount);
    const leaves = leavesBySim.get(simIndex) ?? [];
    let bestQ = -Infinity;
    let bestVal = DEAD_SCORE;
    for (const leaf of leaves) {
      if (leaf.dead) {
        const deadQ = DEAD_SCORE + priorTerm;
        if (deadQ > bestQ) {
          bestQ = deadQ;
          bestVal = DEAD_SCORE;
        }
        continue;
      }
      const r2 = stepReward(leaf.scoreGain, leaf.fruitCount);
      const expectedVal = expectedByLeaf.get(leaf) ?? 0;
      const q2 = r1 + DISCOUNT * (r2 + DISCOUNT * expectedVal) + priorTerm;
      if (q2 > bestQ) {
        bestQ = q2;
        bestVal = expectedVal;
      }
    }
    ranked.push({
      col: sim.col,
      x: dropXs[sim.col]!,
      score: bestQ,
      value: bestVal,
      gain: sim.scoreGain,
      trajectory: sim.trajectory,
      afterFruits: sim.afterFruits,
    });
  }
  ranked.sort((a, b) => b.score - a.score);
  return { ranked, branches: sims.length + ply2SimCount, exact: allExact };
}

/**
 * Picks the best column for `observation` using the loaded ONNX session and optional in-browser
 * 1-ply or 2-ply Rapier physics lookahead over the top-K policy columns.
 */
export async function chooseColumnInBrowser(
  session: OnnxInferenceSession,
  observation: GameObservation,
  columns: number,
  searchTopK: number,
  bag: readonly number[],
  searchPly2K = 0,
  riskAversion = 0,
): Promise<BrowserChoice> {
  const held = observation.held;
  const next = observation.next ?? FruitType.Cherry;
  const rootRow = encodeObservation(observation.fruits, held, next, bag);
  const { logits, values: rootValues } = await session.run(rootRow, 1);

  if (searchTopK <= 0) {
    return {
      col: topKIndices(logits, 1)[0]!,
      predictedGain: 0,
      value: rootValues[0] ?? 0,
      branches: 0,
      best: [],
    };
  }

  const candidates = topKIndices(logits, searchTopK);
  const logProbs = logSoftmax(logits);
  const dropXs = sampleDropColumns(held, columns);
  const base = sourceFromObservation(observation);
  let usedExactState = base.exact !== null;

  const sims: Ply1Sim[] = [];
  for (const col of candidates) {
    const { game: sim, exact } = openSim(base);
    usedExactState = usedExactState && exact;
    try {
      const dropX = dropXs[col]!;
      const handle = sim.drop(held, dropX);
      const trajectory = stepUntilCalm(sim, handle, dropX);
      const afterFruits = sim.snapshot();
      sims.push({
        col,
        dead: sim.isDead,
        scoreGain: sim.score,
        fruitCount: afterFruits.length,
        afterFruits,
        source: secondDropSource(searchPly2K, exact, sim, afterFruits),
        trajectory,
      });
    } finally {
      sim.dispose();
    }
  }

  const aliveIndices: number[] = [];
  for (let i = 0; i < sims.length; i += 1) {
    if (!sims[i]!.dead) {
      aliveIndices.push(i);
    }
  }
  if (aliveIndices.length === 0) {
    return {
      col: candidates[0]!,
      predictedGain: sims[0]?.scoreGain ?? 0,
      value: DEAD_SCORE,
      branches: sims.length,
      best: [],
      candidates: sims.map((sim) => ({ col: sim.col, q: DEAD_SCORE + PRIOR_WEIGHT * logProbs[sim.col]! })),
      usedExactState,
      ...(sims[0] ? { trajectory: sims[0].trajectory, afterFruits: sims[0].afterFruits } : {}),
    };
  }

  if (searchPly2K > 0) {
    const {
      ranked,
      branches,
      exact: secondDropExact,
    } = await scoreTwoPlyCandidates(
      session,
      sims,
      aliveIndices,
      next,
      columns,
      searchPly2K,
      bag,
      dropXs,
      logProbs,
      riskAversion,
    );
    const winner = ranked[0]!;
    return {
      col: winner.col,
      predictedGain: winner.gain,
      value: winner.value,
      branches,
      best: ranked.slice(0, 3).map(({ x, score, gain }) => ({ x, score, gain })),
      candidates: ranked.map(({ col, score }) => ({ col, q: score })),
      trajectory: winner.trajectory,
      afterFruits: winner.afterFruits,
      usedExactState: usedExactState && secondDropExact,
    };
  }

  // Evaluate E_{next fruit ~ bag}[V(afterstate)] for every surviving column in one batched ONNX call.
  const draws = nextFruitDraws(bag);
  const batchCount = aliveIndices.length * draws.length;
  const batchObs = new Float32Array(batchCount * OBSERVATION_SIZE);
  for (let idx = 0; idx < aliveIndices.length; idx += 1) {
    const sim = sims[aliveIndices[idx]!]!;
    draws.forEach((draw, drawIndex) => {
      const row = encodeObservation(sim.afterFruits, next, draw.fruit, draw.bagAfter);
      batchObs.set(row, (idx * draws.length + drawIndex) * OBSERVATION_SIZE);
    });
  }
  const { values } = await session.run(batchObs, batchCount);

  const ranked: RankedCandidate[] = [];
  for (let idx = 0; idx < aliveIndices.length; idx += 1) {
    const sim = sims[aliveIndices[idx]!]!;
    const expectedVal = blendedDrawValue(draws, values, idx * draws.length, riskAversion);
    const r1 = stepReward(sim.scoreGain, sim.fruitCount);
    const total = r1 + DISCOUNT * expectedVal + PRIOR_WEIGHT * logProbs[sim.col]!;
    ranked.push({
      col: sim.col,
      x: dropXs[sim.col]!,
      score: total,
      value: expectedVal,
      gain: sim.scoreGain,
      trajectory: sim.trajectory,
      afterFruits: sim.afterFruits,
    });
  }
  ranked.sort((a, b) => b.score - a.score);
  const winner = ranked[0]!;

  return {
    col: winner.col,
    predictedGain: winner.gain,
    value: winner.value,
    branches: sims.length,
    best: ranked.slice(0, 3).map(({ x, score, gain }) => ({ x, score, gain })),
    candidates: ranked.map(({ col, score }) => ({ col, q: score })),
    trajectory: winner.trajectory,
    afterFruits: winner.afterFruits,
    usedExactState,
  };
}

/**
 * 100% in-browser DropAdvisor backed by ONNX Runtime Web (WebGPU/WASM) and suika.world's own
 * Rapier physics engine. Zero Python server or external backend required.
 */
export function createOnnxDropAdvisor(options: OnnxAdvisorOptions = {}): OnnxDropAdvisor {
  const columns = options.columns ?? DEFAULT_COLUMNS;
  const searchTopK = options.searchTopK ?? 8;
  const searchPly2K = options.searchPly2K ?? 4;
  const riskAversion = options.riskAversion ?? DEFAULT_RISK_AVERSION;
  const wasmPaths = options.wasmPaths ?? DEFAULT_ORT_CDN;
  const buildSession = options.createSession ?? ((bytes: Uint8Array) => createOrtSession(bytes, wasmPaths));

  let session: OnnxInferenceSession | null = null;
  let disposed = false;
  let modelFailed = false;
  let lastSeenKey = "";
  let stableTicks = 0;
  let requestedKey = "";
  let latestAdvice: DropAdvice | null = null;
  let lastRestless: RestlessFruit | null = null;
  let lastFruitCount = 0;
  let lastPinned = false;
  const pinnedBoard = new PinnedBoardTracker();
  const bagTracker = new BagTracker();
  const now = options.now ?? (() => performance.now());
  const guard = new EvaluationGuard(now);

  async function loadModelBytes(bytes: Uint8Array): Promise<void> {
    const nextSession = await buildSession(bytes);
    if (disposed) {
      nextSession.dispose();
      return;
    }
    session?.dispose();
    session = nextSession;
    modelFailed = false;
    requestedKey = "";
    latestAdvice = null;
  }

  if (options.modelUrl) {
    void window
      .fetch(options.modelUrl)
      .then((response) => {
        if (!response.ok) {
          modelFailed = true;
          guard.report("model-load-error", `model request failed with HTTP ${response.status}`);
          return null;
        }
        return response.arrayBuffer();
      })
      .then((buffer) => {
        if (buffer && !disposed) {
          return loadModelBytes(new Uint8Array(buffer));
        }
        return undefined;
      })
      .catch((error: unknown) => {
        modelFailed = true;
        guard.reportError("model-load-error", error);
      });
  }

  function evaluateAsync(key: string, observation: GameObservation): void {
    const active = session;
    if (!active) {
      return;
    }
    const ticket = guard.begin();
    requestedKey = key;
    const startedAt = now();
    void chooseColumnInBrowser(
      active,
      observation,
      columns,
      searchTopK,
      bagTracker.remaining(),
      searchPly2K,
      riskAversion,
    )
      .then((choice) => {
        if (disposed || !guard.isCurrent(ticket) || key !== requestedKey) {
          return;
        }
        if (choice.usedExactState === false) {
          guard.report("exact-state-unavailable", "searched from fruit at rest instead of an exact world copy");
        }
        const dropXs = sampleDropColumns(observation.held, columns);
        latestAdvice = {
          x: dropXs[choice.col]!,
          signature: key,
          predictedGain: choice.predictedGain,
          value: choice.value,
          thinkMs: Math.round((now() - startedAt) * 10) / 10,
          branches: choice.branches,
          best: choice.best,
          ...(choice.trajectory ? { trajectory: choice.trajectory } : {}),
          ...(choice.afterFruits ? { afterFruits: choice.afterFruits } : {}),
        };
      })
      .catch((error: unknown) => {
        // Forget the key so the same board is evaluated again once the pause after a failure ends.
        if (guard.fail(ticket, error)) {
          requestedKey = "";
        }
      })
      .finally(() => guard.finish(ticket));
  }

  return {
    get modelLoaded() {
      return session !== null;
    },
    get modelFailed() {
      return modelFailed;
    },
    loadModelBytes,
    advise(observation: GameObservation): DropAdvice | null {
      if (!session) {
        return null;
      }
      if (guard.abandonIfHung()) {
        requestedKey = "";
      }
      lastPinned = pinnedBoard.update(observation.fruits);
      lastRestless = findRestlessFruit(observation, lastPinned);
      lastFruitCount = observation.fruits.length;
      if (lastRestless) {
        lastSeenKey = "";
        stableTicks = 0;
        requestedKey = "";
        latestAdvice = null;
        return null;
      }
      bagTracker.observe(observation);
      const key = boardFingerprint(observation);
      if (key === lastSeenKey) {
        stableTicks += 1;
      } else {
        lastSeenKey = key;
        stableTicks = 1;
        latestAdvice = null;
      }
      if (guard.canStart() && stableTicks >= STABLE_TICKS_REQUIRED && key !== requestedKey) {
        evaluateAsync(key, observation);
      }
      return latestAdvice;
    },
    drainEvents: () => guard.drainEvents(),
    status: () => ({
      modelLoaded: session !== null,
      evaluating: guard.isRunning,
      evaluatingMs: Math.round(guard.runningMs),
      stableTicks,
      hasAdvice: latestAdvice !== null,
      calm: lastRestless === null,
      fruitCount: lastFruitCount,
      pinned: lastPinned,
      restless: lastRestless,
    }),
    dispose(): void {
      disposed = true;
      latestAdvice = null;
      session?.dispose();
      session = null;
    },
  };
}
