import { FruitType, sampleDropColumns, SPAWN_Y } from "@suika/core";
import { atRest, RealGame } from "@suika/engine";
import type { GameObservation } from "@suika/extractor";
import { BAG_TYPES, BagTracker } from "./bag-tracker";
import type { DropAdvice, DropAdvisor, DropCandidateSummary, DropTrajectory, WorldPoint } from "./drop-advisor";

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
const STABLE_TICKS_REQUIRED = 3;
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
const DEFAULT_ORT_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

export interface OnnxInferenceSession {
  run(observation: Float32Array, batch: number): Promise<{ logits: Float32Array; values: Float32Array }>;
  dispose(): void;
}

export interface OnnxAdvisorOptions {
  /** Number of top policy columns to verify with in-browser Rapier 1-ply lookahead (0 = pure 0-ply). */
  readonly searchTopK?: number;
  readonly columns?: number;
  /** Optional URL to auto-fetch a .onnx model file (used in dev mode). */
  readonly modelUrl?: string;
  /** Optional base URL for onnxruntime-web .wasm assets; defaults to jsDelivr CDN. */
  readonly wasmPaths?: string;
  /** Injected session factory for unit tests. */
  readonly createSession?: (bytes: Uint8Array) => Promise<OnnxInferenceSession>;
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

/** True only when no fruit is freshly released or still falling/rolling across the board. */
export function isBoardCalm(observation: Pick<GameObservation, "fruits">): boolean {
  for (const fruit of observation.fruits) {
    if (fruit.y <= SPAWN_Y + SPAWN_RELEASE_BAND) {
      return false;
    }
    const speed = Math.hypot(fruit.motion.vx, fruit.motion.vy);
    if (speed >= LIVE_CALM_LINEAR_LIMIT || Math.abs(fruit.motion.angularVelocity) >= LIVE_CALM_ANGULAR_LIMIT) {
      return false;
    }
  }
  return true;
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
  readonly trajectory?: DropTrajectory;
}

/**
 * Picks the best column for `observation` using the loaded ONNX session and optional in-browser
 * 1-ply Rapier physics lookahead over the top-K policy columns.
 */
export async function chooseColumnInBrowser(
  session: OnnxInferenceSession,
  observation: GameObservation,
  columns: number,
  searchTopK: number,
  bag: readonly number[],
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
  const baseRest = atRest(observation.fruits);

  interface CandidateSim {
    readonly col: number;
    readonly dead: boolean;
    readonly scoreGain: number;
    readonly fruitCount: number;
    readonly afterFruits: readonly { readonly type: number; readonly x: number; readonly y: number }[];
    readonly trajectory: DropTrajectory;
  }

  const sims: CandidateSim[] = [];
  for (const col of candidates) {
    const sim = new RealGame(baseRest);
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
      ...(sims[0] ? { trajectory: sims[0].trajectory } : {}),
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

  const ranked: {
    readonly col: number;
    readonly x: number;
    readonly score: number;
    readonly value: number;
    readonly gain: number;
    readonly trajectory: DropTrajectory;
  }[] = [];
  for (let idx = 0; idx < aliveIndices.length; idx += 1) {
    const sim = sims[aliveIndices[idx]!]!;
    let expectedVal = 0;
    draws.forEach((draw, drawIndex) => {
      expectedVal += draw.weight * values[idx * draws.length + drawIndex]!;
    });
    const clutter = Math.max(sim.fruitCount - CLUTTER_THRESHOLD, 0) * CLUTTER_PENALTY;
    const stepReward = (1.0 + SCORE_WEIGHT * sim.scoreGain - clutter) * REWARD_SCALE;
    const total = stepReward + DISCOUNT * expectedVal + PRIOR_WEIGHT * logProbs[sim.col]!;
    ranked.push({
      col: sim.col,
      x: dropXs[sim.col]!,
      score: total,
      value: expectedVal,
      gain: sim.scoreGain,
      trajectory: sim.trajectory,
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
    trajectory: winner.trajectory,
  };
}

/**
 * 100% in-browser DropAdvisor backed by ONNX Runtime Web (WebGPU/WASM) and suika.world's own
 * Rapier physics engine. Zero Python server or external backend required.
 */
export function createOnnxDropAdvisor(options: OnnxAdvisorOptions = {}): OnnxDropAdvisor {
  const columns = options.columns ?? DEFAULT_COLUMNS;
  const searchTopK = options.searchTopK ?? 8;
  const wasmPaths = options.wasmPaths ?? DEFAULT_ORT_CDN;
  const buildSession = options.createSession ?? ((bytes: Uint8Array) => createOrtSession(bytes, wasmPaths));

  let session: OnnxInferenceSession | null = null;
  let disposed = false;
  let lastSeenKey = "";
  let stableTicks = 0;
  let requestedKey = "";
  let inFlight = false;
  let latestAdvice: DropAdvice | null = null;
  const bagTracker = new BagTracker();

  async function loadModelBytes(bytes: Uint8Array): Promise<void> {
    const nextSession = await buildSession(bytes);
    if (disposed) {
      nextSession.dispose();
      return;
    }
    session?.dispose();
    session = nextSession;
    requestedKey = "";
    latestAdvice = null;
  }

  if (options.modelUrl) {
    void window
      .fetch(options.modelUrl)
      .then((response) => (response.ok ? response.arrayBuffer() : null))
      .then((buffer) => {
        if (buffer && !disposed) {
          return loadModelBytes(new Uint8Array(buffer));
        }
        return undefined;
      })
      .catch(() => undefined);
  }

  function evaluateAsync(key: string, observation: GameObservation): void {
    const active = session;
    if (!active) {
      return;
    }
    inFlight = true;
    requestedKey = key;
    const startedAt = window.performance.now();
    void chooseColumnInBrowser(active, observation, columns, searchTopK, bagTracker.remaining())
      .then((choice) => {
        if (disposed || key !== requestedKey) {
          return;
        }
        const dropXs = sampleDropColumns(observation.held, columns);
        latestAdvice = {
          x: dropXs[choice.col]!,
          signature: key,
          predictedGain: choice.predictedGain,
          value: choice.value,
          thinkMs: Math.round((window.performance.now() - startedAt) * 10) / 10,
          branches: choice.branches,
          best: choice.best,
          ...(choice.trajectory ? { trajectory: choice.trajectory } : {}),
        };
      })
      .catch(() => undefined)
      .finally(() => {
        inFlight = false;
      });
  }

  return {
    get modelLoaded() {
      return session !== null;
    },
    loadModelBytes,
    advise(observation: GameObservation): DropAdvice | null {
      if (!session) {
        return null;
      }
      if (!isBoardCalm(observation)) {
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
      if (!inFlight && stableTicks >= STABLE_TICKS_REQUIRED && key !== requestedKey) {
        evaluateAsync(key, observation);
      }
      return latestAdvice;
    },
    dispose(): void {
      disposed = true;
      latestAdvice = null;
      session?.dispose();
      session = null;
    },
  };
}
