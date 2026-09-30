import { ReplayBoards } from "./replay-boards";
import { BAG_TYPES } from "./fruit-queue";
import {
  FRUIT_FIELDS,
  MAX_FRUITS,
  OBSERVATION_SIZE,
  Probe2Branch,
  StartBoard,
  StepResult,
  SuikaEnv,
} from "./suika-env";

/**
 * The request protocol between the Python learner and one Node worker process, one JSON object
 * per line each way. A worker hosts several games, so one round trip steps all of them. Its first
 * line, before any request, is {"ready": <EnvLayout>}, so the learner never keeps its own copy of
 * the observation layout.
 *
 * reset: {"op":"reset","envs":[0,2],"seeds":[11,12],"starts":[null,{"replay":"x.bin","drop":300}]}
 *   -> {"observations":[[...],[...]],"over":[false,true]}  (one per listed game; a start board
 *      can already be lost once it settles, and such a game must be reset again before it steps)
 * step:  {"op":"step","actions":[3,17,...]}  (one column per game, every game)
 *   -> {"observations":[[...],...],"results":[{"scoreGain":..,"died":..,"drops":..,"fruitCount":..},...]}
 * Any failure answers {"error":"..."} and leaves the games as they were before the request.
 */
export type Start = null | { readonly board: StartBoard } | { readonly replay: string; readonly drop: number };

export interface ResetRequest {
  readonly op: "reset";
  readonly envs: readonly number[];
  readonly seeds: readonly number[];
  readonly starts?: readonly Start[];
}

export interface StepRequest {
  readonly op: "step";
  readonly actions: readonly number[];
}

export interface ProbeRequest {
  readonly op: "probe";
  readonly candidates: readonly (readonly number[])[];
}

export interface Probe2Request {
  readonly op: "probe2";
  readonly branches: readonly (readonly Probe2Branch[])[];
}

export type EnvRequest = ResetRequest | StepRequest | ProbeRequest | Probe2Request;

export type EnvResponse =
  | { readonly observations: number[][]; readonly over: boolean[] }
  | { readonly observations: number[][]; readonly results: StepResult[] }
  | {
      readonly observations: number[][][];
      readonly results: { readonly scoreGain: number; readonly died: boolean; readonly fruitCount: number }[][];
    }
  | {
      readonly observations: number[][][][];
      readonly results: { readonly scoreGain: number; readonly died: boolean; readonly fruitCount: number }[][][];
    }
  | { readonly error: string };

/** What a worker announces when it is ready: its games and how observations are laid out. */
export interface EnvLayout {
  readonly games: number;
  readonly columns: number;
  readonly observationSize: number;
  readonly maxFruits: number;
  readonly fruitFields: number;
  readonly bagTypes: number;
}

export class EnvServer {
  private readonly envs: SuikaEnv[];
  private readonly replays = new ReplayBoards();

  constructor(count: number, columns: number) {
    if (!Number.isInteger(count) || count < 1) {
      throw new Error(`a worker needs at least one game, not ${count}`);
    }
    this.envs = Array.from({ length: count }, () => new SuikaEnv(columns));
  }

  get layout(): EnvLayout {
    return {
      games: this.envs.length,
      columns: this.envs[0]!.columns,
      observationSize: OBSERVATION_SIZE,
      maxFruits: MAX_FRUITS,
      fruitFields: FRUIT_FIELDS,
      bagTypes: BAG_TYPES,
    };
  }

  /** Answers one request line; never throws, so one bad request cannot end the worker. */
  handle(line: string): EnvResponse {
    try {
      const request = JSON.parse(line) as EnvRequest;
      if (request.op === "reset") {
        return this.reset(request);
      }
      if (request.op === "step") {
        return this.step(request);
      }
      if (request.op === "probe") {
        return this.probe(request);
      }
      if (request.op === "probe2") {
        return this.probe2(request);
      }
      return { error: `unknown op ${JSON.stringify((request as { op?: unknown }).op)}` };
    } catch (error) {
      return { error: error instanceof Error ? error.message : String(error) };
    }
  }

  dispose(): void {
    for (const env of this.envs) {
      env.dispose();
    }
  }

  private reset(request: ResetRequest): EnvResponse {
    if (request.seeds.length !== request.envs.length) {
      throw new Error(`reset lists ${request.envs.length} games but ${request.seeds.length} seeds`);
    }
    const starts = request.starts ?? request.envs.map(() => null);
    if (starts.length !== request.envs.length) {
      throw new Error(`reset lists ${request.envs.length} games but ${starts.length} starts`);
    }
    const boards = starts.map((start) => this.startBoard(start));
    const games = request.envs.map((index) => this.env(index));
    const observations = games.map((env, i) => env.reset(request.seeds[i]!, boards[i]!));
    return { observations, over: games.map((env) => env.isOver) };
  }

  private step(request: StepRequest): EnvResponse {
    if (request.actions.length !== this.envs.length) {
      throw new Error(`step needs one action per game (${this.envs.length}), got ${request.actions.length}`);
    }
    // Checked for every game before any steps, so a failed request changes nothing.
    const over = this.envs.flatMap((env, index) => (env.isOver ? [index] : []));
    if (over.length > 0) {
      throw new Error(`games ${over.join(", ")} are over; reset them before stepping`);
    }
    request.actions.forEach((column, index) => this.envs[index]!.checkColumn(column));
    const results = this.envs.map((env, i) => env.step(request.actions[i]!));
    return { observations: this.envs.map((env) => env.observation()), results };
  }

  private probe(request: ProbeRequest): EnvResponse {
    if (request.candidates.length !== this.envs.length) {
      throw new Error(
        `probe needs one candidate list per game (${this.envs.length}), got ${request.candidates.length}`,
      );
    }
    const over = this.envs.flatMap((env, index) => (env.isOver ? [index] : []));
    if (over.length > 0) {
      throw new Error(`games ${over.join(", ")} are over; reset them before probing`);
    }
    const perGame = this.envs.map((env, i) => env.probe(request.candidates[i]!));
    return {
      observations: perGame.map((items) => items.map((item) => item.observation)),
      results: perGame.map((items) =>
        items.map(({ scoreGain, died, fruitCount }) => ({ scoreGain, died, fruitCount })),
      ),
    };
  }

  private probe2(request: Probe2Request): EnvResponse {
    if (request.branches.length !== this.envs.length) {
      throw new Error(
        `probe2 needs one branch list per game (${this.envs.length}), got ${request.branches.length}`,
      );
    }
    const over = this.envs.flatMap((env, index) => (env.isOver ? [index] : []));
    if (over.length > 0) {
      throw new Error(`games ${over.join(", ")} are over; reset them before probing`);
    }
    const perGame = this.envs.map((env, i) => env.probe2(request.branches[i]!));
    return {
      observations: perGame.map((branches) =>
        branches.map((items) => items.map((item) => item.observation)),
      ),
      results: perGame.map((branches) =>
        branches.map((items) =>
          items.map(({ scoreGain, died, fruitCount }) => ({ scoreGain, died, fruitCount })),
        ),
      ),
    };
  }

  private startBoard(start: Start): StartBoard | null {
    if (start === null) {
      return null;
    }
    if ("board" in start) {
      return start.board;
    }
    return this.replays.boardAt(start.replay, start.drop);
  }

  private env(index: number): SuikaEnv {
    const env = this.envs[index];
    if (!env) {
      throw new Error(`no game ${index}; this worker hosts ${this.envs.length}`);
    }
    return env;
  }
}
