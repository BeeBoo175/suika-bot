import { resolve } from "node:path";
import { beforeAll, describe, expect, it } from "vitest";
import { floorRestingY, FruitType } from "@suika/core";
import { EnvServer } from "../src/env-server";
import { BAG_TYPES, FruitQueue } from "../src/fruit-queue";
import { loadEngine } from "../src/load-engine";
import { FRUIT_FIELDS, MAX_FRUITS, OBSERVATION_SIZE, SuikaEnv } from "../src/suika-env";

const COLUMNS = 16;
const TAIL = MAX_FRUITS * FRUIT_FIELDS;
const REPLAY_PATH = resolve(__dirname, "fixtures/top-game-30732.bin");

beforeAll(async () => {
  await loadEngine();
});

describe("fruit queue", () => {
  it("deals two of each small fruit per bag and counts down what the bag has left", () => {
    const queue = new FruitQueue(7);
    const dealt = Array.from({ length: 10 }, () => queue.next());
    expect([...dealt].sort()).toEqual([1, 1, 2, 2, 3, 3, 4, 4, 5, 5]);
    expect(queue.remaining()).toEqual(new Array(BAG_TYPES).fill(0));
    const first = queue.next();
    const left = queue.remaining();
    expect(left.reduce((sum, count) => sum + count, 0)).toBe(9);
    expect(left[first - 1]).toBe(1);
  });

  it("repeats the same fruit for the same seed", () => {
    const deal = (seed: number) => {
      const queue = new FruitQueue(seed);
      return Array.from({ length: 30 }, () => queue.next());
    };
    expect(deal(3)).toEqual(deal(3));
    expect(deal(3)).not.toEqual(deal(4));
  });
});

describe("game environment", () => {
  it("encodes an empty container with the held and next fruit and the bag's remaining counts", () => {
    const env = new SuikaEnv(COLUMNS);
    const observation = env.reset(5);
    expect(observation).toHaveLength(OBSERVATION_SIZE);
    expect(observation.slice(0, TAIL).every((value) => value === 0)).toBe(true);
    expect(observation[TAIL]).toBeGreaterThanOrEqual(FruitType.Cherry);
    expect(observation.slice(TAIL + 2).reduce((sum, count) => sum + count, 0)).toBe(8);
    env.dispose();
  });

  it("plays the same game for the same seed and columns, and counts drops", () => {
    const play = () => {
      const env = new SuikaEnv(COLUMNS);
      env.reset(11);
      const results = [3, 9, 3, 12, 0, 15].map((column) => env.step(column));
      const observation = env.observation();
      env.dispose();
      return { results, observation };
    };
    const first = play();
    expect(first).toEqual(play());
    expect(first.results.map((result) => result.drops)).toEqual([1, 2, 3, 4, 5, 6]);
    expect(first.observation[0]).not.toBe(0);
  });

  it("starts from a given board at rest, bottom fruit first", () => {
    const env = new SuikaEnv(COLUMNS);
    const observation = env.reset(1, [
      { type: FruitType.Grape, x: 0.08, y: floorRestingY(FruitType.Grape) },
      { type: FruitType.Apple, x: 0.2, y: floorRestingY(FruitType.Apple) },
    ]);
    expect(observation[0]).toBe(FruitType.Grape);
    expect(observation[FRUIT_FIELDS]).toBe(FruitType.Apple);
    env.dispose();
  });

  it("rejects columns it does not offer and steps after the game is over", () => {
    const env = new SuikaEnv(COLUMNS);
    env.reset(2);
    expect(() => env.step(COLUMNS)).toThrow(/column/);
    expect(() => env.step(1.5)).toThrow(/column/);
    env.reset(2, [{ type: FruitType.Watermelon, x: 0.15, y: 0 }]);
    expect(env.isOver).toBe(true);
    expect(() => env.step(0)).toThrow(/over/);
    env.dispose();
  });
});

describe("worker protocol", () => {
  it("resets listed games, steps every game in one round trip and reports each result", () => {
    const server = new EnvServer(2, COLUMNS);
    expect(server.layout).toMatchObject({ games: 2, columns: COLUMNS, observationSize: OBSERVATION_SIZE });
    const reset = server.handle(JSON.stringify({ op: "reset", envs: [0, 1], seeds: [1, 2] }));
    expect("observations" in reset && reset.observations).toHaveLength(2);
    const step = server.handle(JSON.stringify({ op: "step", actions: [0, 15] }));
    expect("results" in step && step.results.map((result) => ("drops" in result ? result.drops : -1))).toEqual([1, 1]);
    server.dispose();
  });

  it("answers a bad request with an error and changes no game", () => {
    const server = new EnvServer(2, COLUMNS);
    server.handle(JSON.stringify({ op: "reset", envs: [0, 1], seeds: [1, 2] }));
    const wrong = server.handle(JSON.stringify({ op: "step", actions: [0, 99] }));
    expect(wrong).toEqual({ error: expect.stringContaining("column") });
    const ok = server.handle(JSON.stringify({ op: "step", actions: [0, 1] }));
    expect("results" in ok && ok.results.map((result) => ("drops" in result ? result.drops : -1))).toEqual([1, 1]);
    expect(server.handle("not json")).toEqual({ error: expect.any(String) });
    expect(server.handle(JSON.stringify({ op: "dance" }))).toEqual({ error: expect.stringContaining("dance") });
    server.dispose();
  });

  it("reports games whose start board is already lost once it settles", () => {
    const server = new EnvServer(2, COLUMNS);
    const lost = [{ type: FruitType.Watermelon, x: 0.15, y: 0 }];
    const reset = server.handle(
      JSON.stringify({ op: "reset", envs: [0, 1], seeds: [1, 2], starts: [{ board: lost }, null] }),
    );
    expect("over" in reset && reset.over).toEqual([true, false]);
    server.dispose();
  });

  it("starts a game from a recorded game's board after a number of drops", () => {
    const server = new EnvServer(1, COLUMNS);
    const reset = server.handle(
      JSON.stringify({ op: "reset", envs: [0], seeds: [1], starts: [{ replay: REPLAY_PATH, drop: 40 }] }),
    );
    expect("observations" in reset).toBe(true);
    const observation = (reset as { observations: number[][] }).observations[0]!;
    expect(observation[0]).toBeGreaterThan(0);
    server.dispose();
  });
});
