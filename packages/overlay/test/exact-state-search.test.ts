import RAPIER from "@dimforge/rapier2d-compat";
import { FruitType, sampleDropColumns } from "@suika/core";
import { RealGame, useRapier } from "@suika/engine";
import type { GameObservation } from "@suika/extractor";
import { beforeAll, describe, expect, it } from "vitest";
import { chooseColumnInBrowser, type OnnxInferenceSession } from "../src/onnx-advisor";
import { observation } from "./fixtures";

const COLUMNS = 32;
const BAG = [2, 2, 2, 2, 2];
const CALM_QUIET_STEPS = 30;
const CALM_MAX_STEPS = 420;

function flatSession(): OnnxInferenceSession {
  return {
    async run(_obs, batch) {
      const logits = new Float32Array(batch * COLUMNS);
      for (let b = 0; b < batch; b += 1) {
        for (let c = 0; c < COLUMNS; c += 1) {
          logits[b * COLUMNS + c] = Math.sin(c * 0.9 + b);
        }
      }
      return { logits, values: new Float32Array(batch) };
    },
    dispose() {},
  };
}

function settle(game: RealGame): void {
  let quiet = 0;
  for (let steps = 0; steps < CALM_MAX_STEPS && quiet < CALM_QUIET_STEPS && !game.isDead; steps += 1) {
    game.step();
    quiet = game.isCalm(0.02, 4) ? quiet + 1 : 0;
  }
}

/** A live-looking observation taken from a real game in progress, carrying a real exact copy. */
function liveObservation(drops: number): { observation: GameObservation; state: ReturnType<RealGame["capture"]> } {
  const game = new RealGame();
  const types = [FruitType.Grape, FruitType.Cherry, FruitType.Orange, FruitType.Cherry, FruitType.Strawberry];
  for (let index = 0; index < drops; index += 1) {
    const type = types[index % types.length]!;
    const columns = sampleDropColumns(type, COLUMNS);
    game.drop(type, columns[(index * 11) % COLUMNS]!);
    settle(game);
  }
  const state = game.capture();
  const fruits = game.snapshot().map(({ type, x, y, vx, vy, angle, angularVelocity }) => ({
    type,
    x,
    y,
    motion: { vx, vy, angle, angularVelocity },
  }));
  game.dispose();
  return {
    observation: { ...observation(), fruits, held: FruitType.Grape, next: FruitType.Orange, capture: () => state },
    state,
  };
}

describe("search from an exact world copy", () => {
  beforeAll(async () => {
    await RAPIER.init();
    useRapier(RAPIER);
  });

  it("scores each column by continuing the live world, in one-drop and two-drop search", async () => {
    const { observation: live, state } = liveObservation(14);
    for (const ply2 of [0, 3]) {
      const choice = await chooseColumnInBrowser(flatSession(), live, COLUMNS, 4, BAG, ply2);
      expect(choice.usedExactState).toBe(true);

      const expected = new RealGame(state);
      expected.drop(FruitType.Grape, sampleDropColumns(FruitType.Grape, COLUMNS)[choice.col]!);
      settle(expected);
      expect(choice.predictedGain).toBe(expected.score);
      expected.dispose();
    }
  });

  it("falls back to fruit at rest and still answers when the exact copy cannot be taken", async () => {
    const { observation: live } = liveObservation(14);
    const withoutCopy = {
      ...live,
      capture: () => {
        throw new Error("no world");
      },
    };
    const choice = await chooseColumnInBrowser(flatSession(), withoutCopy, COLUMNS, 4, BAG, 3);
    expect(choice.usedExactState).toBe(false);
    expect(choice.branches).toBeGreaterThan(4);
  });

  it("falls back when the exact copy cannot be restored", async () => {
    const { observation: live } = liveObservation(14);
    const unreadable = { ...live, capture: () => ({ ...liveObservation(3).state, world: new Uint8Array([0]) }) };
    const choice = await chooseColumnInBrowser(flatSession(), unreadable, COLUMNS, 4, BAG, 0);
    expect(choice.usedExactState).toBe(false);
    expect(choice.branches).toBe(4);
  });
});
