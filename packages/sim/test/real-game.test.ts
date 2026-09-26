import { beforeAll, describe, expect, it } from "vitest";
import { FruitType, getFruitSpec } from "@suika/core";
import { RealGame, restingOnFloor } from "@suika/engine";
import { loadEngine } from "../src/load-engine";

const SETTLE_STEPS = 400;

beforeAll(async () => {
  await loadEngine();
});

describe("real engine game", () => {
  it("merges two equal fruit into the next tier and scores it", () => {
    const game = new RealGame([restingOnFloor(FruitType.Cherry, 0.1)]);
    game.drop(FruitType.Cherry, 0.1);
    for (let step = 0; step < SETTLE_STEPS; step++) {
      game.step();
    }
    const tiers = game.snapshot().map((fruit) => fruit.type);
    expect(tiers).toEqual([FruitType.Strawberry]);
    expect(game.score).toBe(getFruitSpec(FruitType.Cherry).score);
    game.dispose();
  });

  it("ends the game once fruit stays above the kill line for longer than the grace period", () => {
    const game = new RealGame([{ ...restingOnFloor(FruitType.Watermelon, 0.15), y: 0 }]);
    for (let step = 0; step < 60; step++) {
      game.step();
    }
    expect(game.isDead).toBe(true);
    game.dispose();
  });
});
