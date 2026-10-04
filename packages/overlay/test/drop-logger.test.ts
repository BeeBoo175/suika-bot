import { FruitType } from "@suika/core";
import { describe, expect, it } from "vitest";
import { DropLogger } from "../src/drop-logger";
import { observation } from "./fixtures";

describe("drop logger", () => {
  it("pairs each advised turn with its settled score gain, pile, and autoplay timing", () => {
    const logger = new DropLogger();
    logger.reset("20261120-193000");

    const turn1 = {
      ...observation([{ type: FruitType.Grape, x: 0.12, y: 0.38 }]),
      held: FruitType.Grape,
      next: FruitType.Orange,
      score: 100,
    };
    const first = logger.observeAdvice(
      turn1,
      { x: 0.12, signature: "sig-1", predictedGain: 6, value: 8.1234, thinkMs: 42.5, branches: 8 },
      1_000,
    );
    expect(first).toBeNull();
    logger.recordAutoDrop(0.12, 1_300);

    const turn2 = {
      ...observation([{ type: FruitType.Orange, x: 0.12, y: 0.37 }]),
      held: FruitType.Orange,
      next: FruitType.Cherry,
      score: 106,
    };
    const entry = logger.observeAdvice(turn2, { x: 0.18, signature: "sig-2", predictedGain: 10 }, 2_500);
    expect(entry).not.toBeNull();
    expect(entry!.id).toBe(1);
    expect(entry!.game).toBe("20261120-193000");
    expect(entry!.held).toBe("Grape");
    expect(entry!.next).toBe("Orange");
    expect(entry!.predictedGain).toBe(6);
    expect(entry!.actualGain).toBe(6);
    expect(entry!.value).toBe(8.123);
    expect(entry!.thinkMs).toBe(42.5);
    expect(entry!.branches).toBe(8);
    expect(entry!.pile).toEqual({ total: 1, byType: { Grape: 1 } });
    expect(entry!.pileAfter).toEqual({ total: 1, byType: { Orange: 1 } });
    expect(entry!.auto).toBe(true);
    expect(entry!.droppedX).toBe(0.12);
    expect(entry!.timing).toEqual({ dropAfterAdviceMs: 300, nextAdviceAfterDropMs: 1200 });
  });

  it("flushes the final pending turn on game over and resets ids on a new game", () => {
    const logger = new DropLogger();
    logger.reset("game-a");
    const obs = { ...observation(), held: FruitType.Cherry, next: FruitType.Strawberry, score: 50 };
    logger.observeAdvice(obs, { x: 0.15, signature: "sig-final", predictedGain: 0 }, 5_000);
    const flushed = logger.finish({ ...observation(), score: 51 }, 6_000);
    expect(flushed?.id).toBe(1);
    expect(flushed?.actualGain).toBe(1);
    expect(logger.finish(obs, 6_500)).toBeNull();

    logger.reset("game-b");
    logger.observeAdvice(obs, { x: 0.1, signature: "sig-new", predictedGain: 3 }, 7_000);
    const nextGame = logger.finish(obs, 8_000);
    expect(nextGame?.id).toBe(1);
    expect(nextGame?.game).toBe("game-b");
  });

  it("updates the pending turn in place instead of logging duplicate auto:false revisions", () => {
    const logger = new DropLogger();
    logger.reset("game-rev");
    const obs = { ...observation(), held: FruitType.Strawberry, score: 230 };
    expect(logger.observeAdvice(obs, { x: 0.2, signature: "sig-a", predictedGain: 3 }, 1_000)).toBeNull();
    expect(logger.observeAdvice(obs, { x: 0.22, signature: "sig-b", predictedGain: 3 }, 1_200)).toBeNull();
    logger.recordAutoDrop(0.22, 1_500);
    const nextObs = { ...observation(), held: FruitType.Cherry, score: 233 };
    const entry = logger.observeAdvice(nextObs, { x: 0.1, signature: "sig-c", predictedGain: 0 }, 2_800);
    expect(entry?.id).toBe(1);
    expect(entry?.x).toBe(0.22);
    expect(entry?.auto).toBe(true);
    expect(entry?.actualGain).toBe(3);
  });
});
