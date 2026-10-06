import RAPIER from "@dimforge/rapier2d-compat";
import { beforeAll, describe, expect, it } from "vitest";
import { FruitType, getDropRange } from "@suika/core";
import { RealGame, useRapier } from "../src";

const STEPS_BETWEEN_DROPS = 72;
const TOTAL_DROPS = 60;
const CAPTURE_AFTER_DROPS = 25;

beforeAll(async () => {
  await RAPIER.init();
  useRapier(RAPIER);
});

/** A fixed pseudo-random drop sequence, so every run and every copy sees the same inputs. */
function scriptedDrop(index: number): { type: FruitType; x: number } {
  const type = (1 + ((index * 7) % 5)) as FruitType;
  const [minX, maxX] = getDropRange(type);
  const fraction = ((index * 2654435761) % 1000) / 1000;
  return { type, x: minX + (maxX - minX) * fraction };
}

function playDrops(game: RealGame, from: number, to: number): void {
  for (let index = from; index < to; index++) {
    const { type, x } = scriptedDrop(index);
    game.drop(type, x);
    for (let step = 0; step < STEPS_BETWEEN_DROPS; step++) {
      game.step();
    }
  }
}

describe("exact game state", () => {
  it("refuses a snapshot that cannot be read instead of building a broken game", () => {
    const unreadable = {
      world: new Uint8Array([0]),
      fruitTypes: [],
      floorHandle: 0,
      fallingHandle: null,
      overflowTicks: 0,
    };
    expect(() => new RealGame(unreadable)).toThrow("could not be restored");
  });

  it("continues bit for bit after a restore, through merges and bounces", () => {
    const original = new RealGame();
    playDrops(original, 0, CAPTURE_AFTER_DROPS);
    const copy = new RealGame(original.capture());

    playDrops(original, CAPTURE_AFTER_DROPS, TOTAL_DROPS);
    playDrops(copy, CAPTURE_AFTER_DROPS, TOTAL_DROPS);

    expect(copy.snapshot()).toEqual(original.snapshot());
    expect(original.score).toBeGreaterThan(0);
    original.dispose();
    copy.dispose();
  });

  it("tracks the same score gain from the capture point", () => {
    const original = new RealGame();
    playDrops(original, 0, CAPTURE_AFTER_DROPS);
    const scoreAtCapture = original.score;
    const copy = new RealGame(original.capture());

    playDrops(original, CAPTURE_AFTER_DROPS, TOTAL_DROPS);
    playDrops(copy, CAPTURE_AFTER_DROPS, TOTAL_DROPS);

    expect(copy.score).toBe(original.score - scoreAtCapture);
    original.dispose();
    copy.dispose();
  });

  it("keeps following a fruit that is still falling when the copy is taken", () => {
    const original = new RealGame();
    original.drop(FruitType.Grape, 0.15);
    for (let step = 0; step < 6; step++) {
      original.step();
    }
    expect(original.hasFallingFruit).toBe(true);
    const copy = new RealGame(original.capture());
    expect(copy.hasFallingFruit).toBe(true);

    let landedAtStep = -1;
    let copyLandedAtStep = -1;
    for (let step = 0; step < 200; step++) {
      original.step();
      copy.step();
      if (landedAtStep < 0 && !original.hasFallingFruit) {
        landedAtStep = step;
      }
      if (copyLandedAtStep < 0 && !copy.hasFallingFruit) {
        copyLandedAtStep = step;
      }
    }
    expect(landedAtStep).toBeGreaterThan(0);
    expect(copyLandedAtStep).toBe(landedAtStep);
    expect(copy.snapshot()).toEqual(original.snapshot());
    original.dispose();
    copy.dispose();
  });

  it("carries the kill-line counter so a copy dies on the same step", () => {
    const tall = { type: FruitType.Watermelon, x: 0.15, y: 0, vx: 0, vy: 0, angle: 0, angularVelocity: 0 };
    const original = new RealGame([tall]);
    for (let step = 0; step < 20; step++) {
      original.step();
    }
    expect(original.isDead).toBe(false);
    const copy = new RealGame(original.capture());
    let diedAt = -1;
    let copyDiedAt = -1;
    for (let step = 0; step < 40; step++) {
      original.step();
      copy.step();
      if (diedAt < 0 && original.isDead) {
        diedAt = step;
      }
      if (copyDiedAt < 0 && copy.isDead) {
        copyDiedAt = step;
      }
    }
    expect(diedAt).toBeGreaterThanOrEqual(0);
    expect(copyDiedAt).toBe(diedAt);
    original.dispose();
    copy.dispose();
  });
});
