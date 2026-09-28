import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { beforeAll, describe, expect, it } from "vitest";
import { FruitType, getDropRange } from "@suika/core";
import { bagRemainingAfterNext, expertExamples } from "../src/expert-examples";
import { loadEngine } from "../src/load-engine";
import { decodeReplay, ReplayDrop } from "../src/replay-format";
import { FRUIT_FIELDS, MAX_FRUITS, nearestColumn } from "../src/suika-env";

const COLUMNS = 32;
const TAIL = MAX_FRUITS * FRUIT_FIELDS;

function recordedDrops(): readonly ReplayDrop[] {
  const [drops] = [...decodeReplay(readFileSync(resolve(__dirname, "fixtures/top-game-30732.bin"))).boards.values()];
  return drops!;
}

beforeAll(async () => {
  await loadEngine();
});

describe("bag counts from recorded drops", () => {
  const drop = (type: number): ReplayDrop => ({ tick: 0, type, x: 0.1 });
  const bag = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 3, 3, 3].map(drop);

  it("counts what the next fruit's bag still holds", () => {
    expect(bagRemainingAfterNext(bag, 0)).toEqual([1, 1, 2, 2, 2]);
    expect(bagRemainingAfterNext(bag, 8)).toEqual([0, 0, 0, 0, 0]);
    expect(bagRemainingAfterNext(bag, 9)).toEqual([2, 2, 1, 2, 2]);
  });

  it("rejects a bag dealing a fruit three times", () => {
    expect(bagRemainingAfterNext(bag, 10)).toEqual([2, 2, 0, 2, 2]);
    expect(() => bagRemainingAfterNext(bag, 11)).toThrow(/bag/);
  });
});

describe("nearest column", () => {
  it("maps the drop range's ends to the first and last column and clamps beyond them", () => {
    const [minX, maxX] = getDropRange(FruitType.Grape);
    expect(nearestColumn(FruitType.Grape, minX, COLUMNS)).toBe(0);
    expect(nearestColumn(FruitType.Grape, maxX, COLUMNS)).toBe(COLUMNS - 1);
    expect(nearestColumn(FruitType.Grape, maxX + 1, COLUMNS)).toBe(COLUMNS - 1);
    expect(nearestColumn(FruitType.Grape, minX + ((maxX - minX) * 8) / (COLUMNS - 1), COLUMNS)).toBe(8);
  });
});

describe("expert examples", () => {
  it("encodes each recorded drop with the held and next fruit as the player saw them", () => {
    const drops = recordedDrops().slice(0, 120);
    const examples = expertExamples(drops, COLUMNS);
    expect(examples).toHaveLength(drops.length - 1);
    const first = examples[0]!;
    expect(first.observation.slice(0, TAIL).every((value) => value === 0)).toBe(true);
    expect(first.observation[TAIL]).toBe(drops[0]!.type);
    expect(first.observation[TAIL + 1]).toBe(drops[1]!.type);
    const later = examples[100]!;
    expect(later.drop).toBe(100);
    expect(later.observation[0]).toBeGreaterThan(0);
    expect(later.column).toBe(nearestColumn(drops[100]!.type, drops[100]!.x, COLUMNS));
  });
});
