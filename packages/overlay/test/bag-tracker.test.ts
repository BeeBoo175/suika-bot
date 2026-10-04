import { FruitType } from "@suika/core";
import { describe, expect, it } from "vitest";
import { BAG_SIZE, BagTracker } from "../src/bag-tracker";

const FULL_BAG = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5];

/** Deals `bags` shuffled bags with a fixed-seed generator, the way the game deals its fruit. */
function dealSequence(bags: number, seed: number): number[] {
  let state = seed >>> 0;
  const random = () => {
    state = (Math.imul(state, 1_664_525) + 1_013_904_223) >>> 0;
    return state / 4_294_967_296;
  };
  const sequence: number[] = [];
  for (let bag = 0; bag < bags; bag += 1) {
    const shuffled = [...FULL_BAG];
    for (let i = shuffled.length - 1; i > 0; i -= 1) {
      const j = Math.floor(random() * (i + 1));
      [shuffled[i], shuffled[j]] = [shuffled[j]!, shuffled[i]!];
    }
    sequence.push(...shuffled);
  }
  return sequence;
}

/** The same count training reports: the current bag after the fruit at `nextIndex` was dealt. */
function expectedRemaining(sequence: readonly number[], nextIndex: number): number[] {
  const bagStart = Math.floor(nextIndex / BAG_SIZE) * BAG_SIZE;
  const left = [2, 2, 2, 2, 2];
  for (let position = bagStart; position <= nextIndex; position += 1) {
    left[sequence[position]! - 1]! -= 1;
  }
  return left;
}

/** A settled board for turn `turn`: its fruit mix differs from every other turn's. */
function turnView(sequence: readonly number[], turn: number) {
  const fruits = Array.from({ length: turn }, () => ({ type: FruitType.Cherry }));
  return { fruits, held: sequence[turn]! as FruitType, next: sequence[turn + 1]! as FruitType };
}

describe("bag tracker", () => {
  it("matches the training bag counts on every turn of a game watched from its start", () => {
    const sequence = dealSequence(6, 11);
    const tracker = new BagTracker();
    for (let turn = 0; turn < sequence.length - 1; turn += 1) {
      tracker.observe(turnView(sequence, turn));
      expect(tracker.pinned).toBe(true);
      expect(tracker.remaining()).toEqual(expectedRemaining(sequence, turn + 1));
    }
  });

  it("counts a settled board seen again as the same turn, not a new deal", () => {
    const sequence = dealSequence(1, 5);
    const tracker = new BagTracker();
    tracker.observe(turnView(sequence, 0));
    tracker.observe(turnView(sequence, 1));
    tracker.observe(turnView(sequence, 1));
    expect(tracker.remaining()).toEqual(expectedRemaining(sequence, 2));
  });

  it("averages over possible bag positions mid-game, then pins the position from the deals", () => {
    const sequence = dealSequence(40, 3);
    const firstTurn = 37;
    const tracker = new BagTracker();
    tracker.observe(turnView(sequence, firstTurn));
    expect(tracker.pinned).toBe(false);
    const unknownTotal = tracker.remaining().reduce((sum, count) => sum + count, 0);
    expect(unknownTotal).toBeGreaterThan(0);
    expect(unknownTotal).toBeLessThan(BAG_SIZE);

    for (let turn = firstTurn + 1; turn < sequence.length - 1; turn += 1) {
      tracker.observe(turnView(sequence, turn));
    }
    expect(tracker.pinned).toBe(true);
    expect(tracker.remaining()).toEqual(expectedRemaining(sequence, sequence.length - 1));
  });

  it("starts over when the held fruit is not the one dealt as next", () => {
    const sequence = dealSequence(2, 9);
    const tracker = new BagTracker();
    tracker.observe(turnView(sequence, 0));
    tracker.observe(turnView(sequence, 1));
    const wrongHeld = sequence[2] === 1 ? 2 : 1;
    tracker.observe({ ...turnView(sequence, 2), held: wrongHeld as FruitType });
    expect(tracker.pinned).toBe(false);
  });
});
