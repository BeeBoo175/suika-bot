import { describe, expect, it } from "vitest";
import { compareBoards, DIVERGENT_ERROR } from "../src/board-compare";

describe("board comparison", () => {
  it("reports no error for identical boards", () => {
    const board = [
      { type: 1, x: 0.1, y: 0.4 },
      { type: 3, x: 0.2, y: 0.38 },
    ];
    const result = compareBoards(board, board);
    expect(result).toEqual({
      predictedCount: 2,
      actualCount: 2,
      matched: 2,
      meanError: 0,
      maxError: 0,
      divergent: false,
    });
  });

  it("pairs same-type fruit by nearest position, not by list order", () => {
    const predicted = [
      { type: 1, x: 0.1, y: 0.4 },
      { type: 1, x: 0.2, y: 0.4 },
    ];
    const actual = [
      { type: 1, x: 0.2012, y: 0.4 },
      { type: 1, x: 0.1, y: 0.4 },
    ];
    const result = compareBoards(predicted, actual);
    expect(result.matched).toBe(2);
    expect(result.maxError).toBeCloseTo(0.0012, 6);
    expect(result.meanError).toBeCloseTo(0.0006, 6);
    expect(result.divergent).toBe(false);
  });

  it("flags a board whose fruit count differs, such as a predicted merge that did not happen", () => {
    const predicted = [{ type: 2, x: 0.15, y: 0.4 }];
    const actual = [
      { type: 1, x: 0.14, y: 0.4 },
      { type: 1, x: 0.16, y: 0.4 },
    ];
    const result = compareBoards(predicted, actual);
    expect(result.predictedCount).toBe(1);
    expect(result.actualCount).toBe(2);
    expect(result.matched).toBe(0);
    expect(result.divergent).toBe(true);
  });

  it("flags a fruit that settled further from its prediction than the threshold", () => {
    const predicted = [{ type: 4, x: 0.1, y: 0.4 }];
    const actual = [{ type: 4, x: 0.1 + DIVERGENT_ERROR * 2, y: 0.4 }];
    const result = compareBoards(predicted, actual);
    expect(result.maxError).toBeCloseTo(DIVERGENT_ERROR * 2, 9);
    expect(result.divergent).toBe(true);
  });

  it("accepts two empty boards", () => {
    expect(compareBoards([], [])).toEqual({
      predictedCount: 0,
      actualCount: 0,
      matched: 0,
      meanError: 0,
      maxError: 0,
      divergent: false,
    });
  });
});
