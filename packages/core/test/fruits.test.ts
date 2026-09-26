import { describe, expect, it } from "vitest";
import {
  FRUIT_SPECS,
  FruitType,
  getFruitSpec,
  getMergeOutcome,
  LEFT_WALL_INNER_X,
  RIGHT_WALL_INNER_X,
  ValidationError,
} from "../src";

describe("fruit specifications", () => {
  it("grows radius and score along the merge chain", () => {
    const chain = FRUIT_SPECS.slice(FruitType.Cherry - 1, FruitType.Watermelon);
    for (let i = 1; i < chain.length; i++) {
      expect(chain[i]!.radius).toBeGreaterThan(chain[i - 1]!.radius);
      expect(chain[i]!.score).toBeGreaterThan(chain[i - 1]!.score);
    }
    expect(chain[0]!.score).toBe(1);
    expect(chain[chain.length - 1]!.score).toBe(66);
  });

  it("derives radii from sprite width, hitbox fraction and scale", () => {
    expect(getFruitSpec(FruitType.Cherry).radius).toBeCloseTo(0.00967, 5);
    expect(getFruitSpec(FruitType.Watermelon).radius).toBeCloseTo(0.07652, 5);
  });

  it("fits the largest fruit inside the container", () => {
    const watermelonDiameter = 2 * getFruitSpec(FruitType.Watermelon).radius;
    expect(watermelonDiameter).toBeLessThan(RIGHT_WALL_INNER_X - LEFT_WALL_INNER_X);
  });

  it("rejects unknown fruit types", () => {
    expect(() => getFruitSpec(0)).toThrow(ValidationError);
    expect(() => getFruitSpec(24)).toThrow(ValidationError);
    expect(() => getFruitSpec(1.5)).toThrow(ValidationError);
  });
});

describe("merge rules", () => {
  it("promotes a regular fruit to the next type and scores its own value", () => {
    expect(getMergeOutcome(FruitType.Grape)).toEqual({ output: FruitType.Orange, score: 6 });
  });

  it("turns two watermelons into a blueberry worth 66", () => {
    expect(getMergeOutcome(FruitType.Watermelon)).toEqual({
      output: FruitType.Blueberry,
      score: 66,
    });
  });

  it("makes rotten pairs vanish without score", () => {
    expect(getMergeOutcome(FruitType.RottenApple)).toEqual({ output: null, score: 0 });
  });

  it("never merges blueberries", () => {
    expect(getMergeOutcome(FruitType.Blueberry)).toBeNull();
  });
});
