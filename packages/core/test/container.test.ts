import { describe, expect, it } from "vitest";
import { FLOOR_TOP_Y, floorRestingY, FruitType, getDropRange, getFruitSpec, sampleDropColumns } from "../src";

describe("drop columns", () => {
  it("never samples a column outside the legal drop range, for any count", () => {
    for (let type = FruitType.Cherry; type <= FruitType.Persimmon; type++) {
      const [minX, maxX] = getDropRange(type);
      for (let count = 1; count <= 60; count++) {
        for (const x of sampleDropColumns(type, count)) {
          expect(x).toBeGreaterThanOrEqual(minX);
          expect(x).toBeLessThanOrEqual(maxX);
        }
      }
    }
  });

  it("spans the legal drop range inclusively", () => {
    const columns = sampleDropColumns(FruitType.Orange, 9);
    const [minX, maxX] = getDropRange(FruitType.Orange);
    expect(columns).toHaveLength(9);
    expect(columns[0]).toBeCloseTo(minX, 10);
    expect(columns[8]).toBeCloseTo(maxX, 10);
  });

  it("keeps bigger fruit further from the walls", () => {
    const [cherryMin] = getDropRange(FruitType.Cherry);
    const [persimmonMin] = getDropRange(FruitType.Persimmon);
    expect(persimmonMin).toBeGreaterThan(cherryMin);
  });
});

describe("floor resting height", () => {
  it("puts the fruit's lowest point on the floor", () => {
    const radius = getFruitSpec(FruitType.Watermelon).radius;
    expect(floorRestingY(FruitType.Watermelon) + radius).toBeCloseTo(FLOOR_TOP_Y, 12);
  });
});
