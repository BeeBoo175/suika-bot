import { describe, expect, it } from "vitest";
import { blendedDrawValue } from "../src/draw-value";

const DRAWS = [{ weight: 0.25 }, { weight: 0.5 }, { weight: 0.25 }];

describe("blended draw value", () => {
  it("is the bag-weighted average without risk aversion", () => {
    expect(blendedDrawValue(DRAWS, [1, 3, 5], 0, 0)).toBeCloseTo(3, 9);
  });

  it("mixes in the worst draw by the risk share", () => {
    expect(blendedDrawValue(DRAWS, [1, 3, 5], 0, 0.5)).toBeCloseTo(2, 9);
    expect(blendedDrawValue(DRAWS, [1, 3, 5], 0, 1)).toBeCloseTo(1, 9);
  });

  it("reads its values from the given offset", () => {
    expect(blendedDrawValue(DRAWS, [9, 9, 9, 2, 4, 6], 3, 0.3)).toBeCloseTo(0.7 * 4 + 0.3 * 2, 9);
  });

  it("matches the Python search's stand-in test (bag [1,0,2,0,1] draws values 1, 3, 5)", () => {
    expect(blendedDrawValue(DRAWS, [1, 3, 5], 0, 0.5)).toBeCloseTo(2.0, 9);
  });

  it("is zero when there is nothing to deal", () => {
    expect(blendedDrawValue([], [], 0, 0.3)).toBe(0);
  });
});
