import { FruitType, SPAWN_Y } from "@suika/core";
import { describe, expect, it } from "vitest";
import {
  chooseColumnInBrowser,
  encodeObservation,
  isBoardCalm,
  nextFruitDraws,
  OBSERVATION_SIZE,
  type OnnxInferenceSession,
} from "../src/onnx-advisor";
import { observation } from "./fixtures";

describe("in-browser ONNX advisor", () => {
  it("encodes fruits bottom-first with held, next, and bag counts", () => {
    const row = encodeObservation(
      [
        { type: FruitType.Cherry, x: 0.1, y: 0.3 },
        { type: FruitType.Orange, x: 0.2, y: 0.39 },
      ],
      FruitType.Grape,
      FruitType.Apple,
      [1, 0, 2, 1, 0],
    );
    expect(row.length).toBe(OBSERVATION_SIZE);
    expect(row[0]).toBe(FruitType.Orange);
    expect(row[3]).toBe(FruitType.Cherry);
    expect(row[192]).toBe(FruitType.Grape);
    expect(row[193]).toBe(FruitType.Apple);
    expect(Array.from(row.slice(194, 199))).toEqual([1, 0, 2, 1, 0]);
  });

  it("weights the next fruit by the bag and draws it out, as the training search does", () => {
    const draws = nextFruitDraws([1, 0, 2, 1, 0]);
    expect(draws.map((draw) => draw.fruit)).toEqual([1, 3, 4]);
    expect(draws.map((draw) => draw.weight)).toEqual([0.25, 0.5, 0.25]);
    expect(draws[1]!.bagAfter).toEqual([1, 0, 1, 1, 0]);
  });

  it("scores an emptied bag as an even draw with the counts left at zero", () => {
    const draws = nextFruitDraws([0, 0, 0, 0, 0]);
    expect(draws).toHaveLength(5);
    for (const draw of draws) {
      expect(draw.weight).toBeCloseTo(0.2);
      expect(draw.bagAfter).toEqual([0, 0, 0, 0, 0]);
    }
  });

  it("picks the highest-logit column directly in 0-ply mode", async () => {
    const session: OnnxInferenceSession = {
      async run(_obs, batch) {
        const logits = new Float32Array(batch * 32);
        logits[19] = 5.0;
        return { logits, values: new Float32Array(batch) };
      },
      dispose() {},
    };
    const obs = observation();
    const choice = await chooseColumnInBrowser(session, obs, 32, 0, [2, 2, 1, 2, 1]);
    expect(choice.col).toBe(19);
    expect(choice.predictedGain).toBe(0);
    expect(choice.branches).toBe(0);
  });

  it("treats falling, rolling, or freshly spawned fruits as not calm", () => {
    const resting = observation();
    expect(isBoardCalm(resting)).toBe(true);

    const falling = {
      fruits: [{ type: FruitType.Cherry, x: 0.12, y: 0.2, motion: { vx: 0, vy: 0.4, angle: 0, angularVelocity: 0 } }],
    };
    expect(isBoardCalm(falling)).toBe(false);

    const spawned = {
      fruits: [{ type: FruitType.Cherry, x: 0.12, y: SPAWN_Y, motion: { vx: 0, vy: 0, angle: 0, angularVelocity: 0 } }],
    };
    expect(isBoardCalm(spawned)).toBe(false);
  });
});
