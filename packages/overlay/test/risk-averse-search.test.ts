import RAPIER from "@dimforge/rapier2d-compat";
import { useRapier } from "@suika/engine";
import { beforeAll, describe, expect, it } from "vitest";
import { chooseColumnInBrowser, OBSERVATION_SIZE, type OnnxInferenceSession } from "../src/onnx-advisor";
import { observation } from "./fixtures";

const COLUMNS = 32;
const HELD_NEXT_INDEX = 64 * 3 + 1;

/** A model whose value is the type of the fruit dealt next, so each fruit the bag can still deal gives a different value. */
function nextFruitSession(): OnnxInferenceSession {
  return {
    async run(obs, batch) {
      const logits = new Float32Array(batch * COLUMNS);
      const values = new Float32Array(batch);
      for (let b = 0; b < batch; b += 1) {
        values[b] = obs[b * OBSERVATION_SIZE + HELD_NEXT_INDEX]!;
        for (let c = 0; c < COLUMNS; c += 1) {
          logits[b * COLUMNS + c] = Math.sin(c * 0.7);
        }
      }
      return { logits, values };
    },
    dispose() {},
  };
}

describe("risk-averse search", () => {
  beforeAll(async () => {
    await RAPIER.init();
    useRapier(RAPIER);
  });

  it("lowers a move's value toward the worst fruit the bag can still deal", async () => {
    const board = observation();
    const bag = [1, 0, 2, 0, 1];
    const plain = await chooseColumnInBrowser(nextFruitSession(), board, COLUMNS, 3, bag, 0, 0);
    const cautious = await chooseColumnInBrowser(nextFruitSession(), board, COLUMNS, 3, bag, 0, 0.5);

    expect(plain.value).toBeCloseTo(3, 5);
    expect(cautious.value).toBeCloseTo(2, 5);
  });

  it("applies the same mixing to the second drop's leaf values", async () => {
    const board = observation();
    const bag = [1, 0, 2, 0, 1];
    const plain = await chooseColumnInBrowser(nextFruitSession(), board, COLUMNS, 3, bag, 2, 0);
    const worstOnly = await chooseColumnInBrowser(nextFruitSession(), board, COLUMNS, 3, bag, 2, 1);

    expect(worstOnly.value).toBeLessThan(plain.value);
    expect(worstOnly.value).toBeCloseTo(1, 5);
  });
});
