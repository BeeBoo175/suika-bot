import { performance } from "node:perf_hooks";
import RAPIER from "@dimforge/rapier2d-compat";
import { FruitType, SPAWN_Y } from "@suika/core";
import { useRapier } from "@suika/engine";
import { beforeAll, describe, expect, it } from "vitest";
import {
  chooseColumnInBrowser,
  encodeObservation,
  findRestlessFruit,
  isBoardCalm,
  nextFruitDraws,
  OBSERVATION_SIZE,
  type OnnxInferenceSession,
} from "../src/onnx-advisor";
import { observation } from "./fixtures";
import { TWO_DROP_PARITY_FIXTURES } from "./two-drop-parity.fixture";

function createDeterministicParitySession(): OnnxInferenceSession {
  return {
    async run(obs: Float32Array, batch: number) {
      const logits = new Float32Array(batch * 32);
      const values = new Float32Array(batch);
      for (let b = 0; b < batch; b += 1) {
        const base = b * OBSERVATION_SIZE;
        let mass = 0;
        let center = 0;
        for (let s = 0; s < 64; s += 1) {
          const t = obs[base + s * 3]!;
          const x = obs[base + s * 3 + 1]!;
          const y = obs[base + s * 3 + 2]!;
          mass += t * (0.5 + x - 0.3 * y);
          center += t * x;
        }
        const held = obs[base + 192]!;
        const nxt = obs[base + 193]!;
        const bagScore =
          obs[base + 194]! + 2 * obs[base + 195]! + 3 * obs[base + 196]! + 4 * obs[base + 197]! + 5 * obs[base + 198]!;
        values[b] = Math.tanh(0.03 * mass + 0.05 * held + 0.02 * nxt + 0.04 * bagScore - 1.5);
        for (let c = 0; c < 32; c += 1) {
          logits[b * 32 + c] =
            Math.sin(0.7 * c + 0.3 * held + 0.1 * nxt + 0.2 * center) + 0.15 * Math.cos(0.4 * c - 0.1 * mass);
        }
      }
      return { logits, values };
    },
    dispose() {},
  };
}

describe("in-browser ONNX advisor", () => {
  beforeAll(async () => {
    await RAPIER.init();
    useRapier(RAPIER);
  });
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

  it("names the fruit that keeps a board from being calm, and why", () => {
    const moving = {
      fruits: [
        { type: FruitType.Grape, x: 0.1, y: 0.38, motion: { vx: 0, vy: 0, angle: 0, angularVelocity: 0 } },
        { type: FruitType.Orange, x: 0.2, y: 0.3, motion: { vx: 0.05, vy: 0.03, angle: 0, angularVelocity: 0 } },
      ],
    };
    expect(findRestlessFruit(moving)).toEqual({
      reason: "speed",
      type: FruitType.Orange,
      x: 0.2,
      y: 0.3,
      vx: 0.05,
      vy: 0.03,
      angularVelocity: 0,
    });
    expect(findRestlessFruit(observation())).toBeNull();
  });

  it("matches Python two-drop Q values within 1e-3 on three fixed boards", async () => {
    const session = createDeterministicParitySession();
    for (const fixture of TWO_DROP_PARITY_FIXTURES) {
      const obs = {
        ...observation(fixture.fruits),
        held: fixture.held,
        next: fixture.next,
      };
      const choice = await chooseColumnInBrowser(session, obs, 32, 8, fixture.bag, 4);
      expect(choice.col).toBe(fixture.bestCol);
      expect(choice.candidates).toBeDefined();
      const byCol = new Map(choice.candidates!.map((entry) => [entry.col, entry.q]));
      expect(byCol.size).toBe(fixture.candidates.length);
      for (const expected of fixture.candidates) {
        const actual = byCol.get(expected.col);
        expect(actual).toBeDefined();
        expect(Math.abs(actual! - expected.q)).toBeLessThan(1e-3);
      }
    }
  });

  it("measures two-drop 8x4 decision latency across 20 boards", async () => {
    const session = createDeterministicParitySession();
    const timesMs: number[] = [];
    for (let i = 0; i < 20; i += 1) {
      const fixture = TWO_DROP_PARITY_FIXTURES[i % TWO_DROP_PARITY_FIXTURES.length]!;
      const obs = {
        ...observation(fixture.fruits),
        held: fixture.held,
        next: fixture.next,
      };
      const started = performance.now();
      const choice = await chooseColumnInBrowser(session, obs, 32, 8, fixture.bag, 4);
      timesMs.push(performance.now() - started);
      expect(choice.branches).toBeGreaterThan(8);
    }
    const sorted = [...timesMs].sort((a, b) => a - b);
    const meanMs = timesMs.reduce((sum, t) => sum + t, 0) / timesMs.length;
    const p95Ms = sorted[Math.min(sorted.length - 1, Math.floor(0.95 * sorted.length))]!;
    console.info(`[two-drop latency 8x4] 20 boards: mean ${meanMs.toFixed(1)} ms, p95 ${p95Ms.toFixed(1)} ms`);
    expect(p95Ms).toBeLessThan(1500);
  });
});
