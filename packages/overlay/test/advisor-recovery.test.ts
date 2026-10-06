import RAPIER from "@dimforge/rapier2d-compat";
import { useRapier } from "@suika/engine";
import { beforeAll, describe, expect, it } from "vitest";
import { EVALUATION_TIMEOUT_MS, RETRY_AFTER_FAILURE_MS } from "../src/evaluation-guard";
import { createOnnxDropAdvisor, type OnnxInferenceSession, STABLE_TICKS_REQUIRED } from "../src/onnx-advisor";
import { observation } from "./fixtures";

type Behaviour = "fail" | "hang";

/** An advisor whose fake model fails or never answers, driven by a clock the test moves. */
function advisorWithBrokenModel(behaviour: Behaviour) {
  const clock = { now: 1_000 };
  const calls = { run: 0 };
  const session: OnnxInferenceSession = {
    run() {
      calls.run += 1;
      return behaviour === "fail" ? Promise.reject(new Error("session lost")) : new Promise(() => undefined);
    },
    dispose() {},
  };
  const advisor = createOnnxDropAdvisor({ createSession: () => Promise.resolve(session), now: () => clock.now });
  return { advisor, clock, calls };
}

async function settle(): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, 0));
}

function adviseUntilEvaluating(advisor: ReturnType<typeof advisorWithBrokenModel>["advisor"]): void {
  for (let tick = 0; tick < STABLE_TICKS_REQUIRED; tick += 1) {
    advisor.advise(observation());
  }
}

describe("advisor recovery", () => {
  beforeAll(async () => {
    await RAPIER.init();
    useRapier(RAPIER);
  });

  it("reports a failed evaluation and retries the same board after the pause", async () => {
    const { advisor, clock, calls } = advisorWithBrokenModel("fail");
    await advisor.loadModelBytes(new Uint8Array([1]));

    adviseUntilEvaluating(advisor);
    await settle();
    expect(calls.run).toBe(1);
    expect(advisor.drainEvents?.().map((event) => event.event)).toEqual(["advice-error"]);

    advisor.advise(observation());
    expect(calls.run).toBe(1);

    clock.now += RETRY_AFTER_FAILURE_MS;
    advisor.advise(observation());
    await settle();
    expect(calls.run).toBe(2);
  });

  it("abandons an evaluation that never answers and starts a new one", async () => {
    const { advisor, clock, calls } = advisorWithBrokenModel("hang");
    await advisor.loadModelBytes(new Uint8Array([1]));

    adviseUntilEvaluating(advisor);
    await settle();
    expect(calls.run).toBe(1);
    expect(advisor.status?.().evaluating).toBe(true);

    clock.now += EVALUATION_TIMEOUT_MS + 1;
    advisor.advise(observation());
    expect(advisor.drainEvents?.().map((event) => event.event)).toEqual(["advice-timeout"]);
    expect(advisor.status?.().evaluating).toBe(false);

    clock.now += RETRY_AFTER_FAILURE_MS;
    advisor.advise(observation());
    await settle();
    expect(calls.run).toBe(2);
  });

  it("describes what it is doing for a stall report", async () => {
    const { advisor } = advisorWithBrokenModel("hang");
    await advisor.loadModelBytes(new Uint8Array([1]));
    adviseUntilEvaluating(advisor);

    expect(advisor.status?.()).toMatchObject({
      modelLoaded: true,
      evaluating: true,
      hasAdvice: false,
      calm: true,
      fruitCount: 1,
      restless: null,
    });
  });
});
