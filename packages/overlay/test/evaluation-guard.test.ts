import { describe, expect, it } from "vitest";
import {
  EVALUATION_TIMEOUT_MS,
  EVENT_REPEAT_MS,
  EvaluationGuard,
  RETRY_AFTER_FAILURE_MS,
} from "../src/evaluation-guard";

function guardWithClock() {
  const clock = { now: 1_000 };
  return { guard: new EvaluationGuard(() => clock.now), clock };
}

describe("evaluation guard", () => {
  it("allows one evaluation at a time", () => {
    const { guard } = guardWithClock();
    expect(guard.canStart()).toBe(true);
    const ticket = guard.begin();
    expect(guard.canStart()).toBe(false);
    guard.finish(ticket);
    expect(guard.canStart()).toBe(true);
  });

  it("pauses after a failure, queues the error, and then allows a retry", () => {
    const { guard, clock } = guardWithClock();
    const ticket = guard.begin();
    expect(guard.fail(ticket, new Error("wasm trap"))).toBe(true);

    expect(guard.canStart()).toBe(false);
    clock.now += RETRY_AFTER_FAILURE_MS;
    expect(guard.canStart()).toBe(true);

    const events = guard.drainEvents();
    expect(events).toHaveLength(1);
    expect(events[0]!.event).toBe("advice-error");
    expect(events[0]!.message).toContain("wasm trap");
    expect(guard.drainEvents()).toEqual([]);
  });

  it("abandons an evaluation that never settles and ignores its late result", () => {
    const { guard, clock } = guardWithClock();
    const hung = guard.begin();

    clock.now += EVALUATION_TIMEOUT_MS;
    expect(guard.abandonIfHung()).toBe(false);
    clock.now += 1;
    expect(guard.abandonIfHung()).toBe(true);

    expect(guard.isCurrent(hung)).toBe(false);
    expect(guard.fail(hung, new Error("late"))).toBe(false);
    clock.now += RETRY_AFTER_FAILURE_MS;
    expect(guard.canStart()).toBe(true);
    expect(guard.drainEvents().map((event) => event.event)).toEqual(["advice-timeout"]);
  });

  it("does not abandon an evaluation that is still within the timeout", () => {
    const { guard, clock } = guardWithClock();
    guard.begin();
    clock.now += EVALUATION_TIMEOUT_MS - 1;
    expect(guard.abandonIfHung()).toBe(false);
    expect(guard.isRunning).toBe(true);
  });

  it("queues a repeating fault once per interval instead of every retry", () => {
    const { guard, clock } = guardWithClock();
    for (let attempt = 0; attempt < 5; attempt += 1) {
      guard.fail(guard.begin(), new Error("same fault"));
      clock.now += RETRY_AFTER_FAILURE_MS;
    }
    expect(guard.drainEvents()).toHaveLength(1);

    clock.now += EVENT_REPEAT_MS;
    guard.fail(guard.begin(), new Error("same fault"));
    expect(guard.drainEvents()).toHaveLength(1);
  });
});
