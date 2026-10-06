import { describe, expect, it } from "vitest";
import { STALL_AFTER_MS, STALL_REPEAT_MS, StallWatch } from "../src/stall-watch";

const RUNNING = { autoplaying: true, live: true, gameStartedAt: 0, lastDropAt: -Infinity };

describe("stall watch", () => {
  it("stays quiet until autoplay has been silent long enough", () => {
    const watch = new StallWatch();
    expect(watch.check({ ...RUNNING, now: STALL_AFTER_MS - 1 })).toBeNull();
    expect(watch.check({ ...RUNNING, now: STALL_AFTER_MS })).toBe(STALL_AFTER_MS);
  });

  it("counts from the last drop once the game has dropped something", () => {
    const watch = new StallWatch();
    const state = { ...RUNNING, lastDropAt: 40_000 };
    expect(watch.check({ ...state, now: 40_000 + STALL_AFTER_MS - 1 })).toBeNull();
    expect(watch.check({ ...state, now: 40_000 + STALL_AFTER_MS })).toBe(STALL_AFTER_MS);
  });

  it("repeats a lasting stall only at the repeat interval", () => {
    const watch = new StallWatch();
    expect(watch.check({ ...RUNNING, now: 20_000 })).not.toBeNull();
    expect(watch.check({ ...RUNNING, now: 20_000 + STALL_REPEAT_MS - 1 })).toBeNull();
    expect(watch.check({ ...RUNNING, now: 20_000 + STALL_REPEAT_MS })).not.toBeNull();
  });

  it("ignores a game that is not autoplayed or not on screen", () => {
    const watch = new StallWatch();
    expect(watch.check({ ...RUNNING, autoplaying: false, now: 60_000 })).toBeNull();
    expect(watch.check({ ...RUNNING, live: false, now: 60_000 })).toBeNull();
  });
});
