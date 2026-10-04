import { describe, expect, it } from "vitest";
import { Autoplayer } from "../src/autoplay";

describe("Autoplayer", () => {
  it("waits for the brief hold time then drops each new board signature once", () => {
    const auto = new Autoplayer();
    auto.toggle();
    const advice = { x: 0.14, signature: "board-1" };

    expect(auto.decide({ advice, now: 1000, lastStepAt: 990, pageVisible: true })).toBeNull();
    expect(auto.decide({ advice, now: 1200, lastStepAt: 1190, pageVisible: true })).toBeNull();
    expect(auto.decide({ advice, now: 1260, lastStepAt: 1250, pageVisible: true })).toEqual({
      kind: "drop",
      worldX: 0.14,
    });
    // Does not double-drop immediately on the same board signature.
    expect(auto.decide({ advice, now: 1650, lastStepAt: 1640, pageVisible: true })).toBeNull();
  });

  it("stops autoplay at game over unless auto-restart is enabled", () => {
    const auto = new Autoplayer();
    auto.toggle();
    expect(auto.decide({ advice: null, now: 5000, lastStepAt: 1000, pageVisible: true })).toBeNull();
    expect(auto.isEnabled).toBe(false);

    auto.toggle();
    auto.toggleAutoRestart();
    expect(auto.decide({ advice: null, now: 6000, lastStepAt: 1000, pageVisible: true })).toEqual({
      kind: "restart",
    });
    expect(auto.isEnabled).toBe(true);
  });

  it("honors initial enabled and autoRestart options", () => {
    const auto = new Autoplayer({ enabled: true, autoRestart: true });
    expect(auto.isEnabled).toBe(true);
    expect(auto.autoRestart).toBe(true);
  });
});
