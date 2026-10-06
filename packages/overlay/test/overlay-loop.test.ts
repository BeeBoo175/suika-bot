import { describe, expect, it, vi } from "vitest";
import { FruitType } from "@suika/core";
import type { GameObservation } from "@suika/extractor";
import {
  Canvas2DLike,
  DropAdvice,
  GAME_OVER_SILENCE_MS,
  GameSession,
  OverlayLoop,
  OverlayParts,
  PanelModel,
} from "../src";
import { Autoplayer } from "../src/autoplay";
import { STALL_AFTER_MS } from "../src/stall-watch";
import { observation } from "./fixtures";

/** A running game on a fake page: the clock and the physics' last step are moved by the test. */
function fakeOverlay(overrides: Partial<OverlayParts> = {}) {
  const clock = { now: 10_000, lastStepAt: 9_990 };
  const logged: { event?: string }[] = [];
  const panel = { update: vi.fn((_model: PanelModel) => undefined) };
  const surface = { context: silentCanvas(), viewport: () => ({ width: 800, height: 600 }), clear: vi.fn() };
  const parts: OverlayParts = {
    probe: {
      world: {} as OverlayParts["probe"]["world"],
      heldFruit: FruitType.Cherry,
      get lastStepAt() {
        return clock.lastStepAt;
      },
    },
    observe: () => observation(),
    canvasReady: () => true,
    now: () => clock.now,
    pageVisible: () => true,
    advisor: null,
    session: new GameSession(),
    panel,
    surface,
    postLog: (line) => logged.push(line as { event?: string }),
    ...overrides,
  };
  return { loop: new OverlayLoop(parts), clock, logged, panel, surface };
}

function silentCanvas(): Canvas2DLike {
  const noop = () => undefined;
  return {
    save: noop,
    restore: noop,
    clearRect: noop,
    beginPath: noop,
    moveTo: noop,
    lineTo: noop,
    arc: noop,
    stroke: noop,
    fill: noop,
    setLineDash: noop,
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 0,
    shadowColor: "",
    shadowBlur: 0,
  };
}

describe("overlay loop", () => {
  it("logs one game start and one game over as the physics starts and stops", () => {
    const { loop, clock, logged } = fakeOverlay();
    loop.step();
    expect(loop.gameId).not.toBe("");
    clock.now += GAME_OVER_SILENCE_MS + 100;
    loop.step();
    loop.step();
    expect(logged.filter((line) => line.event === "game-start")).toHaveLength(1);
    expect(logged.filter((line) => line.event === "game-over")).toHaveLength(1);
  });

  it("shows the live game without an advisor and never draws a guide", () => {
    const { loop, panel, surface } = fakeOverlay();
    loop.step();
    const model = panel.update.mock.calls[0]![0];
    expect(model.status).toContain("No advisor");
    expect(model.lines.length).toBeGreaterThan(0);
    expect(surface.clear).not.toHaveBeenCalled();
  });

  it("asks the advisor about the live board and clears the guide when advice goes away", () => {
    let advice: DropAdvice | null = { x: 0.12 };
    const advise = vi.fn((_observation: GameObservation) => advice);
    const { loop, panel, surface } = fakeOverlay({ advisor: { advise } });
    loop.step();
    expect(advise).toHaveBeenCalledTimes(1);
    expect(panel.update.mock.calls[0]![0].status).toBeNull();
    advice = null;
    loop.step();
    expect(surface.clear).toHaveBeenCalledTimes(1);
  });

  it("stops asking the advisor once the game is over", () => {
    const advise = vi.fn(() => ({ x: 0.12 }));
    const { loop, clock } = fakeOverlay({ advisor: { advise } });
    loop.step();
    clock.now += GAME_OVER_SILENCE_MS + 100;
    loop.step();
    expect(advise).toHaveBeenCalledTimes(1);
  });

  it("reports a failing tick once per distinct error and keeps running", () => {
    let message = "first";
    const { loop, logged } = fakeOverlay({
      observe: () => {
        throw new Error(message);
      },
    });
    loop.step();
    loop.step();
    message = "second";
    loop.step();
    expect(logged.filter((line) => line.event === "tick-error")).toHaveLength(2);
  });

  it("redraws the panel only when what it shows changes", () => {
    const { loop, panel } = fakeOverlay();
    loop.step();
    loop.step();
    expect(panel.update).toHaveBeenCalledTimes(1);
  });

  it("forwards the advisor's diagnostics to the log", () => {
    const drainEvents = vi
      .fn<() => { event: string; message: string }[]>()
      .mockReturnValueOnce([{ event: "advice-error", message: "session lost" }])
      .mockReturnValue([]);
    const { loop, logged } = fakeOverlay({ advisor: { advise: () => null, drainEvents } });
    loop.step();
    loop.step();
    expect(logged.filter((line) => line.event === "advice-error")).toHaveLength(1);
  });

  it("logs one stall report with the advisor's state when autoplay makes no drop for a while", () => {
    const status = {
      modelLoaded: true,
      evaluating: true,
      evaluatingMs: 9000,
      stableTicks: 5,
      hasAdvice: false,
      calm: true,
      fruitCount: 1,
      pinned: false,
      restless: null,
    };
    const { loop, clock, logged } = fakeOverlay({
      advisor: { advise: () => null, status: () => status },
      autoplayer: new Autoplayer({ enabled: true }),
    });
    loop.step();
    clock.now += STALL_AFTER_MS;
    clock.lastStepAt = clock.now - 10;
    loop.step();
    clock.now += 1_000;
    clock.lastStepAt = clock.now - 10;
    loop.step();

    const stalls = logged.filter((line) => line.event === "autoplay-stall");
    expect(stalls).toHaveLength(1);
    expect(stalls[0]).toMatchObject({ sinceDropMs: STALL_AFTER_MS, pageVisible: true, advisor: status });
  });

  it("does not report a stall when autoplay is off", () => {
    const { loop, clock, logged } = fakeOverlay({ autoplayer: new Autoplayer({ enabled: false }) });
    loop.step();
    clock.now += STALL_AFTER_MS * 2;
    clock.lastStepAt = clock.now - 10;
    loop.step();
    expect(logged.filter((line) => line.event === "autoplay-stall")).toHaveLength(0);
  });

  it("emits per-drop records with predicted and actual score gain", () => {
    let obs = { ...observation(), held: FruitType.Cherry, score: 10 };
    let advice: DropAdvice | null = { x: 0.12, signature: "sig-1", predictedGain: 1 };
    const { loop, clock, logged } = fakeOverlay({
      observe: () => obs,
      advisor: { advise: () => advice },
    });
    loop.step();
    clock.now += 500;
    clock.lastStepAt = clock.now - 10;
    obs = { ...observation(), held: FruitType.Grape, score: 11 };
    advice = { x: 0.2, signature: "sig-2", predictedGain: 6 };
    loop.step();
    const dropLogs = logged.filter((line) => "predictedGain" in line) as {
      predictedGain?: number;
      actualGain?: number;
    }[];
    expect(dropLogs).toHaveLength(1);
    expect(dropLogs[0]).toMatchObject({ predictedGain: 1, actualGain: 1 });
  });
});
