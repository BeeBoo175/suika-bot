import { describe, expect, it } from "vitest";
import {
  DANGER_LINE_Y,
  FLOOR_TOP_Y,
  floorRestingY,
  FruitType,
  LEFT_WALL_INNER_X,
  RIGHT_WALL_INNER_X,
  SPAWN_Y,
} from "@suika/core";
import { createCanvasMapping } from "@suika/extractor";
import { buildGuide, buildPanelModel, Canvas2DLike, dangerColor, drawGuide, pileHeightShare } from "../src";
import { observation } from "./fixtures";

const mapping = createCanvasMapping({ left: 100, top: 40, width: 1335 });
const MIDDLE_X = (LEFT_WALL_INNER_X + RIGHT_WALL_INNER_X) / 2;

function recordingContext() {
  const calls: string[] = [];
  const record = (name: string) => () => {
    calls.push(name);
  };
  const context = {
    save: record("save"),
    restore: record("restore"),
    clearRect: record("clearRect"),
    beginPath: record("beginPath"),
    moveTo: record("moveTo"),
    lineTo: record("lineTo"),
    arc: record("arc"),
    stroke: record("stroke"),
    fill: record("fill"),
    setLineDash: record("setLineDash"),
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 0,
    shadowColor: "",
    shadowBlur: 0,
  } as Canvas2DLike;
  return { context, calls };
}

describe("palette", () => {
  it("runs green when safe to red at the danger line, clamping out-of-range levels", () => {
    expect(dangerColor(0)).toBe("hsl(120, 85%, 52%)");
    expect(dangerColor(1)).toBe("hsl(0, 85%, 52%)");
    expect(dangerColor(-1)).toBe(dangerColor(0));
    expect(dangerColor(3)).toBe(dangerColor(1));
  });
});

describe("guide", () => {
  it("runs from the release height to the floor at the advised column", () => {
    const guide = buildGuide({ x: 0.1 }, mapping);
    expect(guide.x).toBeCloseTo(mapping.toScreen({ x: 0.1, y: 0 }).x, 9);
    expect(guide.top).toBeCloseTo(mapping.toScreen({ x: 0.1, y: SPAWN_Y }).y, 9);
    expect(guide.bottom).toBeCloseTo(mapping.toScreen({ x: 0.1, y: FLOOR_TOP_Y }).y, 9);
  });

  it("clears the canvas before drawing the line", () => {
    const { context, calls } = recordingContext();
    drawGuide(context, buildGuide({ x: 0.1 }, mapping), { width: 800, height: 600 });
    expect(calls[0]).toBe("clearRect");
    expect(calls).toContain("stroke");
  });

  it("draws the trajectory path and ghost landing circle when trajectory data is present", () => {
    const { context, calls } = recordingContext();
    const guide = buildGuide(
      {
        x: 0.12,
        trajectory: {
          points: [
            { x: 0.12, y: SPAWN_Y },
            { x: 0.12, y: 0.35 },
            { x: 0.14, y: 0.38 },
          ],
          end: { x: 0.14, y: 0.38 },
          landingY: 0.35,
          endsInMerge: true,
        },
      },
      mapping,
      FruitType.Grape,
    );
    expect(guide.ghost?.endsInMerge).toBe(true);
    expect(guide.ghost?.radius).toBeGreaterThan(0);
    drawGuide(context, guide, { width: 800, height: 600 });
    expect(calls).toContain("setLineDash");
    expect(calls).toContain("arc");
    expect(calls).toContain("fill");
  });
});

describe("pile height", () => {
  it("is zero on an empty board and measures the highest fruit's top against the danger line", () => {
    expect(pileHeightShare({ fruits: [] })).toBe(0);
    const melon = observation([{ type: FruitType.Watermelon, x: MIDDLE_X, y: floorRestingY(FruitType.Watermelon) }]);
    const melonTop = 2 * 0.0765;
    expect(pileHeightShare(melon)).toBeCloseTo(melonTop / (FLOOR_TOP_Y - DANGER_LINE_Y), 2);
  });

  it("never exceeds 1 when fruit sit above the danger line", () => {
    const overflowing = observation([{ type: FruitType.Watermelon, x: MIDDLE_X, y: DANGER_LINE_Y }]);
    expect(pileHeightShare(overflowing)).toBe(1);
  });

  it("ignores freshly released or falling fruits when computing pile height", () => {
    const falling = {
      fruits: [
        { type: FruitType.Cherry, x: MIDDLE_X, y: SPAWN_Y, motion: { vx: 0, vy: 0, angle: 0, angularVelocity: 0 } },
        {
          type: FruitType.Grape,
          x: MIDDLE_X,
          y: DANGER_LINE_Y,
          motion: { vx: 0, vy: 0.3, angle: 0, angularVelocity: 0 },
        },
      ],
    };
    expect(pileHeightShare(falling)).toBe(0);
  });
});

describe("panel model", () => {
  it("explains every waiting state instead of showing nothing", () => {
    for (const phase of ["waiting-for-physics", "waiting-for-held-fruit", "waiting-for-canvas", "game-over"] as const) {
      const model = buildPanelModel(phase, null, false, null);
      expect(model.status).toBeTruthy();
      expect(model.lines).toEqual([]);
      expect(model.pileHeight).toBeNull();
    }
  });

  it("shows the live game and says when no advisor is loaded", () => {
    const model = buildPanelModel("watching", observation(), false, null);
    expect(model.status).toContain("No advisor");
    expect(model.lines.join("\n")).toContain("Score      120");
    expect(model.lines.join("\n")).toContain("Held       Cherry, next Grape");
    expect(model.lines.join("\n")).toContain("On board   1 fruit");
  });

  it("adds the advice as a share of the container width and drops the status once advice is in", () => {
    const waiting = buildPanelModel("watching", observation(), true, null);
    expect(waiting.status).toContain("Waiting for advice");
    const advised = buildPanelModel("watching", observation(), true, { x: MIDDLE_X });
    expect(advised.status).toBeNull();
    expect(advised.lines[advised.lines.length - 1]).toBe("Advice     drop at 50% across");
  });

  it("shows the model as loading until it is ready, and says so when it fails", () => {
    const controls = { autoplay: "off", autoRestart: "off", modelLoaded: false } as const;
    const loading = buildPanelModel("watching", observation(), true, null, controls);
    expect(loading.modelLoading).toBe(true);
    expect(loading.status).toBeNull();

    const failed = buildPanelModel("watching", observation(), true, null, { ...controls, modelFailed: true });
    expect(failed.modelLoading).toBeUndefined();
    expect(failed.status).toContain("did not load");

    const withoutModel = buildPanelModel("watching", observation(), false, null, controls);
    expect(withoutModel.modelLoading).toBeUndefined();
  });
});
