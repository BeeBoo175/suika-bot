import { describe, expect, it } from "vitest";
import { FRUIT_SPECS, FruitType, getFruitSpec, ValidationError } from "@suika/core";
import {
  captureExactState,
  createCanvasMapping,
  detectGameMode,
  FloorNotFoundError,
  HookEnvironment,
  installRapierHook,
  locateRapierChunk,
  matchFruitByName,
  matchFruitByRadius,
  observeGame,
  RapierChunkNotFoundError,
  RapierColliderLike,
  RapierModuleLike,
  readCanvasRect,
  readFruits,
  readNextFruit,
  readScore,
} from "../src";

let nextHandle = 0;

function fakeCollider(radius: number | null, x = 0, y = 0): RapierColliderLike {
  return {
    handle: nextHandle++,
    radius: () => radius,
    translation: () => ({ x, y }),
    parent: () => ({
      translation: () => ({ x, y }),
      linvel: () => ({ x: 0.1, y: 0.2 }),
      angvel: () => 0.3,
      rotation: () => 0.4,
    }),
  };
}

const SNAPSHOT_BYTES = new Uint8Array([1, 2, 3]);

function fakeWorld(colliders: RapierColliderLike[]) {
  return {
    colliders: { forEach: (callback: (c: RapierColliderLike) => void) => colliders.forEach(callback) },
    takeSnapshot: () => SNAPSHOT_BYTES,
  };
}

function fakeRapierModule(): RapierModuleLike & { steps: number } {
  const module = {
    steps: 0,
    World: {
      prototype: {
        step() {
          module.steps++;
        },
        castShape: () => null,
      },
    },
  };
  return module;
}

function fakeDocument(images: string[], canvasWidth = 300) {
  const element = (alt: string, width: number) => ({
    alt,
    getBoundingClientRect: () => ({ left: 100, top: 50, width }),
  });
  return {
    querySelectorAll: (selector: string) =>
      selector === "img" ? images.map((alt) => element(alt, 0)) : [element("", canvasWidth)],
  };
}

describe("canvas mapping", () => {
  it("round-trips world and screen coordinates", () => {
    const mapping = createCanvasMapping({ left: 262.4, top: 129.3, width: 307.19 });
    const world = { x: 0.1479, y: 0.2032 };
    const back = mapping.toWorld(mapping.toScreen(world));
    expect(back.x).toBeCloseTo(world.x, 9);
    expect(back.y).toBeCloseTo(world.y, 9);
  });

  it("matches the game's stage scale of 4500 * width / 1335", () => {
    const mapping = createCanvasMapping({ left: 0, top: 0, width: 1335 });
    expect(mapping.pixelsPerWorldUnit).toBeCloseTo(4500, 9);
    expect(mapping.toScreen({ x: 0.2, y: 0.1 })).toEqual({ x: 900, y: 450 });
  });

  it("rejects a collapsed canvas", () => {
    expect(() => createCanvasMapping({ left: 0, top: 0, width: 0 })).toThrow(ValidationError);
  });
});

describe("fruit matching", () => {
  it("identifies every regular fruit from its own radius", () => {
    for (const spec of FRUIT_SPECS.filter((candidate) => !candidate.rotten)) {
      expect(matchFruitByRadius(spec.radius)).toBe(spec.type);
    }
  });

  it("never reports a rotten fruit, even when float noise favours its twin's radius", () => {
    for (const spec of FRUIT_SPECS.filter((candidate) => !candidate.rotten)) {
      for (const noise of [-2e-16, 0, 2e-16]) {
        const matched = matchFruitByRadius(spec.radius * (1 + noise));
        expect(matched).toBe(spec.type);
        expect(getFruitSpec(matched!).rotten).toBe(false);
      }
    }
    expect(matchFruitByRadius(getFruitSpec(FruitType.Persimmon).radius * (1 + 2e-16))).toBe(FruitType.Persimmon);
  });

  it("rejects radii that belong to no fruit", () => {
    expect(matchFruitByRadius(0.05)).toBeNull();
  });

  it("identifies fruit by display name regardless of case", () => {
    expect(matchFruitByName(" cherry ")).toBe(FruitType.Cherry);
    expect(matchFruitByName("Fruit Chart")).toBeNull();
  });
});

describe("board reading", () => {
  it("reads fruit and skips static colliders and unknown radii", () => {
    const world = fakeWorld([
      fakeCollider(null),
      fakeCollider(getFruitSpec(FruitType.Apple).radius, 0.1, 0.3),
      fakeCollider(0.123),
    ]);
    const fruits = readFruits(world);
    expect(fruits).toHaveLength(1);
    expect(fruits[0]).toMatchObject({ type: FruitType.Apple, x: 0.1, y: 0.3 });
    expect(fruits[0]!.motion).toEqual({ vx: 0.1, vy: 0.2, angle: 0.4, angularVelocity: 0.3 });
  });

  it("captures an exact state: the world snapshot, a type per fruit handle and the lowest wall as floor", () => {
    const ceiling = fakeCollider(null, 0.15, 0.07);
    const floor = fakeCollider(null, 0.15, 0.4132);
    const wall = fakeCollider(null, 0.01, 0.2);
    const grape = fakeCollider(getFruitSpec(FruitType.Grape).radius, 0.2, 0.39);
    const cherry = fakeCollider(getFruitSpec(FruitType.Cherry).radius, 0.1, 0.39);
    const unknown = fakeCollider(0.123, 0.3, 0.3);
    const state = captureExactState(fakeWorld([ceiling, floor, wall, grape, cherry, unknown]));
    expect(state.world).toBe(SNAPSHOT_BYTES);
    expect(state.floorHandle).toBe(floor.handle);
    expect(state.fruitTypes).toEqual([
      [grape.handle, FruitType.Grape],
      [cherry.handle, FruitType.Cherry],
    ]);
    expect(state.fallingHandle).toBeNull();
    expect(state.overflowTicks).toBe(0);
  });

  it("refuses to capture a world that has no floor", () => {
    const cherry = fakeCollider(getFruitSpec(FruitType.Cherry).radius, 0.1, 0.39);
    expect(() => captureExactState(fakeWorld([cherry]))).toThrow(FloorNotFoundError);
  });
});

describe("page reading", () => {
  it("finds the next fruit among unrelated images", () => {
    expect(readNextFruit(fakeDocument(["Suika World", "Star", "Peach", "Fruit Chart"]))).toBe(FruitType.Peach);
    expect(readNextFruit(fakeDocument(["Suika World"]))).toBeNull();
  });

  it("reads the canvas rect and ignores collapsed canvases", () => {
    expect(readCanvasRect(fakeDocument([], 300))).toEqual({ left: 100, top: 50, width: 300 });
    expect(readCanvasRect(fakeDocument([], 0))).toBeNull();
  });

  it("recognises offline and singleplayer games and nothing else", () => {
    const id = "123e4567-e89b-12d3-a456-426614174000";
    expect(detectGameMode({ hostname: "suika.world", pathname: "/play/offline" })).toBe("offline");
    expect(detectGameMode({ hostname: "suika.world", pathname: `/play/${id}` })).toBe("singleplayer");
    expect(detectGameMode({ hostname: "suika.world", pathname: "/play/ABCDEFGHJK" })).toBeNull();
    expect(detectGameMode({ hostname: "suika.world", pathname: "/" })).toBeNull();
    expect(detectGameMode({ hostname: "example.com", pathname: `/play/${id}` })).toBeNull();
  });

  it("accepts suika.world and its subdomains but not look-alike hosts", () => {
    expect(detectGameMode({ hostname: "www.suika.world", pathname: "/play/offline" })).toBe("offline");
    expect(detectGameMode({ hostname: "notsuika.world", pathname: "/play/offline" })).toBeNull();
    expect(detectGameMode({ hostname: "suika.world.example.com", pathname: "/play/offline" })).toBeNull();
  });

  it("reads the displayed score from its digits and nothing when none show", () => {
    const scoreDocument = (text: string | null) => ({
      querySelectorAll: (selector: string) =>
        selector === ".score" && text !== null
          ? [{ alt: "", textContent: text, getBoundingClientRect: () => ({ left: 0, top: 0, width: 0 }) }]
          : [],
    });
    expect(readScore(scoreDocument("Score: 1,234"))).toBe(1234);
    expect(readScore(scoreDocument("Score: -"))).toBeNull();
    expect(readScore(scoreDocument(null))).toBeNull();
  });
});

describe("rapier hook", () => {
  const urls = [
    "https://suika.world/_app/immutable/chunks/index.352ee9c6.js",
    "https://suika.world/_app/immutable/chunks/rapier.5ac5f184.js",
    "https://suika.world/_app/immutable/assets/rapier_wasm2d_bg.b5dc53dc.wasm",
  ];

  function environment(overrides: Partial<HookEnvironment> = {}): HookEnvironment {
    return {
      now: () => 1,
      resourceUrls: () => urls,
      scriptUrls: () => [],
      fetchText: async () => "",
      importModule: async () => fakeRapierModule(),
      ...overrides,
    };
  }

  it("picks the rapier chunk from the resource list but not its wasm asset", async () => {
    expect(await locateRapierChunk(environment())).toContain("rapier.5ac5f184.js");
  });

  it("falls back to the page's preloaded scripts when the resource list is full and lacks the chunk", async () => {
    const layout = "https://suika.world/_app/immutable/chunks/GameLayout.4a914c01.js";
    const fetched: string[] = [];
    const url = await locateRapierChunk(
      environment({
        resourceUrls: () => [urls[0]!],
        scriptUrls: () => [urls[0]!, layout, layout],
        fetchText: async (target) => {
          fetched.push(target);
          return target === layout ? 'import{R as t}from"./rapier.5ac5f184.js";export{t}' : "export{}";
        },
      }),
    );
    expect(url).toBe("https://suika.world/_app/immutable/chunks/rapier.5ac5f184.js");
    expect(fetched.filter((target) => target === layout)).toHaveLength(1);
  });

  it("resolves a reference to a sibling directory against the script that names it", async () => {
    const node = "https://suika.world/_app/immutable/nodes/4.dc89eaf0.js";
    const url = await locateRapierChunk(
      environment({
        resourceUrls: () => [],
        scriptUrls: () => [node],
        fetchText: async () => 'import("../chunks/rapier.0a1b2c.js")',
      }),
    );
    expect(url).toBe("https://suika.world/_app/immutable/chunks/rapier.0a1b2c.js");
  });

  it("skips scripts that fail to load and reports a missing chunk clearly", async () => {
    await expect(
      locateRapierChunk(
        environment({
          resourceUrls: () => [],
          scriptUrls: () => ["https://suika.world/a.js", "https://suika.world/b.js"],
          fetchText: async (target) => {
            if (target.endsWith("a.js")) {
              throw new Error("network");
            }
            return "no engine here";
          },
        }),
      ),
    ).rejects.toThrow(RapierChunkNotFoundError);
  });

  it("captures the world on step and the held fruit on castShape, then restores both", async () => {
    const module = fakeRapierModule();
    const originalStep = module.World.prototype.step;
    const probe = await installRapierHook(environment({ now: () => 1234, importModule: async () => module }));
    expect(probe.world).toBeNull();
    expect(probe.lastStepAt).toBeNull();

    const gameWorld = fakeWorld([]);
    module.World.prototype.step.call(gameWorld);
    module.World.prototype.castShape(
      { x: 0.15, y: 0.06 },
      0,
      { x: 0, y: 1 },
      { radius: getFruitSpec(FruitType.Orange).radius },
    );

    expect(probe.world).toBe(gameWorld);
    expect(module.steps).toBe(1);
    expect(probe.heldFruit).toBe(FruitType.Orange);
    expect(probe.heldX).toBe(0.15);
    expect(probe.lastStepAt).toBe(1234);

    probe.dispose();
    expect(module.World.prototype.step).toBe(originalStep);
  });
});

describe("game observation", () => {
  it("is unavailable until the probe has seen the world and held fruit", async () => {
    const module = fakeRapierModule();
    const probe = await installRapierHook({
      now: () => 1,
      resourceUrls: () => ["rapier.0a1b2c.js"],
      scriptUrls: () => [],
      fetchText: async () => "",
      importModule: async () => module,
    });
    expect(observeGame(probe, fakeDocument(["Cherry"]))).toBeNull();

    module.World.prototype.step.call(
      fakeWorld([fakeCollider(null, 0.15, 0.4132), fakeCollider(getFruitSpec(FruitType.Grape).radius, 0.1, 0.38)]),
    );
    module.World.prototype.castShape(
      { x: 0.2, y: 0.06 },
      0,
      { x: 0, y: 1 },
      { radius: getFruitSpec(FruitType.Cherry).radius },
    );

    const observation = observeGame(probe, fakeDocument(["Strawberry"]));
    expect(observation).not.toBeNull();
    expect(observation!.held).toBe(FruitType.Cherry);
    expect(observation!.next).toBe(FruitType.Strawberry);
    expect(observation!.fruits).toHaveLength(1);
    expect(observation!.mapping.pixelsPerWorldUnit).toBeGreaterThan(0);
    expect(observation!.rapierUrl).toBe("rapier.0a1b2c.js");
    expect(observation!.capture().fruitTypes).toHaveLength(1);
  });

  it("reports no game when the probe's world has been freed", async () => {
    const module = fakeRapierModule();
    const probe = await installRapierHook({
      now: () => 1,
      resourceUrls: () => ["rapier.0a1b2c.js"],
      scriptUrls: () => [],
      fetchText: async () => "",
      importModule: async () => module,
    });
    const dead = fakeWorld([]) as unknown as { colliders: unknown };
    module.World.prototype.step.call(dead);
    module.World.prototype.castShape(
      { x: 0.2, y: 0.06 },
      0,
      { x: 0, y: 1 },
      { radius: getFruitSpec(FruitType.Cherry).radius },
    );
    dead.colliders = undefined;
    expect(observeGame(probe, fakeDocument(["Cherry"]))).toBeNull();
  });
});
