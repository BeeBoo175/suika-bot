import { FruitType } from "@suika/core";
import { RapierWorldLike } from "./board-reader";
import { matchFruitByRadius } from "./fruit-match";

type Vector = { x: number; y: number };

/** Rapier module surface touched by the hook (the game's own module instance). */
export interface RapierModuleLike {
  World: {
    prototype: {
      step: (...args: unknown[]) => unknown;
      castShape: (
        origin: Vector,
        rotation: number,
        velocity: Vector,
        shape: { radius?: number },
        ...rest: unknown[]
      ) => unknown;
    };
  };
}

export interface RapierProbe {
  /** The live game world, or null until the game has stepped once after install. */
  readonly world: RapierWorldLike | null;
  /** Fruit the player is currently holding, derived from the aiming ray's ball radius. */
  readonly heldFruit: FruitType | null;
  /** Horizontal hover position of the held fruit in world units. */
  readonly heldX: number | null;
  /** performance.now() of the game's latest physics step; stops advancing when the game ends. */
  readonly lastStepAt: number | null;
  /** The game's Rapier module and where it was loaded from, for running the same engine elsewhere. */
  readonly module: RapierModuleLike;
  readonly rapierUrl: string;
  dispose(): void;
}

export interface HookEnvironment {
  now(): number;
  /** URLs the browser reports as loaded; incomplete once its 250-entry buffer has filled up. */
  resourceUrls(): string[];
  /** Scripts the page itself declares (preloaded modules and script tags). */
  scriptUrls(): string[];
  fetchText(url: string): Promise<string>;
  importModule(url: string): Promise<RapierModuleLike>;
}

const RAPIER_CHUNK_PATTERN = /rapier\.[0-9a-f]+\.js(?:$|\?)/;
/** A reference to the chunk inside script source, absolute or relative (`./rapier.<hash>.js`). */
const RAPIER_REFERENCE_PATTERN = /[^"'`\s(),]*rapier\.[0-9a-f]+\.js/;

export class RapierChunkNotFoundError extends Error {
  constructor() {
    super("Could not find the game's physics engine on this page; is a game running?");
    this.name = "RapierChunkNotFoundError";
  }
}

function matchRapierChunk(urls: readonly string[]): string | null {
  return urls.find((candidate) => RAPIER_CHUNK_PATTERN.test(candidate)) ?? null;
}

/** Reads each declared script and returns the chunk URL the first one that mentions it resolves to. */
async function findReferencedChunk(environment: HookEnvironment): Promise<string | null> {
  const scripts = [...new Set(environment.scriptUrls())];
  const sources = await Promise.allSettled(scripts.map((url) => environment.fetchText(url)));
  for (const [index, source] of sources.entries()) {
    if (source.status !== "fulfilled") {
      continue;
    }
    const reference = RAPIER_REFERENCE_PATTERN.exec(source.value)?.[0];
    if (reference) {
      return new URL(reference, scripts[index]).href;
    }
  }
  return null;
}

/**
 * Finds the game's Rapier chunk. The browser's resource list is checked first, but it silently
 * stops recording after 250 entries (this site polls constantly), so a tab that has been open for
 * a while no longer lists a chunk loaded later. The page's own preloaded scripts always name it.
 */
export async function locateRapierChunk(environment: HookEnvironment): Promise<string> {
  const url = matchRapierChunk(environment.resourceUrls()) ?? (await findReferencedChunk(environment));
  if (!url) {
    throw new RapierChunkNotFoundError();
  }
  return url;
}

/**
 * Wraps the game's Rapier `step` and `castShape` to observe its world. Importing the
 * chunk by URL returns the module instance the game already loaded.
 */
export async function installRapierHook(environment: HookEnvironment): Promise<RapierProbe> {
  const rapierUrl = await locateRapierChunk(environment);
  const module = await environment.importModule(rapierUrl);
  const prototype = module.World.prototype;
  const originalStep = prototype.step;
  const originalCastShape = prototype.castShape;
  let world: RapierWorldLike | null = null;
  let heldFruit: FruitType | null = null;
  let heldX: number | null = null;
  let lastStepAt: number | null = null;

  prototype.step = function (this: RapierWorldLike, ...args: unknown[]) {
    // Keeping the game's own World instance is the point of the hook, not a closure shortcut.
    // eslint-disable-next-line @typescript-eslint/no-this-alias
    world = this;
    lastStepAt = environment.now();
    return originalStep.apply(this, args);
  };
  prototype.castShape = function (
    this: unknown,
    origin: Vector,
    rotation: number,
    velocity: Vector,
    shape: { radius?: number },
    ...rest: unknown[]
  ) {
    if (typeof shape.radius === "number") {
      heldFruit = matchFruitByRadius(shape.radius);
      heldX = origin.x;
    }
    return originalCastShape.call(this, origin, rotation, velocity, shape, ...rest);
  };

  return {
    get world() {
      return world;
    },
    get heldFruit() {
      return heldFruit;
    },
    get heldX() {
      return heldX;
    },
    get lastStepAt() {
      return lastStepAt;
    },
    module,
    rapierUrl,
    dispose() {
      prototype.step = originalStep;
      prototype.castShape = originalCastShape;
    },
  };
}
