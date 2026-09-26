import { FruitType } from "@suika/core";
import type { ExactState } from "@suika/engine";
import { matchFruitByRadius } from "./fruit-match";

/** The slice of Rapier's world API the reader needs; lets tests supply plain fakes. */
export interface RapierBodyLike {
  translation(): { x: number; y: number };
  linvel(): { x: number; y: number };
  angvel(): number;
  rotation(): number;
}

export interface RapierColliderLike {
  readonly handle: number;
  radius(): number | null | undefined;
  translation(): { x: number; y: number };
  parent(): RapierBodyLike | null;
}

export interface RapierWorldLike {
  colliders: { forEach(callback: (collider: RapierColliderLike) => void): void };
  /** Serialises the whole world, including contact and solver state. */
  takeSnapshot(): Uint8Array;
}

export interface ObservedMotion {
  readonly vx: number;
  readonly vy: number;
  readonly angle: number;
  readonly angularVelocity: number;
}

export interface ObservedFruit {
  readonly type: FruitType;
  readonly x: number;
  readonly y: number;
  readonly motion: ObservedMotion;
}

interface WorldColliders {
  /** Colliders whose radius is a fruit's, with that fruit's type. */
  readonly fruits: readonly { readonly collider: RapierColliderLike; readonly type: FruitType }[];
  /** Colliders without a radius: the walls and the floor. */
  readonly walls: readonly RapierColliderLike[];
}

/** Sorts the world's colliders once: fruit by their radius, walls by having none. */
function classifyColliders(world: RapierWorldLike): WorldColliders {
  const fruits: { collider: RapierColliderLike; type: FruitType }[] = [];
  const walls: RapierColliderLike[] = [];
  world.colliders.forEach((collider) => {
    const radius = collider.radius();
    if (typeof radius !== "number") {
      walls.push(collider);
      return;
    }
    const type = matchFruitByRadius(radius);
    if (type !== null) {
      fruits.push({ collider, type });
    }
  });
  return { fruits, walls };
}

/** Reads every fruit currently simulated by the game; walls and unknown radii are skipped. */
export function readFruits(world: RapierWorldLike): ObservedFruit[] {
  const fruits: ObservedFruit[] = [];
  for (const { collider, type } of classifyColliders(world).fruits) {
    const body = collider.parent();
    if (!body) {
      continue;
    }
    const position = body.translation();
    const velocity = body.linvel();
    fruits.push({
      type,
      x: position.x,
      y: position.y,
      motion: {
        vx: velocity.x,
        vy: velocity.y,
        angle: body.rotation(),
        angularVelocity: body.angvel(),
      },
    });
  }
  return fruits;
}

export class FloorNotFoundError extends Error {
  constructor() {
    super("The game's floor collider was not found in its physics world");
    this.name = "FloorNotFoundError";
  }
}

/**
 * Takes an exact copy of the live game world for the engine to continue from. The world only
 * knows radii, so fruit types come from matching them; the floor is the lowest wall-like collider.
 * The falling fruit and the kill-line counter live in the game's own scripts, so a copy taken
 * between drops (when no fruit is falling and the pile is quiet) starts them at none and zero.
 */
export function captureExactState(world: RapierWorldLike): ExactState {
  const { fruits, walls } = classifyColliders(world);
  let floor: RapierColliderLike | null = null;
  for (const wall of walls) {
    if (!floor || wall.translation().y > floor.translation().y) {
      floor = wall;
    }
  }
  if (!floor) {
    throw new FloorNotFoundError();
  }
  return {
    world: world.takeSnapshot(),
    fruitTypes: fruits.map(({ collider, type }): [number, number] => [collider.handle, type]),
    floorHandle: floor.handle,
    fallingHandle: null,
    overflowTicks: 0,
  };
}
