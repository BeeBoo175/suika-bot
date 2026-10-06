import type RAPIER from "@dimforge/rapier2d-compat";
import {
  CONTAINER_HEIGHT,
  CONTAINER_OFFSET,
  CONTAINER_WIDTH,
  DANGER_LINE_Y,
  floorRestingY,
  FRUIT_DENSITY,
  FRUIT_FRICTION,
  FRUIT_RESTITUTION,
  getFruitSpec,
  getMergeOutcome,
  GRAVITY_Y,
  INITIAL_FRUIT_ANGLE,
  KILL_GRACE_TICKS,
  LINEAR_DAMPING,
  SPAWN_Y,
  WALL_HALF_THICKNESS,
} from "@suika/core";

/** The Rapier API surface; the game's own module in a browser, the npm package in Node. */
export type RapierModule = typeof RAPIER;

/** Collision groups the game assigns: fruit rising faster than the ceiling threshold also hit the ceiling. */
const GROUPS_SETTLED = 65537;
const GROUPS_RISING = 196609;
const GROUPS_CEILING_ONLY = 4294901762;
const RISING_SPEED = -0.2;

let rapier: RapierModule | null = null;

/** One fruit at rest on the container floor at `x`. */
export function restingOnFloor(type: number, x: number): FruitState {
  return atRest([{ type, x, y: floorRestingY(type) }])[0]!;
}

/** Fruit at the given positions with no motion, for rebuilding a recorded board. */
export function atRest(fruits: readonly { type: number; x: number; y: number }[]): FruitState[] {
  return fruits.map(({ type, x, y }) => ({ type, x, y, vx: 0, vy: 0, angle: 0, angularVelocity: 0 }));
}

/**
 * Chooses the Rapier module every game in this JavaScript realm runs on. The overlay passes the
 * game's own module so behaviour is identical by construction; Node tools pass the npm build of
 * the same version.
 */
export function useRapier(module: RapierModule): void {
  rapier = module;
}

function engine(): RapierModule {
  if (!rapier) {
    throw new Error("Call useRapier() before creating a RealGame");
  }
  return rapier;
}

export interface FruitState {
  readonly type: number;
  readonly x: number;
  readonly y: number;
  readonly vx: number;
  readonly vy: number;
  readonly angle: number;
  readonly angularVelocity: number;
}

/**
 * An exact copy of a game in progress: the whole Rapier world (including contact and solver
 * state) plus the bookkeeping the game keeps outside it. Restoring it continues the physics
 * bit for bit.
 */
export interface ExactState {
  readonly world: Uint8Array;
  /** Fruit type per collider handle; the world itself only knows radii. */
  readonly fruitTypes: readonly (readonly [number, number])[];
  readonly floorHandle: number;
  /** Collider of the fruit that has not touched anything yet, if any. */
  readonly fallingHandle: number | null;
  /** Consecutive steps the pile has been above the kill line. */
  readonly overflowTicks: number;
}

interface LiveFruit {
  readonly type: number;
  readonly body: RAPIER.RigidBody;
  readonly collider: RAPIER.Collider;
}

function isExactState(source: readonly FruitState[] | ExactState): source is ExactState {
  return "world" in source;
}

function buildContainer(world: RAPIER.World): number {
  const rapierModule = engine();
  const { x: offsetX, y: offsetY } = CONTAINER_OFFSET;
  const slab = (halfWidth: number, halfHeight: number, centreX: number, centreY: number) =>
    rapierModule.ColliderDesc.cuboid(halfWidth, halfHeight)
      .setTranslation(centreX, centreY)
      .setRestitution(0)
      .setRestitutionCombineRule(rapierModule.CoefficientCombineRule.Min);
  const wall = (centreX: number) =>
    rapierModule.ColliderDesc.cuboid(WALL_HALF_THICKNESS, CONTAINER_HEIGHT / 2).setTranslation(
      centreX,
      CONTAINER_HEIGHT / 2 + offsetY,
    );

  const floor = world.createCollider(
    slab(
      CONTAINER_WIDTH / 2,
      WALL_HALF_THICKNESS,
      CONTAINER_WIDTH / 2 + offsetX,
      CONTAINER_HEIGHT + WALL_HALF_THICKNESS + offsetY,
    ),
  );
  world.createCollider(wall(offsetX + WALL_HALF_THICKNESS));
  world.createCollider(wall(offsetX + CONTAINER_WIDTH - WALL_HALF_THICKNESS));
  world.createCollider(
    slab(
      CONTAINER_WIDTH / 2,
      WALL_HALF_THICKNESS,
      CONTAINER_WIDTH / 2 + offsetX,
      DANGER_LINE_Y - WALL_HALF_THICKNESS + offsetY,
    ).setCollisionGroups(GROUPS_CEILING_ONLY),
  );
  return floor.handle;
}

/**
 * The suika.world game loop on Rapier: gravity, collision events that merge equal fruit, the
 * ceiling groups and the kill-line counter. Used as ground truth by benchmarks and as the
 * overlay's physics, so what it predicts is what the game does.
 */
export class RealGame {
  score = 0;
  private readonly world: RAPIER.World;
  private readonly events: RAPIER.EventQueue;
  private readonly floorHandle: number;
  private readonly fruits = new Map<number, LiveFruit>();
  private falling: LiveFruit | null = null;
  private overflowTicks = 0;
  private dead = false;

  /** Starts from a list of resting fruit, or from an exact copy of a game in progress. */
  constructor(source: readonly FruitState[] | ExactState = []) {
    const rapierModule = engine();
    this.events = new rapierModule.EventQueue(true);
    if (isExactState(source)) {
      // Rapier answers an unreadable snapshot with null instead of throwing.
      const restored = rapierModule.World.restoreSnapshot(source.world) as RAPIER.World | null;
      if (!restored) {
        this.events.free();
        throw new Error("The physics snapshot could not be restored");
      }
      this.world = restored;
      this.floorHandle = source.floorHandle;
      for (const [handle, type] of source.fruitTypes) {
        this.adoptFruit(handle, type);
      }
      this.falling = source.fallingHandle === null ? null : (this.fruits.get(source.fallingHandle) ?? null);
      this.overflowTicks = source.overflowTicks;
      return;
    }
    this.world = new rapierModule.World({ x: 0, y: GRAVITY_Y });
    this.floorHandle = buildContainer(this.world);
    for (const fruit of source) {
      this.createFruit(fruit);
    }
  }

  get isDead(): boolean {
    return this.dead;
  }

  get hasFallingFruit(): boolean {
    return this.falling !== null;
  }

  /**
   * Releases a fruit from the spawn height at rest, as the game does. Returns the fruit's
   * handle, which `positionOf` follows until the fruit merges away.
   */
  drop(type: number, x: number): number {
    this.falling = this.createFruit({
      type,
      x,
      y: SPAWN_Y,
      vx: 0,
      vy: 0,
      angle: INITIAL_FRUIT_ANGLE,
      angularVelocity: 0,
    });
    return this.falling.collider.handle;
  }

  /** Where a fruit is now, or null once it has merged into another fruit. */
  positionOf(handle: number): { x: number; y: number } | null {
    const fruit = this.fruits.get(handle);
    if (!fruit) {
      return null;
    }
    const { x, y } = fruit.body.translation();
    return { x, y };
  }

  step(): void {
    this.world.step(this.events);
    for (const fruit of this.fruits.values()) {
      const rising = fruit.body.linvel().y < RISING_SPEED;
      fruit.collider.setCollisionGroups(rising ? GROUPS_RISING : GROUPS_SETTLED);
    }
    this.events.drainCollisionEvents((first, second, started) => {
      if (started) {
        this.handleContact(first, second);
      }
    });
    this.overflowTicks = this.topEdge() < DANGER_LINE_Y ? this.overflowTicks + 1 : 0;
    this.dead = this.dead || this.overflowTicks > KILL_GRACE_TICKS;
  }

  /** Highest resting fruit edge; the falling fruit is ignored until it lands. */
  topEdge(): number {
    let top = Infinity;
    for (const fruit of this.fruits.values()) {
      if (fruit === this.falling) {
        continue;
      }
      top = Math.min(top, fruit.body.translation().y - getFruitSpec(fruit.type).radius);
    }
    return top;
  }

  /** Positions and velocities of every fruit; a plain-data view, not a restorable copy. */
  snapshot(): FruitState[] {
    return [...this.fruits.values()].map((fruit) => {
      const position = fruit.body.translation();
      const velocity = fruit.body.linvel();
      return {
        type: fruit.type,
        x: position.x,
        y: position.y,
        vx: velocity.x,
        vy: velocity.y,
        angle: fruit.body.rotation(),
        angularVelocity: fruit.body.angvel(),
      };
    });
  }

  /** An exact copy of this game that `new RealGame(state)` continues identically. */
  capture(): ExactState {
    return {
      world: this.world.takeSnapshot(),
      fruitTypes: [...this.fruits.entries()].map(([handle, fruit]) => [handle, fruit.type]),
      floorHandle: this.floorHandle,
      fallingHandle: this.falling ? this.falling.collider.handle : null,
      overflowTicks: this.overflowTicks,
    };
  }

  isCalm(linearLimit: number, angularLimit: number): boolean {
    if (this.falling) {
      return false;
    }
    for (const fruit of this.fruits.values()) {
      const velocity = fruit.body.linvel();
      const exceedsLinear = Math.hypot(velocity.x, velocity.y) >= linearLimit;
      if (exceedsLinear || Math.abs(fruit.body.angvel()) >= angularLimit) {
        return false;
      }
    }
    return true;
  }

  dispose(): void {
    this.events.free();
    this.world.free();
  }

  private createFruit(state: FruitState): LiveFruit {
    const rapierModule = engine();
    const body = this.world.createRigidBody(
      rapierModule.RigidBodyDesc.dynamic()
        .setCcdEnabled(true)
        .setTranslation(state.x, state.y)
        .setRotation(state.angle)
        .setLinvel(state.vx, state.vy)
        .setAngvel(state.angularVelocity)
        .setLinearDamping(LINEAR_DAMPING),
    );
    const collider = this.world.createCollider(
      rapierModule.ColliderDesc.ball(getFruitSpec(state.type).radius)
        .setFriction(FRUIT_FRICTION)
        .setDensity(FRUIT_DENSITY)
        .setCollisionGroups(GROUPS_SETTLED)
        .setRestitution(FRUIT_RESTITUTION),
      body,
    );
    collider.setActiveEvents(rapierModule.ActiveEvents.COLLISION_EVENTS);
    const fruit: LiveFruit = { type: state.type, body, collider };
    this.fruits.set(collider.handle, fruit);
    return fruit;
  }

  /** Wraps a fruit that already exists in a restored world. */
  private adoptFruit(handle: number, type: number): void {
    const collider = this.world.getCollider(handle);
    const body = collider.parent();
    if (!body) {
      throw new Error(`Restored collider ${handle} has no body`);
    }
    this.fruits.set(handle, { type, body, collider });
  }

  private removeFruit(fruit: LiveFruit): void {
    this.world.removeRigidBody(fruit.body);
    this.fruits.delete(fruit.collider.handle);
  }

  private handleContact(firstHandle: number, secondHandle: number): void {
    this.landFallingFruit(firstHandle, secondHandle);
    const first = this.fruits.get(firstHandle);
    const second = this.fruits.get(secondHandle);
    if (!first || !second || first.type !== second.type) {
      return;
    }
    const merged = getMergeOutcome(first.type);
    if (!merged) {
      return;
    }
    this.score += merged.score;
    const firstPosition = first.body.translation();
    const secondPosition = second.body.translation();
    this.removeFruit(first);
    this.removeFruit(second);
    if (merged.output === null) {
      return;
    }
    this.createFruit({
      type: merged.output,
      x: (firstPosition.x + secondPosition.x) / 2,
      y: (firstPosition.y + secondPosition.y) / 2,
      vx: 0,
      vy: 0,
      angle: INITIAL_FRUIT_ANGLE,
      angularVelocity: 0,
    });
  }

  private landFallingFruit(firstHandle: number, secondHandle: number): void {
    if (!this.falling) {
      return;
    }
    const fallingHandle = this.falling.collider.handle;
    if (firstHandle !== fallingHandle && secondHandle !== fallingHandle) {
      return;
    }
    const other = firstHandle === fallingHandle ? secondHandle : firstHandle;
    if (other === this.floorHandle || this.fruits.has(other)) {
      this.falling = null;
    }
  }
}
