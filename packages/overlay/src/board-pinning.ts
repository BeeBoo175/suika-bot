import type { ObservedFruit } from "@suika/extractor";

/** A fruit that moves less than this between two ticks is not really moving (world units). */
export const PINNED_MAX_DISPLACEMENT = 0.001;
/** Consecutive ticks without real movement before a board with a twitching fruit counts as settled. */
export const PINNED_TICKS_REQUIRED = 5;

type BoardFruit = Pick<ObservedFruit, "type" | "x" | "y">;

/**
 * Spots boards that stay put although the physics keeps reporting small velocities, as a fruit
 * wedged against the wall or its neighbours does: the solver pushes it every step, so its speed
 * never reaches zero while it goes nowhere. Judging calm by speed alone then waits forever.
 */
export class PinnedBoardTracker {
  private previous: readonly BoardFruit[] = [];
  private stillTicks = 0;

  /** Feeds the latest board; true once it has not moved for enough consecutive ticks. */
  update(fruits: readonly BoardFruit[]): boolean {
    this.stillTicks = this.hasMoved(fruits) ? 0 : this.stillTicks + 1;
    this.previous = fruits.map(({ type, x, y }) => ({ type, x, y }));
    return this.stillTicks >= PINNED_TICKS_REQUIRED;
  }

  private hasMoved(fruits: readonly BoardFruit[]): boolean {
    if (fruits.length !== this.previous.length) {
      return true;
    }
    return fruits.some((fruit, index) => {
      const before = this.previous[index]!;
      return before.type !== fruit.type || Math.hypot(fruit.x - before.x, fruit.y - before.y) > PINNED_MAX_DISPLACEMENT;
    });
  }
}
