import type { FruitType } from "@suika/core";

/** suika.world deals shuffled bags of ten: two of each of the five smallest fruit. */
export const BAG_SIZE = 10;
export const BAG_TYPES = 5;
const COPIES_PER_BAG = 2;
/** Mean count per fruit over every bag position (nine to none left), used when nothing is known. */
const UNKNOWN_BAG_COUNT = (BAG_SIZE - 1) / 2 / BAG_TYPES;

/** The parts of a settled board the tracker reads; a `GameObservation` satisfies it. */
export interface TurnView {
  readonly fruits: readonly { readonly type: FruitType }[];
  readonly held: FruitType;
  readonly next: FruitType | null;
}

function fruitMixKey(fruits: TurnView["fruits"]): string {
  return fruits
    .map((fruit) => fruit.type)
    .sort((a, b) => a - b)
    .join(",");
}

function isBagFruit(type: number): boolean {
  return type >= 1 && type <= BAG_TYPES;
}

/** True when every bag implied by `offset` holds at most two of each fruit. */
function fitsOffset(dealt: readonly number[], offset: number): boolean {
  const counts = new Map<number, number>();
  for (let i = 0; i < dealt.length; i += 1) {
    const type = dealt[i]!;
    if (!isBagFruit(type)) {
      return false;
    }
    const bag = Math.floor((offset + i) / BAG_SIZE);
    const key = bag * (BAG_TYPES + 1) + type;
    const count = (counts.get(key) ?? 0) + 1;
    if (count > COPIES_PER_BAG) {
      return false;
    }
    counts.set(key, count);
  }
  return true;
}

/**
 * What the current bag still holds after the next fruit was dealt, when `dealt[0]` sits at
 * position `offset` of the deal order. Fruit dealt before tracking began are spread over the
 * types not yet seen in their bag, so the total stays exact even when their types are unknown.
 */
function remainingForOffset(dealt: readonly number[], offset: number): number[] {
  const nextPosition = offset + dealt.length - 1;
  const bagStart = Math.floor(nextPosition / BAG_SIZE) * BAG_SIZE;
  const left = new Array<number>(BAG_TYPES).fill(COPIES_PER_BAG);
  for (let position = Math.max(bagStart, offset); position <= nextPosition; position += 1) {
    const type = dealt[position - offset]!;
    left[type - 1]! -= 1;
  }
  const remainingTotal = BAG_SIZE - (nextPosition - bagStart + 1);
  const leftTotal = left.reduce((sum, count) => sum + count, 0);
  if (leftTotal === 0) {
    return left;
  }
  const scale = remainingTotal / leftTotal;
  return left.map((count) => count * scale);
}

/**
 * Follows the fruit the game deals so the advisor can send the model the same bag counts it saw in
 * training. A drop always changes the mix of fruit types on a settled board, so a settled board with
 * a new mix marks one deal. An empty board is a new game, whose first held fruit opens a bag; when
 * tracking starts mid-game, every bag position that fits the deals seen so far stays possible and
 * the counts are averaged over them until the deals pin it down.
 */
export class BagTracker {
  private dealt: number[] = [];
  private offsets: number[] = [];
  private lastMixKey = "";

  /** Records a settled board; boards with no readable next fruit are ignored. */
  observe(turn: TurnView): void {
    if (turn.next === null) {
      return;
    }
    if (turn.fruits.length === 0) {
      this.restart(turn, [0], "");
      return;
    }
    const mixKey = fruitMixKey(turn.fruits);
    if (this.dealt.length === 0) {
      this.restart(turn, allOffsets(), mixKey);
      return;
    }
    if (mixKey === this.lastMixKey) {
      return;
    }
    if (turn.held !== this.dealt[this.dealt.length - 1]) {
      this.restart(turn, allOffsets(), mixKey);
      return;
    }
    this.dealt.push(turn.next);
    this.lastMixKey = mixKey;
    this.offsets = this.offsets.filter((offset) => fitsOffset(this.dealt, offset));
    if (this.offsets.length === 0) {
      this.restart(turn, allOffsets(), mixKey);
    }
  }

  /** Expected count of each bag fruit (cherry first) left after the next fruit was dealt. */
  remaining(): number[] {
    if (this.offsets.length === 0) {
      return new Array<number>(BAG_TYPES).fill(UNKNOWN_BAG_COUNT);
    }
    const sum = new Array<number>(BAG_TYPES).fill(0);
    for (const offset of this.offsets) {
      const counts = remainingForOffset(this.dealt, offset);
      counts.forEach((count, index) => {
        sum[index]! += count;
      });
    }
    return sum.map((total) => total / this.offsets.length);
  }

  /** True once the position in the bag is known exactly. */
  get pinned(): boolean {
    return this.offsets.length === 1;
  }

  private restart(turn: TurnView, offsets: number[], mixKey: string): void {
    this.dealt = [turn.held, turn.next ?? turn.held];
    this.lastMixKey = mixKey;
    this.offsets = offsets.filter((offset) => fitsOffset(this.dealt, offset));
  }
}

function allOffsets(): number[] {
  return Array.from({ length: BAG_SIZE }, (_, offset) => offset);
}
