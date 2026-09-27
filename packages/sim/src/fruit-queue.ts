/** Mirrors suika.world's queue: shuffled bags holding two of each of the five smallest fruit. */
const BAG: readonly number[] = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5];
/** The fruit types a bag deals, cherry (1) to persimmon (5). */
export const BAG_TYPES = 5;

export function seededRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

/**
 * The game's fruit queue for one seed. Besides the next fruit it tells what is still left in the
 * current bag, which a player can work out from the fruit already dealt.
 */
export class FruitQueue {
  private readonly random: () => number;
  private bag: number[] = [];

  constructor(seed: number) {
    this.random = seededRandom(seed);
  }

  next(): number {
    if (this.bag.length === 0) {
      this.bag = this.shuffledBag();
    }
    return this.bag.pop()!;
  }

  /** How many of each type (cherry first) the current bag still holds; a fresh bag is not counted. */
  remaining(): number[] {
    const counts = new Array<number>(BAG_TYPES).fill(0);
    for (const type of this.bag) {
      counts[type - 1]!++;
    }
    return counts;
  }

  private shuffledBag(): number[] {
    const bag = [...BAG];
    for (let i = bag.length - 1; i > 0; i--) {
      const j = Math.floor(this.random() * (i + 1));
      [bag[i], bag[j]] = [bag[j]!, bag[i]!];
    }
    return bag;
  }
}
