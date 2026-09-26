/** Mirrors suika.world's queue: shuffled bags holding two of each of the five smallest fruit. */
const BAG: readonly number[] = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5];

export function seededRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

export function* fruitQueue(seed: number): Generator<number> {
  const random = seededRandom(seed);
  while (true) {
    const bag = [...BAG];
    for (let i = bag.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [bag[i], bag[j]] = [bag[j]!, bag[i]!];
    }
    yield* bag;
  }
}
