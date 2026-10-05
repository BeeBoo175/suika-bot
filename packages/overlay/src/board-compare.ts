/** A settled fruit in world units. */
export interface BoardFruit {
  readonly type: number;
  readonly x: number;
  readonly y: number;
}

export interface BoardComparison {
  readonly predictedCount: number;
  readonly actualCount: number;
  /** Fruit paired between the two boards by type and nearest position. */
  readonly matched: number;
  readonly meanError: number;
  readonly maxError: number;
  /** True when the fruit counts differ or any pair is further apart than the threshold. */
  readonly divergent: boolean;
}

/** World-unit distance beyond which a predicted and a real resting fruit count as diverged. */
export const DIVERGENT_ERROR = 0.005;

interface Pair {
  readonly predictedIndex: number;
  readonly actualIndex: number;
  readonly distance: number;
}

function sameTypePairs(predicted: readonly BoardFruit[], actual: readonly BoardFruit[]): Pair[] {
  const pairs: Pair[] = [];
  predicted.forEach((p, predictedIndex) => {
    actual.forEach((a, actualIndex) => {
      if (p.type === a.type) {
        pairs.push({ predictedIndex, actualIndex, distance: Math.hypot(p.x - a.x, p.y - a.y) });
      }
    });
  });
  return pairs.sort((left, right) => left.distance - right.distance);
}

/**
 * Pairs fruit of the same type greedily from the closest pair outward, so the error measures
 * how far the live game's board ended up from the advisor's simulated one.
 */
export function compareBoards(predicted: readonly BoardFruit[], actual: readonly BoardFruit[]): BoardComparison {
  const usedPredicted = new Set<number>();
  const usedActual = new Set<number>();
  let errorSum = 0;
  let maxError = 0;
  for (const pair of sameTypePairs(predicted, actual)) {
    if (usedPredicted.has(pair.predictedIndex) || usedActual.has(pair.actualIndex)) {
      continue;
    }
    usedPredicted.add(pair.predictedIndex);
    usedActual.add(pair.actualIndex);
    errorSum += pair.distance;
    maxError = Math.max(maxError, pair.distance);
  }
  const matched = usedPredicted.size;
  return {
    predictedCount: predicted.length,
    actualCount: actual.length,
    matched,
    meanError: matched === 0 ? 0 : errorSum / matched,
    maxError,
    divergent: predicted.length !== actual.length || maxError > DIVERGENT_ERROR,
  };
}
