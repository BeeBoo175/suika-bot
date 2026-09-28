import { RealGame } from "@suika/engine";
import { BAG_TYPES } from "./fruit-queue";
import { playReplayDrops, ReplayDrop } from "./replay-format";
import { encodeObservation, nearestColumn } from "./suika-env";

/** suika.world deals bags of ten, two of each small fruit, aligned from a game's first drop. */
const BAG_SIZE = 10;
const COPIES_PER_BAG = 2;

/** One expert decision: the board as the player saw it and the column nearest to their drop. */
export interface ExpertExample {
  readonly observation: number[];
  readonly column: number;
  /** Which drop of the recorded game this is, counting from 0. */
  readonly drop: number;
}

/**
 * What the current bag still holds once the fruit after drop `index` has been dealt, the same
 * count a practice game reports. Recorded games always deal full bags (checked on all 300 top
 * boards), so the counts follow from the drops alone.
 */
export function bagRemainingAfterNext(drops: readonly ReplayDrop[], index: number): number[] {
  const nextIndex = index + 1;
  const bagStart = Math.floor(nextIndex / BAG_SIZE) * BAG_SIZE;
  const remaining = new Array<number>(BAG_TYPES).fill(COPIES_PER_BAG);
  for (let dealt = bagStart; dealt <= nextIndex; dealt++) {
    const type = drops[dealt]!.type;
    if (type < 1 || type > BAG_TYPES || remaining[type - 1] === 0) {
      throw new Error(`drop ${dealt} deals type ${type}, which its bag of ${BAG_SIZE} cannot hold`);
    }
    remaining[type - 1]!--;
  }
  return remaining;
}

/**
 * Replays one recorded board on the exact engine and turns every drop that has a known next fruit
 * into an example, encoding the board at the moment of the drop as the player saw it.
 */
export function expertExamples(drops: readonly ReplayDrop[], columns: number): ExpertExample[] {
  const examples: ExpertExample[] = [];
  const game = new RealGame();
  playReplayDrops(game, drops, {
    stopAtDeath: true,
    beforeDrop: (index, drop) => {
      const next = drops[index + 1];
      if (!next) {
        return;
      }
      examples.push({
        observation: encodeObservation(game.snapshot(), drop.type, next.type, bagRemainingAfterNext(drops, index)),
        column: nearestColumn(drop.type, drop.x, columns),
        drop: index,
      });
    },
  });
  game.dispose();
  return examples;
}
