/**
 * Replays every recorded board of the replay files in a folder and prints, as JSON, when each one
 * ends: a faithful engine keeps a board alive through its last recorded drop and ends it soon
 * after, since the recording stops when the player's game does.
 * Usage: npx vite-node packages/sim/scripts/replay-check.ts <replay folder>
 */
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { RealGame } from "@suika/engine";
import { loadEngine } from "../src/load-engine";
import { decodeReplay, playReplayDrops, STEPS_PER_TICK, type ReplayDrop } from "../src/replay-format";

/** Server ticks per second. */
const TICKS_PER_SECOND = 10;
/** A board still alive this long after its last drop did not end as recorded. */
const WATCHED_SECONDS = 60;

interface BoardEnd {
  readonly file: string;
  readonly board: number;
  readonly drops: number;
  readonly dropsPlayed: number;
  /** The score when the watch ended: what the player of this board reached. */
  readonly score: number;
  /** Seconds from the last recorded drop to the death; null when still alive after the watch. */
  readonly secondsToDeath: number | null;
}

function boardEnd(file: string, board: number, drops: readonly ReplayDrop[]): BoardEnd {
  const game = new RealGame();
  let dropsPlayed = 0;
  playReplayDrops(game, drops, { stopAtDeath: true, beforeDrop: () => dropsPlayed++ });
  let steps = 0;
  const limit = WATCHED_SECONDS * TICKS_PER_SECOND * STEPS_PER_TICK;
  while (!game.isDead && steps < limit) {
    game.step();
    steps++;
  }
  const secondsToDeath = game.isDead ? steps / (TICKS_PER_SECOND * STEPS_PER_TICK) : null;
  const { score } = game;
  game.dispose();
  return { file, board, drops: drops.length, dropsPlayed, score, secondsToDeath };
}

const folder = process.argv[2];
if (!folder) {
  throw new Error("name the folder of replay files");
}
await loadEngine();
const ends: BoardEnd[] = [];
for (const file of readdirSync(folder)
  .filter((name) => name.endsWith(".bin"))
  .sort()) {
  const boards = [...decodeReplay(readFileSync(join(folder, file))).boards.values()];
  boards.forEach((drops, board) => ends.push(boardEnd(file, board, drops)));
}
process.stdout.write(JSON.stringify(ends));
