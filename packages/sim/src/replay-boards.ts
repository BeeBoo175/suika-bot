import { readFileSync } from "node:fs";
import { RealGame } from "@suika/engine";
import { decodeReplay, playReplayDrops } from "./replay-format";
import type { StartBoard } from "./suika-env";
import { stepUntilCalm } from "./suika-env";

/**
 * The settled board of a recorded game after its first `drop` drops, as a training start. Boards
 * are cached per file and drop, since many episodes start from the same few positions.
 */
export class ReplayBoards {
  private readonly cache = new Map<string, StartBoard>();

  boardAt(path: string, drop: number, boardIndex = 0): StartBoard {
    const key = `${path}#${boardIndex}#${drop}`;
    const cached = this.cache.get(key);
    if (cached) {
      return cached;
    }
    const boards = [...decodeReplay(readFileSync(path)).boards.values()];
    const drops = boards[boardIndex];
    if (!drops) {
      throw new Error(`${path} has ${boards.length} boards, no board ${boardIndex}`);
    }
    if (!Number.isInteger(drop) || drop < 0 || drop > drops.length) {
      throw new Error(`${path} board ${boardIndex} has ${drops.length} drops, cannot start after ${drop}`);
    }
    const game = new RealGame();
    playReplayDrops(game, drops.slice(0, drop), { stopAtDeath: true });
    stepUntilCalm(game);
    if (game.isDead) {
      game.dispose();
      throw new Error(`${path} board ${boardIndex} is already over after ${drop} drops`);
    }
    const board = game.snapshot().map(({ type, x, y }) => ({ type, x, y }));
    game.dispose();
    this.cache.set(key, board);
    return board;
  }
}
