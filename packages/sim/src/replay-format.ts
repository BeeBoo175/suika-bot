import { gunzipSync } from "node:zlib";
import type { RealGame } from "@suika/engine";

/** One drop in a suika.world replay: server tick, fruit type and horizontal position. */
export interface ReplayDrop {
  readonly tick: number;
  readonly type: number;
  readonly x: number;
}

export interface Replay {
  /** Drops per player id; singleplayer replays hold exactly one board. */
  readonly boards: ReadonlyMap<string, readonly ReplayDrop[]>;
}

/** Physics steps the game runs per server tick (client rate 60 Hz over server rate 10 Hz). */
export const STEPS_PER_TICK = 6;

export interface ReplayPlayback {
  /** First drop to play, and the physics steps already taken before it. */
  readonly start?: number;
  readonly steps?: number;
  /** Stop stepping and dropping once the game is over, as the live game does. */
  readonly stopAtDeath?: boolean;
  /** Called at each drop's tick, just before the drop. */
  readonly beforeDrop?: (index: number, drop: ReplayDrop) => void;
}

/**
 * Plays recorded drops on `game`: steps the physics to each drop's tick, then drops the fruit
 * there. Returns the physics steps taken in all, so a later call can resume from them.
 */
export function playReplayDrops(game: RealGame, drops: readonly ReplayDrop[], playback: ReplayPlayback = {}): number {
  const over = () => playback.stopAtDeath === true && game.isDead;
  let steps = playback.steps ?? 0;
  for (let index = playback.start ?? 0; index < drops.length && !over(); index++) {
    const drop = drops[index]!;
    while (steps < drop.tick * STEPS_PER_TICK && !over()) {
      game.step();
      steps++;
    }
    playback.beforeDrop?.(index, drop);
    game.drop(drop.type, drop.x);
  }
  return steps;
}

/**
 * Decodes the gzip + Bebop file served at replays.suika.world/<game id>:
 * a map of player id to drops, each drop being uint32 tick, byte type, float32 x.
 */
export function decodeReplay(compressed: Uint8Array): Replay {
  const raw = gunzipSync(compressed);
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  let offset = 0;
  const readUint32 = (): number => {
    const value = view.getUint32(offset, true);
    offset += 4;
    return value;
  };
  const boards = new Map<string, ReplayDrop[]>();
  const boardCount = readUint32();
  for (let board = 0; board < boardCount; board++) {
    const idLength = readUint32();
    const id = Buffer.from(raw.buffer, raw.byteOffset + offset, idLength).toString("utf8");
    offset += idLength;
    const dropCount = readUint32();
    const drops: ReplayDrop[] = [];
    for (let i = 0; i < dropCount; i++) {
      const tick = readUint32();
      const type = view.getUint8(offset);
      offset += 1;
      const x = view.getFloat32(offset, true);
      offset += 4;
      drops.push({ tick, type, x });
    }
    boards.set(id, drops);
  }
  if (offset !== raw.length) {
    throw new Error(`Replay has ${raw.length - offset} unread trailing bytes`);
  }
  return { boards };
}
