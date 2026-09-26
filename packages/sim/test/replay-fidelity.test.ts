import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { beforeAll, describe, expect, it } from "vitest";
import { RealGame } from "@suika/engine";
import { loadEngine } from "../src/load-engine";
import { decodeReplay, playReplayDrops, ReplayDrop } from "../src/replay-format";

/**
 * A recorded top-score suika.world game (2,650 drops, committed as a fixture) is the ground truth
 * for the physics and the game rules: replaying it must reproduce the recorded score, and cutting
 * the run at any point and resuming from an exact copy must change nothing.
 */
const REPLAY_PATH = resolve(__dirname, "fixtures/top-game-30732.bin");
const RECORDED_SCORE = 30732;
const CUT_POINTS = [300, 1200, 2400];

interface Cut {
  readonly dropIndex: number;
  readonly steps: number;
  readonly score: number;
  readonly state: ReturnType<RealGame["capture"]>;
}

function loadDrops(): readonly ReplayDrop[] {
  const [drops] = [...decodeReplay(readFileSync(REPLAY_PATH)).boards.values()];
  return drops!;
}

beforeAll(async () => {
  await loadEngine();
});

describe("recorded game", () => {
  it("reproduces the recorded final score and survives cut-and-resume from exact copies", () => {
    const drops = loadDrops();
    const straight = new RealGame();
    const cuts: Cut[] = [];
    let steps = 0;
    for (let index = 0; index < drops.length; index++) {
      if (CUT_POINTS.includes(index)) {
        cuts.push({ dropIndex: index, steps, score: straight.score, state: straight.capture() });
      }
      steps = playReplayDrops(straight, drops.slice(0, index + 1), { start: index, steps });
    }
    expect(straight.score).toBe(RECORDED_SCORE);

    for (const cut of cuts) {
      const resumed = new RealGame(cut.state);
      playReplayDrops(resumed, drops, { start: cut.dropIndex, steps: cut.steps });
      expect(cut.score + resumed.score).toBe(RECORDED_SCORE);
      expect(resumed.snapshot()).toEqual(straight.snapshot());
      resumed.dispose();
    }
    straight.dispose();
  }, 120_000);
});
