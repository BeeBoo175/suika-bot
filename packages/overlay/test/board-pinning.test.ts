import { describe, expect, it } from "vitest";
import { PINNED_MAX_DISPLACEMENT, PINNED_TICKS_REQUIRED, PinnedBoardTracker } from "../src/board-pinning";

const BOARD = [
  { type: 1, x: 0.1, y: 0.39 },
  { type: 4, x: 0.259, y: 0.228 },
];

function feed(tracker: PinnedBoardTracker, ticks: number, board = BOARD): boolean {
  let pinned = false;
  for (let tick = 0; tick < ticks; tick += 1) {
    pinned = tracker.update(board);
  }
  return pinned;
}

describe("pinned board tracker", () => {
  it("calls a board pinned once it has not moved for enough consecutive ticks", () => {
    const tracker = new PinnedBoardTracker();
    expect(feed(tracker, PINNED_TICKS_REQUIRED)).toBe(false);
    expect(tracker.update(BOARD)).toBe(true);
  });

  it("restarts the count when a fruit moves more than the threshold", () => {
    const tracker = new PinnedBoardTracker();
    feed(tracker, PINNED_TICKS_REQUIRED + 3);
    const shifted = [BOARD[0]!, { ...BOARD[1]!, y: BOARD[1]!.y + PINNED_MAX_DISPLACEMENT * 2 }];
    expect(tracker.update(shifted)).toBe(false);
    expect(feed(tracker, PINNED_TICKS_REQUIRED - 1, shifted)).toBe(false);
    expect(tracker.update(shifted)).toBe(true);
  });

  it("tolerates jitter smaller than the threshold", () => {
    const tracker = new PinnedBoardTracker();
    let pinned = false;
    for (let tick = 0; tick < PINNED_TICKS_REQUIRED + 3; tick += 1) {
      const nudge = tick % 2 === 0 ? 0 : PINNED_MAX_DISPLACEMENT / 2;
      pinned = tracker.update([BOARD[0]!, { ...BOARD[1]!, x: BOARD[1]!.x + nudge }]);
    }
    expect(pinned).toBe(true);
  });

  it("never calls a creeping fruit pinned", () => {
    const tracker = new PinnedBoardTracker();
    let pinned = false;
    for (let tick = 0; tick < 40; tick += 1) {
      pinned = tracker.update([BOARD[0]!, { ...BOARD[1]!, y: BOARD[1]!.y + tick * 0.004 }]);
    }
    expect(pinned).toBe(false);
  });

  it("restarts the count when a fruit appears or merges away", () => {
    const tracker = new PinnedBoardTracker();
    feed(tracker, PINNED_TICKS_REQUIRED + 3);
    expect(tracker.update([BOARD[0]!])).toBe(false);
  });
});
