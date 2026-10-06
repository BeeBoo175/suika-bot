/** No drop for this long during autoplay counts as a stall worth reporting. */
export const STALL_AFTER_MS = 10_000;
/** While a stall lasts it is reported again at this interval. */
export const STALL_REPEAT_MS = 30_000;

export interface StallCheck {
  readonly autoplaying: boolean;
  /** True while a game is on screen and readable. */
  readonly live: boolean;
  readonly now: number;
  readonly lastDropAt: number;
  readonly gameStartedAt: number;
}

/** Decides when autoplay has been silent long enough to log one stall report. */
export class StallWatch {
  private lastReportAt = -Infinity;

  /** Milliseconds since the last drop (or the game start) when a report is due, otherwise null. */
  check(state: StallCheck): number | null {
    if (!state.autoplaying || !state.live) {
      return null;
    }
    const since = state.now - Math.max(state.lastDropAt, state.gameStartedAt);
    if (since < STALL_AFTER_MS || state.now - this.lastReportAt < STALL_REPEAT_MS) {
      return null;
    }
    this.lastReportAt = state.now;
    return since;
  }
}
