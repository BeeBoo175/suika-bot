/** The game stops stepping its physics once it is over, so this much silence means game over. */
export const GAME_OVER_SILENCE_MS = 2500;

export function isGameOverSilence(lastStepAt: number | null, now: number): boolean {
  return lastStepAt !== null && now - lastStepAt > GAME_OVER_SILENCE_MS;
}

export interface SessionTick {
  readonly over: boolean;
  /** Identifies the game in progress; changes whenever a new game starts. */
  readonly gameId: string;
  /** Set on the single tick where a game starts or ends. */
  readonly change: "started" | "ended" | null;
}

function compactTimestamp(date: Date): string {
  const pad = (value: number) => String(value).padStart(2, "0");
  return (
    `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}-` +
    `${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`
  );
}

/**
 * Tells games apart: a game ends when the physics goes quiet and a new one starts when it steps
 * again. A hidden tab pauses the game too, so those ticks never count as a game ending.
 */
export class GameSession {
  private over = false;
  private gameId = "";

  update(now: number, lastStepAt: number | null, pageVisible: boolean, clock: Date = new Date()): SessionTick {
    if (!pageVisible) {
      return { over: this.over, gameId: this.gameId, change: null };
    }
    const over = isGameOverSilence(lastStepAt, now);
    let change: SessionTick["change"] = null;
    if (over && !this.over) {
      change = "ended";
    }
    if (!over && (this.over || this.gameId === "") && lastStepAt !== null) {
      this.gameId = compactTimestamp(clock);
      change = "started";
    }
    this.over = over;
    return { over, gameId: this.gameId, change };
  }
}
