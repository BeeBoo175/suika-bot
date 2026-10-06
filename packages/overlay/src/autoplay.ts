import type { DropAdvice } from "./drop-advisor";
import { isGameOverSilence } from "./game-session";

export type AutoAction = { readonly kind: "drop"; readonly worldX: number } | { readonly kind: "restart" };

export interface AutoplayState {
  readonly advice: DropAdvice | null;
  readonly now: number;
  /** When the game last stepped its physics; null before the first step. */
  readonly lastStepAt: number | null;
  readonly pageVisible: boolean;
}

const RESTART_COOLDOWN_MS = 4000;
const MIN_DROP_INTERVAL_MS = 350;
/** Brief hold time before auto-dropping; OnnxDropAdvisor already waits 2 calm ticks first. */
const ADVICE_HOLD_MS = 250;
/** A drop can be ignored while the game's own cooldown runs; try the same advice again. */
const DROP_RETRY_MS = 1200;

function adviceKey(advice: DropAdvice): string {
  return advice.signature ?? advice.x.toFixed(4);
}

export interface AutoplayerOptions {
  readonly enabled?: boolean;
  readonly autoRestart?: boolean;
}

/** Turns advice into inputs: drops each recommendation once and restarts after game over. */
export class Autoplayer {
  private enabled: boolean;
  private restartsGames: boolean;
  private lastDropSignature: string | null = null;
  private lastDropAt = -Infinity;
  private lastRestartAt = -Infinity;
  private watchedSignature: string | null = null;
  private watchedSince = 0;

  constructor(options: AutoplayerOptions = {}) {
    this.enabled = options.enabled ?? false;
    this.restartsGames = options.autoRestart ?? false;
  }

  get isEnabled(): boolean {
    return this.enabled;
  }

  toggle(): boolean {
    this.enabled = !this.enabled;
    return this.enabled;
  }

  /** When the last drop was sent; negative infinity before the first one. */
  get lastDropTime(): number {
    return this.lastDropAt;
  }

  get autoRestart(): boolean {
    return this.restartsGames;
  }

  toggleAutoRestart(): boolean {
    this.restartsGames = !this.restartsGames;
    return this.restartsGames;
  }

  decide(state: AutoplayState): AutoAction | null {
    if (!this.enabled || !state.pageVisible) {
      return null;
    }
    if (isGameOverSilence(state.lastStepAt, state.now)) {
      return this.afterGameOver(state.now);
    }
    return this.nextDrop(state);
  }

  private afterGameOver(now: number): AutoAction | null {
    if (!this.restartsGames) {
      this.enabled = false;
      this.lastDropSignature = null;
      this.watchedSignature = null;
      return null;
    }
    return now - this.lastRestartAt > RESTART_COOLDOWN_MS ? this.restart(now) : null;
  }

  private restart(now: number): AutoAction {
    this.lastRestartAt = now;
    this.lastDropSignature = null;
    this.watchedSignature = null;
    return { kind: "restart" };
  }

  private hasHeldLongEnough(signature: string, now: number): boolean {
    if (signature !== this.watchedSignature) {
      this.watchedSignature = signature;
      this.watchedSince = now;
    }
    return now - this.watchedSince >= ADVICE_HOLD_MS;
  }

  private nextDrop({ advice, now }: AutoplayState): AutoAction | null {
    if (!advice) {
      this.watchedSignature = null;
      return null;
    }
    const sig = adviceKey(advice);
    if (!this.hasHeldLongEnough(sig, now) || now - this.lastDropAt < MIN_DROP_INTERVAL_MS) {
      return null;
    }
    const isNewAdvice = sig !== this.lastDropSignature;
    if (!isNewAdvice && now - this.lastDropAt < DROP_RETRY_MS) {
      return null;
    }
    this.lastDropSignature = sig;
    this.lastDropAt = now;
    return { kind: "drop", worldX: advice.x };
  }
}
