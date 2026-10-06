import type { AdvisorEvent } from "./drop-advisor";

/** An evaluation that has not settled after this long is abandoned so the advisor can retry. */
export const EVALUATION_TIMEOUT_MS = 6000;
/** Pause before retrying a board whose evaluation failed, so a persistent fault cannot spin. */
export const RETRY_AFTER_FAILURE_MS = 1000;
/** The same diagnostic is queued again only after this long, so a repeating fault stays readable. */
export const EVENT_REPEAT_MS = 20_000;
const MAX_QUEUED_EVENTS = 20;
const MAX_ERROR_TEXT = 400;

function describeError(error: unknown): string {
  if (error instanceof Error) {
    return (error.stack ?? `${error.name}: ${error.message}`).slice(0, MAX_ERROR_TEXT);
  }
  return String(error).slice(0, MAX_ERROR_TEXT);
}

/**
 * Owns the one in-flight advice evaluation: hands out tickets so a late result of an abandoned
 * evaluation is ignored, abandons hung evaluations, pauses after failures, and queues what went
 * wrong for the overlay to log. Without it a swallowed error or a promise that never settles
 * leaves the advisor silent for the rest of the game.
 */
export class EvaluationGuard {
  private ticket = 0;
  private running = false;
  private startedAt = 0;
  private retryAt = 0;
  private readonly queued: AdvisorEvent[] = [];
  private readonly lastQueuedAt = new Map<string, number>();

  constructor(private readonly now: () => number) {}

  get isRunning(): boolean {
    return this.running;
  }

  get runningMs(): number {
    return this.running ? this.now() - this.startedAt : 0;
  }

  /** True when no evaluation runs and the pause after the last failure is over. */
  canStart(): boolean {
    return !this.running && this.now() >= this.retryAt;
  }

  /** Marks an evaluation as running; its ticket identifies it when it settles. */
  begin(): number {
    this.ticket += 1;
    this.running = true;
    this.startedAt = this.now();
    return this.ticket;
  }

  isCurrent(ticket: number): boolean {
    return ticket === this.ticket;
  }

  /** Ends the evaluation the ticket belongs to; an abandoned evaluation's ticket does nothing. */
  finish(ticket: number): void {
    if (this.isCurrent(ticket)) {
      this.running = false;
    }
  }

  /** Records a failed evaluation; true when the failure belongs to the current evaluation. */
  fail(ticket: number, error: unknown): boolean {
    if (!this.isCurrent(ticket)) {
      return false;
    }
    this.running = false;
    this.retryAt = this.now() + RETRY_AFTER_FAILURE_MS;
    this.report("advice-error", describeError(error));
    return true;
  }

  /** Abandons an evaluation that outlived the timeout; true when it did. */
  abandonIfHung(): boolean {
    if (!this.running || this.runningMs <= EVALUATION_TIMEOUT_MS) {
      return false;
    }
    const waited = Math.round(this.runningMs);
    this.ticket += 1;
    this.running = false;
    this.retryAt = this.now() + RETRY_AFTER_FAILURE_MS;
    this.report("advice-timeout", `no result after ${waited} ms`);
    return true;
  }

  report(event: string, message: string): void {
    const key = `${event}:${message}`;
    const last = this.lastQueuedAt.get(key);
    if (last !== undefined && this.now() - last < EVENT_REPEAT_MS) {
      return;
    }
    this.lastQueuedAt.set(key, this.now());
    if (this.queued.length < MAX_QUEUED_EVENTS) {
      this.queued.push({ event, message });
    }
  }

  reportError(event: string, error: unknown): void {
    this.report(event, describeError(error));
  }

  drainEvents(): AdvisorEvent[] {
    return this.queued.splice(0, this.queued.length);
  }
}
