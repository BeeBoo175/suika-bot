import {
  DANGER_LINE_Y,
  FLOOR_TOP_Y,
  FruitType,
  getFruitSpec,
  LEFT_WALL_INNER_X,
  RIGHT_WALL_INNER_X,
  SPAWN_Y,
} from "@suika/core";
import type { GameObservation } from "@suika/extractor";
import { DropAdvice } from "./drop-advisor";

/** How far the overlay has got; shown so a blank game never looks like a broken overlay. */
export type OverlayPhase =
  | "waiting-for-physics"
  | "waiting-for-held-fruit"
  | "waiting-for-canvas"
  | "game-over"
  | "watching";

export type ToggleState = "on" | "off";

export interface PanelModel {
  /** What the overlay is doing or waiting for; null when advice for the current board is shown. */
  readonly status: string | null;
  /** The live game's numbers, then the advice when there is any. */
  readonly lines: readonly string[];
  /** How close the pile's top is to the danger line, 0 to 1; null until the board is readable. */
  readonly pileHeight: number | null;
  readonly autoplay?: ToggleState;
  readonly autoRestart?: ToggleState;
  readonly modelLoaded?: boolean;
  readonly modelFailed?: boolean;
  /** True while the advisor's model is still on its way; the panel shows a throbber. */
  readonly modelLoading?: boolean;
}

const PHASE_TEXT: Record<Exclude<OverlayPhase, "watching">, string> = {
  "waiting-for-physics": "Waiting for the game's physics. Drop a fruit or reload the game.",
  "waiting-for-held-fruit": "Waiting for the held fruit to appear.",
  "waiting-for-canvas": "Waiting for the game canvas.",
  "game-over": "Game over. Start a new game to continue.",
};
const NO_ADVISOR_TEXT = "Watching the game. No advisor is loaded.";
const MODEL_FAILED_TEXT = "The model did not load. Reload the page and click the bookmark again.";
const WAITING_FOR_ADVICE_TEXT = "Waiting for advice on this board.";

const FALLING_VY_THRESHOLD = 0.05;
const SPAWN_RELEASE_BAND = 0.005;

/** Share of the height between floor and danger line that the settled pile's highest fruit reaches. */
export function pileHeightShare(observation: Pick<GameObservation, "fruits">): number {
  let highest = 0;
  for (const fruit of observation.fruits) {
    if (fruit.y <= SPAWN_Y + SPAWN_RELEASE_BAND || fruit.motion.vy > FALLING_VY_THRESHOLD) {
      continue;
    }
    const top = FLOOR_TOP_Y - (fruit.y - getFruitSpec(fruit.type).radius);
    highest = Math.max(highest, top);
  }
  return Math.min(highest / (FLOOR_TOP_Y - DANGER_LINE_Y), 1);
}

function fruitName(type: FruitType | null): string {
  return type === null ? "unknown" : getFruitSpec(type).name;
}

function liveLines(observation: GameObservation): string[] {
  const score = observation.score === null ? "unknown" : String(observation.score);
  return [
    `Score      ${score}`,
    `Held       ${fruitName(observation.held)}, next ${fruitName(observation.next)}`,
    `On board   ${observation.fruits.length} fruit`,
  ];
}

/** The advised column as a share of the container's inner width, left wall 0%, right wall 100%. */
function adviceLine(advice: DropAdvice): string {
  const across = (advice.x - LEFT_WALL_INNER_X) / (RIGHT_WALL_INNER_X - LEFT_WALL_INNER_X);
  return `Advice     drop at ${Math.round(across * 100)}% across`;
}

function statusText(phase: OverlayPhase, hasAdvisor: boolean, advice: DropAdvice | null): string | null {
  if (phase !== "watching") {
    return PHASE_TEXT[phase];
  }
  if (!hasAdvisor) {
    return NO_ADVISOR_TEXT;
  }
  return advice ? null : WAITING_FOR_ADVICE_TEXT;
}

/** Everything the panel shows for one tick; the panel only redraws when this changes. */
export function buildPanelModel(
  phase: OverlayPhase,
  observation: GameObservation | null,
  hasAdvisor: boolean,
  advice: DropAdvice | null,
  controls?: {
    readonly autoplay: ToggleState;
    readonly autoRestart: ToggleState;
    /** Undefined for advisors that need no model. */
    readonly modelLoaded?: boolean;
    readonly modelFailed?: boolean;
  },
): PanelModel {
  const lines = observation ? liveLines(observation) : [];
  if (observation && advice) {
    lines.push(adviceLine(advice));
  }
  const modelFailed = hasAdvisor && controls?.modelFailed === true;
  const modelLoading = hasAdvisor && !modelFailed && controls?.modelLoaded === false;
  let status = statusText(phase, hasAdvisor, advice);
  // The throbber or the failure message replaces the wait for advice, which cannot come yet.
  if (phase === "watching" && modelFailed) {
    status = MODEL_FAILED_TEXT;
  } else if (phase === "watching" && modelLoading) {
    status = null;
  }
  return {
    status,
    lines,
    pileHeight: observation ? pileHeightShare(observation) : null,
    ...(controls ?? {}),
    ...(modelLoading ? { modelLoading } : {}),
  };
}
