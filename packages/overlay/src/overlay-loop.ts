import type { GameObservation, RapierProbe } from "@suika/extractor";
import { Autoplayer } from "./autoplay";
import { OverlaySurface } from "./canvas";
import { DropAdvice, DropAdvisor } from "./drop-advisor";
import { buildGuide } from "./frame";
import { GameSession } from "./game-session";
import type { GameInput } from "./input";
import { ControlPanel } from "./panel";
import { buildPanelModel, OverlayPhase } from "./panel-model";
import { drawGuide } from "./renderer";

/** Everything one overlay tick reads and drives; `startOverlay` builds them from the page. */
export interface OverlayParts {
  readonly probe: Pick<RapierProbe, "world" | "heldFruit" | "lastStepAt">;
  /** The live game as one snapshot, or null while some part of it is not readable. */
  readonly observe: () => GameObservation | null;
  readonly canvasReady: () => boolean;
  readonly now: () => number;
  readonly pageVisible: () => boolean;
  /** The model that advises drops; null when the overlay only shows the live game. */
  readonly advisor: Pick<DropAdvisor, "advise" | "modelLoaded"> | null;
  readonly session: GameSession;
  readonly autoplayer?: Autoplayer;
  readonly input?: GameInput;
  readonly panel: Pick<ControlPanel, "update">;
  readonly surface: Pick<OverlaySurface, "context" | "viewport" | "clear">;
  /** Sends one diagnostic line to the development log, when one is configured. */
  readonly postLog: (line: unknown) => void;
}

/**
 * One overlay tick, every 60 ms: follows games starting and ending, reads the live board, asks the
 * advisor about it when there is one, and redraws the panel and the guide only when what they
 * show changed.
 */
export class OverlayLoop {
  private game = "";
  private lastGuideKey = "";
  private lastPanelKey = "";
  private lastTickError = "";

  constructor(private readonly parts: OverlayParts) {}

  /** The game in progress, as named by the session; empty before the first one starts. */
  get gameId(): string {
    return this.game;
  }

  /** Runs one tick; a failure is reported once per distinct message instead of every tick. */
  step(): void {
    try {
      this.tick();
    } catch (error) {
      const message = String(error);
      if (message !== this.lastTickError) {
        this.lastTickError = message;
        this.parts.postLog({ game: this.game, event: "tick-error", message });
      }
    }
  }

  private tick(): void {
    const { parts } = this;
    const observation = parts.observe();
    const session = parts.session.update(parts.now(), parts.probe.lastStepAt, parts.pageVisible());
    if (session.change === "ended") {
      parts.postLog({ game: this.game, event: "game-over", score: observation?.score ?? null });
    }
    if (session.change === "started") {
      this.game = session.gameId;
      parts.postLog({ game: this.game, event: "game-start" });
    }
    const live = session.over ? null : observation;
    const advice = live && parts.advisor ? parts.advisor.advise(live) : null;
    if (parts.autoplayer && parts.input) {
      const action = parts.autoplayer.decide({
        advice,
        now: parts.now(),
        lastStepAt: parts.probe.lastStepAt,
        pageVisible: parts.pageVisible(),
      });
      if (action?.kind === "drop" && live) {
        const guide = buildGuide({ x: action.worldX }, live.mapping);
        parts.input.drop(guide.x, (guide.top + guide.bottom) / 2);
      } else if (action?.kind === "restart") {
        void parts.input.restart();
      }
    }
    const phase: OverlayPhase = session.over ? "game-over" : this.phase(observation);
    this.updatePanel(phase, live, advice);
    this.updateGuide(live, advice);
  }

  private phase(observation: GameObservation | null): OverlayPhase {
    const { probe } = this.parts;
    if (observation) {
      return "watching";
    }
    if (!probe.world) {
      return "waiting-for-physics";
    }
    if (!probe.heldFruit) {
      return "waiting-for-held-fruit";
    }
    return this.parts.canvasReady() ? "watching" : "waiting-for-canvas";
  }

  private updatePanel(phase: OverlayPhase, observation: GameObservation | null, advice: DropAdvice | null): void {
    const controls = this.parts.autoplayer
      ? {
          autoplay: (this.parts.autoplayer.isEnabled ? "on" : "off") as "on" | "off",
          autoRestart: (this.parts.autoplayer.autoRestart ? "on" : "off") as "on" | "off",
          modelLoaded: this.parts.advisor?.modelLoaded ?? false,
        }
      : undefined;
    const model = buildPanelModel(phase, observation, this.parts.advisor !== null, advice, controls);
    const panelKey = JSON.stringify(model);
    if (panelKey !== this.lastPanelKey) {
      this.lastPanelKey = panelKey;
      this.parts.panel.update(model);
    }
  }

  private updateGuide(observation: GameObservation | null, advice: DropAdvice | null): void {
    const { surface } = this.parts;
    if (!observation || !advice) {
      if (this.lastGuideKey !== "") {
        surface.clear();
        this.lastGuideKey = "";
      }
      return;
    }
    const guide = buildGuide(advice, observation.mapping);
    const guideKey = JSON.stringify(guide);
    if (guideKey !== this.lastGuideKey) {
      this.lastGuideKey = guideKey;
      drawGuide(surface.context, guide, surface.viewport());
    }
  }
}
