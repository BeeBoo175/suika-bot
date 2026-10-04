import {
  browserHookEnvironment,
  detectGameMode,
  installRapierHook,
  observeGame,
  readCanvasRect,
} from "@suika/extractor";
import { RapierModule, useRapier } from "@suika/engine";
import { Autoplayer } from "./autoplay";
import { createOverlaySurface } from "./canvas";
import { DropAdvisor } from "./drop-advisor";
import { GameSession } from "./game-session";
import { clickElementWithText, createWindowInput } from "./input";
import { OverlayLoop } from "./overlay-loop";
import { createControlPanel } from "./panel";

export interface OverlayHandle {
  stop(): void;
}

export interface OverlayOptions {
  /** Builds the model that advises drops; without one the overlay only shows the live game. */
  readonly createAdvisor?: () => DropAdvisor;
  /** Optional handler invoked when the user loads a `.onnx` model file from the panel. */
  readonly onLoadModelFile?: (advisor: DropAdvisor | null, bytes: Uint8Array, fileName: string) => Promise<void>;
  /** When set, game events and tick errors are also sent here as JSON lines (development only). */
  readonly logUrl?: string;
}

export class UnsupportedModeError extends Error {
  constructor(location: { hostname: string; pathname: string }) {
    super(
      `No supported game on this page (${location.hostname}${location.pathname}). ` +
        "Start a game, then click the bookmark again.",
    );
    this.name = "UnsupportedModeError";
  }
}

export const INSTANCE_KEY = "__suikaBot";

export type OverlayWindow = Window & typeof globalThis & { [INSTANCE_KEY]?: OverlayHandle };

/** Observation cadence; the game steps at 60 Hz but the panel only needs a few updates per second. */
const TICK_MS = 60;
const STORAGE_AUTOPLAY = "suikaBot.autoplay";
const STORAGE_AUTO_RESTART = "suikaBot.autoRestart";

function readFlag(window: OverlayWindow, key: string): boolean {
  try {
    return window.sessionStorage?.getItem(key) === "1";
  } catch {
    return false;
  }
}

function writeFlag(window: OverlayWindow, key: string, value: boolean): void {
  try {
    window.sessionStorage?.setItem(key, value ? "1" : "0");
  } catch {
    // Ignore storage errors on restricted origins.
  }
}

/**
 * Starts the overlay on the current page. Running it again toggles the overlay off,
 * which is how a second bookmarklet click behaves.
 */
export async function startOverlay(window: OverlayWindow, options: OverlayOptions = {}): Promise<OverlayHandle | null> {
  const previous = window[INSTANCE_KEY];
  if (previous) {
    previous.stop();
    return null;
  }
  if (!detectGameMode(window.location)) {
    throw new UnsupportedModeError(window.location);
  }

  const probe = await installRapierHook(
    browserHookEnvironment({
      performance: window.performance,
      document: window.document,
      fetchText: (url) => window.fetch(url).then((response) => response.text()),
      importModule: (url) => import(/* @vite-ignore */ url),
    }),
  );
  // Exact copies of the live world are restored on the game's own engine.
  useRapier(probe.module as unknown as RapierModule);
  const surface = createOverlaySurface(window.document, window);
  const advisor = options.createAdvisor?.() ?? null;
  // A text/plain no-cors POST needs no preflight; a missing server just drops the line.
  const postLog = (line: unknown) => {
    if (options.logUrl) {
      void window
        .fetch(options.logUrl, { method: "POST", mode: "no-cors", body: JSON.stringify(line) })
        .catch(() => undefined);
    }
  };
  const autoplayer = new Autoplayer({
    enabled: readFlag(window, STORAGE_AUTOPLAY),
    autoRestart: readFlag(window, STORAGE_AUTO_RESTART),
  });
  const input = createWindowInput({
    dispatchEvent: (event) => window.dispatchEvent(event),
    setTimeout: (handler, delay) => window.setTimeout(handler, delay),
    clickText: (pattern) => clickElementWithText(window.document, pattern),
  });
  const panel = createControlPanel(window.document, {
    onLoadModelFile: options.onLoadModelFile
      ? (bytes, name) => options.onLoadModelFile!(advisor, bytes, name)
      : undefined,
    onToggleAutoplay: () => {
      writeFlag(window, STORAGE_AUTOPLAY, autoplayer.toggle());
      loop.step();
    },
    onToggleAutoRestart: () => {
      writeFlag(window, STORAGE_AUTO_RESTART, autoplayer.toggleAutoRestart());
      loop.step();
    },
  });
  const loop = new OverlayLoop({
    probe,
    observe: () => observeGame(probe, window.document),
    canvasReady: () => readCanvasRect(window.document) !== null,
    now: () => window.performance.now(),
    pageVisible: () => !window.document.hidden,
    advisor,
    session: new GameSession(),
    autoplayer,
    input,
    panel,
    surface,
    postLog,
  });
  const timer = window.setInterval(() => loop.step(), TICK_MS);
  loop.step();

  const handle: OverlayHandle = {
    stop() {
      window.clearInterval(timer);
      probe.dispose();
      advisor?.dispose();
      panel.destroy();
      surface.destroy();
      delete window[INSTANCE_KEY];
    },
  };
  window[INSTANCE_KEY] = handle;
  return handle;
}
