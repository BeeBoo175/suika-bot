import { FruitType } from "@suika/core";
import { CanvasRect } from "./coordinates";
import { matchFruitByName } from "./fruit-match";
import { HookEnvironment, RapierModuleLike } from "./rapier-hook";

/**
 * Solo games only: multiplayer modes are competitive and affect other players. Offline games
 * live at /play/offline; signed-in singleplayer games use a 36-character game id in the path.
 */
export type GameMode = "offline" | "singleplayer";

const OFFLINE_PATH_PATTERN = /^\/play\/offline\/?$/;
const SINGLEPLAYER_PATH_PATTERN = /^\/play\/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\/?$/i;

const GAME_HOST = "suika.world";

export function detectGameMode(location: { hostname: string; pathname: string }): GameMode | null {
  const host = location.hostname;
  if (host !== GAME_HOST && !host.endsWith(`.${GAME_HOST}`)) {
    return null;
  }
  if (OFFLINE_PATH_PATTERN.test(location.pathname)) {
    return "offline";
  }
  return SINGLEPLAYER_PATH_PATTERN.test(location.pathname) ? "singleplayer" : null;
}

export interface PageElementLike {
  alt: string;
  textContent?: string | null;
  getBoundingClientRect(): { left: number; top: number; width: number };
}

export interface DocumentLike {
  querySelectorAll(selector: string): ArrayLike<PageElementLike>;
}

/** The next-fruit bubble is the only image whose alt text is a fruit name. */
export function readNextFruit(document: DocumentLike): FruitType | null {
  for (const image of Array.from(document.querySelectorAll("img"))) {
    const type = matchFruitByName(image.alt);
    if (type !== null) {
      return type;
    }
  }
  return null;
}

/** The game shows its score in an element with the `score` class; null while it is not readable. */
export function readScore(document: DocumentLike): number | null {
  const text = document.querySelectorAll(".score")[0]?.textContent ?? "";
  const digits = text.replace(/[^0-9]/g, "");
  return digits === "" ? null : Number(digits);
}

/** The game draws into a single canvas; null while it has not mounted yet. */
export function readCanvasRect(document: DocumentLike): CanvasRect | null {
  const canvas = document.querySelectorAll("canvas")[0];
  if (!canvas) {
    return null;
  }
  const { left, top, width } = canvas.getBoundingClientRect();
  return width > 0 ? { left, top, width } : null;
}

/** The browser services the hook needs, kept minimal so tests can stand in for them. */
export interface BrowserServices {
  readonly performance: { now(): number; getEntriesByType(type: string): { name: string }[] };
  readonly document: {
    querySelectorAll(selector: string): ArrayLike<{ href?: string; src?: string }>;
  };
  fetchText(url: string): Promise<string>;
  importModule(url: string): Promise<unknown>;
}

const DECLARED_SCRIPTS = "link[rel=modulepreload], script[src]";

export function browserHookEnvironment(services: BrowserServices): HookEnvironment {
  return {
    now: () => services.performance.now(),
    resourceUrls: () => services.performance.getEntriesByType("resource").map((entry) => entry.name),
    scriptUrls: () =>
      Array.from(services.document.querySelectorAll(DECLARED_SCRIPTS))
        .map((element) => element.href || element.src || "")
        .filter(Boolean),
    fetchText: (url) => services.fetchText(url),
    importModule: (url) => services.importModule(url) as Promise<RapierModuleLike>,
  };
}
