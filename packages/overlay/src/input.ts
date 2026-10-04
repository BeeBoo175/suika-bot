import { PANEL_ID } from "./page-elements";

/** The subset of `window` used to send input into the game. */
export interface InputTarget {
  dispatchEvent(event: Event): boolean;
  setTimeout(handler: () => void, delay: number): number;
  /** Clicks the control whose visible text matches; false when the page has no such control. */
  clickText?(pattern: RegExp): boolean;
}

export interface GameInput {
  /** Aims at a viewport position and releases the held fruit. */
  drop(screenX: number, screenY: number): void;
  /** Presses the game-over screen's New Game control, or holds the reset key during play. */
  restart(): Promise<void>;
}

/** The game-over screen's restart control, matched on its visible text. */
export const NEW_GAME_PATTERN = /^\W*(new\s*game|play\s*again|try\s*again)\W*$/i;
const PANEL_SELECTOR = `#${PANEL_ID}`;

function isVisible(element: HTMLElement): boolean {
  const { width, height } = element.getBoundingClientRect();
  return width > 0 && height > 0;
}

function pressElement(element: HTMLElement, view: Window): void {
  const { left, top, width, height } = element.getBoundingClientRect();
  const init = {
    bubbles: true,
    cancelable: true,
    button: 0,
    clientX: left + width / 2,
    clientY: top + height / 2,
    view,
  };
  const sequence: [string, typeof PointerEvent | typeof MouseEvent][] = [
    ["pointerdown", PointerEvent],
    ["mousedown", MouseEvent],
    ["pointerup", PointerEvent],
    ["mouseup", MouseEvent],
    ["click", MouseEvent],
  ];
  for (const [type, EventType] of sequence) {
    element.dispatchEvent(new EventType(type, init));
  }
}

/** Finds the deepest visible element whose text matches and presses it; returns true if clicked. */
export function clickElementWithText(document: Document, pattern: RegExp): boolean {
  const view = document.defaultView;
  const matches = Array.from(document.querySelectorAll<HTMLElement>("body *")).filter(
    (element) =>
      pattern.test(element.textContent ?? "") &&
      !Array.from(element.children).some((child) => pattern.test(child.textContent ?? "")) &&
      isVisible(element) &&
      !element.closest?.(PANEL_SELECTOR),
  );
  const target = matches[matches.length - 1];
  if (!target || !view) {
    return false;
  }
  pressElement(target, view);
  return true;
}

/**
 * Sends the same window-level events the game listens for. The game reads the pointer's
 * position at release, so a move followed by a release performs a drop at that x.
 */
export function createWindowInput(target: InputTarget): GameInput {
  return {
    drop(screenX, screenY) {
      const init = { clientX: screenX, clientY: screenY, bubbles: true, button: 0 };
      target.dispatchEvent(new PointerEvent("pointermove", init));
      target.dispatchEvent(new PointerEvent("pointerup", init));
    },
    restart() {
      // Only click the visible game-over button; never hold "r", which resets a live running game.
      target.clickText?.(NEW_GAME_PATTERN);
      return Promise.resolve();
    },
  };
}
