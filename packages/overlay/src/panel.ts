import { PANEL_ID, TOP_Z_INDEX } from "./page-elements";
import { dangerColor } from "./palette";
import { PanelModel } from "./panel-model";

const NOTICE_DURATION_MS = 12_000;
const STATUS_COLOR = "#ffd65a";
const THROBBER_TURN_MS = 800;
/** The meter always shows a sliver, so an empty board still reads as a working meter. */
const MIN_METER_PERCENT = 2;

export interface ControlPanel {
  update(model: PanelModel): void;
  destroy(): void;
}

function applyStyle(element: HTMLElement, style: Partial<CSSStyleDeclaration>): void {
  Object.assign(element.style, style);
}

const SHIELDED_EVENTS = ["pointerdown", "pointerup", "mousedown", "mouseup"] as const;

/**
 * The game releases a fruit on any window-level pointer release, so presses inside the panel
 * must never reach it. A capture listener on the document runs before the game's window
 * listener whatever element the browser targets, which a listener on the panel alone does not
 * guarantee. Returns a function that removes the shield.
 */
function shieldFromGame(document: Document, panel: HTMLElement): () => void {
  const swallow = (event: Event) => {
    if (event.target instanceof Node && panel.contains(event.target)) {
      event.stopPropagation();
    }
  };
  for (const type of SHIELDED_EVENTS) {
    document.addEventListener(type, swallow, true);
  }
  return () => {
    for (const type of SHIELDED_EVENTS) {
      document.removeEventListener(type, swallow, true);
    }
  };
}

function createPanelElement(document: Document): HTMLDivElement {
  document.getElementById(PANEL_ID)?.remove();
  const panel = document.createElement("div");
  panel.id = PANEL_ID;
  applyStyle(panel, {
    position: "fixed",
    left: "16px",
    bottom: "16px",
    width: "230px",
    padding: "10px",
    borderRadius: "10px",
    background: "rgba(15, 23, 20, 0.82)",
    color: "#e9fff1",
    font: "13px ui-monospace, Menlo, Consolas, monospace",
    zIndex: TOP_Z_INDEX,
    pointerEvents: "auto",
    userSelect: "none",
  });
  return panel;
}

function createMeter(document: Document): { track: HTMLDivElement; fill: HTMLDivElement } {
  const track = document.createElement("div");
  applyStyle(track, { height: "8px", margin: "6px 0 0", background: "rgba(255,255,255,0.15)" });
  const fill = document.createElement("div");
  applyStyle(fill, { height: "100%", width: "0%" });
  track.appendChild(fill);
  return { track, fill };
}

export interface ControlPanelOptions {
  readonly onToggleAutoplay?: () => void;
  readonly onToggleAutoRestart?: () => void;
}

function createToggleButton(document: Document, onClick: () => void): HTMLButtonElement {
  const button = document.createElement("button");
  button.type = "button";
  applyStyle(button, {
    width: "100%",
    marginTop: "6px",
    padding: "6px 8px",
    border: "0",
    borderRadius: "6px",
    font: "inherit",
    fontWeight: "700",
    cursor: "pointer",
    color: "#fff",
  });
  button.addEventListener("click", (event) => {
    event.stopPropagation();
    onClick();
  });
  return button;
}

/** A spinning ring beside "Loading model", animated from script because the panel has no stylesheet. */
function createThrobber(document: Document): HTMLDivElement {
  const row = document.createElement("div");
  applyStyle(row, { display: "none", alignItems: "center", gap: "8px", marginBottom: "4px", color: STATUS_COLOR });
  const ring = document.createElement("div");
  applyStyle(ring, {
    width: "12px",
    height: "12px",
    boxSizing: "border-box",
    border: "2px solid rgba(255,214,90,0.3)",
    borderTopColor: STATUS_COLOR,
    borderRadius: "50%",
  });
  ring.animate?.([{ transform: "rotate(0deg)" }, { transform: "rotate(360deg)" }], {
    duration: THROBBER_TURN_MS,
    iterations: Infinity,
  });
  const label = document.createElement("span");
  label.textContent = "Loading model";
  row.append(ring, label);
  return row;
}

/** DOM panel: status text, the live game's numbers, pile-height meter and autoplay controls. */
export function createControlPanel(document: Document, options: ControlPanelOptions = {}): ControlPanel {
  const panel = createPanelElement(document);
  const removeShield = shieldFromGame(document, panel);
  const text = document.createElement("div");
  const meter = createMeter(document);
  const throbber = createThrobber(document);
  panel.append(throbber, text, meter.track);
  const autoButton = options.onToggleAutoplay ? createToggleButton(document, options.onToggleAutoplay) : null;
  const restartButton = options.onToggleAutoRestart ? createToggleButton(document, options.onToggleAutoRestart) : null;
  if (autoButton) {
    panel.append(autoButton);
  }
  if (restartButton) {
    panel.append(restartButton);
  }
  document.body.appendChild(panel);

  return {
    update(model) {
      const rows = model.lines.map((line) => {
        const row = document.createElement("div");
        row.textContent = line;
        return row;
      });
      if (model.status) {
        const row = document.createElement("div");
        row.textContent = model.status;
        applyStyle(row, { color: STATUS_COLOR, marginBottom: model.lines.length ? "4px" : "0" });
        rows.unshift(row);
      }
      text.replaceChildren(...rows);
      const level = model.pileHeight ?? 0;
      meter.track.style.display = model.pileHeight === null ? "none" : "block";
      meter.fill.style.width = `${Math.max(level * 100, MIN_METER_PERCENT)}%`;
      meter.fill.style.background = dangerColor(level);
      if (autoButton) {
        const on = model.autoplay === "on";
        autoButton.textContent = on ? "Autoplay: ON (click to stop)" : "Autoplay: OFF (click to start)";
        applyStyle(autoButton, { background: on ? "#e0a030" : "#1f9d55" });
      }
      if (restartButton) {
        const on = model.autoRestart === "on";
        restartButton.textContent = on ? "Auto-restart: ON" : "Auto-restart: OFF";
        applyStyle(restartButton, { background: on ? "#e0a030" : "#4a5a52" });
      }
      throbber.style.display = model.modelLoading ? "flex" : "none";
    },
    destroy: () => {
      removeShield();
      panel.remove();
    },
  };
}

/** One-off on-page message for failures that would otherwise be invisible (or blocked alerts). */
export function showNotice(document: Document, message: string): void {
  const panel = createPanelElement(document);
  const removeShield = shieldFromGame(document, panel);
  panel.textContent = message;
  document.body.appendChild(panel);
  setTimeout(() => {
    removeShield();
    panel.remove();
  }, NOTICE_DURATION_MS);
}
