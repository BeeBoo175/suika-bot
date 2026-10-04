import { PANEL_ID, TOP_Z_INDEX } from "./page-elements";
import { dangerColor } from "./palette";
import { PanelModel } from "./panel-model";

const NOTICE_DURATION_MS = 12_000;
const STATUS_COLOR = "#ffd65a";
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
  /** When set, adds a button to load an exported `.onnx` model directly from disk in-browser. */
  readonly onLoadModelFile?: (bytes: Uint8Array, fileName: string) => Promise<void>;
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

function createModelButton(
  document: Document,
  onLoad: (bytes: Uint8Array, fileName: string) => Promise<void>,
): HTMLElement {
  const wrap = document.createElement("div");
  applyStyle(wrap, { marginTop: "8px", display: "flex", alignItems: "center", gap: "6px" });
  const input = document.createElement("input");
  input.type = "file";
  input.accept = ".onnx";
  input.style.display = "none";
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = "Load model (.onnx)";
  applyStyle(button, {
    width: "100%",
    padding: "4px 8px",
    borderRadius: "6px",
    border: "1px solid rgba(255,255,255,0.25)",
    background: "rgba(38, 92, 66, 0.85)",
    color: "#e9fff1",
    font: "inherit",
    cursor: "pointer",
  });
  button.addEventListener("click", () => input.click());
  input.addEventListener("change", () => {
    const file = input.files?.[0];
    if (!file) {
      return;
    }
    button.textContent = "Loading model...";
    void file
      .arrayBuffer()
      .then((buf) => onLoad(new Uint8Array(buf), file.name))
      .then(() => {
        button.textContent = `Loaded: ${file.name}`;
      })
      .catch(() => {
        button.textContent = "Load failed — retry (.onnx)";
      });
  });
  wrap.append(button, input);
  return wrap;
}

/** DOM panel: status text, the live game's numbers, pile-height meter and autoplay controls. */
export function createControlPanel(document: Document, options: ControlPanelOptions = {}): ControlPanel {
  const panel = createPanelElement(document);
  const removeShield = shieldFromGame(document, panel);
  const text = document.createElement("div");
  const meter = createMeter(document);
  panel.append(text, meter.track);
  const autoButton = options.onToggleAutoplay ? createToggleButton(document, options.onToggleAutoplay) : null;
  const restartButton = options.onToggleAutoRestart ? createToggleButton(document, options.onToggleAutoRestart) : null;
  const modelWrap = options.onLoadModelFile ? createModelButton(document, options.onLoadModelFile) : null;
  if (autoButton) {
    panel.append(autoButton);
  }
  if (restartButton) {
    panel.append(restartButton);
  }
  if (modelWrap) {
    panel.append(modelWrap);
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
      if (modelWrap) {
        modelWrap.style.display = model.modelLoaded ? "none" : "flex";
      }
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
