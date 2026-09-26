import { OVERLAY_ELEMENT_ID, TOP_Z_INDEX } from "./page-elements";
import { Canvas2DLike, Viewport, clearOverlay } from "./renderer";

export interface OverlaySurface {
  readonly context: Canvas2DLike;
  viewport(): Viewport;
  clear(): void;
  destroy(): void;
}

export interface WindowLike {
  readonly innerWidth: number;
  readonly innerHeight: number;
  readonly devicePixelRatio: number;
  addEventListener(type: "resize", listener: () => void): void;
  removeEventListener(type: "resize", listener: () => void): void;
}

/**
 * Full-viewport transparent canvas that never captures input, so the game keeps every click.
 * Sized in device pixels but drawn in CSS pixels.
 */
export function createOverlaySurface(document: Document, window: WindowLike): OverlaySurface {
  document.getElementById(OVERLAY_ELEMENT_ID)?.remove();
  const canvas = document.createElement("canvas");
  canvas.id = OVERLAY_ELEMENT_ID;
  canvas.style.cssText = [
    "position:fixed",
    "inset:0",
    "width:100vw",
    "height:100vh",
    "pointer-events:none",
    `z-index:${TOP_Z_INDEX}`,
  ].join(";");
  const context = canvas.getContext("2d");
  if (!context) {
    throw new Error("Canvas 2D is unavailable in this browser");
  }

  const resize = () => {
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(window.innerWidth * ratio);
    canvas.height = Math.round(window.innerHeight * ratio);
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
  };
  resize();
  window.addEventListener("resize", resize);
  document.body.appendChild(canvas);

  const viewport = (): Viewport => ({ width: window.innerWidth, height: window.innerHeight });
  return {
    context,
    viewport,
    clear: () => clearOverlay(context, viewport()),
    destroy: () => {
      window.removeEventListener("resize", resize);
      canvas.remove();
    },
  };
}
