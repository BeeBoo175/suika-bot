import { GuideFrame } from "./frame";

/** The Canvas 2D subset the renderer uses, so tests can record calls. */
export interface Canvas2DLike {
  save(): void;
  restore(): void;
  clearRect(x: number, y: number, width: number, height: number): void;
  beginPath(): void;
  moveTo(x: number, y: number): void;
  lineTo(x: number, y: number): void;
  stroke(): void;
  strokeStyle: string | CanvasGradient | CanvasPattern;
  lineWidth: number;
  shadowColor: string;
  shadowBlur: number;
}

export interface Viewport {
  readonly width: number;
  readonly height: number;
}

const GLOW_COLOR = "rgba(120, 255, 170, 0.95)";
const GLOW_BLUR = 12;
const GUIDE_WIDTH = 3;

export function clearOverlay(ctx: Canvas2DLike, viewport: Viewport): void {
  ctx.clearRect(0, 0, viewport.width, viewport.height);
}

export function drawGuide(ctx: Canvas2DLike, guide: GuideFrame, viewport: Viewport): void {
  clearOverlay(ctx, viewport);
  ctx.save();
  ctx.strokeStyle = GLOW_COLOR;
  ctx.shadowColor = GLOW_COLOR;
  ctx.shadowBlur = GLOW_BLUR;
  ctx.lineWidth = GUIDE_WIDTH;
  ctx.beginPath();
  ctx.moveTo(guide.x, guide.top);
  ctx.lineTo(guide.x, guide.bottom);
  ctx.stroke();
  ctx.restore();
}
