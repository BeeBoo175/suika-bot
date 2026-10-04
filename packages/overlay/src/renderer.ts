import { GuideFrame, GuideGhost, GuideTrajectory } from "./frame";

/** The Canvas 2D subset the renderer uses, so tests can record calls. */
export interface Canvas2DLike {
  save(): void;
  restore(): void;
  clearRect(x: number, y: number, width: number, height: number): void;
  beginPath(): void;
  moveTo(x: number, y: number): void;
  lineTo(x: number, y: number): void;
  arc(x: number, y: number, radius: number, start: number, end: number): void;
  stroke(): void;
  fill(): void;
  setLineDash(segments: number[]): void;
  fillStyle: string | CanvasGradient | CanvasPattern;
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
const GHOST_REST_FILL = "rgba(120, 255, 170, 0.22)";
const MERGE_COLOR = "rgba(255, 214, 90, 0.95)";
const MERGE_FILL = "rgba(255, 214, 90, 0.25)";
const TRAJECTORY_COLOR = "rgba(255, 255, 255, 0.7)";
const GLOW_BLUR = 12;
const GUIDE_WIDTH = 3;

export function clearOverlay(ctx: Canvas2DLike, viewport: Viewport): void {
  ctx.clearRect(0, 0, viewport.width, viewport.height);
}

function drawTrajectory(ctx: Canvas2DLike, trajectory: GuideTrajectory): void {
  const [first, ...rest] = trajectory.points;
  if (!first || rest.length === 0) {
    return;
  }
  ctx.save();
  ctx.strokeStyle = TRAJECTORY_COLOR;
  ctx.lineWidth = 2;
  ctx.setLineDash([2, 5]);
  ctx.beginPath();
  ctx.moveTo(first.x, first.y);
  for (const point of rest) {
    ctx.lineTo(point.x, point.y);
  }
  ctx.stroke();
  ctx.restore();
}

function drawGhost(ctx: Canvas2DLike, ghost: GuideGhost): void {
  ctx.save();
  ctx.fillStyle = ghost.endsInMerge ? MERGE_FILL : GHOST_REST_FILL;
  ctx.strokeStyle = ghost.endsInMerge ? MERGE_COLOR : GLOW_COLOR;
  ctx.lineWidth = 2;
  ctx.setLineDash([6, 4]);
  ctx.beginPath();
  ctx.arc(ghost.x, ghost.y, ghost.radius, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.restore();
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
  if (guide.trajectory) {
    drawTrajectory(ctx, guide.trajectory);
  }
  if (guide.ghost) {
    drawGhost(ctx, guide.ghost);
  }
}
