const GREEN_HUE = 120;
const SATURATION_PERCENT = 85;
const LIGHTNESS_PERCENT = 52;

/** Maps a level of 0 (safe) .. 1 (at the danger line) onto green -> yellow -> red. */
export function dangerColor(level: number): string {
  const clamped = Math.min(Math.max(level, 0), 1);
  const hue = Math.round(GREEN_HUE * (1 - clamped));
  return `hsl(${hue}, ${SATURATION_PERCENT}%, ${LIGHTNESS_PERCENT}%)`;
}
