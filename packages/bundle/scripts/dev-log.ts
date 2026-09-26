/**
 * The dev server keeps one decision log per game, named from the game id inside each posted line.
 * The id comes from the page, so only letters, digits, `-` and `_` survive into the file name.
 */
export function logFileName(line: string): string {
  try {
    const { game } = JSON.parse(line) as { game?: unknown };
    const safe = typeof game === "string" ? game.replace(/[^A-Za-z0-9_-]/g, "") : "";
    return safe === "" ? "game-unknown" : `game-${safe}`;
  } catch {
    return "game-unknown";
  }
}
