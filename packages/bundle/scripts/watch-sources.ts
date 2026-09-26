import { watch } from "node:fs";
import { join, sep } from "node:path";

const DEBOUNCE_MS = 200;
const WATCHED_PACKAGES = ["core", "engine", "extractor", "overlay", "bundle"];

/** True for source files whose change should rebuild the bundle; build output and tests are ignored. */
export function isRebuildTrigger(relativePath: string): boolean {
  const parts = relativePath.split(sep);
  const inWatchedPackage = WATCHED_PACKAGES.includes(parts[0] ?? "");
  const inSource = parts[1] === "src";
  return inWatchedPackage && inSource && /\.(ts|js|json)$/.test(relativePath);
}

/**
 * Calls `onChange` after source edits settle. Rebuilds never overlap: a change that arrives
 * mid-build schedules exactly one more build when the current one finishes.
 */
export function watchSources(packagesDirectory: string, onChange: () => Promise<void>): void {
  let timer: NodeJS.Timeout | null = null;
  let building = false;
  let pending = false;

  const run = async () => {
    if (building) {
      pending = true;
      return;
    }
    building = true;
    try {
      await onChange();
    } finally {
      building = false;
    }
    if (pending) {
      pending = false;
      await run();
    }
  };

  watch(packagesDirectory, { recursive: true }, (_event, file) => {
    if (!file || !isRebuildTrigger(file)) {
      return;
    }
    if (timer) {
      clearTimeout(timer);
    }
    timer = setTimeout(() => void run(), DEBOUNCE_MS);
  });
  console.log(`watching ${join(packagesDirectory, `{${WATCHED_PACKAGES.join(",")}}`, "src")}`);
}
