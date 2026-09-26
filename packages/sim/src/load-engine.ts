import RAPIER from "@dimforge/rapier2d-compat";
import { useRapier } from "@suika/engine";

/** Starts the npm build of Rapier (the game's version) and makes it the engine for this process. */
export async function loadEngine(): Promise<void> {
  await RAPIER.init();
  useRapier(RAPIER);
}
