import { createOnnxDropAdvisor, showNotice, startOverlay, UnsupportedModeError } from "@suika/overlay";

/** Bookmarklet entry: one click starts the overlay, a second click removes it. */
// Shown first so a click that does anything at all is visible, even if startup then fails.
showNotice(window.document, "Suika Bot: starting...");
/**
 * The dev server and the site set these globals before the bundle runs. Without a model URL the
 * overlay only shows the live game.
 */
const hostGlobals = window as unknown as {
  __suikaLogUrl?: string;
  __suikaModelUrl?: string;
  __suikaWasmPaths?: string;
};
const modelUrl = hostGlobals.__suikaModelUrl;
startOverlay(window, {
  logUrl: hostGlobals.__suikaLogUrl,
  createAdvisor: modelUrl
    ? () => createOnnxDropAdvisor({ modelUrl, wasmPaths: hostGlobals.__suikaWasmPaths, searchTopK: 8 })
    : undefined,
}).catch((error: unknown) => {
  const message =
    error instanceof UnsupportedModeError
      ? error.message
      : `Suika bot could not start: ${error instanceof Error ? error.message : String(error)}`;
  // An on-page notice survives pop-up blockers, which silently swallow alert().
  showNotice(window.document, message);
});
