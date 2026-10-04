import {
  createOnnxDropAdvisor,
  type OnnxDropAdvisor,
  showNotice,
  startOverlay,
  UnsupportedModeError,
} from "@suika/overlay";

/** Bookmarklet entry: one click starts the overlay, a second click removes it. */
// Shown first so a click that does anything at all is visible, even if startup then fails.
showNotice(window.document, "Suika Bot: starting...");
/** The dev server prepends these globals to the bundle it serves; shared builds run standalone. */
const devGlobals = window as unknown as {
  __suikaLogUrl?: string;
  __suikaModelUrl?: string;
  __suikaWasmPaths?: string;
};
startOverlay(window, {
  logUrl: devGlobals.__suikaLogUrl,
  createAdvisor: () =>
    createOnnxDropAdvisor({
      modelUrl: devGlobals.__suikaModelUrl,
      wasmPaths: devGlobals.__suikaWasmPaths,
      searchTopK: 8,
    }),
  onLoadModelFile: async (advisor, bytes) => {
    if (advisor && "loadModelBytes" in advisor) {
      await (advisor as OnnxDropAdvisor).loadModelBytes(bytes);
    }
  },
}).catch((error: unknown) => {
  const message =
    error instanceof UnsupportedModeError
      ? error.message
      : `Suika bot could not start: ${error instanceof Error ? error.message : String(error)}`;
  // An on-page notice survives pop-up blockers, which silently swallow alert().
  showNotice(window.document, message);
});
