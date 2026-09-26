import { showNotice, startOverlay, UnsupportedModeError } from "@suika/overlay";

/** Bookmarklet entry: one click starts the overlay, a second click removes it. */
// Shown first so a click that does anything at all is visible, even if startup then fails.
showNotice(window.document, "Suika Bot: starting...");
/** The dev server prepends this global to the bundle it serves; shared builds never have it. */
const logUrl = (window as unknown as { __suikaLogUrl?: string }).__suikaLogUrl;
startOverlay(window, { logUrl }).catch((error: unknown) => {
  const message =
    error instanceof UnsupportedModeError
      ? error.message
      : `Suika bot could not start: ${error instanceof Error ? error.message : String(error)}`;
  // An on-page notice survives pop-up blockers, which silently swallow alert().
  showNotice(window.document, message);
});
