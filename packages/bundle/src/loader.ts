import { INSTANCE_KEY } from "@suika/overlay";
import { renderSetupPage, toBookmarkletHref } from "./setup-page";

export const DEFAULT_LOADER_PORT = 8787;
/** Page global marking that the rebuild watcher is already running, so clicks never stack watchers. */
export const WATCH_KEY = "__suikaDevWatch";
const POLL_INTERVAL_MS = 1000;

/**
 * Bookmarklet body for development: loads the newest build from the local server, then watches
 * the server's build id and, when a rebuild lands while the overlay is running, restarts the
 * overlay on the new code. The bookmark is installed once and never needs to be dragged again.
 */
export function renderLoaderCode(origin: string): string {
  const script = JSON.stringify(`${origin}/bookmarklet.js`);
  const buildId = JSON.stringify(`${origin}/build-id`);
  return (
    `(function(){var w=window;function load(){var s=document.createElement("script");` +
    `s.src=${script}+"?t="+Date.now();` +
    `s.onerror=function(){alert("Suika Bot: start the local server with npm run dev")};` +
    `document.head.appendChild(s)}load();if(w.${WATCH_KEY})return;var last=null;` +
    `w.${WATCH_KEY}=setInterval(function(){fetch(${buildId}).then(function(r){return r.text()})` +
    `.then(function(id){if(last!==null&&id!==last){var h=w.${INSTANCE_KEY};` +
    `if(h){h.stop();load()}}last=id}).catch(function(){})},${POLL_INTERVAL_MS})})()`
  );
}

const DEV_NOTE =
  "This is the development bookmark. While <code>npm run dev</code> is running, every code change " +
  "rebuilds automatically and the overlay in an open game page restarts on the new build within a " +
  "second, so you add this bookmark once and never again.";

/** Setup page served by the dev server; its bookmark loads builds from the local server. */
export function renderLoaderPage(origin: string): string {
  return renderSetupPage({
    href: toBookmarkletHref(renderLoaderCode(origin)),
    heading: "Suika Bot (development bookmark)",
    note: DEV_NOTE,
  });
}
