/** Turns script source into a `javascript:` URL; the trailing `void 0` keeps the page from navigating. */
export function toBookmarkletHref(code: string): string {
  return `javascript:${encodeURIComponent(`${code};void 0`)}`;
}

export function escapeHtmlAttribute(value: string): string {
  return value.replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

export interface SetupPageOptions {
  /** The `javascript:` URL the bookmark runs. */
  readonly href: string;
  readonly heading: string;
  /** Extra paragraph shown under the steps, for example how the dev loop works. */
  readonly note?: string;
}

const STYLE = `
  body { font-family: system-ui, sans-serif; max-width: 38rem; margin: 3rem auto; padding: 0 1rem; line-height: 1.55; }
  .suika-bookmarklet { display: inline-block; padding: .6rem 1.2rem; border-radius: .6rem; background: #1f9d55; color: #fff; font-weight: 700; text-decoration: none; cursor: grab; }
  button { padding: .55rem 1rem; border-radius: .6rem; border: 1px solid #888; background: #fff; font: inherit; cursor: pointer; }
  ol li { margin: .5rem 0; }
  kbd { padding: .1rem .35rem; border: 1px solid #aaa; border-radius: .3rem; background: #f4f4f4; }
  #copy-status { margin-left: .6rem; color: #1f7a45; }
`;

/** Copies the bookmark URL; falls back to selecting a hidden field when the clipboard API is blocked. */
const COPY_SCRIPT = `
  const button = document.getElementById("copy-bookmark");
  const status = document.getElementById("copy-status");
  const source = document.getElementById("bookmark-source");
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(source.value);
    } catch {
      source.hidden = false;
      source.select();
      document.execCommand("copy");
      source.hidden = true;
    }
    status.textContent = "Copied. Paste it into the bookmark's URL field.";
  });
`;

/** The page users open to add the bookmark: a draggable link, a copy button and Chrome steps. */
export function renderSetupPage(options: SetupPageOptions): string {
  const href = escapeHtmlAttribute(options.href);
  const note = options.note ? `<p>${options.note}</p>` : "";
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Suika Bot</title>
<style>${STYLE}</style>
</head>
<body>
<h1>${options.heading}</h1>
<p>A live drop-position overlay for <a href="https://suika.world/play" target="_blank" rel="noopener">suika.world</a>. It runs entirely in your browser; nothing is installed and nothing leaves your computer.</p>
<p><a class="suika-bookmarklet" draggable="true" href="${href}">Suika Bot</a>
  <button id="copy-bookmark" type="button">Copy bookmark code</button><span id="copy-status"></span></p>
<textarea id="bookmark-source" hidden readonly rows="3" style="width:100%">${href}</textarea>
<h2>Add it to Chrome</h2>
<ol>
  <li>Show the bookmarks bar with <kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>B</kbd> (on a Mac, <kbd>Cmd</kbd>+<kbd>Shift</kbd>+<kbd>B</kbd>).</li>
  <li>Drag the green <strong>Suika Bot</strong> button onto the bookmarks bar.</li>
  <li>If dragging does not work: click <strong>Copy bookmark code</strong>, right-click the bookmarks bar, choose <strong>Add page&hellip;</strong>, name it <em>Suika Bot</em>, paste the code into the <strong>URL</strong> field and save.</li>
  <li>Open a game on suika.world and click the bookmark. The overlay starts; click it again to turn it off.</li>
</ol>
${note}
<script>${COPY_SCRIPT}</script>
</body>
</html>
`;
}
