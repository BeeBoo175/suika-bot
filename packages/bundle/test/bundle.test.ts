import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import vm from "node:vm";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import {
  buildAll,
  BuildArtifacts,
  escapeHtmlAttribute,
  renderLoaderCode,
  renderLoaderPage,
  renderSetupPage,
  toBookmarkletHref,
} from "../src";
import { logFileName } from "../scripts/dev-log";
import { isRebuildTrigger } from "../scripts/watch-sources";

describe("setup page", () => {
  it("encodes code into a javascript URL that decodes back to the source", () => {
    const code = 'var a = "x&y"; alert(`<b>`);';
    const href = toBookmarkletHref(code);
    expect(href.startsWith("javascript:")).toBe(true);
    expect(decodeURIComponent(href.slice("javascript:".length))).toBe(`${code};void 0`);
  });

  it("escapes attribute-breaking characters", () => {
    expect(escapeHtmlAttribute('a"b<c>&')).toBe("a&quot;b&lt;c&gt;&amp;");
  });

  it("renders a draggable link, a copy button and the Chrome steps, without mode restrictions", () => {
    const page = renderSetupPage({ href: "javascript:void%200", heading: "Suika Bot" });
    expect(page).toContain('draggable="true"');
    expect(page).toContain('href="javascript:void%200"');
    expect(page).toContain('id="copy-bookmark"');
    expect(page).toContain("Add page");
    expect(page).not.toMatch(/solo|single/i);
  });
});

/** A fake page for the loader: records injected scripts, serves queued build ids, captures the poller. */
function fakeLoaderPage(buildIds: string[], overlay?: { stop: () => void }) {
  const appended: { src: string }[] = [];
  const poll: { run: () => void; started: number } = { run: () => undefined, started: 0 };
  const window: Record<string, unknown> = {};
  if (overlay) {
    window.__suikaBot = overlay;
  }
  const context = {
    window,
    Date,
    document: {
      createElement: () => ({ src: "", onerror: null as null | (() => void) }),
      head: { appendChild: (element: { src: string }) => appended.push(element) },
    },
    fetch: () => Promise.resolve({ text: () => Promise.resolve(buildIds.shift() ?? "same") }),
    setInterval: (callback: () => void) => {
      poll.run = callback;
      poll.started++;
      return 1;
    },
  };
  return { context, appended, poll };
}

async function pollOnce(poll: { run: () => void }): Promise<void> {
  poll.run();
  await new Promise((resolve) => setImmediate(resolve));
}

describe("loader bookmark", () => {
  const code = renderLoaderCode("http://localhost:8787");

  it("injects a cache-busted script tag pointing at the local server", () => {
    const { context, appended } = fakeLoaderPage([]);
    vm.runInNewContext(code, context);
    expect(appended).toHaveLength(1);
    expect(appended[0]!.src).toMatch(/^http:\/\/localhost:8787\/bookmarklet\.js\?t=\d+$/);
  });

  it("restarts the running overlay on the new build when the build id changes", async () => {
    let stopped = 0;
    const { context, appended, poll } = fakeLoaderPage(["1", "1", "2"], { stop: () => stopped++ });
    vm.runInNewContext(code, context);
    await pollOnce(poll); // first poll only records the current build
    await pollOnce(poll); // unchanged build: nothing happens
    expect(appended).toHaveLength(1);
    await pollOnce(poll); // changed build: stop the overlay, inject the new bundle
    expect(stopped).toBe(1);
    expect(appended).toHaveLength(2);
  });

  it("does not start an overlay the user switched off when a rebuild lands", async () => {
    const { context, appended, poll } = fakeLoaderPage(["1", "2"]);
    vm.runInNewContext(code, context);
    await pollOnce(poll);
    await pollOnce(poll);
    expect(appended).toHaveLength(1);
  });

  it("never starts a second watcher when the bookmark is clicked again", () => {
    const { context, poll } = fakeLoaderPage([]);
    vm.runInNewContext(code, context);
    context.window.__suikaDevWatch = 1;
    vm.runInNewContext(code, context);
    expect(poll.started).toBe(1);
  });

  it("rebuilds only for source files of the watched packages", () => {
    expect(isRebuildTrigger(join("core", "src", "fruits.ts"))).toBe(true);
    expect(isRebuildTrigger(join("engine", "src", "real-game.ts"))).toBe(true);
    expect(isRebuildTrigger(join("overlay", "src", "panel.ts"))).toBe(true);
    expect(isRebuildTrigger(join("core", "test", "fruits.test.ts"))).toBe(false);
    expect(isRebuildTrigger(join("bundle", "dist", "bookmarklet.js"))).toBe(false);
    expect(isRebuildTrigger(join("sim", "src", "replay-format.ts"))).toBe(false);
  });

  it("names a game's log file from its id with every path character removed", () => {
    expect(logFileName(JSON.stringify({ game: "20261119-071501" }))).toBe("game-20261119-071501");
    expect(logFileName(JSON.stringify({ game: "../../etc/passwd" }))).toBe("game-etcpasswd");
    expect(logFileName(JSON.stringify({ game: 7 }))).toBe("game-unknown");
    expect(logFileName("not json")).toBe("game-unknown");
  });

  it("renders a draggable link whose href is a javascript URL", () => {
    const page = renderLoaderPage("http://localhost:8787");
    expect(page).toContain('draggable="true"');
    expect(page).toContain('href="javascript:');
  });
});

describe("build output", () => {
  let outDir = "";
  let artifacts: BuildArtifacts;

  beforeAll(async () => {
    outDir = mkdtempSync(join(tmpdir(), "suika-bundle-"));
    artifacts = await buildAll(outDir);
  }, 120_000);

  afterAll(() => {
    rmSync(outDir, { recursive: true, force: true });
  });

  it("embeds the whole bookmarklet in the setup page", () => {
    const code = readFileSync(artifacts.bookmarkletPath, "utf8");
    const page = readFileSync(artifacts.setupPagePath, "utf8");
    expect(page).toContain(encodeURIComponent(code.slice(0, 40)));
  });

  it("runs standalone and explains on the page why it will not start", async () => {
    const code = readFileSync(artifacts.bookmarkletPath, "utf8");
    const notices: string[] = [];
    const fakeDocument = {
      getElementById: () => null,
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
      createElement: () => ({ style: {}, addEventListener: () => undefined, remove: () => undefined }),
      body: { appendChild: (element: { textContent?: string }) => notices.push(element.textContent ?? "") },
    };
    const fakeWindow = {
      location: { hostname: "suika.world", pathname: "/play/ABCDEFGHJK" },
      document: fakeDocument,
    };
    vm.runInNewContext(code, { window: fakeWindow, console, setTimeout: () => 0 });
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(notices[0]).toContain("starting");
    expect(notices).toHaveLength(2);
    expect(notices[1]).toContain("No supported game on this page");
    expect(notices[1]).not.toMatch(/solo|single/i);
    expect(notices[1]).toContain("suika.world/play/ABCDEFGHJK");
  });
});
