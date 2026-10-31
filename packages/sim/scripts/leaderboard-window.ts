import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setTimeout as wait } from "node:timers/promises";

/**
 * Opens a browser window on suika.world with an empty temporary profile, waits for the person to
 * sign in there, and prints both leaderboards as the signed-in page receives them. The queries run
 * inside the page, so no password, cookie or token ever leaves the browser; the profile is deleted
 * when the window closes. Progress goes to stderr, the answers to stdout as {"answers": [...]}.
 * Environment: SUIKA_BROWSER (path of a Chrome or Edge executable), SUIKA_SIGN_IN_SECONDS,
 * SUIKA_HEADLESS=1 (no window, for checking the script itself).
 * Usage: node node_modules/vite-node/vite-node.mjs packages/sim/scripts/leaderboard-window.ts
 */
const SITE = "https://suika.world";
const BOARDS = ["get_singleplayer", "get_coop"];
const POLL_MS = 2000;
const START_SECONDS = 30;
const SIGN_IN_SECONDS = Number(process.env.SUIKA_SIGN_IN_SECONDS ?? "300");

const BROWSERS: Record<string, string[]> = {
  win32: [
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
  ],
  darwin: [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
  ],
  linux: ["/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser", "/usr/bin/microsoft-edge"],
};

/** Runs in the page: asks both leaderboards with the page's own session. */
const ASK_BOARDS = `(async () => {
  if (location.origin !== ${JSON.stringify(SITE)}) return null;
  const query = new URLSearchParams({ batch: "1", input: JSON.stringify({ 0: "-1" }) });
  const answers = [];
  for (const board of ${JSON.stringify(BOARDS)}) {
    const response = await fetch("/api/trpc/leaderboards." + board + "?" + query);
    if (!response.ok) return { status: response.status };
    answers.push(await response.text());
  }
  return { status: 200, answers };
})()`;

interface Boards {
  readonly status: number;
  readonly answers?: string[];
}

interface Target {
  readonly type: string;
  readonly url: string;
  readonly webSocketDebuggerUrl: string;
}

function findBrowser(): string {
  const chosen = process.env.SUIKA_BROWSER;
  const found = chosen ?? (BROWSERS[process.platform] ?? []).find((path) => existsSync(path));
  if (!found || !existsSync(found)) {
    throw new Error("no Chrome or Edge found; set SUIKA_BROWSER to the browser's executable");
  }
  return found;
}

/** The debugging port the browser wrote into its profile once it was listening. */
async function debuggingPort(profile: string): Promise<number> {
  for (let tries = 0; tries < (START_SECONDS * 1000) / 200; tries++) {
    try {
      const [port] = (await readFile(join(profile, "DevToolsActivePort"), "utf8")).split("\n");
      if (Number(port) > 0) {
        return Number(port);
      }
    } catch {
      // The file appears only when the browser is ready.
    }
    await wait(200);
  }
  throw new Error("the browser did not start listening");
}

/** Sends one command to a browser target and returns its result. */
function send(socketUrl: string, method: string, params: object): Promise<unknown> {
  return new Promise((resolve, reject) => {
    const socket = new WebSocket(socketUrl);
    const timer = globalThis.setTimeout(() => finish(new Error(`${method} timed out`)), START_SECONDS * 1000);
    const finish = (error: Error | null, result?: unknown) => {
      globalThis.clearTimeout(timer);
      socket.close();
      if (error) {
        reject(error);
      } else {
        resolve(result);
      }
    };
    socket.onopen = () => socket.send(JSON.stringify({ id: 1, method, params }));
    socket.onerror = () => finish(new Error(`${method} could not reach the browser`));
    socket.onmessage = (event) => {
      const message = JSON.parse(String(event.data)) as { id?: number; result?: unknown; error?: { message: string } };
      if (message.id === 1) {
        finish(message.error ? new Error(message.error.message) : null, message.result);
      }
    };
  });
}

/** The leaderboards as the open suika.world page sees them, or null while there is no such page. */
async function askPage(port: number): Promise<Boards | null> {
  const targets = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()) as Target[];
  const page = targets.find((target) => target.type === "page" && target.url.startsWith(`${SITE}/`));
  if (!page) {
    return null;
  }
  const evaluated = (await send(page.webSocketDebuggerUrl, "Runtime.evaluate", {
    expression: ASK_BOARDS,
    awaitPromise: true,
    returnByValue: true,
  })) as { result?: { value?: Boards | null } };
  return evaluated.result?.value ?? null;
}

async function waitForBoards(port: number, hasExited: () => boolean): Promise<string[]> {
  const deadline = Date.now() + SIGN_IN_SECONDS * 1000;
  let lastStatus = "the site did not load";
  while (Date.now() < deadline) {
    if (hasExited()) {
      throw new Error("the browser window was closed before the sign-in finished");
    }
    try {
      const boards = await askPage(port);
      if (boards?.answers) {
        return boards.answers;
      }
      if (boards) {
        lastStatus = `the site answered with status ${boards.status}`;
      }
    } catch {
      // The page is navigating, for example to the sign-in provider; ask again.
    }
    await wait(POLL_MS);
  }
  throw new Error(`no sign-in within ${SIGN_IN_SECONDS} s (${lastStatus})`);
}

async function main(): Promise<void> {
  const executable = findBrowser();
  const profile = await mkdtemp(join(tmpdir(), "suika-sign-in-"));
  const headless = process.env.SUIKA_HEADLESS === "1" ? ["--headless=new"] : [];
  const browser = spawn(
    executable,
    [
      "--remote-debugging-port=0",
      `--user-data-dir=${profile}`,
      "--no-first-run",
      "--no-default-browser-check",
      ...headless,
      `${SITE}/`,
    ],
    { stdio: "ignore" },
  );
  let exited = false;
  const closed = new Promise<void>((resolve) => {
    browser.on("exit", () => {
      exited = true;
      resolve();
    });
    browser.on("error", () => {
      exited = true;
      resolve();
    });
  });
  let port = 0;
  try {
    port = await debuggingPort(profile);
    console.error("Sign in to suika.world in the window that opened; it closes by itself afterwards.");
    const answers = await waitForBoards(port, () => exited);
    process.stdout.write(JSON.stringify({ answers }));
  } finally {
    await closeBrowser(port);
    await Promise.race([closed, wait(5000)]);
    if (!exited) {
      browser.kill();
      await Promise.race([closed, wait(5000)]);
    }
    // Browser helper processes can hold files for a moment after the window closed.
    await rm(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 500 });
  }
}

async function closeBrowser(port: number): Promise<void> {
  if (port === 0) {
    return;
  }
  try {
    const version = (await (await fetch(`http://127.0.0.1:${port}/json/version`)).json()) as {
      webSocketDebuggerUrl: string;
    };
    await send(version.webSocketDebuggerUrl, "Browser.close", {});
  } catch {
    // The window is already gone.
  }
}

main().catch((error: Error) => {
  console.error(error.message);
  process.exit(1);
});
