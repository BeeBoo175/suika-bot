import { appendFile, mkdir, readFile, stat } from "node:fs/promises";
import { createServer, IncomingMessage } from "node:http";
import { resolve } from "node:path";
import { buildAll } from "../src/build";
import { DEFAULT_LOADER_PORT, renderLoaderPage } from "../src/loader";
import { logFileName } from "./dev-log";
import { watchSources } from "./watch-sources";

/**
 * Local development server: builds, rebuilds on every source change, serves the setup page and
 * the newest bookmarklet, and reports a build id the dev bookmark polls to restart the overlay.
 * Nothing here ships; the built bookmarklet runs without it.
 */
const distDirectory = resolve(import.meta.dirname, "../dist");
const packagesDirectory = resolve(import.meta.dirname, "../..");
const port = Number(process.env.PORT ?? DEFAULT_LOADER_PORT);
const origin = `http://localhost:${port}`;

/** Decisions the overlay reports land here, one JSON line each; the folder is git-ignored. */
const logDirectory = resolve(import.meta.dirname, "../../../logs");
const modelPath = resolve(import.meta.dirname, "../../../.cache/models/suika-model.onnx");
const ortDistDirectory = resolve(import.meta.dirname, "../../../node_modules/onnxruntime-web/dist");

async function readBody(request: IncomingMessage): Promise<string> {
  const chunks: Buffer[] = [];
  for await (const chunk of request) {
    chunks.push(chunk as Buffer);
  }
  return Buffer.concat(chunks).toString("utf8").replace(/\r?\n/g, " ");
}

/** suika.world's Sentry wrapper adds tracing headers to fetch, so answer CORS preflights too. */
const CORS = {
  "access-control-allow-origin": "*",
  "access-control-allow-methods": "GET, POST, OPTIONS",
  "access-control-allow-headers": "*",
  "access-control-allow-private-network": "true",
};

const server = createServer(async (request, response) => {
  if (request.method === "OPTIONS") {
    response.writeHead(204, CORS).end();
    return;
  }
  const path = new URL(request.url ?? "/", origin).pathname;
  try {
    if (path === "/" || path === "/loader.html") {
      response.writeHead(200, { ...CORS, "content-type": "text/html; charset=utf-8" });
      response.end(renderLoaderPage(origin));
      return;
    }
    if (path === "/build-id") {
      // The bundle's modification time changes on every build.
      const { mtimeMs } = await stat(resolve(distDirectory, "bookmarklet.js"));
      response.writeHead(200, { ...CORS, "content-type": "text/plain", "cache-control": "no-store" });
      response.end(String(mtimeMs));
      return;
    }
    if (path === "/bookmarklet.js") {
      const script = await readFile(resolve(distDirectory, "bookmarklet.js"));
      response.writeHead(200, {
        ...CORS,
        "content-type": "text/javascript; charset=utf-8",
        "cache-control": "no-store",
      });
      response.end(
        `window.__suikaLogUrl=${JSON.stringify(`${origin}/log`)};\n` +
          `window.__suikaModelUrl=${JSON.stringify(`${origin}/model.onnx`)};\n` +
          `window.__suikaWasmPaths=${JSON.stringify(`${origin}/ort/`)};\n${script}`,
      );
      return;
    }
    if (path === "/model.onnx") {
      const bytes = await readFile(modelPath);
      response.writeHead(200, {
        ...CORS,
        "content-type": "application/octet-stream",
        "cache-control": "no-store",
      });
      response.end(bytes);
      return;
    }
    if (path.startsWith("/ort/")) {
      const file = path.slice("/ort/".length);
      if (file.includes("/") || file.includes("\\") || file.includes("..")) {
        response.writeHead(400, CORS).end("Invalid asset path");
        return;
      }
      const bytes = await readFile(resolve(ortDistDirectory, file));
      const contentType = file.endsWith(".wasm") ? "application/wasm" : "text/javascript; charset=utf-8";
      response.writeHead(200, { ...CORS, "content-type": contentType });
      response.end(bytes);
      return;
    }
    if (path === "/log" && request.method === "POST") {
      await mkdir(logDirectory, { recursive: true });
      const line = await readBody(request);
      await appendFile(resolve(logDirectory, `${logFileName(line)}.jsonl`), `${line}\n`);
      response.writeHead(204, CORS).end();
      return;
    }
    response.writeHead(404, CORS).end("Not found");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") {
      response.writeHead(503, CORS).end("The first build has not finished yet");
      return;
    }
    console.error(`request ${request.method} ${path} failed: ${String(error)}`);
    response.writeHead(500, CORS).end(String(error));
  }
});

console.log("building...");
await buildAll(distDirectory);
watchSources(packagesDirectory, async () => {
  const startedAt = Date.now();
  try {
    await buildAll(distDirectory);
    console.log(`rebuilt in ${Date.now() - startedAt} ms; the overlay in open game pages restarts`);
  } catch (error) {
    console.error(`build failed, keeping the previous build: ${String(error)}`);
  }
});

server.on("error", (error: NodeJS.ErrnoException) => {
  if (error.code === "EADDRINUSE") {
    console.error(
      `Port ${port} is already in use, most likely by another \`npm run dev\` that is still running.\n` +
        `Close that terminal, or pick another port with: $env:PORT=8788; npm run dev\n` +
        "(a different port needs a new development bookmark from that port's setup page).",
    );
    process.exit(1);
  }
  throw error;
});

server.listen(port, "127.0.0.1", () => {
  console.log(`Setup page: ${origin}/  (add the green bookmark once)`);
  console.log("Save a file and the overlay in the page restarts on the new build.");
});
