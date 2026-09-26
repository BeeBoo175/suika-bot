import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "vite";
import { renderSetupPage, toBookmarkletHref } from "./setup-page";

const SOURCE_DIRECTORY = dirname(fileURLToPath(import.meta.url));

interface RollupLikeOutput {
  readonly output: readonly { readonly type: string; readonly code?: string }[];
}

/** Compiles one entry into a single self-contained IIFE and returns its source text. */
async function compile(entry: string): Promise<string> {
  const result = (await build({
    configFile: false,
    logLevel: "warn",
    build: {
      write: false,
      target: "es2022",
      minify: "esbuild",
      lib: {
        entry: resolve(SOURCE_DIRECTORY, entry),
        name: "SuikaBot",
        formats: ["iife"],
        fileName: () => "bundle.js",
      },
    },
  })) as RollupLikeOutput | RollupLikeOutput[];
  const chunk = (Array.isArray(result) ? result[0] : result)?.output.find((item) => item.type === "chunk");
  if (!chunk?.code) {
    throw new Error(`Vite produced no code for ${entry}`);
  }
  return chunk.code;
}

export interface BuildArtifacts {
  readonly bookmarkletPath: string;
  readonly setupPagePath: string;
}

const SETUP_HEADING = "Suika Bot";

/** Produces the self-contained bookmarklet and the page that explains how to add it. */
export async function buildAll(outDir: string): Promise<BuildArtifacts> {
  mkdirSync(outDir, { recursive: true });
  const bookmarkletCode = await compile("bookmarklet.ts");
  const bookmarkletPath = join(outDir, "bookmarklet.js");
  writeFileSync(bookmarkletPath, bookmarkletCode);
  const setupPagePath = join(outDir, "index.html");
  writeFileSync(setupPagePath, renderSetupPage({ href: toBookmarkletHref(bookmarkletCode), heading: SETUP_HEADING }));
  return { bookmarkletPath, setupPagePath };
}
