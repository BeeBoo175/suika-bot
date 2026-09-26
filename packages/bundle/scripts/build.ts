import { resolve } from "node:path";
import { buildAll } from "../src/build";

const artifacts = await buildAll(resolve(import.meta.dirname, "../dist"));
console.log(`bookmarklet: ${artifacts.bookmarkletPath}`);
console.log(`setup page (open in a browser, share as is): ${artifacts.setupPagePath}`);
