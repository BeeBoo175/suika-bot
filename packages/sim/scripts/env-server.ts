import { createInterface } from "node:readline";
import { EnvServer } from "../src/env-server";
import { loadEngine } from "../src/load-engine";

/**
 * One Node worker for the Python learner: reads requests from stdin and writes one response line
 * each to stdout (protocol in `src/env-server.ts`). Diagnostics go to stderr, which the learner
 * stamps into its own log.
 * Usage: node node_modules/vite-node/vite-node.mjs packages/sim/scripts/env-server.ts <games> <columns>
 */
const [gamesArgument, columnsArgument] = process.argv.slice(2);
const games = Number(gamesArgument);
const columns = Number(columnsArgument);
if (!Number.isInteger(games) || !Number.isInteger(columns)) {
  console.error("usage: env-server.ts <games> <columns>");
  process.exit(2);
}

await loadEngine();
const server = new EnvServer(games, columns);
process.stdout.write(`${JSON.stringify({ ready: server.layout })}\n`);
const lines = createInterface({ input: process.stdin, crlfDelay: Infinity });
for await (const line of lines) {
  if (line.trim() === "") {
    continue;
  }
  process.stdout.write(`${JSON.stringify(server.handle(line))}\n`);
}
server.dispose();
