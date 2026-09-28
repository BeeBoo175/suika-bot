import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { LEFT_WALL_INNER_X, RIGHT_WALL_INNER_X } from "@suika/core";
import { expertExamples } from "../src/expert-examples";
import { loadEngine } from "../src/load-engine";
import { decodeReplay } from "../src/replay-format";
import { BAG_TYPES } from "../src/fruit-queue";
import { FRUIT_FIELDS, MAX_FRUITS, OBSERVATION_SIZE } from "../src/suika-env";

/**
 * Writes one shard of the expert dataset: every recorded board in the given replay files turned
 * into (observation, column) examples. The learner runs several of these at once and reads the
 * shards back together (`suika_learner.expert_data`).
 * Files: observations.f32 [N, observationSize], columns.i32, games.i32 (index into meta.games),
 * drops.i32, meta.json. Progress goes to stderr, one line per file.
 * Usage: node node_modules/vite-node/vite-node.mjs packages/sim/scripts/expert-dataset.ts <output> <columns> <replay>...
 */
const [output, columnsArgument, ...replays] = process.argv.slice(2);
const columns = Number(columnsArgument);
if (!output || !Number.isInteger(columns) || replays.length === 0) {
  console.error("usage: expert-dataset.ts <output> <columns> <replay>...");
  process.exit(2);
}

await loadEngine();
const observations: number[] = [];
const chosen: number[] = [];
const gameIndex: number[] = [];
const dropIndex: number[] = [];
const games: { file: string; board: string; drops: number; examples: number }[] = [];
for (const path of replays) {
  const startedAt = performance.now();
  let fileExamples = 0;
  for (const [board, drops] of decodeReplay(readFileSync(path)).boards) {
    const examples = expertExamples(drops, columns);
    for (const example of examples) {
      observations.push(...example.observation);
      chosen.push(example.column);
      gameIndex.push(games.length);
      dropIndex.push(example.drop);
    }
    games.push({ file: basename(path), board, drops: drops.length, examples: examples.length });
    fileExamples += examples.length;
  }
  console.error(
    `${basename(path)}: ${fileExamples} examples in ${((performance.now() - startedAt) / 1000).toFixed(1)} s`,
  );
}

mkdirSync(output, { recursive: true });
writeFileSync(join(output, "observations.f32"), new Float32Array(observations));
writeFileSync(join(output, "columns.i32"), new Int32Array(chosen));
writeFileSync(join(output, "games.i32"), new Int32Array(gameIndex));
writeFileSync(join(output, "drops.i32"), new Int32Array(dropIndex));
writeFileSync(
  join(output, "meta.json"),
  JSON.stringify(
    {
      examples: chosen.length,
      layout: {
        observationSize: OBSERVATION_SIZE,
        maxFruits: MAX_FRUITS,
        fruitFields: FRUIT_FIELDS,
        bagTypes: BAG_TYPES,
        columns,
      },
      // Mirroring flips x about this line and column c to columns - 1 - c (the drop range is symmetric).
      mirrorAxisX: (LEFT_WALL_INNER_X + RIGHT_WALL_INNER_X) / 2,
      games,
    },
    null,
    2,
  ),
);
