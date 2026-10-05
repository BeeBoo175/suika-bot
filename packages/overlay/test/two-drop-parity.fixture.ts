import type { FruitType } from "@suika/core";

export interface ParityBoardFixture {
  readonly fruits: readonly { readonly type: FruitType; readonly x: number; readonly y: number }[];
  readonly held: FruitType;
  readonly next: FruitType;
  readonly bag: readonly number[];
  readonly candidates: readonly { readonly col: number; readonly q: number }[];
  readonly bestCol: number;
}

/**
 * Generated once from Python `suika_learner.search` + `EnvPool` (top_k=8, ply2_top_k=4,
 * prior_weight=0.02) using the deterministic toy network shared with `onnx-advisor.test.ts`.
 */
export const TWO_DROP_PARITY_FIXTURES: readonly ParityBoardFixture[] = [
  {
    fruits: [
      { type: 1, x: 0.10000000149011612, y: 0.39460089802742004 },
      { type: 2, x: 0.1599999964237213, y: 0.39126554131507874 },
    ],
    held: 2,
    next: 5,
    bag: [2, 1, 2, 2, 1],
    candidates: [
      { col: 1, q: -0.373566 },
      { col: 0, q: -0.367154 },
      { col: 18, q: -0.38189 },
      { col: 19, q: -0.382532 },
      { col: 28, q: -0.36793 },
      { col: 27, q: -0.368823 },
      { col: 10, q: -0.381885 },
      { col: 9, q: -0.373038 },
    ],
    bestCol: 0,
  },
  {
    fruits: [
      { type: 4, x: 0.11999999731779099, y: 0.3838067650794983 },
      { type: 4, x: 0.17500001192092896, y: 0.3837795555591583 },
      { type: 5, x: 0.05999999865889549, y: 0.378165066242218 },
      { type: 6, x: 0.23000000417232513, y: 0.3706790506839752 },
      { type: 2, x: 0.11999999731779099, y: 0.3514145612716675 },
    ],
    held: 2,
    next: 5,
    bag: [2, 1, 2, 2, 1],
    candidates: [
      { col: 18, q: -0.117341 },
      { col: 0, q: -0.203346 },
      { col: 17, q: -0.120057 },
      { col: 9, q: -0.226491 },
      { col: 27, q: -0.21647 },
      { col: 8, q: -0.228227 },
      { col: 19, q: -0.124271 },
      { col: 1, q: -0.208345 },
    ],
    bestCol: 18,
  },
  {
    fruits: [
      { type: 6, x: 0.15915876626968384, y: 0.3707530200481415 },
      { type: 7, x: 0.056541938334703445, y: 0.36549443006515503 },
      { type: 7, x: 0.2397063672542572, y: 0.3654712438583374 },
      { type: 5, x: 0.11264342814683914, y: 0.3353067636489868 },
      { type: 5, x: 0.19251476228237152, y: 0.3226213753223419 },
      { type: 3, x: 0.25913432240486145, y: 0.3114627003669739 },
      { type: 4, x: 0.0373137891292572, y: 0.310599684715271 },
      { type: 3, x: 0.07634513080120087, y: 0.3093043863773346 },
      { type: 4, x: 0.14927007257938385, y: 0.308394193649292 },
      { type: 2, x: 0.1750805824995041, y: 0.2888147830963135 },
    ],
    held: 2,
    next: 5,
    bag: [2, 1, 2, 2, 1],
    candidates: [
      { col: 8, q: 0.295307 },
      { col: 7, q: 0.29354 },
      { col: 26, q: 0.300805 },
      { col: 25, q: 0.30013 },
      { col: 17, q: 0.282205 },
      { col: 16, q: 0.279115 },
      { col: 9, q: 0.287488 },
      { col: 18, q: 0.276272 },
    ],
    bestCol: 26,
  },
];
