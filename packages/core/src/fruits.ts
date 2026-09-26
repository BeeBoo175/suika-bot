import { FRUIT_DENSITY, SPRITE_SCALE } from "./constants";
import { ValidationError } from "./errors";

export enum FruitType {
  Cherry = 1,
  Strawberry,
  Grape,
  Orange,
  Persimmon,
  Apple,
  Yuzu,
  Peach,
  Pineapple,
  Honeydew,
  Watermelon,
  RottenCherry,
  RottenStrawberry,
  RottenGrape,
  RottenOrange,
  RottenPersimmon,
  RottenApple,
  RottenYuzu,
  RottenPeach,
  RottenPineapple,
  RottenHoneydew,
  RottenWatermelon,
  Blueberry,
}

export interface FruitSpec {
  readonly type: FruitType;
  readonly name: string;
  readonly score: number;
  readonly radius: number;
  readonly mass: number;
  readonly rotten: boolean;
}

export interface MergeOutcome {
  /** Fruit created at the contact midpoint, or null when both fruit just vanish. */
  readonly output: FruitType | null;
  readonly score: number;
}

/** [name, sprite width, hitbox radius fraction, score] exactly as shipped by the game. */
const RAW_FRUIT_DEFINITIONS: readonly (readonly [string, number, number, number])[] = [
  ["Cherry", 98, 0.5007070063694267, 1],
  ["Strawberry", 132, 0.5, 3],
  ["Grape", 200, 0.5, 6],
  ["Orange", 208, 0.5, 10],
  ["Persimmon", 265, 0.4999999999999999, 15],
  ["Apple", 341, 0.4999999999999999, 21],
  ["Yuzu", 394, 0.5, 28],
  ["Peach", 484, 0.4839186335599873, 36],
  ["Pineapple", 536, 0.5, 45],
  ["Honeydew", 660, 0.4999999999999999, 55],
  ["Watermelon", 778, 0.49924357034795763, 66],
  ["Rotten Cherry", 113, 0.4327431046821617, 0],
  ["Rotten Strawberry", 132, 0.5000000000000001, 0],
  ["Rotten Grape", 200, 0.4731308966763676, 0],
  ["Rotten Orange", 208, 0.5000000000000001, 0],
  ["Rotten Persimmon", 265, 0.5, 0],
  ["Rotten Apple", 341, 0.5, 0],
  ["Rotten Yuzu", 394, 0.5, 0],
  ["Rotten Peach", 484, 0.49018336302281945, 0],
  ["Rotten Pineapple", 536, 0.5, 0],
  ["Rotten Honeydew", 660, 0.5, 0],
  ["Rotten Watermelon", 778, 0.5, 0],
  ["Blueberry", 150, 0.37282330897417126, 0],
];

function buildSpec(
  index: number,
  [name, spriteWidth, hitboxFraction, score]: readonly [string, number, number, number],
): FruitSpec {
  const type: FruitType = index + 1;
  const radius = hitboxFraction * spriteWidth * SPRITE_SCALE;
  return {
    type,
    name,
    score,
    radius,
    mass: FRUIT_DENSITY * Math.PI * radius * radius,
    rotten: type >= FruitType.RottenCherry && type <= FruitType.RottenWatermelon,
  };
}

export const FRUIT_SPECS: readonly FruitSpec[] = RAW_FRUIT_DEFINITIONS.map((definition, index) =>
  buildSpec(index, definition),
);

export const FIRST_FRUIT_TYPE = FruitType.Cherry;
export const LAST_FRUIT_TYPE = FruitType.Blueberry;

export function isFruitType(value: number): value is FruitType {
  return Number.isInteger(value) && value >= FIRST_FRUIT_TYPE && value <= LAST_FRUIT_TYPE;
}

export function getFruitSpec(type: number): FruitSpec {
  const spec = isFruitType(type) ? FRUIT_SPECS[type - 1] : undefined;
  if (!spec) {
    throw new ValidationError(`Unknown fruit type: ${type}`);
  }
  return spec;
}

/** What happens when two fruit of the same type touch. Returns null for types that never merge (the blueberry). */
export function getMergeOutcome(type: FruitType): MergeOutcome | null {
  const spec = getFruitSpec(type);
  if (type === FruitType.Blueberry) {
    return null;
  }
  if (type === FruitType.Watermelon) {
    return { output: FruitType.Blueberry, score: spec.score };
  }
  if (spec.rotten) {
    return { output: null, score: 0 };
  }
  return { output: type + 1, score: spec.score };
}
