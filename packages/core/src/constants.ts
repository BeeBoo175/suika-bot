/**
 * Geometry and physics parameters extracted from the suika.world production
 * bundle (chunks `front.0fde0c17.js` and `GameLayout.4a914c01.js`).
 * World units are the game's Rapier units; the y axis points down.
 */

export const GRAVITY_Y = 0.973;
export const LINEAR_DAMPING = 0.5;

export const FRUIT_FRICTION = 0.15;
export const FRUIT_RESTITUTION = 0.15;
export const FRUIT_DENSITY = 1.5;

/** Sprite size to world size factor: radius = hitbox * spriteWidth * SCALE. */
export const SPRITE_SCALE = 197e-6;
/** Stage units per world unit; the canvas shows 1335 stage units across. */
export const STAGE_UNITS_PER_WORLD_UNIT = 4500;
export const STAGE_WIDTH_UNITS = 1335;

export const CONTAINER_WIDTH = 0.3;
export const CONTAINER_HEIGHT = 0.4;
export const WALL_HALF_THICKNESS = 0.01;
export const CONTAINER_OFFSET = { x: -0.0021, y: 0.0032 } as const;

export const LEFT_WALL_INNER_X = CONTAINER_OFFSET.x + 2 * WALL_HALF_THICKNESS;
export const RIGHT_WALL_INNER_X = CONTAINER_OFFSET.x + CONTAINER_WIDTH - 2 * WALL_HALF_THICKNESS;
export const FLOOR_TOP_Y = CONTAINER_HEIGHT + CONTAINER_OFFSET.y;

/** Height at which the held fruit hovers and at which dropped fruit spawn. */
export const SPAWN_Y = CONTAINER_OFFSET.y + 270 / STAGE_UNITS_PER_WORLD_UNIT;
/** A resting fruit whose top edge is above this line is overflowing. */
export const DANGER_LINE_Y = CONTAINER_OFFSET.y + 350 / STAGE_UNITS_PER_WORLD_UNIT;
/** Consecutive overflowing ticks before the game ends (0.5 s at 60 Hz). */
export const KILL_GRACE_TICKS = 30;
/** Horizontal clearance the game keeps between a spawned fruit and the walls. */
export const DROP_WALL_MARGIN = 10 / STAGE_UNITS_PER_WORLD_UNIT;

export const INITIAL_FRUIT_ANGLE = -0.785398163;
