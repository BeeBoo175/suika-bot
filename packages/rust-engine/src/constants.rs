//! Geometry, physics, and fruit parameters matching `packages/core/src/constants.ts` and `fruits.ts`.

pub const GRAVITY_Y: f32 = 0.973;
pub const LINEAR_DAMPING: f32 = 0.5;

pub const FRUIT_FRICTION: f32 = 0.15;
pub const FRUIT_RESTITUTION: f32 = 0.15;
pub const FRUIT_DENSITY: f32 = 1.5;

pub const SPRITE_SCALE: f64 = 197e-6;
pub const STAGE_UNITS_PER_WORLD_UNIT: f64 = 4500.0;

pub const CONTAINER_WIDTH: f64 = 0.3;
pub const CONTAINER_HEIGHT: f64 = 0.4;
pub const WALL_HALF_THICKNESS: f64 = 0.01;
pub const CONTAINER_OFFSET_X: f64 = -0.0021;
pub const CONTAINER_OFFSET_Y: f64 = 0.0032;

pub const SPAWN_Y: f32 = (CONTAINER_OFFSET_Y + 270.0 / STAGE_UNITS_PER_WORLD_UNIT) as f32;
pub const DANGER_LINE_Y: f32 =
    (CONTAINER_OFFSET_Y + 350.0 / STAGE_UNITS_PER_WORLD_UNIT) as f32;
pub const KILL_GRACE_TICKS: u32 = 30;
pub const INITIAL_FRUIT_ANGLE: f32 = -0.785398163;

pub const WATERMELON_TYPE: u8 = 11;
pub const ROTTEN_CHERRY_TYPE: u8 = 12;
pub const ROTTEN_WATERMELON_TYPE: u8 = 22;
pub const BLUEBERRY_TYPE: u8 = 23;

#[derive(Debug, Clone, Copy)]
pub struct FruitSpec {
    pub fruit_type: u8,
    pub score: u32,
    pub radius: f32,
    pub rotten: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MergeOutcome {
    pub output: Option<u8>,
    pub score: u32,
}

/// `[sprite_width, hitbox_fraction, score]` matching `RAW_FRUIT_DEFINITIONS` bit for bit.
const RAW_FRUITS: [(f64, f64, u32); 23] = [
    (98.0, 0.5007070063694267, 1),    // 1: Cherry
    (132.0, 0.5, 3),                  // 2: Strawberry
    (200.0, 0.5, 6),                  // 3: Grape
    (208.0, 0.5, 10),                 // 4: Orange
    (265.0, 0.4999999999999999, 15),  // 5: Persimmon
    (341.0, 0.4999999999999999, 21),  // 6: Apple
    (394.0, 0.5, 28),                 // 7: Yuzu
    (484.0, 0.4839186335599873, 36),  // 8: Peach
    (536.0, 0.5, 45),                 // 9: Pineapple
    (660.0, 0.4999999999999999, 55),  // 10: Honeydew
    (778.0, 0.49924357034795763, 66), // 11: Watermelon
    (113.0, 0.4327431046821617, 0),   // 12: Rotten Cherry
    (132.0, 0.5000000000000001, 0),   // 13: Rotten Strawberry
    (200.0, 0.4731308966763676, 0),   // 14: Rotten Grape
    (208.0, 0.5000000000000001, 0),   // 15: Rotten Orange
    (265.0, 0.5, 0),                  // 16: Rotten Persimmon
    (341.0, 0.5, 0),                  // 17: Rotten Apple
    (394.0, 0.5, 0),                  // 18: Rotten Yuzu
    (484.0, 0.49018336302281945, 0),  // 19: Rotten Peach
    (536.0, 0.5, 0),                  // 20: Rotten Pineapple
    (660.0, 0.5, 0),                  // 21: Rotten Honeydew
    (778.0, 0.5, 0),                  // 22: Rotten Watermelon
    (150.0, 0.37282330897417126, 0),  // 23: Blueberry
];

#[inline]
pub fn get_fruit_spec(fruit_type: u8) -> FruitSpec {
    assert!(
        (1..=23).contains(&fruit_type),
        "Unknown fruit type: {fruit_type}"
    );
    let (sprite_width, hitbox_fraction, score) = RAW_FRUITS[(fruit_type - 1) as usize];
    let radius = (hitbox_fraction * sprite_width * SPRITE_SCALE) as f32;
    FruitSpec {
        fruit_type,
        score,
        radius,
        rotten: (ROTTEN_CHERRY_TYPE..=ROTTEN_WATERMELON_TYPE).contains(&fruit_type),
    }
}

#[inline]
pub fn get_merge_outcome(fruit_type: u8) -> Option<MergeOutcome> {
    let spec = get_fruit_spec(fruit_type);
    if fruit_type == BLUEBERRY_TYPE {
        return None;
    }
    if fruit_type == WATERMELON_TYPE {
        return Some(MergeOutcome {
            output: Some(BLUEBERRY_TYPE),
            score: spec.score,
        });
    }
    if spec.rotten {
        return Some(MergeOutcome {
            output: None,
            score: 0,
        });
    }
    Some(MergeOutcome {
        output: Some(fruit_type + 1),
        score: spec.score,
    })
}
