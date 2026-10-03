//! Exact 1-to-1 port of `packages/sim/src/fruit-queue.ts`, `container.ts`, and `stepUntilCalm`.

use crate::constants::{
    get_fruit_spec, CONTAINER_OFFSET_X, CONTAINER_WIDTH, STAGE_UNITS_PER_WORLD_UNIT,
    WALL_HALF_THICKNESS,
};
use crate::real_game::{FruitState, RealGame};

const BAG: [u8; 10] = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5];

pub const LEFT_WALL_INNER_X: f64 = CONTAINER_OFFSET_X + 2.0 * WALL_HALF_THICKNESS;
pub const RIGHT_WALL_INNER_X: f64 =
    CONTAINER_OFFSET_X + CONTAINER_WIDTH - 2.0 * WALL_HALF_THICKNESS;
pub const DROP_WALL_MARGIN: f64 = 10.0 / STAGE_UNITS_PER_WORLD_UNIT;

pub const CALM_LINEAR_LIMIT: f32 = 0.02;
pub const CALM_ANGULAR_LIMIT: f32 = 4.0;
pub const CALM_QUIET_STEPS: u32 = 30;
pub const CALM_MAX_STEPS: u32 = 600;

/// Exact LCG matching `seededRandom` in `packages/sim/src/fruit-queue.ts`.
pub struct FruitQueue {
    state: u32,
    bag: Vec<u8>,
}

impl FruitQueue {
    pub fn new(seed: u32) -> Self {
        Self {
            state: seed,
            bag: Vec::with_capacity(10),
        }
    }

    fn next_rand(&mut self) -> f64 {
        self.state = self.state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.state as f64) / 4_294_967_296.0
    }

    fn refill(&mut self) {
        self.bag.clear();
        self.bag.extend_from_slice(&BAG);
        for i in (1..self.bag.len()).rev() {
            let j = (self.next_rand() * ((i + 1) as f64)).floor() as usize;
            self.bag.swap(i, j);
        }
    }

    pub fn next_fruit(&mut self) -> u8 {
        if self.bag.is_empty() {
            self.refill();
        }
        self.bag.pop().unwrap()
    }

    /// How many of each type (cherry=1..persimmon=5) remain in the current bag; empty bag is zeros.
    pub fn remaining(&self) -> [f32; 5] {
        let mut counts = [0.0f32; 5];
        for &ft in &self.bag {
            if (1..=5).contains(&ft) {
                counts[(ft - 1) as usize] += 1.0;
            }
        }
        counts
    }
}

pub fn get_drop_range(fruit_type: u8) -> (f64, f64) {
    let radius = get_fruit_spec(fruit_type).radius as f64;
    let margin = radius + DROP_WALL_MARGIN;
    (LEFT_WALL_INNER_X + margin, RIGHT_WALL_INNER_X - margin)
}

pub fn sample_drop_columns(fruit_type: u8, count: usize) -> Vec<f32> {
    let (min_x, max_x) = get_drop_range(fruit_type);
    if count <= 1 {
        return vec![((min_x + max_x) / 2.0) as f32];
    }
    (0..count)
        .map(|i| {
            let x = min_x + ((max_x - min_x) * (i as f64)) / ((count - 1) as f64);
            x.min(max_x) as f32
        })
        .collect()
}

pub fn at_rest(fruits: &[FruitState]) -> Vec<FruitState> {
    fruits
        .iter()
        .map(|f| FruitState {
            fruit_type: f.fruit_type,
            x: f.x,
            y: f.y,
            vx: 0.0,
            vy: 0.0,
            angle: 0.0,
            angular_velocity: 0.0,
        })
        .collect()
}

pub fn step_until_calm(game: &mut RealGame, quiet_steps: u32) {
    let mut quiet = 0u32;
    for _ in 0..CALM_MAX_STEPS {
        if game.is_dead() {
            break;
        }
        game.step();
        if game.is_calm(CALM_LINEAR_LIMIT, CALM_ANGULAR_LIMIT) {
            quiet += 1;
            if quiet >= quiet_steps {
                break;
            }
        } else {
            quiet = 0;
        }
    }
}
