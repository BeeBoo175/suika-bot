//! 1-to-1 native Rust port of `packages/engine/src/real-game.ts` on `rapier2d = 0.17.2`.

use rapier2d::prelude::*;
use serde::{Deserialize, Serialize};

use crate::constants::{
    get_fruit_spec, get_merge_outcome, CONTAINER_HEIGHT, CONTAINER_OFFSET_X, CONTAINER_OFFSET_Y,
    CONTAINER_WIDTH, DANGER_LINE_Y, FRUIT_DENSITY, FRUIT_FRICTION, FRUIT_RESTITUTION, GRAVITY_Y,
    INITIAL_FRUIT_ANGLE, KILL_GRACE_TICKS, LINEAR_DAMPING, SPAWN_Y, WALL_HALF_THICKNESS,
};

const GROUPS_SETTLED_RAW: u32 = 65537;
const GROUPS_RISING_RAW: u32 = 196609;
const GROUPS_CEILING_ONLY_RAW: u32 = 4294901762;
const RISING_SPEED: f32 = -0.2;

#[inline]
fn groups_from_raw(raw: u32) -> InteractionGroups {
    InteractionGroups::new(
        Group::from_bits_truncate(raw >> 16),
        Group::from_bits_truncate(raw & 0xFFFF),
    )
}

#[derive(Debug, Clone, Copy)]
pub struct FruitState {
    pub fruit_type: u8,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub angle: f32,
    pub angular_velocity: f32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct LiveFruit {
    fruit_type: u8,
    body: RigidBodyHandle,
    collider: ColliderHandle,
}

#[derive(Serialize, Deserialize)]
struct WorldSnapshot {
    gravity: Vector<f32>,
    integration_parameters: IntegrationParameters,
    islands: IslandManager,
    broad_phase: BroadPhase,
    narrow_phase: NarrowPhase,
    bodies: RigidBodySet,
    colliders: ColliderSet,
    impulse_joints: ImpulseJointSet,
    multibody_joints: MultibodyJointSet,
    ccd_solver: CCDSolver,
}

#[derive(Clone)]
pub struct ExactState {
    world_bytes: Vec<u8>,
    fruits: Vec<(ColliderHandle, LiveFruit)>,
    floor_handle: ColliderHandle,
    falling_handle: Option<ColliderHandle>,
    overflow_ticks: u32,
}

pub struct RealGame {
    pub score: u32,
    gravity: Vector<f32>,
    integration_parameters: IntegrationParameters,
    physics_pipeline: PhysicsPipeline,
    islands: IslandManager,
    broad_phase: BroadPhase,
    narrow_phase: NarrowPhase,
    bodies: RigidBodySet,
    colliders: ColliderSet,
    impulse_joints: ImpulseJointSet,
    multibody_joints: MultibodyJointSet,
    ccd_solver: CCDSolver,
    floor_handle: ColliderHandle,
    /// Strict insertion-order list matching JS `Map` iteration order bit for bit.
    fruits: Vec<LiveFruit>,
    falling: Option<ColliderHandle>,
    overflow_ticks: u32,
    dead: bool,
}

fn build_container(colliders: &mut ColliderSet) -> ColliderHandle {
    let ox = CONTAINER_OFFSET_X;
    let oy = CONTAINER_OFFSET_Y;
    let cw = CONTAINER_WIDTH;
    let ch = CONTAINER_HEIGHT;
    let wh = WALL_HALF_THICKNESS;
    let danger_y = oy + 350.0 / 4500.0;

    let slab = |hw: f64, hh: f64, cx: f64, cy: f64| {
        ColliderBuilder::cuboid(hw as f32, hh as f32)
            .translation(vector![cx as f32, cy as f32])
            .restitution(0.0)
            .restitution_combine_rule(CoefficientCombineRule::Min)
    };
    let wall = |cx: f64| {
        ColliderBuilder::cuboid(wh as f32, (ch / 2.0) as f32)
            .translation(vector![cx as f32, (ch / 2.0 + oy) as f32])
    };

    let floor = colliders.insert(
        slab(cw / 2.0, wh, cw / 2.0 + ox, ch + wh + oy).build(),
    );
    colliders.insert(wall(ox + wh).build());
    colliders.insert(wall(ox + cw - wh).build());
    colliders.insert(
        slab(cw / 2.0, wh, cw / 2.0 + ox, danger_y - wh + oy)
            .collision_groups(groups_from_raw(GROUPS_CEILING_ONLY_RAW))
            .build(),
    );
    floor
}

impl RealGame {
    pub fn new(initial_fruits: &[FruitState]) -> Self {
        let mut colliders = ColliderSet::new();
        let floor_handle = build_container(&mut colliders);
        let mut game = Self {
            score: 0,
            gravity: vector![0.0, GRAVITY_Y],
            integration_parameters: IntegrationParameters::default(),
            physics_pipeline: PhysicsPipeline::new(),
            islands: IslandManager::new(),
            broad_phase: BroadPhase::new(),
            narrow_phase: NarrowPhase::new(),
            bodies: RigidBodySet::new(),
            colliders,
            impulse_joints: ImpulseJointSet::new(),
            multibody_joints: MultibodyJointSet::new(),
            ccd_solver: CCDSolver::new(),
            floor_handle,
            fruits: Vec::with_capacity(64),
            falling: None,
            overflow_ticks: 0,
            dead: false,
        };
        for &fruit in initial_fruits {
            game.create_fruit(fruit);
        }
        game
    }

    pub fn from_exact_state(state: &ExactState) -> Self {
        let snap: WorldSnapshot =
            bincode::deserialize(&state.world_bytes).expect("valid world snapshot");
        Self {
            score: 0,
            gravity: snap.gravity,
            integration_parameters: snap.integration_parameters,
            physics_pipeline: PhysicsPipeline::new(),
            islands: snap.islands,
            broad_phase: snap.broad_phase,
            narrow_phase: snap.narrow_phase,
            bodies: snap.bodies,
            colliders: snap.colliders,
            impulse_joints: snap.impulse_joints,
            multibody_joints: snap.multibody_joints,
            ccd_solver: snap.ccd_solver,
            floor_handle: state.floor_handle,
            fruits: state.fruits.iter().map(|&(_, f)| f).collect(),
            falling: state.falling_handle,
            overflow_ticks: state.overflow_ticks,
            dead: false,
        }
    }

    pub fn capture(&self) -> ExactState {
        let snap = WorldSnapshot {
            gravity: self.gravity,
            integration_parameters: self.integration_parameters,
            islands: self.islands.clone(),
            broad_phase: self.broad_phase.clone(),
            narrow_phase: self.narrow_phase.clone(),
            bodies: self.bodies.clone(),
            colliders: self.colliders.clone(),
            impulse_joints: self.impulse_joints.clone(),
            multibody_joints: self.multibody_joints.clone(),
            ccd_solver: self.ccd_solver.clone(),
        };
        ExactState {
            world_bytes: bincode::serialize(&snap).expect("serialize world snapshot"),
            fruits: self.fruits.iter().map(|&f| (f.collider, f)).collect(),
            floor_handle: self.floor_handle,
            falling_handle: self.falling,
            overflow_ticks: self.overflow_ticks,
        }
    }

    #[inline]
    pub fn is_dead(&self) -> bool {
        self.dead
    }

    pub fn is_calm(&self, linear_limit: f32, angular_limit: f32) -> bool {
        if self.falling.is_some() {
            return false;
        }
        let lin_sq = linear_limit * linear_limit;
        for live in &self.fruits {
            if let Some(body) = self.bodies.get(live.body) {
                let vel = body.linvel();
                if vel.x * vel.x + vel.y * vel.y >= lin_sq || body.angvel().abs() >= angular_limit {
                    return false;
                }
            }
        }
        true
    }

    pub fn drop_fruit(&mut self, fruit_type: u8, x: f32) -> ColliderHandle {
        let live = self.create_fruit(FruitState {
            fruit_type,
            x,
            y: SPAWN_Y,
            vx: 0.0,
            vy: 0.0,
            angle: INITIAL_FRUIT_ANGLE,
            angular_velocity: 0.0,
        });
        self.falling = Some(live.collider);
        live.collider
    }

    pub fn step(&mut self) {
        let (collision_send, collision_recv) = crossbeam_channel_unbounded();
        let (contact_force_send, _contact_force_recv) = crossbeam_channel_unbounded();
        let event_handler = ChannelEventCollector::new(collision_send, contact_force_send);

        self.physics_pipeline.step(
            &self.gravity,
            &self.integration_parameters,
            &mut self.islands,
            &mut self.broad_phase,
            &mut self.narrow_phase,
            &mut self.bodies,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
            &mut self.ccd_solver,
            None,
            &(),
            &event_handler,
        );

        let settled_groups = groups_from_raw(GROUPS_SETTLED_RAW);
        let rising_groups = groups_from_raw(GROUPS_RISING_RAW);
        for live in &self.fruits {
            if let Some(body) = self.bodies.get(live.body) {
                let rising = body.linvel().y < RISING_SPEED;
                if let Some(collider) = self.colliders.get_mut(live.collider) {
                    collider.set_collision_groups(if rising {
                        rising_groups
                    } else {
                        settled_groups
                    });
                }
            }
        }

        while let Ok(event) = collision_recv.try_recv() {
            if let CollisionEvent::Started(h1, h2, _) = event {
                self.handle_contact(h1, h2);
            }
        }

        if self.top_edge() < DANGER_LINE_Y {
            self.overflow_ticks += 1;
        } else {
            self.overflow_ticks = 0;
        }
        self.dead = self.dead || self.overflow_ticks > KILL_GRACE_TICKS;
    }

    pub fn top_edge(&self) -> f32 {
        let mut top = f32::INFINITY;
        for live in &self.fruits {
            if Some(live.collider) == self.falling {
                continue;
            }
            if let Some(body) = self.bodies.get(live.body) {
                let edge = body.translation().y - get_fruit_spec(live.fruit_type).radius;
                if edge < top {
                    top = edge;
                }
            }
        }
        top
    }

    pub fn snapshot(&self) -> Vec<FruitState> {
        self.fruits
            .iter()
            .filter_map(|live| {
                let body = self.bodies.get(live.body)?;
                let pos = body.translation();
                let vel = body.linvel();
                Some(FruitState {
                    fruit_type: live.fruit_type,
                    x: pos.x,
                    y: pos.y,
                    vx: vel.x,
                    vy: vel.y,
                    angle: body.rotation().angle(),
                    angular_velocity: body.angvel(),
                })
            })
            .collect()
    }

    fn find_fruit(&self, handle: ColliderHandle) -> Option<LiveFruit> {
        self.fruits.iter().find(|f| f.collider == handle).copied()
    }

    fn create_fruit(&mut self, state: FruitState) -> LiveFruit {
        let body_handle = self.bodies.insert(
            RigidBodyBuilder::dynamic()
                .ccd_enabled(true)
                .translation(vector![state.x, state.y])
                .rotation(state.angle)
                .linvel(vector![state.vx, state.vy])
                .angvel(state.angular_velocity)
                .linear_damping(LINEAR_DAMPING)
                .build(),
        );
        let collider_handle = self.colliders.insert_with_parent(
            ColliderBuilder::ball(get_fruit_spec(state.fruit_type).radius)
                .friction(FRUIT_FRICTION)
                .density(FRUIT_DENSITY)
                .collision_groups(groups_from_raw(GROUPS_SETTLED_RAW))
                .restitution(FRUIT_RESTITUTION)
                .active_events(ActiveEvents::COLLISION_EVENTS)
                .build(),
            body_handle,
            &mut self.bodies,
        );
        let live = LiveFruit {
            fruit_type: state.fruit_type,
            body: body_handle,
            collider: collider_handle,
        };
        self.fruits.push(live);
        live
    }

    fn remove_fruit(&mut self, live: LiveFruit) {
        self.bodies.remove(
            live.body,
            &mut self.islands,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
            true,
        );
        if let Some(pos) = self.fruits.iter().position(|f| f.collider == live.collider) {
            self.fruits.remove(pos);
        }
    }

    fn handle_contact(&mut self, first_handle: ColliderHandle, second_handle: ColliderHandle) {
        self.land_falling_fruit(first_handle, second_handle);
        let (first, second) = match (self.find_fruit(first_handle), self.find_fruit(second_handle))
        {
            (Some(a), Some(b)) if a.fruit_type == b.fruit_type => (a, b),
            _ => return,
        };
        let merged = match get_merge_outcome(first.fruit_type) {
            Some(m) => m,
            None => return,
        };
        self.score += merged.score;
        let first_pos = *self.bodies[first.body].translation();
        let second_pos = *self.bodies[second.body].translation();
        self.remove_fruit(first);
        self.remove_fruit(second);
        let Some(output_type) = merged.output else {
            return;
        };
        self.create_fruit(FruitState {
            fruit_type: output_type,
            x: ((first_pos.x as f64 + second_pos.x as f64) / 2.0) as f32,
            y: ((first_pos.y as f64 + second_pos.y as f64) / 2.0) as f32,
            vx: 0.0,
            vy: 0.0,
            angle: INITIAL_FRUIT_ANGLE,
            angular_velocity: 0.0,
        });
    }

    fn land_falling_fruit(&mut self, first_handle: ColliderHandle, second_handle: ColliderHandle) {
        let Some(falling_handle) = self.falling else {
            return;
        };
        if first_handle != falling_handle && second_handle != falling_handle {
            return;
        }
        let other = if first_handle == falling_handle {
            second_handle
        } else {
            first_handle
        };
        if other == self.floor_handle || self.find_fruit(other).is_some() {
            self.falling = None;
        }
    }
}

fn crossbeam_channel_unbounded<T>() -> (
    rapier2d::crossbeam::channel::Sender<T>,
    rapier2d::crossbeam::channel::Receiver<T>,
) {
    rapier2d::crossbeam::channel::unbounded()
}
