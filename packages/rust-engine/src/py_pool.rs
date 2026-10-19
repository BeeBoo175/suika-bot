//! PyO3 native Rayon-parallel environment pool matching `packages/sim/src/suika-env.ts` 1-to-1.

use std::collections::HashMap;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;

fn f32_as_pybytes<'py>(py: Python<'py>, data: &[f32]) -> Bound<'py, PyBytes> {
    let bytes = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
    };
    PyBytes::new(py, bytes)
}

use crate::fruit_queue::{
    at_rest, sample_drop_columns, step_until_calm, FruitQueue, CALM_QUIET_STEPS,
};
use crate::real_game::{ExactState, FruitState, RealGame};

const MAX_FRUITS: usize = 64;
const FRUIT_FIELDS: usize = 3;
const BAG_TYPES: usize = 5;
const OBSERVATION_SIZE: usize = MAX_FRUITS * FRUIT_FIELDS + 2 + BAG_TYPES;
const CHERRY: u8 = 1;

fn encode_observation(
    fruits: &[FruitState],
    held: u8,
    next: u8,
    bag_remaining: [f32; BAG_TYPES],
) -> [f32; OBSERVATION_SIZE] {
    let mut values = [0.0f32; OBSERVATION_SIZE];
    let mut sorted: Vec<&FruitState> = fruits.iter().collect();
    sorted.sort_by(|a, b| b.y.total_cmp(&a.y));
    for (slot, fruit) in sorted.into_iter().take(MAX_FRUITS).enumerate() {
        let base = slot * FRUIT_FIELDS;
        values[base] = fruit.fruit_type as f32;
        values[base + 1] = fruit.x;
        values[base + 2] = fruit.y;
    }
    let tail = MAX_FRUITS * FRUIT_FIELDS;
    values[tail] = held as f32;
    values[tail + 1] = next as f32;
    values[tail + 2..tail + 2 + BAG_TYPES].copy_from_slice(&bag_remaining);
    values
}

struct Ply1Entry {
    rest: Option<Vec<FruitState>>,
    /// The world as the first drop left it, kept when planning continues the exact physics.
    exact: Option<ExactState>,
    dead: bool,
}

/// What a lookahead starts from: the current board, the fruit dealt, and optionally the exact world.
struct PlanContext {
    rest: Vec<FruitState>,
    held: u8,
    next: u8,
    bag: [f32; BAG_TYPES],
    /// Present when planning continues the exact physics (speeds, spins and contact state kept)
    /// instead of rebuilding the board from fruit at rest.
    exact: Option<ExactState>,
}

impl PlanContext {
    fn open(&self) -> RealGame {
        match &self.exact {
            Some(state) => RealGame::from_exact_state(state),
            None => RealGame::new(&self.rest),
        }
    }
}

/// Opens a game on the world a first drop left behind, from the exact copy when one was kept.
fn open_after_first_drop(entry: &Ply1Entry) -> RealGame {
    match &entry.exact {
        Some(state) => RealGame::from_exact_state(state),
        None => RealGame::new(entry.rest.as_ref().expect("a surviving first drop keeps its board")),
    }
}

struct RustSuikaEnv {
    columns: usize,
    game: Option<RealGame>,
    queue: Option<FruitQueue>,
    held: u8,
    next: u8,
    drops: i64,
    ply1_cache: HashMap<usize, Ply1Entry>,
}

impl RustSuikaEnv {
    fn new(columns: usize) -> Self {
        Self {
            columns,
            game: None,
            queue: None,
            held: CHERRY,
            next: CHERRY,
            drops: 0,
            ply1_cache: HashMap::new(),
        }
    }

    fn reset(
        &mut self,
        seed: i64,
        start: Option<&[(u8, f64, f64)]>,
    ) -> ([f32; OBSERVATION_SIZE], bool) {
        self.ply1_cache.clear();
        let initial: Vec<FruitState> = match start {
            Some(items) => items
                .iter()
                .map(|&(ft, x, y)| FruitState {
                    fruit_type: ft,
                    x: x as f32,
                    y: y as f32,
                    vx: 0.0,
                    vy: 0.0,
                    angle: 0.0,
                    angular_velocity: 0.0,
                })
                .collect(),
            None => Vec::new(),
        };
        let mut game = RealGame::new(&initial);
        if start.is_some() {
            step_until_calm(&mut game, CALM_QUIET_STEPS);
        }
        let mut queue = FruitQueue::new(seed as u32);
        let held = queue.next_fruit();
        let next = queue.next_fruit();
        let obs = encode_observation(&game.snapshot(), held, next, queue.remaining());
        let over = game.is_dead();
        self.game = Some(game);
        self.queue = Some(queue);
        self.held = held;
        self.next = next;
        self.drops = 0;
        (obs, over)
    }

    fn step(
        &mut self,
        column: usize,
    ) -> Result<([f32; OBSERVATION_SIZE], f32, bool, i64, i64), String> {
        let game = self
            .game
            .as_mut()
            .ok_or_else(|| "reset the environment before using it".to_string())?;
        if column >= self.columns {
            return Err(format!("column {column} out of range 0..{}", self.columns));
        }
        if game.is_dead() {
            return Err("the game is over; reset before stepping again".to_string());
        }
        self.ply1_cache.clear();
        let before = game.score;
        let drop_x = sample_drop_columns(self.held, self.columns)[column];
        game.drop_fruit(self.held, drop_x);
        step_until_calm(game, CALM_QUIET_STEPS);
        self.drops += 1;
        let queue = self.queue.as_mut().unwrap();
        self.held = self.next;
        self.next = queue.next_fruit();
        let snap = game.snapshot();
        let obs = encode_observation(&snap, self.held, self.next, queue.remaining());
        Ok((
            obs,
            (game.score - before) as f32,
            game.is_dead(),
            self.drops,
            snap.len() as i64,
        ))
    }

    fn snapshot_context(&self, exact_planning: bool) -> Result<PlanContext, String> {
        let game = self
            .game
            .as_ref()
            .ok_or_else(|| "reset the environment before using it".to_string())?;
        if game.is_dead() {
            return Err("the game is over; reset before probing".to_string());
        }
        Ok(PlanContext {
            rest: at_rest(&game.snapshot()),
            held: self.held,
            next: self.next,
            bag: self.queue.as_ref().unwrap().remaining(),
            exact: exact_planning.then(|| game.capture()),
        })
    }
}

#[pyclass]
struct RustPool {
    envs: Vec<RustSuikaEnv>,
    columns: usize,
    exact_planning: bool,
}

#[pymethods]
impl RustPool {
    #[new]
    fn new(size: usize, columns: usize) -> PyResult<Self> {
        if size == 0 || columns < 2 {
            return Err(PyValueError::new_err("need size >= 1 and columns >= 2"));
        }
        let envs = (0..size).map(|_| RustSuikaEnv::new(columns)).collect();
        Ok(Self {
            envs,
            columns,
            exact_planning: false,
        })
    }

    /// Chooses what lookaheads (`probe`, `probe2`) simulate from: the exact world (speeds, spins
    /// and contacts kept, as the real step continues it) or the fruit at rest, the default.
    fn set_exact_planning(&mut self, enabled: bool) {
        self.exact_planning = enabled;
    }

    #[getter]
    fn size(&self) -> usize {
        self.envs.len()
    }

    #[getter]
    fn columns(&self) -> usize {
        self.columns
    }

    #[getter]
    fn observation_size(&self) -> usize {
        OBSERVATION_SIZE
    }

    #[getter]
    fn max_fruits(&self) -> usize {
        MAX_FRUITS
    }

    #[getter]
    fn fruit_fields(&self) -> usize {
        FRUIT_FIELDS
    }

    #[getter]
    fn bag_types(&self) -> usize {
        BAG_TYPES
    }

    fn reset<'py>(
        &mut self,
        py: Python<'py>,
        games: Vec<usize>,
        seeds: Vec<i64>,
        starts: Vec<Option<Vec<(u8, f64, f64)>>>,
    ) -> PyResult<(Bound<'py, PyBytes>, Vec<bool>)> {
        if games.len() != seeds.len() || games.len() != starts.len() {
            return Err(PyValueError::new_err(
                "games, seeds, and starts must have equal length",
            ));
        }
        let n = self.envs.len();
        for &g in &games {
            if g >= n {
                return Err(PyValueError::new_err(format!("game index {g} >= {n}")));
            }
        }
        let envs = &mut self.envs;
        let columns = self.columns;
        let (obs_flat, over) = py.allow_threads(|| {
            let mut obs_flat = vec![0.0f32; games.len() * OBSERVATION_SIZE];
            let mut over = vec![false; games.len()];
            let results: Vec<(usize, [f32; OBSERVATION_SIZE], bool, RustSuikaEnv)> = games
                .par_iter()
                .zip(seeds.par_iter())
                .zip(starts.par_iter())
                .enumerate()
                .map(|(pos, ((&_g, &seed), start))| {
                    let mut env = RustSuikaEnv::new(columns);
                    let (obs, dead) = env.reset(seed, start.as_deref());
                    (pos, obs, dead, env)
                })
                .collect();
            for (pos, obs, dead, env) in results {
                let g = games[pos];
                envs[g] = env;
                obs_flat[pos * OBSERVATION_SIZE..(pos + 1) * OBSERVATION_SIZE]
                    .copy_from_slice(&obs);
                over[pos] = dead;
            }
            (obs_flat, over)
        });
        Ok((f32_as_pybytes(py, &obs_flat), over))
    }

    fn step<'py>(
        &mut self,
        py: Python<'py>,
        columns: Vec<usize>,
    ) -> PyResult<(Bound<'py, PyBytes>, Vec<f32>, Vec<bool>, Vec<i64>, Vec<i64>)> {
        if columns.len() != self.envs.len() {
            return Err(PyValueError::new_err(format!(
                "expected {} columns, got {}",
                self.envs.len(),
                columns.len()
            )));
        }
        self.step_range(py, 0, columns)
    }

    fn step_range<'py>(
        &mut self,
        py: Python<'py>,
        start: usize,
        columns: Vec<usize>,
    ) -> PyResult<(Bound<'py, PyBytes>, Vec<f32>, Vec<bool>, Vec<i64>, Vec<i64>)> {
        let end = start + columns.len();
        if end > self.envs.len() {
            return Err(PyValueError::new_err(format!(
                "step_range {start}..{end} out of bounds for pool size {}",
                self.envs.len()
            )));
        }
        let envs = &mut self.envs[start..end];
        let res: Result<Vec<_>, String> = py.allow_threads(|| {
            envs.par_iter_mut()
                .zip(columns.par_iter())
                .map(|(env, &col)| env.step(col))
                .collect()
        });
        let items = res.map_err(PyValueError::new_err)?;
        let n = items.len();
        let mut obs_flat = Vec::with_capacity(n * OBSERVATION_SIZE);
        let mut score_gain = Vec::with_capacity(n);
        let mut died = Vec::with_capacity(n);
        let mut drops = Vec::with_capacity(n);
        let mut fruit_count = Vec::with_capacity(n);
        for (obs, gain, dead, d, fc) in items {
            obs_flat.extend_from_slice(&obs);
            score_gain.push(gain);
            died.push(dead);
            drops.push(d);
            fruit_count.push(fc);
        }
        Ok((f32_as_pybytes(py, &obs_flat), score_gain, died, drops, fruit_count))
    }

    fn probe<'py>(
        &mut self,
        py: Python<'py>,
        candidates: Vec<Vec<usize>>,
    ) -> PyResult<(Bound<'py, PyBytes>, Vec<f32>, Vec<bool>, Vec<i64>)> {
        if candidates.len() != self.envs.len() {
            return Err(PyValueError::new_err("candidates length must equal pool size"));
        }
        let k = candidates.first().map(|c| c.len()).unwrap_or(0);
        if k == 0 || candidates.iter().any(|c| c.len() != k) {
            return Err(PyValueError::new_err("candidates must have uniform K >= 1"));
        }
        for row in &candidates {
            for &col in row {
                if col >= self.columns {
                    return Err(PyValueError::new_err("candidate column out of range"));
                }
            }
        }
        let cols_count = self.columns;
        let exact_planning = self.exact_planning;
        let contexts: Vec<PlanContext> = self
            .envs
            .iter()
            .map(|e| e.snapshot_context(exact_planning))
            .collect::<Result<Vec<_>, _>>()
            .map_err(PyValueError::new_err)?;

        let cands = &candidates;
        let tasks: Vec<(usize, usize, usize)> = (0..self.envs.len())
            .flat_map(|g| (0..k).map(move |ki| (g, ki, cands[g][ki])))
            .collect();

        let results: Vec<(
            usize,
            usize,
            [f32; OBSERVATION_SIZE],
            f32,
            bool,
            i64,
            Option<Vec<FruitState>>,
            Option<ExactState>,
        )> = py.allow_threads(|| {
            tasks
                .par_iter()
                .map(|&(g, _ki, col)| {
                    let ctx = &contexts[g];
                    let drop_x = sample_drop_columns(ctx.held, cols_count)[col];
                    let mut sim = ctx.open();
                    sim.drop_fruit(ctx.held, drop_x);
                    step_until_calm(&mut sim, CALM_QUIET_STEPS);
                    let dead = sim.is_dead();
                    let after = sim.snapshot();
                    let obs = encode_observation(&after, ctx.next, CHERRY, ctx.bag);
                    let cached_rest = if dead { None } else { Some(at_rest(&after)) };
                    let cached_exact = (exact_planning && !dead).then(|| sim.capture());
                    (
                        g,
                        col,
                        obs,
                        sim.score as f32,
                        dead,
                        after.len() as i64,
                        cached_rest,
                        cached_exact,
                    )
                })
                .collect()
        });

        for env in &mut self.envs {
            env.ply1_cache.clear();
        }
        let total = tasks.len();
        let mut obs_flat = Vec::with_capacity(total * OBSERVATION_SIZE);
        let mut score_gain = Vec::with_capacity(total);
        let mut died = Vec::with_capacity(total);
        let mut fruit_count = Vec::with_capacity(total);
        for (g, col, obs, gain, dead, fc, cached_rest, cached_exact) in results {
            self.envs[g].ply1_cache.insert(
                col,
                Ply1Entry {
                    rest: cached_rest,
                    exact: cached_exact,
                    dead,
                },
            );
            obs_flat.extend_from_slice(&obs);
            score_gain.push(gain);
            died.push(dead);
            fruit_count.push(fc);
        }
        Ok((f32_as_pybytes(py, &obs_flat), score_gain, died, fruit_count))
    }

    fn probe2<'py>(
        &mut self,
        py: Python<'py>,
        col1: Vec<Vec<usize>>,
        col2: Vec<Vec<Vec<usize>>>,
    ) -> PyResult<(Bound<'py, PyBytes>, Vec<f32>, Vec<bool>, Vec<i64>)> {
        let n = self.envs.len();
        if col1.len() != n || col2.len() != n {
            return Err(PyValueError::new_err("col1/col2 length must equal pool size"));
        }
        let k1 = col1.first().map(|c| c.len()).unwrap_or(0);
        let k2 = col2
            .first()
            .and_then(|c| c.first())
            .map(|c| c.len())
            .unwrap_or(0);
        if k1 == 0 || k2 == 0 {
            return Err(PyValueError::new_err("probe2 requires K1 >= 1 and K2 >= 1"));
        }
        let cols_count = self.columns;
        let exact_planning = self.exact_planning;
        let contexts: Vec<PlanContext> = self
            .envs
            .iter()
            .map(|e| e.snapshot_context(exact_planning))
            .collect::<Result<Vec<_>, _>>()
            .map_err(PyValueError::new_err)?;

        let mut missing: Vec<(usize, usize)> = Vec::new();
        for g in 0..n {
            for &c1 in &col1[g] {
                if c1 >= cols_count {
                    return Err(PyValueError::new_err("col1 out of range"));
                }
                if !self.envs[g].ply1_cache.contains_key(&c1) {
                    missing.push((g, c1));
                }
            }
            for row in &col2[g] {
                for &c2 in row {
                    if c2 >= cols_count {
                        return Err(PyValueError::new_err("col2 out of range"));
                    }
                }
            }
        }
        if !missing.is_empty() {
            let computed: Vec<(
                usize,
                usize,
                Option<Vec<FruitState>>,
                Option<ExactState>,
                bool,
            )> = py.allow_threads(|| {
                missing
                    .par_iter()
                    .map(|&(g, c1)| {
                        let ctx = &contexts[g];
                        let drop_x = sample_drop_columns(ctx.held, cols_count)[c1];
                        let mut sim = ctx.open();
                        sim.drop_fruit(ctx.held, drop_x);
                        step_until_calm(&mut sim, CALM_QUIET_STEPS);
                        let dead = sim.is_dead();
                        let next_rest = if dead {
                            None
                        } else {
                            Some(at_rest(&sim.snapshot()))
                        };
                        let next_exact = (exact_planning && !dead).then(|| sim.capture());
                        (g, c1, next_rest, next_exact, dead)
                    })
                    .collect()
            });
            for (g, c1, next_rest, next_exact, dead) in computed {
                self.envs[g].ply1_cache.insert(
                    c1,
                    Ply1Entry {
                        rest: next_rest,
                        exact: next_exact,
                        dead,
                    },
                );
            }
        }

        let tasks: Vec<(usize, usize, usize)> = (0..n)
            .flat_map(|g| (0..k1).flat_map(move |i1| (0..k2).map(move |i2| (g, i1, i2))))
            .collect();
        let envs_ref = &self.envs;
        let results: Vec<([f32; OBSERVATION_SIZE], f32, bool, i64)> = py.allow_threads(|| {
            tasks
                .par_iter()
                .map(|&(g, i1, i2)| {
                    let c1 = col1[g][i1];
                    let c2 = col2[g][i1][i2];
                    let entry = envs_ref[g].ply1_cache.get(&c1).unwrap();
                    if entry.dead || entry.rest.is_none() {
                        return ([0.0f32; OBSERVATION_SIZE], 0.0, true, MAX_FRUITS as i64);
                    }
                    let ctx = &contexts[g];
                    let drop_x2 = sample_drop_columns(ctx.next, cols_count)[c2];
                    let mut sim2 = open_after_first_drop(entry);
                    sim2.drop_fruit(ctx.next, drop_x2);
                    step_until_calm(&mut sim2, CALM_QUIET_STEPS);
                    let after2 = sim2.snapshot();
                    let obs = encode_observation(&after2, CHERRY, CHERRY, ctx.bag);
                    (obs, sim2.score as f32, sim2.is_dead(), after2.len() as i64)
                })
                .collect()
        });

        let total = results.len();
        let mut obs_flat = Vec::with_capacity(total * OBSERVATION_SIZE);
        let mut score_gain = Vec::with_capacity(total);
        let mut died = Vec::with_capacity(total);
        let mut fruit_count = Vec::with_capacity(total);
        for (obs, gain, dead, fc) in results {
            obs_flat.extend_from_slice(&obs);
            score_gain.push(gain);
            died.push(dead);
            fruit_count.push(fc);
        }
        Ok((f32_as_pybytes(py, &obs_flat), score_gain, died, fruit_count))
    }

    /// Three-drop lookahead from the first-drop cache that the preceding `probe` filled.
    ///
    /// The third fruit is not dealt yet, so every fruit type the bag can still deal is tried at
    /// each third-drop column; the caller weights the types by the bag and picks the best column
    /// per type. Results are ordered [game][ply1][ply2][type][ply3]; games that are not `active`,
    /// dead branches and types the bag cannot deal come back as dead placeholders.
    fn probe3<'py>(
        &mut self,
        py: Python<'py>,
        col1: Vec<Vec<usize>>,
        col2: Vec<Vec<Vec<usize>>>,
        col3: Vec<Vec<Vec<Vec<Vec<usize>>>>>,
        active: Vec<bool>,
    ) -> PyResult<(Bound<'py, PyBytes>, Vec<f32>, Vec<bool>, Vec<i64>)> {
        let n = self.envs.len();
        if col1.len() != n || col2.len() != n || col3.len() != n || active.len() != n {
            return Err(PyValueError::new_err("probe3 arguments must have one row per game"));
        }
        let k1 = col1[0].len();
        let k2 = col2[0].first().map(|c| c.len()).unwrap_or(0);
        let k3 = col3[0]
            .first()
            .and_then(|a| a.first())
            .and_then(|a| a.first())
            .map(|c| c.len())
            .unwrap_or(0);
        if k1 == 0 || k2 == 0 || k3 == 0 {
            return Err(PyValueError::new_err("probe3 requires K1, K2 and K3 >= 1"));
        }
        let cols_count = self.columns;
        let exact_planning = self.exact_planning;
        let contexts: Vec<PlanContext> = self
            .envs
            .iter()
            .map(|e| e.snapshot_context(exact_planning))
            .collect::<Result<Vec<_>, _>>()
            .map_err(PyValueError::new_err)?;
        for g in 0..n {
            if !active[g] {
                continue;
            }
            for &c1 in &col1[g] {
                if !self.envs[g].ply1_cache.contains_key(&c1) {
                    return Err(PyValueError::new_err("probe3 needs the columns of the last probe"));
                }
            }
        }

        // The worlds left by the first two drops, once per branch rather than once per third drop.
        let second_tasks: Vec<(usize, usize, usize)> = (0..n)
            .filter(|&g| active[g])
            .flat_map(|g| (0..k1).flat_map(move |i1| (0..k2).map(move |i2| (g, i1, i2))))
            .collect();
        let envs_ref = &self.envs;
        let seconds: Vec<Option<(Vec<FruitState>, Option<ExactState>)>> = py.allow_threads(|| {
            second_tasks
                .par_iter()
                .map(|&(g, i1, i2)| {
                    let entry = envs_ref[g].ply1_cache.get(&col1[g][i1]).unwrap();
                    if entry.dead || entry.rest.is_none() {
                        return None;
                    }
                    let ctx = &contexts[g];
                    let drop_x = sample_drop_columns(ctx.next, cols_count)[col2[g][i1][i2]];
                    let mut sim = open_after_first_drop(entry);
                    sim.drop_fruit(ctx.next, drop_x);
                    step_until_calm(&mut sim, CALM_QUIET_STEPS);
                    if sim.is_dead() {
                        return None;
                    }
                    let exact = exact_planning.then(|| sim.capture());
                    Some((at_rest(&sim.snapshot()), exact))
                })
                .collect()
        });
        let mut second_index: HashMap<(usize, usize, usize), usize> = HashMap::new();
        for (slot, &key) in second_tasks.iter().enumerate() {
            second_index.insert(key, slot);
        }

        let tasks: Vec<(usize, usize, usize, usize, usize)> = (0..n)
            .flat_map(|g| {
                (0..k1).flat_map(move |i1| {
                    (0..k2).flat_map(move |i2| {
                        (0..BAG_TYPES)
                            .flat_map(move |t| (0..k3).map(move |i3| (g, i1, i2, t, i3)))
                    })
                })
            })
            .collect();
        let results: Vec<([f32; OBSERVATION_SIZE], f32, bool, i64)> = py.allow_threads(|| {
            tasks
                .par_iter()
                .map(|&(g, i1, i2, t, i3)| {
                    let dead_branch = ([0.0f32; OBSERVATION_SIZE], 0.0, true, MAX_FRUITS as i64);
                    if !active[g] {
                        return dead_branch;
                    }
                    let bag = contexts[g].bag;
                    let total: f32 = bag.iter().sum();
                    if total > 0.0 && bag[t] <= 0.0 {
                        return dead_branch;
                    }
                    let Some(&slot) = second_index.get(&(g, i1, i2)) else {
                        return dead_branch;
                    };
                    let Some((rest, exact)) = &seconds[slot] else {
                        return dead_branch;
                    };
                    let fruit = (t + 1) as u8;
                    let mut bag_after = bag;
                    if total > 0.0 {
                        bag_after[t] -= 1.0;
                    }
                    let mut sim = match exact {
                        Some(state) => RealGame::from_exact_state(state),
                        None => RealGame::new(rest),
                    };
                    let drop_x = sample_drop_columns(fruit, cols_count)[col3[g][i1][i2][t][i3]];
                    sim.drop_fruit(fruit, drop_x);
                    step_until_calm(&mut sim, CALM_QUIET_STEPS);
                    let after = sim.snapshot();
                    let obs = encode_observation(&after, CHERRY, CHERRY, bag_after);
                    (obs, sim.score as f32, sim.is_dead(), after.len() as i64)
                })
                .collect()
        });

        let mut obs_flat = Vec::with_capacity(results.len() * OBSERVATION_SIZE);
        let mut score_gain = Vec::with_capacity(results.len());
        let mut died = Vec::with_capacity(results.len());
        let mut fruit_count = Vec::with_capacity(results.len());
        for (obs, gain, dead, fc) in results {
            obs_flat.extend_from_slice(&obs);
            score_gain.push(gain);
            died.push(dead);
            fruit_count.push(fc);
        }
        Ok((f32_as_pybytes(py, &obs_flat), score_gain, died, fruit_count))
    }
}

#[pymodule]
fn suika_rust_env(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustPool>()?;
    Ok(())
}
