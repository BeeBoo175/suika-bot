//! 1-to-1 replay fidelity test against `packages/sim/test/fixtures/top-game-30732.bin`.

use std::fs::File;
use std::io::Read;
use std::path::PathBuf;
use std::time::Instant;

use flate2::read::GzDecoder;
use suika_rust_env::{ExactState, RealGame};

const CHECKPOINT_DROP: usize = 900;
const CHECKPOINT_SCORE: u32 = 10_332;
const CHECKPOINT_FRUITS: usize = 12;
const STEPS_PER_TICK: u32 = 6;
const CUT_POINTS: [usize; 3] = [100, 300, 600];

#[derive(Debug, Clone, Copy)]
struct ReplayDrop {
    tick: u32,
    fruit_type: u8,
    x: f32,
}

fn decode_replay(path: &PathBuf) -> Vec<ReplayDrop> {
    let file = File::open(path).expect("open replay fixture");
    let mut gz = GzDecoder::new(file);
    let mut raw = Vec::new();
    gz.read_to_end(&mut raw).expect("decompress replay");

    let mut offset = 0usize;
    let read_u32 = |buf: &[u8], off: &mut usize| -> u32 {
        let val = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
        *off += 4;
        val
    };
    let read_f32 = |buf: &[u8], off: &mut usize| -> f32 {
        let val = f32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
        *off += 4;
        val
    };

    let board_count = read_u32(&raw, &mut offset);
    assert!(board_count >= 1);
    let id_len = read_u32(&raw, &mut offset) as usize;
    offset += id_len;
    let drop_count = read_u32(&raw, &mut offset) as usize;
    let mut drops = Vec::with_capacity(drop_count);
    for _ in 0..drop_count {
        let tick = read_u32(&raw, &mut offset);
        let fruit_type = raw[offset];
        offset += 1;
        let x = read_f32(&raw, &mut offset);
        drops.push(ReplayDrop {
            tick,
            fruit_type,
            x,
        });
    }
    drops
}

fn play_drops(game: &mut RealGame, drops: &[ReplayDrop], start: usize, mut steps: u32) -> u32 {
    for drop in &drops[start..] {
        while steps < drop.tick * STEPS_PER_TICK {
            game.step();
            steps += 1;
        }
        game.drop_fruit(drop.fruit_type, drop.x);
    }
    steps
}

#[test]
fn reproduces_900_drop_suika_world_replay_and_survives_cut_and_resume() {
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("sim")
        .join("test")
        .join("fixtures")
        .join("top-game-30732.bin");
    let drops = decode_replay(&fixture);
    assert_eq!(drops.len(), 2650);
    let prefix = &drops[..=CHECKPOINT_DROP];

    let started = Instant::now();
    let mut straight = RealGame::new(&[]);
    let mut cuts: Vec<(usize, u32, u32, ExactState)> = Vec::new();
    let mut steps = 0u32;
    for (idx, drop) in prefix.iter().enumerate() {
        if CUT_POINTS.contains(&idx) {
            cuts.push((idx, steps, straight.score, straight.capture()));
        }
        while steps < drop.tick * STEPS_PER_TICK {
            straight.step();
            steps += 1;
        }
        straight.drop_fruit(drop.fruit_type, drop.x);
    }
    let elapsed = started.elapsed();
    let final_fruits = straight.snapshot().len();
    println!(
        "Rust native replay of {} drops finished in {:.1} ms (score: {}, fruits: {})",
        prefix.len(),
        elapsed.as_secs_f64() * 1000.0,
        straight.score,
        final_fruits
    );
    assert_eq!(
        straight.score, CHECKPOINT_SCORE,
        "Rust engine score must match suika.world ground truth 1-to-1 through drop 900"
    );
    assert_eq!(final_fruits, CHECKPOINT_FRUITS);

    for (cut_idx, cut_steps, cut_score, state) in cuts {
        let mut resumed = RealGame::from_exact_state(&state);
        play_drops(&mut resumed, prefix, cut_idx, cut_steps);
        assert_eq!(
            cut_score + resumed.score,
            CHECKPOINT_SCORE,
            "cut-and-resume at drop {cut_idx} must reproduce exact score"
        );
    }
}
