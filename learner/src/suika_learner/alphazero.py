"""AlphaZero-style Expert Iteration (ExIt) built on top of PolicyValueNet and 2-ply physics search.

Each iteration:
  1. Self-play: plays parallel games with 2-ply policy+value search, recording every board's soft
     search target distribution pi_search(a|s) and realized Monte Carlo discounted return G_t.
  2. Distillation: trains a candidate copy of PolicyValueNet on the mirrored search replay buffer
     (soft cross-entropy for the policy head + MSE for the value head).
  3. Arena gate: plays candidate vs. champion head-to-head on identical unseen seeds using 2-ply
     search. Promotes candidate to `best.pt` only when it beats champion; otherwise auto-terminates
     once `patience` consecutive iterations fail to improve.

Usage: cd learner; uv run suika-alphazero --run az-001 --init ../.cache/runs/spatial-run-001/best.pt
"""

from __future__ import annotations

import argparse
import copy
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from suika_learner.env_pool import REPO_ROOT, EnvPool
from suika_learner.expert_data import DEFAULT_COLUMNS, default_dataset, load
from suika_learner.hardware import configure_torch_runtime, plan_resources
from suika_learner.imitation import default_model
from suika_learner.live_view import WATCHED_SLOTS, LiveView
from suika_learner.log import Log
from suika_learner.model import (
    LEFT_WALL_INNER_X,
    RIGHT_WALL_INNER_X,
    PolicyValueNet,
    load_network,
    pick_device,
    save_network,
)
from suika_learner.play_check import describe, paired_interval, play
from suika_learner.ppo import explained_variance
from suika_learner.practice import BEST_FILE, LOG_FILE, StopRequest, summarise
from suika_learner.rollout import RewardConfig
from suika_learner.search import SearchConfig, search_policy, search_policy_with_targets
from suika_learner.starts import StartSampler, fixed_late_starts

SOURCE = "alphazero"
ARENA_FIRST_SEED = 200_000
ARENA_LATE_SEED = 29
MIRROR_AXIS_X = 0.5 * (LEFT_WALL_INNER_X + RIGHT_WALL_INNER_X)


@dataclass(frozen=True)
class DistillConfig:
    epochs: int = 2
    batch_size: int = 1024
    learning_rate: float = 3e-5
    min_learning_rate: float = 1e-5
    weight_decay: float = 1e-4
    value_weight: float = 0.35
    kl_weight: float = 0.25
    entropy_weight: float = 0.01
    td_lambda: float = 0.85
    max_grad_norm: float = 1.0
    validation_share: float = 0.1


@dataclass
class SelfPlayData:
    observations: np.ndarray  # [N, obs_size] float32
    target_probs: np.ndarray  # [N, columns] float32
    returns: np.ndarray  # [N] float32
    episode_drops: list[int]
    episode_scores: list[float]


def compute_discounted_returns(
    score_gains: list[float],
    fruit_counts: list[int],
    died_at_end: bool,
    reward: RewardConfig,
) -> np.ndarray:
    """Computes exact Monte Carlo discounted returns G_t matching the PPO critic's reward scale."""
    length = len(score_gains)
    returns = np.zeros(length, dtype=np.float32)
    running = 0.0
    for idx in reversed(range(length)):
        is_fatal = died_at_end and idx == length - 1
        if is_fatal:
            step_r = -reward.death_penalty * reward.reward_scale
        else:
            clutter = max(fruit_counts[idx] - reward.clutter_threshold, 0) * reward.clutter_penalty
            step_r = (1.0 + reward.score_weight * score_gains[idx] - clutter) * reward.reward_scale
        running = step_r + reward.discount * running
        returns[idx] = running
    return returns


def compute_lambda_returns(
    score_gains: list[float],
    fruit_counts: list[int],
    values: np.ndarray,
    died_at_end: bool,
    reward: RewardConfig,
    td_lambda: float = 0.85,
) -> np.ndarray:
    """Computes low-variance TD(lambda) return targets using the champion critic's value estimates.

    Reduces single-game RNG fruit-sequence variance compared to pure Monte Carlo returns so the
    value head stays calibrated while adapting to deeper 2-ply search boards.
    """
    length = len(score_gains)
    returns = np.zeros(length, dtype=np.float32)
    next_g = 0.0
    for idx in reversed(range(length)):
        is_fatal = died_at_end and idx == length - 1
        if is_fatal:
            step_r = -reward.death_penalty * reward.reward_scale
            next_g = step_r
        else:
            clutter = max(fruit_counts[idx] - reward.clutter_threshold, 0) * reward.clutter_penalty
            step_r = (1.0 + reward.score_weight * score_gains[idx] - clutter) * reward.reward_scale
            if idx == length - 1:
                next_v = 0.0 if died_at_end else float(values[idx])
                next_g = step_r + reward.discount * next_v
            else:
                next_v = float(values[idx + 1])
                next_g = step_r + reward.discount * (
                    (1.0 - td_lambda) * next_v + td_lambda * next_g
                )
        returns[idx] = next_g
    return returns


def mirror_batch(
    observations: np.ndarray, target_probs: np.ndarray, max_fruits: int, fruit_fields: int
) -> tuple[np.ndarray, np.ndarray]:
    """Horizontally mirrors boards and column probabilities for 2x exact symmetry augmentation."""
    mirrored_obs = observations.copy()
    slots = mirrored_obs[:, : max_fruits * fruit_fields].reshape(-1, max_fruits, fruit_fields)
    present = slots[:, :, 0] > 0
    slots[:, :, 1] = np.where(present, 2.0 * MIRROR_AXIS_X - slots[:, :, 1], slots[:, :, 1])
    mirrored_probs = target_probs[:, ::-1].copy()
    return mirrored_obs, mirrored_probs


class ReplayBuffer:
    """Rolling buffer holding the most recent `max_iterations` of self-play search data."""

    def __init__(self, max_iterations: int = 2):
        self.max_iterations = max(1, max_iterations)
        self._chunks: list[SelfPlayData] = []

    def add(self, data: SelfPlayData) -> None:
        self._chunks.append(data)
        if len(self._chunks) > self.max_iterations:
            self._chunks = self._chunks[-self.max_iterations :]

    def merged(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        obs = np.concatenate([c.observations for c in self._chunks], axis=0)
        probs = np.concatenate([c.target_probs for c in self._chunks], axis=0)
        rets = np.concatenate([c.returns for c in self._chunks], axis=0)
        return obs, probs, rets


STREAM_CHUNK_STEPS = 32


def generate_self_play(
    pool: EnvPool,
    network: PolicyValueNet,
    sampler: StartSampler,
    device: torch.device,
    search_cfg: SearchConfig,
    num_games: int,
    max_drops: int,
    seed_start: int,
    sample_temp: float,
    log: Log,
    stop: StopRequest,
    live_view: LiveView | None = None,
    iteration: int = 1,
    run_started: float = 0.0,
    chunk_counter: list[int] | None = None,
    last_critic_r2: float = 0.95,
    last_value_mse: float = 0.01,
) -> tuple[SelfPlayData, int]:
    """Plays `num_games` complete games with 2-ply search and collects training trajectories."""
    rng = np.random.default_rng(seed_start)
    choose = search_policy_with_targets(
        pool,
        network,
        device,
        search_cfg,
        target_temperature=0.05,
        sample_temperature=sample_temp,
        rng=rng,
    )
    next_seed = seed_start

    def _next_seeds(count: int) -> list[int]:
        nonlocal next_seed
        out = list(range(next_seed, next_seed + count))
        next_seed += count
        return out

    observations = pool.reset(
        list(range(pool.size)),
        _next_seeds(pool.size),
        sampler.sample(pool.size),
        lambda: sampler.sample(1)[0],
    )
    ep_obs: list[list[np.ndarray]] = [[] for _ in range(pool.size)]
    ep_probs: list[list[np.ndarray]] = [[] for _ in range(pool.size)]
    ep_gains: list[list[float]] = [[] for _ in range(pool.size)]
    ep_counts: list[list[int]] = [[] for _ in range(pool.size)]
    ep_scores = np.zeros(pool.size, dtype=np.float64)

    watched = min(WATCHED_SLOTS, pool.size)
    chunk_obs: list[np.ndarray] = []
    chunk_act: list[np.ndarray] = []
    chunk_prob: list[np.ndarray] = []
    chunk_gain: list[np.ndarray] = []
    chunk_done: list[np.ndarray] = []
    chunk_started = time.monotonic()

    all_obs: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    all_returns: list[np.ndarray] = []
    ep_drops: list[int] = []
    ep_final_scores: list[float] = []

    started = time.monotonic()
    last_log = 0
    while len(ep_drops) < num_games and not stop.requested:
        actions, target_probs = choose(observations)
        batch = pool.step(actions)
        done = batch.died | (batch.drops >= max_drops)

        if live_view is not None:
            chunk_obs.append(observations[:watched].copy())
            chunk_act.append(actions[:watched].copy())
            chunk_prob.append(target_probs[:watched].copy())
            chunk_gain.append(batch.score_gain[:watched].copy())
            chunk_done.append(done[:watched].copy())
            if len(chunk_obs) >= STREAM_CHUNK_STEPS:
                chunk_dt = max(time.monotonic() - chunk_started, 1e-4)
                chunk_rate = (STREAM_CHUNK_STEPS * pool.size) / chunk_dt * 3600.0
                if chunk_counter is not None:
                    chunk_counter[0] += 1
                    cid = chunk_counter[0]
                else:
                    cid = 1
                med = float(np.median(ep_drops)) if ep_drops else 0.0
                live_view.record_search_chunk(
                    chunk_id=cid,
                    iteration=iteration,
                    elapsed_seconds=time.monotonic() - (run_started or started),
                    rate=chunk_rate,
                    median_drops=med,
                    obs_chunk=np.stack(chunk_obs, axis=0),
                    act_chunk=np.stack(chunk_act, axis=0),
                    prob_chunk=np.stack(chunk_prob, axis=0),
                    gain_chunk=np.stack(chunk_gain, axis=0),
                    done_chunk=np.stack(chunk_done, axis=0),
                    network=network,
                    device=device,
                    label=f"AZ Iter {iteration} ({len(ep_drops)}/{num_games} games, 2-ply)",
                    critic_r2=last_critic_r2,
                    value_mse=last_value_mse,
                )
                chunk_obs.clear()
                chunk_act.clear()
                chunk_prob.clear()
                chunk_gain.clear()
                chunk_done.clear()
                chunk_started = time.monotonic()

        for g in range(pool.size):
            ep_obs[g].append(observations[g].copy())
            ep_probs[g].append(target_probs[g])
            ep_gains[g].append(float(batch.score_gain[g]))
            ep_counts[g].append(int(batch.fruit_count[g]))
            ep_scores[g] += float(batch.score_gain[g])

        observations = batch.observations
        ended = np.flatnonzero(done).tolist()
        for g in ended:
            if len(ep_drops) < num_games:
                obs_arr = np.asarray(ep_obs[g], dtype=np.float32)
                with torch.no_grad():
                    ep_vals = network(torch.from_numpy(obs_arr).to(device))[1].float().cpu().numpy()
                rets = compute_lambda_returns(
                    ep_gains[g], ep_counts[g], ep_vals, bool(batch.died[g]), search_cfg.reward
                )
                all_obs.append(obs_arr)
                all_probs.append(np.asarray(ep_probs[g], dtype=np.float32))
                all_returns.append(rets)
                ep_drops.append(int(batch.drops[g]))
                ep_final_scores.append(float(ep_scores[g]))
            ep_obs[g].clear()
            ep_probs[g].clear()
            ep_gains[g].clear()
            ep_counts[g].clear()
            ep_scores[g] = 0.0
        if ended:
            observations[ended] = pool.reset(
                ended,
                _next_seeds(len(ended)),
                sampler.sample(len(ended)),
                lambda: sampler.sample(1)[0],
            )
            if len(ep_drops) - last_log >= 32 or len(ep_drops) >= num_games:
                last_log = len(ep_drops)
                elapsed_min = max((time.monotonic() - started) / 60.0, 1e-4)
                log.info(
                    SOURCE,
                    f"self-play {len(ep_drops)}/{num_games} games "
                    f"({len(ep_drops) / elapsed_min:.1f} games/min); "
                    f"mean {np.mean(ep_drops):.1f} drops, score {np.mean(ep_final_scores):.0f}",
                )

    if not all_obs:
        empty = np.zeros((0, network.layout.observation_size), dtype=np.float32)
        return SelfPlayData(
            empty,
            np.zeros((0, network.layout.columns), dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            [],
            [],
        ), next_seed

    return SelfPlayData(
        observations=np.concatenate(all_obs, axis=0),
        target_probs=np.concatenate(all_probs, axis=0),
        returns=np.concatenate(all_returns, axis=0),
        episode_drops=ep_drops,
        episode_scores=ep_final_scores,
    ), next_seed


def distill_network(
    champion: PolicyValueNet,
    observations: np.ndarray,
    target_probs: np.ndarray,
    returns: np.ndarray,
    device: torch.device,
    config: DistillConfig = DistillConfig(),
    seed: int = 0,
) -> tuple[PolicyValueNet, dict]:
    """Trains a candidate PolicyValueNet on search target policies and realized returns."""
    candidate = copy.deepcopy(champion).to(device)
    champion.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    # Hold out a contiguous tail slice of games before mirroring so neither adjacent frames
    # nor horizontal reflections leak across train and validation.
    total = len(observations)
    val_count = max(1, int(total * config.validation_share))
    split = total - val_count if total > val_count else total
    train_obs, train_probs, train_rets = (
        observations[:split],
        target_probs[:split],
        returns[:split],
    )
    val_obs, val_probs, val_rets = (
        observations[split:] if split < total else observations,
        target_probs[split:] if split < total else target_probs,
        returns[split:] if split < total else returns,
    )
    m_obs, m_probs = mirror_batch(
        train_obs, train_probs, champion.layout.max_fruits, champion.layout.fruit_fields
    )
    train_obs = np.concatenate([train_obs, m_obs], axis=0)
    train_probs = np.concatenate([train_probs, m_probs], axis=0)
    train_rets = np.concatenate([train_rets, train_rets], axis=0)

    train_obs_t = torch.from_numpy(train_obs)
    train_probs_t = torch.from_numpy(train_probs)
    train_rets_t = torch.from_numpy(train_rets)
    val_obs_t = torch.from_numpy(val_obs)
    val_probs_t = torch.from_numpy(val_probs)
    val_rets_t = torch.from_numpy(val_rets)

    optimizer = torch.optim.AdamW(
        candidate.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, config.epochs), eta_min=config.min_learning_rate
    )

    gen = torch.Generator().manual_seed(seed)
    for _ in range(config.epochs):
        candidate.train()
        perm = torch.randperm(len(train_obs_t), generator=gen)
        for start in range(0, len(perm), config.batch_size):
            batch_idx = perm[start : start + config.batch_size]
            bx = train_obs_t[batch_idx].to(device, non_blocking=True)
            bp = train_probs_t[batch_idx].to(device, non_blocking=True)
            br = train_rets_t[batch_idx].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits, values = candidate(bx)
                if config.kl_weight > 0.0:
                    with torch.no_grad():
                        champ_logits, _ = champion(bx)
            log_p = torch.log_softmax(logits.float(), dim=-1)
            policy_loss = -(bp * log_p).sum(dim=-1).mean()
            entropy = -(log_p.exp() * log_p).sum(dim=-1).mean()
            kl_loss = (
                nn.functional.kl_div(
                    log_p,
                    torch.log_softmax(champ_logits.float(), dim=-1),
                    log_target=True,
                    reduction="batchmean",
                )
                if config.kl_weight > 0.0
                else 0.0
            )
            value_loss = nn.functional.mse_loss(values.float(), br)
            loss = (
                policy_loss
                + config.kl_weight * kl_loss
                - config.entropy_weight * entropy
                + config.value_weight * value_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(candidate.parameters(), config.max_grad_norm)
            optimizer.step()
        scheduler.step()

    candidate.eval()
    val_preds: list[torch.Tensor] = []
    val_logits: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(val_obs_t), config.batch_size):
            bx = val_obs_t[start : start + config.batch_size].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits, values = candidate(bx)
            val_logits.append(logits.float().cpu())
            val_preds.append(values.float().cpu())
    all_v_logits = torch.cat(val_logits, dim=0)
    all_v_preds = torch.cat(val_preds, dim=0)
    val_policy_acc = float(
        (all_v_logits.argmax(dim=-1) == val_probs_t.argmax(dim=-1)).float().mean()
    )
    val_log_p = torch.log_softmax(all_v_logits, dim=-1)
    val_policy_entropy = float(-(val_log_p.exp() * val_log_p).sum(dim=-1).mean().item())
    val_value_r2 = explained_variance(all_v_preds, val_rets_t)
    val_value_mse = float(nn.functional.mse_loss(all_v_preds, val_rets_t).item())
    return candidate, {
        "valPolicyAcc": val_policy_acc,
        "valPolicyEntropy": val_policy_entropy,
        "valValueR2": val_value_r2,
        "valValueMse": val_value_mse,
        "samples": len(train_obs),
    }


def should_promote(
    candidate_drops: np.ndarray, champion_drops: np.ndarray, min_gain: float
) -> tuple[bool, float, float, float]:
    """Returns (promoted, mean_diff, ci_low, ci_high) for paired arena drops."""
    diffs = candidate_drops - champion_drops
    low, high = paired_interval(diffs)
    mean_diff = float(diffs.mean())
    promoted = mean_diff >= min_gain and low > 0.0
    return promoted, mean_diff, low, high


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="run name; files go to .cache/runs/<run>")
    parser.add_argument(
        "--init", type=Path, default=default_model(), help="starting champion model"
    )
    parser.add_argument("--iterations", type=int, default=6, help="max AlphaZero iterations")
    parser.add_argument(
        "--games-per-iter", type=int, default=800, help="self-play games per iteration"
    )
    parser.add_argument(
        "--late-share", type=float, default=0.5, help="late-board share in self-play"
    )
    parser.add_argument("--search-top-k", type=int, default=6, help="ply-1 candidate columns")
    parser.add_argument("--search-ply2-k", type=int, default=4, help="ply-2 follow-up columns")
    parser.add_argument("--prior-weight", type=float, default=0.02)
    parser.add_argument(
        "--sample-temp", type=float, default=0.012, help="self-play exploration temp"
    )
    parser.add_argument(
        "--replay-window", type=int, default=2, help="iterations kept in replay buffer"
    )
    parser.add_argument("--epochs", type=int, default=2, help="distillation epochs per iteration")
    parser.add_argument(
        "--arena-empty", type=int, default=64, help="unseen empty-board arena seeds"
    )
    parser.add_argument("--arena-late", type=int, default=64, help="unseen late-board arena seeds")
    parser.add_argument(
        "--min-gain", type=float, default=2.0, help="min mean drops gain to promote"
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=1,
        help="auto-terminate after this many consecutive iterations without improvement",
    )
    parser.add_argument("--max-drops", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--games", type=int, default=6, help="parallel games per worker")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _run_alphazero(args: argparse.Namespace, run_dir: Path, log: Log) -> None:
    torch.manual_seed(args.seed)
    resources = plan_resources()
    configure_torch_runtime(resources)
    workers = args.workers if args.workers is not None else resources.workers
    device = pick_device()
    champion = load_network(args.init, device)
    save_network(champion, run_dir / BEST_FILE, {"iteration": 0, "init": str(args.init)})
    search_cfg = SearchConfig(
        top_k=args.search_top_k, ply2_top_k=args.search_ply2_k, prior_weight=args.prior_weight
    )
    distill_cfg = DistillConfig(epochs=args.epochs)
    log.info(
        SOURCE,
        f"starting AlphaZero ExIt: workers={workers}, games/worker={args.games}, "
        f"search={args.search_top_k}x{args.search_ply2_k}, games/iter={args.games_per_iter}, "
        f"arena={args.arena_empty}+{args.arena_late}, patience={args.patience}",
    )

    data = load(default_dataset(DEFAULT_COLUMNS))
    sampler = StartSampler(data, args.late_share, np.random.default_rng(args.seed))
    arena_seeds = list(
        range(ARENA_FIRST_SEED, ARENA_FIRST_SEED + args.arena_empty + args.arena_late)
    )
    arena_starts: dict[int, dict] = {}
    if args.arena_late:
        boards = fixed_late_starts(data, args.arena_late, ARENA_LATE_SEED)
        arena_starts = dict(zip(arena_seeds[args.arena_empty :], boards, strict=True))

    replay = ReplayBuffer(max_iterations=args.replay_window)
    live_view = LiveView(run_dir, args.run, patience=args.patience, eval_every=1)
    stop = StopRequest()
    next_seed = args.seed * 100_000 + 1
    no_gain_streak = 0
    champion_arena = None
    stop_reason = "iteration limit"
    run_started = time.monotonic()
    chunk_counter = [0]
    last_critic_r2 = 0.95
    last_value_mse = 0.01
    last_iteration = 0

    with EnvPool(workers, args.games, champion.layout.columns, log) as pool:
        log.info(SOURCE, f"benchmarking initial champion on {len(arena_seeds)} arena seeds")
        champ_policy = search_policy(pool, champion, device, search_cfg)
        champion_arena = play(
            pool, champ_policy, arena_seeds, args.max_drops, Log(echo=False), arena_starts
        )
        log.info(SOURCE, describe("champion (iter 0)", champion_arena))
        live_view.record_evaluation(0, summarise(champion_arena, args.arena_empty), True, 0)

        for iteration in range(1, args.iterations + 1):
            last_iteration = iteration
            if stop.requested:
                stop_reason = "stop signal"
                break
            log.info(SOURCE, f"=== iteration {iteration}/{args.iterations}: self-play ===")
            sp_data, next_seed = generate_self_play(
                pool,
                champion,
                sampler,
                device,
                search_cfg,
                args.games_per_iter,
                args.max_drops,
                next_seed,
                args.sample_temp,
                log,
                stop,
                live_view=live_view,
                iteration=iteration,
                run_started=run_started,
                chunk_counter=chunk_counter,
                last_critic_r2=last_critic_r2,
                last_value_mse=last_value_mse,
            )
            if stop.requested or len(sp_data.observations) == 0:
                stop_reason = "stop signal"
                break
            replay.add(sp_data)
            all_obs, all_probs, all_rets = replay.merged()
            log.info(
                SOURCE,
                f"iteration {iteration}: distilling candidate on {len(all_obs):,} frames "
                f"(2x mirrored for train)",
            )
            candidate, d_stats = distill_network(
                champion,
                all_obs,
                all_probs,
                all_rets,
                device,
                distill_cfg,
                seed=args.seed + iteration,
            )
            last_critic_r2 = d_stats["valValueR2"]
            last_value_mse = d_stats["valValueMse"]
            log.info(
                SOURCE,
                f"iteration {iteration}: distill val policy acc {d_stats['valPolicyAcc']:.3f}, "
                f"ent {d_stats['valPolicyEntropy']:.2f}, "
                f"val value R2 {d_stats['valValueR2']:.3f}, mse {d_stats['valValueMse']:.5f}",
            )

            log.info(SOURCE, f"iteration {iteration}: arena gate ({len(arena_seeds)} paired seeds)")
            cand_policy = search_policy(pool, candidate, device, search_cfg)
            cand_arena = play(
                pool, cand_policy, arena_seeds, args.max_drops, Log(echo=False), arena_starts
            )
            log.info(SOURCE, describe(f"candidate (iter {iteration})", cand_arena))

            cand_drops = np.array([r.drops for r in cand_arena], dtype=float)
            champ_drops = np.array([r.drops for r in champion_arena], dtype=float)
            promoted, mean_diff, low, high = should_promote(cand_drops, champ_drops, args.min_gain)
            log.info(
                SOURCE,
                f"iteration {iteration}: candidate minus champion: mean {mean_diff:+.1f} "
                f"[{low:+.1f}, {high:+.1f}]; "
                + ("PROMOTED to best.pt" if promoted else "REJECTED (no statistically clear gain)"),
            )
            if promoted:
                champion = candidate
                champion_arena = cand_arena
                no_gain_streak = 0
                save_network(
                    champion,
                    run_dir / BEST_FILE,
                    {
                        "iteration": iteration,
                        "meanGain": mean_diff,
                        "ci": [low, high],
                        "distill": d_stats,
                        "search": asdict(search_cfg),
                    },
                )
            else:
                no_gain_streak += 1
            live_view.record_evaluation(
                iteration,
                summarise(cand_arena, args.arena_empty),
                promoted,
                no_gain_streak,
            )
            if not promoted and no_gain_streak >= args.patience:
                stop_reason = f"no improvement for {no_gain_streak} iteration(s)"
                break

    live_view.record_stop(stop_reason, last_iteration)
    log.info(
        SOURCE,
        f"stopped ({stop_reason}); champion saved in {run_dir / BEST_FILE}",
    )


def main() -> None:
    args = _arguments()
    run_dir = REPO_ROOT / ".cache" / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    log = Log(run_dir / LOG_FILE)
    try:
        _run_alphazero(args, run_dir, log)
    except BaseException:
        log.error(SOURCE, "stopped by an error:\n" + traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
