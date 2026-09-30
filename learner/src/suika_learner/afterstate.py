"""Off-policy Afterstate Value TD-Learning with Permanent Grandmaster Replay.

Unlike on-policy PPO (which discards the 628-drop grandmaster trajectories on round 1) or
shallow 2-ply AlphaZero distillation, this loop:
  1. Keeps all 300 grandmaster games (~171k consecutive transitions) permanently in an expert
     replay pool with exact merge-score rewards.
  2. Collects fast 1-ply exact Box2D physics self-play rollouts (`EnvPool.probe` over top-K
     policy columns) into a rolling self-play ring buffer.
  3. Trains `PolicyValueNet` off-policy on mixed grandmaster + self-play minibatches using
     Smooth-L1 TD targets against a Polyak EMA target network (`y = r + gamma * V_target(s')`),
     plus light KL-anchored policy distillation from the 1-ply search targets.
  4. Evaluates on 64 unseen empty seeds with 1-ply search and auto-stops on plateau.

Usage: cd learner; uv run suika-afterstate --run afterstate-001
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

from suika_learner.alphazero import MIRROR_AXIS_X, mirror_batch
from suika_learner.env_pool import REPO_ROOT, EnvPool
from suika_learner.expert_data import DEFAULT_COLUMNS, ExpertData, default_dataset, load
from suika_learner.hardware import configure_torch_runtime, plan_resources
from suika_learner.imitation import default_model
from suika_learner.log import Log
from suika_learner.model import (
    PolicyValueNet,
    load_network,
    pick_device,
    save_network,
)
from suika_learner.play_check import describe, play
from suika_learner.ppo import explained_variance
from suika_learner.practice import BEST_FILE, LOG_FILE, StopRequest
from suika_learner.rollout import RewardConfig
from suika_learner.search import SearchConfig, search_policy, search_policy_with_targets
from suika_learner.starts import StartSampler

SOURCE = "afterstate"
EVAL_FIRST_SEED = 200_000


def _cumulative_merge_table(size: int = 32) -> np.ndarray:
    """Cumulative merge score embodied in a fruit of type k (k=1..11, 0 for empty)."""
    table = np.zeros(size, dtype=np.float64)
    for tier in range(2, 12):
        table[tier] = 2.0 * table[tier - 1] + (tier * (tier - 1)) / 2.0
    return table


_CUMULATIVE_SCORE = _cumulative_merge_table()


@dataclass(frozen=True)
class TransitionBatch:
    obs: np.ndarray  # [N, obs_size] float32
    next_obs: np.ndarray  # [N, obs_size] float32
    rewards: np.ndarray  # [N] float32
    dones: np.ndarray  # [N] float32 (1.0 when terminal)
    target_probs: np.ndarray  # [N, columns] float32


@dataclass(frozen=True)
class TdConfig:
    learning_rate: float = 5e-5
    weight_decay: float = 1e-4
    batch_size: int = 1024
    updates_per_round: int = 120
    gm_share: float = 0.35
    polyak_tau: float = 0.005
    policy_weight: float = 0.25
    kl_weight: float = 0.10
    max_grad_norm: float = 1.0
    reward: RewardConfig = RewardConfig()


def _board_score_potential(obs: np.ndarray, max_fruits: int, fruit_fields: int) -> np.ndarray:
    slots = obs[:, : max_fruits * fruit_fields].reshape(-1, max_fruits, fruit_fields)
    types = np.clip(slots[:, :, 0].astype(np.int32), 0, len(_CUMULATIVE_SCORE) - 1)
    return _CUMULATIVE_SCORE[types].sum(axis=1)


def _board_fruit_counts(obs: np.ndarray, max_fruits: int, fruit_fields: int) -> np.ndarray:
    slots = obs[:, : max_fruits * fruit_fields].reshape(-1, max_fruits, fruit_fields)
    return (slots[:, :, 0] > 0).sum(axis=1)


def extract_grandmaster_transitions(
    data: ExpertData, reward: RewardConfig | None = None
) -> TransitionBatch:
    """Builds exact consecutive (s, r, s', done, pi_gm) transitions from recorded expert games."""
    reward = reward or RewardConfig()
    n = len(data.observations)
    layout = data.layout
    same_next = np.zeros(n, dtype=bool)
    same_next[:-1] = data.games[:-1] == data.games[1:]
    dones = (~same_next).astype(np.float32)

    next_obs = np.empty_like(data.observations)
    next_obs[:-1] = data.observations[1:]
    next_obs[-1] = data.observations[-1]
    next_obs[~same_next] = 0.0

    pot_now = _board_score_potential(data.observations, layout.max_fruits, layout.fruit_fields)
    pot_next = _board_score_potential(next_obs, layout.max_fruits, layout.fruit_fields)
    held_idx = layout.max_fruits * layout.fruit_fields
    held_types = np.clip(
        data.observations[:, held_idx].astype(np.int32), 0, len(_CUMULATIVE_SCORE) - 1
    )
    raw_delta = pot_next - pot_now - _CUMULATIVE_SCORE[held_types]
    # Double-watermelon disappearance drops cumulative score by ~8034 while awarding +66 pts.
    score_gain = np.where(raw_delta < -1000.0, 66.0, np.maximum(raw_delta, 0.0))

    counts_next = _board_fruit_counts(next_obs, layout.max_fruits, layout.fruit_fields)
    clutter = np.maximum(counts_next - reward.clutter_threshold, 0) * reward.clutter_penalty
    alive_r = (1.0 + reward.score_weight * score_gain - clutter) * reward.reward_scale
    death_r = -reward.death_penalty * reward.reward_scale
    rewards = np.where(same_next, alive_r, death_r).astype(np.float32)

    target_probs = np.zeros((n, layout.columns), dtype=np.float32)
    target_probs[np.arange(n), data.columns] = 1.0
    return TransitionBatch(
        obs=data.observations,
        next_obs=next_obs,
        rewards=rewards,
        dones=dones,
        target_probs=target_probs,
    )


class TransitionBuffer:
    """Fixed-capacity ring buffer storing off-policy (s, r, s', done, pi) transitions."""

    def __init__(self, capacity: int, obs_size: int, columns: int):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_size), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_size), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.target_probs = np.zeros((capacity, columns), dtype=np.float32)
        self.size = 0
        self.cursor = 0

    def add(self, batch: TransitionBatch) -> None:
        count = len(batch.rewards)
        if count == 0:
            return
        if count >= self.capacity:
            sl = slice(count - self.capacity, count)
            self.obs[:] = batch.obs[sl]
            self.next_obs[:] = batch.next_obs[sl]
            self.rewards[:] = batch.rewards[sl]
            self.dones[:] = batch.dones[sl]
            self.target_probs[:] = batch.target_probs[sl]
            self.size = self.capacity
            self.cursor = 0
            return
        first = min(count, self.capacity - self.cursor)
        self.obs[self.cursor : self.cursor + first] = batch.obs[:first]
        self.next_obs[self.cursor : self.cursor + first] = batch.next_obs[:first]
        self.rewards[self.cursor : self.cursor + first] = batch.rewards[:first]
        self.dones[self.cursor : self.cursor + first] = batch.dones[:first]
        self.target_probs[self.cursor : self.cursor + first] = batch.target_probs[:first]
        rem = count - first
        if rem > 0:
            self.obs[:rem] = batch.obs[first:]
            self.next_obs[:rem] = batch.next_obs[first:]
            self.rewards[:rem] = batch.rewards[first:]
            self.dones[:rem] = batch.dones[first:]
            self.target_probs[:rem] = batch.target_probs[first:]
        self.cursor = (self.cursor + count) % self.capacity
        self.size = min(self.size + count, self.capacity)

    def sample(self, count: int, rng: np.random.Generator) -> TransitionBatch:
        idx = rng.integers(0, self.size, size=count)
        return TransitionBatch(
            obs=self.obs[idx],
            next_obs=self.next_obs[idx],
            rewards=self.rewards[idx],
            dones=self.dones[idx],
            target_probs=self.target_probs[idx],
        )


def _mirror_transitions(
    batch: TransitionBatch, max_fruits: int, fruit_fields: int, rng: np.random.Generator
) -> TransitionBatch:
    """Randomly horizontally mirrors 50% of transitions for exact left-right symmetry."""
    flip = rng.random(len(batch.rewards)) < 0.5
    if not flip.any():
        return batch
    obs = batch.obs.copy()
    next_obs = batch.next_obs.copy()
    probs = batch.target_probs.copy()
    obs[flip], probs[flip] = mirror_batch(obs[flip], probs[flip], max_fruits, fruit_fields)
    slots = next_obs[flip, : max_fruits * fruit_fields].reshape(-1, max_fruits, fruit_fields)
    present = slots[:, :, 0] > 0
    slots[:, :, 1] = np.where(present, 2.0 * MIRROR_AXIS_X - slots[:, :, 1], slots[:, :, 1])
    next_obs[flip, : max_fruits * fruit_fields] = slots.reshape(-1, max_fruits * fruit_fields)
    return TransitionBatch(obs, next_obs, batch.rewards, batch.dones, probs)


def td_update_steps(
    online: PolicyValueNet,
    target: PolicyValueNet,
    anchor: PolicyValueNet,
    optimizer: torch.optim.Optimizer,
    gm_pool: TransitionBuffer,
    sp_pool: TransitionBuffer,
    device: torch.device,
    config: TdConfig,
    rng: np.random.Generator,
) -> dict:
    """Runs off-policy Smooth-L1 TD + light KL-anchored policy updates on mixed GM/SP batches."""
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    layout = online.layout
    target.eval()
    anchor.eval()
    online.train()

    gm_count = int(config.batch_size * config.gm_share) if gm_pool.size > 0 else 0
    sp_count = config.batch_size - gm_count
    v_loss_sum = p_loss_sum = r2_sum = 0.0

    for _ in range(config.updates_per_round):
        parts: list[TransitionBatch] = []
        if gm_count > 0:
            parts.append(gm_pool.sample(gm_count, rng))
        if sp_count > 0:
            parts.append(sp_pool.sample(sp_count, rng))
        merged = TransitionBatch(
            obs=np.concatenate([p.obs for p in parts], axis=0),
            next_obs=np.concatenate([p.next_obs for p in parts], axis=0),
            rewards=np.concatenate([p.rewards for p in parts], axis=0),
            dones=np.concatenate([p.dones for p in parts], axis=0),
            target_probs=np.concatenate([p.target_probs for p in parts], axis=0),
        )
        batch = _mirror_transitions(merged, layout.max_fruits, layout.fruit_fields, rng)

        obs_t = torch.from_numpy(batch.obs).to(device, non_blocking=True)
        next_t = torch.from_numpy(batch.next_obs).to(device, non_blocking=True)
        rew_t = torch.from_numpy(batch.rewards).to(device, non_blocking=True)
        done_t = torch.from_numpy(batch.dones).to(device, non_blocking=True)
        prob_t = torch.from_numpy(batch.target_probs).to(device, non_blocking=True)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            next_v = target(next_t)[1].float()
            anchor_log_p = torch.log_softmax(anchor(obs_t)[0].float(), dim=-1)
        td_target = rew_t + config.reward.discount * (1.0 - done_t) * next_v

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits, values = online(obs_t)
        values_f = values.float()
        log_p = torch.log_softmax(logits.float(), dim=-1)

        value_loss = nn.functional.smooth_l1_loss(values_f, td_target)
        policy_loss = -(prob_t * log_p).sum(dim=-1).mean()
        kl_loss = nn.functional.kl_div(log_p, anchor_log_p, log_target=True, reduction="batchmean")
        loss = value_loss + config.policy_weight * policy_loss + config.kl_weight * kl_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(online.parameters(), config.max_grad_norm)
        optimizer.step()

        with torch.no_grad():
            tau = config.polyak_tau
            for p_on, p_tg in zip(online.parameters(), target.parameters(), strict=True):
                p_tg.data.mul_(1.0 - tau).add_(p_on.data, alpha=tau)

        v_loss_sum += value_loss.item()
        p_loss_sum += policy_loss.item()
        r2_sum += explained_variance(values_f.detach(), td_target)

    steps = max(config.updates_per_round, 1)
    return {
        "valueLoss": v_loss_sum / steps,
        "policyLoss": p_loss_sum / steps,
        "tdR2": r2_sum / steps,
    }


def _collect_afterstate_steps(
    pool: EnvPool,
    network: PolicyValueNet,
    observations: np.ndarray,
    sampler: StartSampler,
    device: torch.device,
    search_cfg: SearchConfig,
    steps: int,
    max_drops: int,
    sample_temp: float,
    next_seed: int,
    rng: np.random.Generator,
) -> tuple[TransitionBatch, np.ndarray, int, list[int]]:
    choose = search_policy_with_targets(
        pool,
        network,
        device,
        search_cfg,
        target_temperature=0.05,
        sample_temperature=sample_temp,
        rng=rng,
    )
    reward = search_cfg.reward
    obs_list: list[np.ndarray] = []
    next_list: list[np.ndarray] = []
    rew_list: list[np.ndarray] = []
    done_list: list[np.ndarray] = []
    prob_list: list[np.ndarray] = []
    ep_drops: list[int] = []

    for _ in range(steps):
        actions, probs = choose(observations)
        batch = pool.step(actions)
        alive = (~batch.died).astype(np.float32)
        clutter = np.maximum(batch.fruit_count - reward.clutter_threshold, 0) * (
            reward.clutter_penalty
        )
        step_r = (
            alive * (1.0 + reward.score_weight * batch.score_gain - clutter)
            - batch.died.astype(np.float32) * reward.death_penalty
        ) * reward.reward_scale
        done = batch.died | (batch.drops >= max_drops)

        obs_list.append(observations.copy())
        next_list.append(batch.observations.copy())
        rew_list.append(step_r.astype(np.float32))
        done_list.append(batch.died.astype(np.float32))
        prob_list.append(probs)

        observations = batch.observations
        ended = np.flatnonzero(done).tolist()
        if ended:
            for g in ended:
                ep_drops.append(int(batch.drops[g]))
            seeds = list(range(next_seed, next_seed + len(ended)))
            next_seed += len(ended)
            observations[ended] = pool.reset(
                ended, seeds, sampler.sample(len(ended)), lambda: sampler.sample(1)[0]
            )

    return (
        TransitionBatch(
            obs=np.concatenate(obs_list, axis=0),
            next_obs=np.concatenate(next_list, axis=0),
            rewards=np.concatenate(rew_list, axis=0),
            dones=np.concatenate(done_list, axis=0),
            target_probs=np.concatenate(prob_list, axis=0),
        ),
        observations,
        next_seed,
        ep_drops,
    )


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True)
    parser.add_argument("--init", type=Path, default=default_model())
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--steps", type=int, default=96, help="1-ply steps per game per round")
    parser.add_argument("--search-top-k", type=int, default=10, help="1-ply candidate columns")
    parser.add_argument("--sample-temp", type=float, default=0.015)
    parser.add_argument("--gm-share", type=float, default=0.35, help="grandmaster batch share")
    parser.add_argument("--buffer-size", type=int, default=400_000)
    parser.add_argument("--updates-per-round", type=int, default=120)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--late-share", type=float, default=0.25)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--eval-seeds", type=int, default=64)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--max-drops", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--games", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _run_afterstate(args: argparse.Namespace, run_dir: Path, log: Log) -> None:
    torch.manual_seed(args.seed)
    resources = plan_resources()
    configure_torch_runtime(resources)
    workers = args.workers if args.workers is not None else resources.workers
    device = pick_device()
    rng = np.random.default_rng(args.seed)

    online = load_network(args.init, device)
    target = copy.deepcopy(online).to(device).eval()
    anchor = copy.deepcopy(online).to(device).eval()
    save_network(online, run_dir / BEST_FILE, {"round": 0, "init": str(args.init)})

    td_cfg = TdConfig(
        learning_rate=args.lr,
        updates_per_round=args.updates_per_round,
        gm_share=args.gm_share,
    )
    search_cfg = SearchConfig(top_k=args.search_top_k, ply2_top_k=0)
    optimizer = torch.optim.AdamW(
        online.parameters(), lr=td_cfg.learning_rate, weight_decay=td_cfg.weight_decay
    )

    data = load(default_dataset(DEFAULT_COLUMNS))
    gm_trans = extract_grandmaster_transitions(data, td_cfg.reward)
    gm_pool = TransitionBuffer(
        len(gm_trans.rewards), online.layout.observation_size, online.layout.columns
    )
    gm_pool.add(gm_trans)
    sp_pool = TransitionBuffer(
        args.buffer_size, online.layout.observation_size, online.layout.columns
    )
    sampler = StartSampler(data, args.late_share, np.random.default_rng(args.seed))

    eval_seeds = list(range(EVAL_FIRST_SEED, EVAL_FIRST_SEED + args.eval_seeds))
    stop = StopRequest()
    next_seed = args.seed * 100_000 + 1
    no_gain = 0
    stop_reason = "round limit"

    log.info(
        SOURCE,
        f"starting Afterstate TD: workers={workers}, games={args.games}, "
        f"top_k={args.search_top_k}, gm_transitions={gm_pool.size:,}, "
        f"gm_share={args.gm_share}, lr={args.lr}",
    )

    with EnvPool(workers, args.games, online.layout.columns, log) as pool:
        eval_policy = search_policy(pool, online, device, search_cfg)
        base_recs = play(pool, eval_policy, eval_seeds, args.max_drops, Log(echo=False))
        best_mean = float(np.mean([r.drops for r in base_recs]))
        log.info(SOURCE, describe("round 0 (init 1-ply)", base_recs))

        seeds = list(range(next_seed, next_seed + pool.size))
        next_seed += pool.size
        observations = pool.reset(
            list(range(pool.size)), seeds, sampler.sample(pool.size), lambda: sampler.sample(1)[0]
        )

        for r in range(1, args.rounds + 1):
            if stop.requested:
                stop_reason = "stop signal"
                break
            t0 = time.monotonic()
            sp_batch, observations, next_seed, ep_drops = _collect_afterstate_steps(
                pool,
                online,
                observations,
                sampler,
                device,
                search_cfg,
                args.steps,
                args.max_drops,
                args.sample_temp,
                next_seed,
                rng,
            )
            sp_pool.add(sp_batch)
            stats = td_update_steps(
                online, target, anchor, optimizer, gm_pool, sp_pool, device, td_cfg, rng
            )
            dt = max(time.monotonic() - t0, 1e-4)
            med = float(np.median(ep_drops)) if ep_drops else 0.0
            log.info(
                SOURCE,
                f"round {r}/{args.rounds} ({dt:.1f}s): collected {len(sp_batch.rewards):,} "
                f"transitions (buf {sp_pool.size:,}), {len(ep_drops)} games (med {med:.0f}); "
                f"td_loss {stats['valueLoss']:.5f}, td_R2 {stats['tdR2']:.3f}, "
                f"pi_loss {stats['policyLoss']:.3f}",
            )
            if r % args.eval_every == 0:
                eval_policy = search_policy(pool, online, device, search_cfg)
                recs = play(pool, eval_policy, eval_seeds, args.max_drops, Log(echo=False))
                mean_drops = float(np.mean([rec.drops for rec in recs]))
                improved = mean_drops > best_mean + 2.0
                if improved:
                    best_mean = mean_drops
                    no_gain = 0
                    save_network(
                        online,
                        run_dir / BEST_FILE,
                        {"round": r, "evalMean": mean_drops, "td": asdict(td_cfg)},
                    )
                else:
                    no_gain += 1
                log.info(
                    SOURCE,
                    describe(f"round {r} (1-ply)", recs)
                    + ("; NEW BEST saved" if improved else f"; no gain {no_gain}/{args.patience}"),
                )
                # Re-reset training pool after eval used the workers.
                seeds = list(range(next_seed, next_seed + pool.size))
                next_seed += pool.size
                observations = pool.reset(
                    list(range(pool.size)),
                    seeds,
                    sampler.sample(pool.size),
                    lambda: sampler.sample(1)[0],
                )
                if no_gain >= args.patience:
                    stop_reason = f"plateau ({no_gain} evals without gain)"
                    break

    log.info(
        SOURCE,
        f"stopped ({stop_reason}); best 1-ply mean {best_mean:.1f}, saved in {run_dir / BEST_FILE}",
    )


def main() -> None:
    args = _arguments()
    run_dir = REPO_ROOT / ".cache" / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    log = Log(run_dir / LOG_FILE)
    try:
        _run_afterstate(args, run_dir, log)
    except BaseException:
        log.error(SOURCE, "stopped by an error:\n" + traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
