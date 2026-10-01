"""Off-policy Multi-Step Afterstate Value TD-Learning (IQL Expectile + Grandmaster Replay).

Combines three mechanisms that PPO and 2-ply AlphaZero lack:
  1. Permanent 628-drop grandmaster replay: extracts exact n-step (default 20-step) discounted
     transitions with exact Suika merge-score rewards from all 300 expert games.
  2. Fast 1-ply physics self-play: collects n-step trajectories using exact Box2D `EnvPool.probe`
     over top-K policy columns into a rolling self-play ring buffer.
  3. Asymmetric IQL expectile TD (`tau = 0.65`) against a Polyak EMA target network so `V(s)`
     learns the upper-tail grandmaster value function V*(s) instead of averaging down to 230-drop
     self-play, while a KL anchor preserves the shared trunk's top-K proposal policy.

Usage: cd learner; uv run suika-afterstate --run afterstate-002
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

from suika_learner.alphazero import MIRROR_AXIS_X
from suika_learner.env_pool import REPO_ROOT, EnvPool
from suika_learner.expert_data import DEFAULT_COLUMNS, ExpertData, default_dataset, load
from suika_learner.hardware import configure_torch_runtime, plan_resources
from suika_learner.imitation import default_model
from suika_learner.live_view import WATCHED_SLOTS, LiveView
from suika_learner.log import Log
from suika_learner.model import (
    PolicyValueNet,
    load_network,
    pick_device,
    save_network,
)
from suika_learner.play_check import describe, play
from suika_learner.ppo import explained_variance
from suika_learner.practice import BEST_FILE, LOG_FILE, StopRequest, summarise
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
    next_obs: np.ndarray  # [N, obs_size] float32 (n-step ahead observation)
    returns_n: np.ndarray  # [N] float32 (n-step discounted reward sum)
    gamma_n: np.ndarray  # [N] float32 (0.0 if terminal within n steps, else discount**k)


@dataclass(frozen=True)
class TdConfig:
    learning_rate: float = 3e-5
    weight_decay: float = 1e-4
    batch_size: int = 1024
    updates_per_round: int = 120
    gm_share: float = 0.40
    n_step: int = 20
    expectile: float = 0.65
    polyak_tau: float = 0.005
    kl_weight: float = 0.50
    max_grad_norm: float = 1.0
    reward: RewardConfig = RewardConfig()


def _board_score_potential(obs: np.ndarray, max_fruits: int, fruit_fields: int) -> np.ndarray:
    slots = obs[:, : max_fruits * fruit_fields].reshape(-1, max_fruits, fruit_fields)
    types = np.clip(slots[:, :, 0].astype(np.int32), 0, len(_CUMULATIVE_SCORE) - 1)
    return _CUMULATIVE_SCORE[types].sum(axis=1)


def _board_fruit_counts(obs: np.ndarray, max_fruits: int, fruit_fields: int) -> np.ndarray:
    slots = obs[:, : max_fruits * fruit_fields].reshape(-1, max_fruits, fruit_fields)
    return (slots[:, :, 0] > 0).sum(axis=1)


def _build_nstep_episode(
    obs_seq: np.ndarray,
    next_obs_seq: np.ndarray,
    rew_seq: np.ndarray,
    died_seq: np.ndarray,
    n_step: int,
    discount: float,
) -> TransitionBatch:
    """Computes exact n-step (s_t, R_n, s_{t+k}, gamma^k) transitions for one episode."""
    length = len(rew_seq)
    returns_n = np.zeros(length, dtype=np.float32)
    gamma_n = np.zeros(length, dtype=np.float32)
    boot_obs = np.zeros_like(obs_seq)
    for t in range(length):
        acc = 0.0
        pow_g = 1.0
        end = min(t + n_step, length)
        terminated = False
        for k in range(t, end):
            acc += pow_g * float(rew_seq[k])
            pow_g *= discount
            if died_seq[k]:
                terminated = True
                break
        returns_n[t] = acc
        if not terminated:
            gamma_n[t] = pow_g
            boot_obs[t] = next_obs_seq[end - 1]
    return TransitionBatch(obs_seq, boot_obs, returns_n, gamma_n)


def extract_grandmaster_transitions(
    data: ExpertData, reward: RewardConfig | None = None, n_step: int = 20
) -> TransitionBatch:
    """Builds exact n-step transitions with merge-score rewards from recorded expert games."""
    reward = reward or RewardConfig()
    n = len(data.observations)
    layout = data.layout
    same_next = np.zeros(n, dtype=bool)
    same_next[:-1] = data.games[:-1] == data.games[1:]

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
    score_gain = np.where(raw_delta < -1000.0, 66.0, np.maximum(raw_delta, 0.0))

    counts_next = _board_fruit_counts(next_obs, layout.max_fruits, layout.fruit_fields)
    clutter = np.maximum(counts_next - reward.clutter_threshold, 0) * reward.clutter_penalty
    alive_r = (1.0 + reward.score_weight * score_gain - clutter) * reward.reward_scale
    death_r = -reward.death_penalty * reward.reward_scale
    step_rewards = np.where(same_next, alive_r, death_r).astype(np.float32)
    step_died = ~same_next

    # Split into contiguous game segments and compute exact n-step returns per game.
    boundaries = np.flatnonzero(~same_next) + 1
    starts = np.concatenate([[0], boundaries[:-1]])
    parts = [
        _build_nstep_episode(
            data.observations[s:e],
            next_obs[s:e],
            step_rewards[s:e],
            step_died[s:e],
            n_step,
            reward.discount,
        )
        for s, e in zip(starts.tolist(), boundaries.tolist(), strict=True)
        if e > s
    ]
    return TransitionBatch(
        obs=np.concatenate([p.obs for p in parts], axis=0),
        next_obs=np.concatenate([p.next_obs for p in parts], axis=0),
        returns_n=np.concatenate([p.returns_n for p in parts], axis=0),
        gamma_n=np.concatenate([p.gamma_n for p in parts], axis=0),
    )


class TransitionBuffer:
    """Fixed-capacity ring buffer storing off-policy n-step transitions."""

    def __init__(self, capacity: int, obs_size: int):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_size), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_size), dtype=np.float32)
        self.returns_n = np.zeros(capacity, dtype=np.float32)
        self.gamma_n = np.zeros(capacity, dtype=np.float32)
        self.size = 0
        self.cursor = 0

    def add(self, batch: TransitionBatch) -> None:
        count = len(batch.returns_n)
        if count == 0:
            return
        if count >= self.capacity:
            sl = slice(count - self.capacity, count)
            self.obs[:] = batch.obs[sl]
            self.next_obs[:] = batch.next_obs[sl]
            self.returns_n[:] = batch.returns_n[sl]
            self.gamma_n[:] = batch.gamma_n[sl]
            self.size = self.capacity
            self.cursor = 0
            return
        first = min(count, self.capacity - self.cursor)
        self.obs[self.cursor : self.cursor + first] = batch.obs[:first]
        self.next_obs[self.cursor : self.cursor + first] = batch.next_obs[:first]
        self.returns_n[self.cursor : self.cursor + first] = batch.returns_n[:first]
        self.gamma_n[self.cursor : self.cursor + first] = batch.gamma_n[:first]
        rem = count - first
        if rem > 0:
            self.obs[:rem] = batch.obs[first:]
            self.next_obs[:rem] = batch.next_obs[first:]
            self.returns_n[:rem] = batch.returns_n[first:]
            self.gamma_n[:rem] = batch.gamma_n[first:]
        self.cursor = (self.cursor + count) % self.capacity
        self.size = min(self.size + count, self.capacity)

    def sample(self, count: int, rng: np.random.Generator) -> TransitionBatch:
        idx = rng.integers(0, self.size, size=count)
        return TransitionBatch(
            obs=self.obs[idx],
            next_obs=self.next_obs[idx],
            returns_n=self.returns_n[idx],
            gamma_n=self.gamma_n[idx],
        )


def _mirror_obs_inplace(obs: np.ndarray, max_fruits: int, fruit_fields: int) -> None:
    slots = obs[:, : max_fruits * fruit_fields].reshape(-1, max_fruits, fruit_fields)
    present = slots[:, :, 0] > 0
    slots[:, :, 1] = np.where(present, 2.0 * MIRROR_AXIS_X - slots[:, :, 1], slots[:, :, 1])
    obs[:, : max_fruits * fruit_fields] = slots.reshape(-1, max_fruits * fruit_fields)


def _mirror_transitions(
    batch: TransitionBatch, max_fruits: int, fruit_fields: int, rng: np.random.Generator
) -> TransitionBatch:
    """Randomly horizontally mirrors 50% of transitions for exact left-right symmetry."""
    flip = rng.random(len(batch.returns_n)) < 0.5
    if not flip.any():
        return batch
    obs = batch.obs.copy()
    next_obs = batch.next_obs.copy()
    _mirror_obs_inplace(obs[flip], max_fruits, fruit_fields)
    _mirror_obs_inplace(next_obs[flip], max_fruits, fruit_fields)
    return TransitionBatch(obs, next_obs, batch.returns_n, batch.gamma_n)


def expectile_loss(diff: torch.Tensor, expectile: float) -> torch.Tensor:
    """Asymmetric IQL expectile loss: weights positive surprises (target > pred) by `expectile`."""
    weight = torch.where(diff > 0.0, expectile, 1.0 - expectile)
    return (weight * diff.square()).mean()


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
    """Runs off-policy multi-step IQL expectile TD updates + policy KL anchor on mixed batches."""
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    layout = online.layout
    target.eval()
    anchor.eval()
    online.train()

    gm_count = int(config.batch_size * config.gm_share) if gm_pool.size > 0 else 0
    sp_count = config.batch_size - gm_count
    v_loss_sum = kl_sum = r2_sum = v_mean_sum = 0.0

    for _ in range(config.updates_per_round):
        parts: list[TransitionBatch] = []
        if gm_count > 0:
            parts.append(gm_pool.sample(gm_count, rng))
        if sp_count > 0:
            parts.append(sp_pool.sample(sp_count, rng))
        merged = TransitionBatch(
            obs=np.concatenate([p.obs for p in parts], axis=0),
            next_obs=np.concatenate([p.next_obs for p in parts], axis=0),
            returns_n=np.concatenate([p.returns_n for p in parts], axis=0),
            gamma_n=np.concatenate([p.gamma_n for p in parts], axis=0),
        )
        batch = _mirror_transitions(merged, layout.max_fruits, layout.fruit_fields, rng)

        obs_t = torch.from_numpy(batch.obs).to(device, non_blocking=True)
        next_t = torch.from_numpy(batch.next_obs).to(device, non_blocking=True)
        ret_t = torch.from_numpy(batch.returns_n).to(device, non_blocking=True)
        gam_t = torch.from_numpy(batch.gamma_n).to(device, non_blocking=True)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            next_v = target(next_t)[1].float()
            anchor_log_p = torch.log_softmax(anchor(obs_t)[0].float(), dim=-1)
        td_target = ret_t + gam_t * next_v

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits, values = online(obs_t)
        values_f = values.float()
        log_p = torch.log_softmax(logits.float(), dim=-1)

        value_loss = expectile_loss(td_target - values_f, config.expectile)
        kl_loss = nn.functional.kl_div(log_p, anchor_log_p, log_target=True, reduction="batchmean")
        loss = value_loss + config.kl_weight * kl_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(online.parameters(), config.max_grad_norm)
        optimizer.step()

        with torch.no_grad():
            tau = config.polyak_tau
            for p_on, p_tg in zip(online.parameters(), target.parameters(), strict=True):
                p_tg.data.mul_(1.0 - tau).add_(p_on.data, alpha=tau)

        v_loss_sum += value_loss.item()
        kl_sum += kl_loss.item()
        r2_sum += explained_variance(values_f.detach(), td_target)
        v_mean_sum += values_f.detach().mean().item()

    steps = max(config.updates_per_round, 1)
    return {
        "valueLoss": v_loss_sum / steps,
        "klLoss": kl_sum / steps,
        "tdR2": r2_sum / steps,
        "vMean": v_mean_sum / steps,
    }


def _collect_afterstate_steps(
    pool: EnvPool,
    network: PolicyValueNet,
    observations: np.ndarray,
    sampler: StartSampler,
    device: torch.device,
    search_cfg: SearchConfig,
    steps: int,
    n_step: int,
    max_drops: int,
    sample_temp: float,
    next_seed: int,
    rng: np.random.Generator,
    live_view: LiveView | None = None,
    round_num: int = 1,
    run_started: float = 0.0,
    last_r2: float = 0.98,
    last_vloss: float = 0.002,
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
    obs_hist = np.zeros((steps, pool.size, network.layout.observation_size), dtype=np.float32)
    next_hist = np.zeros((steps, pool.size, network.layout.observation_size), dtype=np.float32)
    rew_hist = np.zeros((steps, pool.size), dtype=np.float32)
    died_hist = np.zeros((steps, pool.size), dtype=bool)
    done_hist = np.zeros((steps, pool.size), dtype=bool)
    watched = min(WATCHED_SLOTS, pool.size)
    act_watch: list[np.ndarray] = []
    prob_watch: list[np.ndarray] = []
    gain_watch: list[np.ndarray] = []
    ep_drops: list[int] = []
    started = time.monotonic()

    for t in range(steps):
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

        obs_hist[t] = observations
        next_hist[t] = batch.observations
        rew_hist[t] = step_r
        died_hist[t] = batch.died
        done_hist[t] = done
        if live_view is not None:
            act_watch.append(actions[:watched].copy())
            prob_watch.append(probs[:watched].copy())
            gain_watch.append(batch.score_gain[:watched].copy())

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

    if live_view is not None:
        dt = max(time.monotonic() - started, 1e-4)
        rate = (steps * pool.size) / dt * 3600.0
        med = float(np.median(ep_drops)) if ep_drops else 0.0
        live_view.record_search_chunk(
            chunk_id=round_num,
            iteration=round_num,
            elapsed_seconds=time.monotonic() - (run_started or started),
            rate=rate,
            median_drops=med,
            obs_chunk=obs_hist[:, :watched],
            act_chunk=np.stack(act_watch, axis=0),
            prob_chunk=np.stack(prob_watch, axis=0),
            gain_chunk=np.stack(gain_watch, axis=0),
            done_chunk=done_hist[:, :watched],
            network=network,
            device=device,
            label=f"Afterstate TD R{round_num} (1-ply top-{search_cfg.top_k})",
            critic_r2=last_r2,
            value_mse=last_vloss,
        )

    # Convert each game slot's contiguous trajectory segments into exact n-step transitions.
    parts: list[TransitionBatch] = []
    for g in range(pool.size):
        seg_start = 0
        for t in range(steps):
            if done_hist[t, g] or t == steps - 1:
                parts.append(
                    _build_nstep_episode(
                        obs_hist[seg_start : t + 1, g],
                        next_hist[seg_start : t + 1, g],
                        rew_hist[seg_start : t + 1, g],
                        died_hist[seg_start : t + 1, g],
                        n_step,
                        reward.discount,
                    )
                )
                seg_start = t + 1

    return (
        TransitionBatch(
            obs=np.concatenate([p.obs for p in parts], axis=0),
            next_obs=np.concatenate([p.next_obs for p in parts], axis=0),
            returns_n=np.concatenate([p.returns_n for p in parts], axis=0),
            gamma_n=np.concatenate([p.gamma_n for p in parts], axis=0),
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
    parser.add_argument("--n-step", type=int, default=20, help="multi-step TD return horizon")
    parser.add_argument("--expectile", type=float, default=0.65, help="IQL upper-tail expectile")
    parser.add_argument("--search-top-k", type=int, default=10, help="1-ply candidate columns")
    parser.add_argument("--sample-temp", type=float, default=0.015)
    parser.add_argument("--gm-share", type=float, default=0.40, help="grandmaster batch share")
    parser.add_argument("--buffer-size", type=int, default=400_000)
    parser.add_argument("--updates-per-round", type=int, default=120)
    parser.add_argument("--lr", type=float, default=3e-5)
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
        n_step=args.n_step,
        expectile=args.expectile,
    )
    search_cfg = SearchConfig(top_k=args.search_top_k, ply2_top_k=0)
    optimizer = torch.optim.AdamW(
        online.parameters(), lr=td_cfg.learning_rate, weight_decay=td_cfg.weight_decay
    )

    data = load(default_dataset(DEFAULT_COLUMNS))
    gm_trans = extract_grandmaster_transitions(data, td_cfg.reward, n_step=td_cfg.n_step)
    gm_pool = TransitionBuffer(len(gm_trans.returns_n), online.layout.observation_size)
    gm_pool.add(gm_trans)
    sp_pool = TransitionBuffer(args.buffer_size, online.layout.observation_size)
    sampler = StartSampler(data, args.late_share, np.random.default_rng(args.seed))

    eval_seeds = list(range(EVAL_FIRST_SEED, EVAL_FIRST_SEED + args.eval_seeds))
    live_view = LiveView(run_dir, args.run, patience=args.patience, eval_every=args.eval_every)
    stop = StopRequest()
    next_seed = args.seed * 100_000 + 1
    no_gain = 0
    stop_reason = "round limit"
    run_started = time.monotonic()
    last_r2 = 0.98
    last_vloss = 0.002
    last_round = 0

    log.info(
        SOURCE,
        f"starting Afterstate IQL-TD: workers={workers}, games={args.games}, "
        f"top_k={args.search_top_k}, n_step={args.n_step}, expectile={args.expectile}, "
        f"gm_transitions={gm_pool.size:,}, gm_share={args.gm_share}, lr={args.lr}",
    )

    with EnvPool(workers, args.games, online.layout.columns, log) as pool:
        eval_policy = search_policy(pool, online, device, search_cfg)
        base_recs = play(pool, eval_policy, eval_seeds, args.max_drops, Log(echo=False))
        best_mean = float(np.mean([r.drops for r in base_recs]))
        log.info(SOURCE, describe("round 0 (init 1-ply)", base_recs))
        live_view.record_evaluation(0, summarise(base_recs, len(eval_seeds)), True, 0)

        seeds = list(range(next_seed, next_seed + pool.size))
        next_seed += pool.size
        observations = pool.reset(
            list(range(pool.size)), seeds, sampler.sample(pool.size), lambda: sampler.sample(1)[0]
        )

        for r in range(1, args.rounds + 1):
            last_round = r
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
                args.n_step,
                args.max_drops,
                args.sample_temp,
                next_seed,
                rng,
                live_view=live_view,
                round_num=r,
                run_started=run_started,
                last_r2=last_r2,
                last_vloss=last_vloss,
            )
            sp_pool.add(sp_batch)
            stats = td_update_steps(
                online, target, anchor, optimizer, gm_pool, sp_pool, device, td_cfg, rng
            )
            last_r2 = stats["tdR2"]
            last_vloss = stats["valueLoss"]
            dt = max(time.monotonic() - t0, 1e-4)
            med = float(np.median(ep_drops)) if ep_drops else 0.0
            log.info(
                SOURCE,
                f"round {r}/{args.rounds} ({dt:.1f}s): collected {len(sp_batch.returns_n):,} "
                f"(buf {sp_pool.size:,}), {len(ep_drops)} games (med {med:.0f}); "
                f"v_loss {stats['valueLoss']:.5f}, td_R2 {stats['tdR2']:.3f}, "
                f"v_mean {stats['vMean']:.3f}, kl {stats['klLoss']:.4f}",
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
                live_view.record_evaluation(
                    r, summarise(recs, len(eval_seeds)), improved, no_gain
                )
                log.info(
                    SOURCE,
                    describe(f"round {r} (1-ply)", recs)
                    + ("; NEW BEST saved" if improved else f"; no gain {no_gain}/{args.patience}"),
                )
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

    live_view.record_stop(stop_reason, last_round)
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
