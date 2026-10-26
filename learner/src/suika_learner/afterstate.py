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
import math
import time
import traceback
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from suika_learner.ensemble_net import load_teacher
from suika_learner.env_pool import REPO_ROOT, EnvPool
from suika_learner.expert_data import DEFAULT_COLUMNS, default_dataset, load
from suika_learner.expert_games import MODES, games_for_mode, select_games
from suika_learner.gates import (
    TESTS_FILE,
    EvalRecord,
    GatePolicy,
    Verdict,
    append_test,
    consistency_value,
    decide,
    read_tests,
    write_verdict,
)
from suika_learner.hardware import configure_torch_runtime, plan_resources
from suika_learner.imitation import default_model
from suika_learner.live_view import WATCHED_SLOTS, LiveView
from suika_learner.log import Log
from suika_learner.model import (
    PolicyValueNet,
    load_network,
    pick_device,
    save_network,
    with_melon_head,
    with_value_stages,
)
from suika_learner.play_check import describe, play
from suika_learner.ppo import explained_variance
from suika_learner.practice import BEST_FILE, LOG_FILE, StopRequest, summarise
from suika_learner.rollout import RewardConfig
from suika_learner.run_state import (
    PAUSED_EXIT_CODE,
    RunPersistence,
    clear_state,
    training_settings,
)
from suika_learner.search import SearchConfig, search_policy, search_policy_with_targets
from suika_learner.starts import (
    MELON_RING_CAPACITY,
    NEAR_DEATH_MAX_BEFORE,
    NEAR_DEATH_MIN_BEFORE,
    NEAR_DEATH_RING_CAPACITY,
    NearDeathRing,
    StartSampler,
    count_watermelons,
)
from suika_learner.transitions import (
    TransitionBatch,
    TransitionBuffer,
    build_nstep_episode,
    extract_grandmaster_transitions,
    mirror_transitions,
    pair_merge_game_rows,
    repeat_rows,
    with_melon_labels,
)
from suika_learner.weight_average import blend_into, scheduled_learning_rate
from suika_learner.weight_choice import KEEP_BEST, KEEP_CHOICES, KEEP_FINAL, judge_test, plateaued

SOURCE = "afterstate"
# Written only when a run ends normally; `best.pt` exists from round 0 and cannot show completion.
FINISHED_FILE = "finished.txt"
EVAL_FIRST_SEED = 200_000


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
    kl_weight: float = 0.10
    policy_weight: float = 1.0
    max_grad_norm: float = 1.0
    reward: RewardConfig = RewardConfig()
    melon_weight: float = 0.0
    melon_horizon: int = 50


def _merged_labels(parts: list[TransitionBatch]) -> np.ndarray | None:
    if all(p.melon_soon is None for p in parts):
        return None
    return np.concatenate(
        [
            p.melon_soon
            if p.melon_soon is not None
            else np.full(len(p.returns_n), -1.0, dtype=np.float32)
            for p in parts
        ]
    )


def _merge_batches(parts: list[TransitionBatch], columns: int) -> TransitionBatch:
    has_any_targets = any(p.policy_targets is not None for p in parts)
    policy_targets: np.ndarray | None = None
    has_policy_target: np.ndarray | None = None
    if has_any_targets:
        target_parts: list[np.ndarray] = []
        mask_parts: list[np.ndarray] = []
        for part in parts:
            n = len(part.returns_n)
            if part.policy_targets is not None:
                target_parts.append(part.policy_targets)
                mask_parts.append(
                    part.has_policy_target
                    if part.has_policy_target is not None
                    else np.ones(n, dtype=bool)
                )
            else:
                target_parts.append(np.zeros((n, columns), dtype=np.float32))
                mask_parts.append(np.zeros(n, dtype=bool))
        policy_targets = np.concatenate(target_parts, axis=0)
        has_policy_target = np.concatenate(mask_parts, axis=0)
    return TransitionBatch(
        obs=np.concatenate([p.obs for p in parts], axis=0),
        next_obs=np.concatenate([p.next_obs for p in parts], axis=0),
        returns_n=np.concatenate([p.returns_n for p in parts], axis=0),
        gamma_n=np.concatenate([p.gamma_n for p in parts], axis=0),
        policy_targets=policy_targets,
        has_policy_target=has_policy_target,
        melon_soon=_merged_labels(parts),
    )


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
    v_loss_sum = p_loss_sum = kl_sum = r2_sum = v_mean_sum = melon_sum = 0.0
    learn_melon = config.melon_weight > 0.0 and online.melon is not None

    for _ in range(config.updates_per_round):
        parts: list[TransitionBatch] = []
        if gm_count > 0:
            parts.append(gm_pool.sample(gm_count, rng))
        if sp_count > 0:
            parts.append(sp_pool.sample(sp_count, rng))
        merged = _merge_batches(parts, layout.columns)
        batch = mirror_transitions(merged, layout.max_fruits, layout.fruit_fields, rng)

        obs_t = torch.from_numpy(batch.obs).to(device, non_blocking=True)
        next_t = torch.from_numpy(batch.next_obs).to(device, non_blocking=True)
        ret_t = torch.from_numpy(batch.returns_n).to(device, non_blocking=True)
        gam_t = torch.from_numpy(batch.gamma_n).to(device, non_blocking=True)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            next_v = target.forward_value(next_t).float()
            anchor_log_p = torch.log_softmax(anchor(obs_t)[0].float(), dim=-1)
        td_target = ret_t + gam_t * next_v

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if learn_melon:
                logits, values, melon_logit = online.forward_with_melon(obs_t)
            else:
                logits, values = online(obs_t)
        values_f = values.float()
        log_p = torch.log_softmax(logits.float(), dim=-1)

        value_loss = expectile_loss(td_target - values_f, config.expectile)
        policy_loss = torch.zeros((), device=device, dtype=torch.float32)
        if batch.policy_targets is not None and batch.has_policy_target is not None:
            mask_t = torch.from_numpy(batch.has_policy_target).to(device, non_blocking=True)
            if mask_t.any():
                targets_t = torch.from_numpy(batch.policy_targets).to(device, non_blocking=True)
                per_row_ce = -(targets_t * log_p).sum(dim=-1)
                policy_loss = per_row_ce[mask_t].mean()
        kl_loss = nn.functional.kl_div(log_p, anchor_log_p, log_target=True, reduction="batchmean")
        loss = value_loss + config.policy_weight * policy_loss + config.kl_weight * kl_loss
        if learn_melon:
            melon_loss = _melon_loss(melon_logit.float(), batch.melon_soon, device)
            loss = loss + config.melon_weight * melon_loss
            melon_sum += melon_loss.item()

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
        kl_sum += kl_loss.item()
        r2_sum += explained_variance(values_f.detach(), td_target)
        v_mean_sum += values_f.detach().mean().item()

    steps = max(config.updates_per_round, 1)
    return {
        "valueLoss": v_loss_sum / steps,
        "policyLoss": p_loss_sum / steps,
        "klLoss": kl_sum / steps,
        "tdR2": r2_sum / steps,
        "vMean": v_mean_sum / steps,
        "melonLoss": melon_sum / steps,
    }


def _melon_loss(
    logit: torch.Tensor, labels: np.ndarray | None, device: torch.device
) -> torch.Tensor:
    """Cross-entropy of the watermelon-soon prediction over the rows whose outcome is known."""
    if labels is None:
        return torch.zeros((), device=device)
    labels_t = torch.from_numpy(labels).to(device, non_blocking=True)
    known = labels_t >= 0.0
    if not known.any():
        return torch.zeros((), device=device)
    return nn.functional.binary_cross_entropy_with_logits(logit[known], labels_t[known])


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
    target_temp: float,
    sample_temp: float,
    next_seed: int,
    rng: np.random.Generator,
    near_death_ring: NearDeathRing | None = None,
    slot_histories: list[deque[np.ndarray]] | None = None,
    melon_horizon: int = 0,
    own_melon_ring: NearDeathRing | None = None,
) -> tuple[TransitionBatch, np.ndarray, int, list[int], dict]:
    choose = search_policy_with_targets(
        pool,
        network,
        device,
        search_cfg,
        target_temperature=target_temp,
        sample_temperature=sample_temp,
        rng=rng,
    )
    reward = search_cfg.reward
    obs_hist = np.zeros((steps, pool.size, network.layout.observation_size), dtype=np.float32)
    next_hist = np.zeros((steps, pool.size, network.layout.observation_size), dtype=np.float32)
    prob_hist = np.zeros((steps, pool.size, network.layout.columns), dtype=np.float32)
    rew_hist = np.zeros((steps, pool.size), dtype=np.float32)
    died_hist = np.zeros((steps, pool.size), dtype=bool)
    done_hist = np.zeros((steps, pool.size), dtype=bool)
    watched = min(WATCHED_SLOTS, pool.size)
    act_watch: list[np.ndarray] = []
    prob_watch: list[np.ndarray] = []
    gain_watch: list[np.ndarray] = []
    ep_drops: list[int] = []
    started = time.monotonic()
    had_melon = count_watermelons(observations, network.layout) >= 1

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
        prob_hist[t] = probs
        rew_hist[t] = step_r
        died_hist[t] = batch.died
        done_hist[t] = done
        if slot_histories is not None:
            for g in range(pool.size):
                slot_histories[g].append(observations[g].copy())
        act_watch.append(actions[:watched].copy())
        prob_watch.append(probs[:watched].copy())
        gain_watch.append(batch.score_gain[:watched].copy())

        observations = batch.observations
        if own_melon_ring is not None:
            # The board right after a game's first watermelon is a start for the stage the
            # recorded games hardly cover.
            holds_melon = count_watermelons(observations, network.layout) >= 1
            first_melon = np.flatnonzero(holds_melon & ~had_melon & ~done)
            if len(first_melon) > 0:
                own_melon_ring.add(observations[first_melon].copy())
            had_melon = holds_melon
        ended = np.flatnonzero(done).tolist()
        if ended:
            for g in ended:
                ep_drops.append(int(batch.drops[g]))
                if slot_histories is not None:
                    if near_death_ring is not None and batch.died[g]:
                        hist = list(slot_histories[g])
                        if len(hist) > NEAR_DEATH_MIN_BEFORE:
                            saved = np.stack(hist[:-NEAR_DEATH_MIN_BEFORE], axis=0)
                            near_death_ring.add(saved)
                    slot_histories[g].clear()
            seeds = list(range(next_seed, next_seed + len(ended)))
            next_seed += len(ended)
            observations[ended] = pool.reset(
                ended, seeds, sampler.sample(len(ended)), lambda: sampler.sample(1)[0]
            )
            had_melon[ended] = count_watermelons(observations[ended], network.layout) >= 1

    dt = max(time.monotonic() - started, 1e-4)
    watched_chunk = {
        "rate": (steps * pool.size) / dt * 3600.0,
        "median_drops": float(np.median(ep_drops)) if ep_drops else 0.0,
        "obs_chunk": obs_hist[:, :watched],
        "act_chunk": np.stack(act_watch, axis=0),
        "prob_chunk": np.stack(prob_watch, axis=0),
        "gain_chunk": np.stack(gain_watch, axis=0),
        "done_chunk": done_hist[:, :watched],
    }

    # Convert each game slot's contiguous trajectory segments into exact n-step transitions.
    parts: list[TransitionBatch] = []
    for g in range(pool.size):
        seg_start = 0
        for t in range(steps):
            if done_hist[t, g] or t == steps - 1:
                segment = build_nstep_episode(
                    obs_hist[seg_start : t + 1, g],
                    next_hist[seg_start : t + 1, g],
                    rew_hist[seg_start : t + 1, g],
                    died_hist[seg_start : t + 1, g],
                    n_step,
                    reward.discount,
                    prob_hist[seg_start : t + 1, g],
                )
                if melon_horizon > 0:
                    segment = with_melon_labels(
                        segment,
                        next_hist[seg_start : t + 1, g],
                        died_hist[seg_start : t + 1, g],
                        melon_horizon,
                        network.layout.max_fruits,
                        network.layout.fruit_fields,
                    )
                parts.append(segment)
                seg_start = t + 1

    return (
        _merge_batches(parts, network.layout.columns),
        observations,
        next_seed,
        ep_drops,
        watched_chunk,
    )


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True)
    parser.add_argument("--init", type=Path, default=default_model())
    parser.add_argument(
        "--value-stages",
        type=int,
        default=1,
        help="tell this many game stages (by watermelons on the board) apart in the value",
    )
    parser.add_argument(
        "--melon-weight",
        type=float,
        default=0.0,
        help="weight of the auxiliary loss that predicts whether a watermelon forms soon (0 = off)",
    )
    parser.add_argument(
        "--melon-horizon", type=int, default=50, help="drops ahead the watermelon prediction covers"
    )
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--steps", type=int, default=96, help="1-ply steps per game per round")
    parser.add_argument("--n-step", type=int, default=20, help="multi-step TD return horizon")
    parser.add_argument(
        "--gm-n-step",
        type=int,
        default=0,
        help="return horizon for the recorded expert games (0 = same as --n-step; a horizon longer "
        "than a game gives the experts' full discounted return with no bootstrapping)",
    )
    parser.add_argument(
        "--expert-games",
        choices=MODES,
        default="all",
        help="which recorded games feed the expert part of training: all, solo only, or solo plus "
        "strong cooperative boards",
    )
    parser.add_argument(
        "--gm-success-repeat",
        type=int,
        default=0,
        help="extra copies of the expert rows from games that merged a watermelon pair",
    )
    parser.add_argument("--expectile", type=float, default=0.65, help="IQL upper-tail expectile")
    parser.add_argument(
        "--score-weight",
        type=float,
        default=RewardConfig.score_weight,
        help="reward per merge point, against 1 per drop survived",
    )
    parser.add_argument(
        "--clutter-penalty",
        type=float,
        default=RewardConfig.clutter_penalty,
        help="reward lost per fruit above the clutter threshold, each drop",
    )
    parser.add_argument("--search-top-k", type=int, default=10, help="ply-1 candidate columns")
    parser.add_argument(
        "--search-ply2-k",
        type=int,
        default=0,
        help="if > 0, expand top-K2 ply-2 follow-ups for self-play and in-run eval",
    )
    parser.add_argument(
        "--exact-planning",
        action="store_true",
        help="plan self-play and in-run tests from the exact world instead of fruit at rest",
    )
    parser.add_argument("--policy-weight", type=float, default=1.0, help="search policy CE weight")
    parser.add_argument("--kl-weight", type=float, default=0.10, help="anchor KL weight")
    parser.add_argument(
        "--target-temp", type=float, default=0.005, help="softmax temperature for search targets"
    )
    parser.add_argument("--sample-temp", type=float, default=0.015)
    parser.add_argument("--gm-share", type=float, default=0.40, help="grandmaster batch share")
    parser.add_argument("--buffer-size", type=int, default=400_000)
    parser.add_argument("--updates-per-round", type=int, default=120)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument(
        "--lr-final-fraction",
        type=float,
        default=1.0,
        help="the learning rate decays (cosine) over the rounds to this fraction of --lr",
    )
    parser.add_argument(
        "--average-decay",
        type=float,
        default=0.0,
        help="per-round decay of a running average of the weights that is tested and saved "
        "instead of the live weights (0 = off)",
    )
    parser.add_argument(
        "--teacher-models",
        default=None,
        help="comma-separated network files whose averaged search plays the self-play games and "
        "gives the policy targets; the network being trained is only the student (default: the "
        "network trains on its own search)",
    )
    parser.add_argument("--late-share", type=float, default=0.25)
    parser.add_argument(
        "--near-death-share",
        type=float,
        default=0.0,
        help="share of self-play starts drawn from the near-death board ring once ready",
    )
    parser.add_argument(
        "--melon-start-share",
        type=float,
        default=0.0,
        help="share of self-play starts from recorded boards that already hold one watermelon",
    )
    parser.add_argument(
        "--own-melon-share",
        type=float,
        default=0.0,
        help="share of self-play starts from the model's own boards right after a first watermelon",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="also save the weights every N rounds as ckpt-rNNNN.pt (0 = only the best)",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=5,
        help="save the full run state every N rounds so a stop loses at most N rounds (0 = never)",
    )
    parser.add_argument(
        "--pause-file",
        type=Path,
        default=None,
        help="when this file exists the run saves its state at the end of the round and stops",
    )
    parser.add_argument(
        "--gate-reference",
        default=None,
        help="comma-separated run directories of the references whose mean tests this run is "
        "compared with; the run stops itself when it is clearly worse or, at the cap round, not "
        "clearly better",
    )
    parser.add_argument("--gate-grace", type=int, default=30, help="no verdict before this round")
    parser.add_argument("--gate-cap", type=int, default=60, help="last round of the proof")
    parser.add_argument(
        "--gate-futile-below",
        type=float,
        default=None,
        help="stop at the grace round when the paired difference is not above this value",
    )
    parser.add_argument(
        "--gate-metric", default="breakthrough", choices=("drops", "score", "breakthrough")
    )
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--eval-seeds", type=int, default=64)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument(
        "--keep-weights",
        choices=KEEP_CHOICES,
        default=KEEP_BEST,
        help="best: keep the weights of the best in-run test and stop after --patience tests "
        "without gain; final: train every round, keep the last weights, and use the tests only "
        "to chart progress (they are too noisy to pick a winner)",
    )
    parser.add_argument(
        "--min-gain",
        type=float,
        default=2.0,
        help="score points (games capped at the breakthrough score) a test must beat the best by",
    )
    parser.add_argument("--max-drops", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--games", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not 0.0 <= args.average_decay < 1.0:
        parser.error("--average-decay must be in [0, 1)")
    if not 0.0 <= args.lr_final_fraction <= 1.0:
        parser.error("--lr-final-fraction must be in [0, 1]")
    return args


def _empty_learner_stats() -> dict:
    nan = float("nan")
    return {
        "valueLoss": nan,
        "policyLoss": nan,
        "klLoss": nan,
        "tdR2": nan,
        "vMean": nan,
        "melonLoss": nan,
    }


def _test_outcome(args: argparse.Namespace, improved: bool, no_gain: int) -> str:
    """The end of a test's log line: what the test did to the kept weights."""
    if args.keep_weights == KEEP_FINAL:
        return "; the final weights are kept"
    if improved:
        return "; NEW BEST saved"
    return f"; no gain {no_gain}/{args.patience}"


def _search_tag(cfg: SearchConfig) -> str:
    return f"2-ply {cfg.top_k}x{cfg.ply2_top_k}" if cfg.ply2_top_k > 0 else f"1-ply top-{cfg.top_k}"


def _evaluate(
    pool: EnvPool,
    network: PolicyValueNet,
    device: torch.device,
    search_cfg: SearchConfig,
    seeds: list[int],
    max_drops: int,
) -> list:
    policy = search_policy(pool, network, device, search_cfg)
    return play(pool, policy, seeds, max_drops, Log(echo=False))


def _run_afterstate(args: argparse.Namespace, run_dir: Path, log: Log) -> bool:
    """Runs the training; returns True when it paused (state saved), False when it finished."""
    torch.manual_seed(args.seed)
    resources = plan_resources()
    configure_torch_runtime(resources)
    workers = args.workers if args.workers is not None else resources.workers
    device = pick_device()
    rng = np.random.default_rng(args.seed)
    # numpy generators are not thread-safe, so the learner thread samples batches with its own.
    learner_rng = np.random.default_rng(args.seed + 1)

    online = with_value_stages(load_network(args.init, device), args.value_stages)
    if args.melon_weight > 0:
        online = with_melon_head(online)
    target = copy.deepcopy(online).to(device).eval()
    anchor = copy.deepcopy(online).to(device).eval()
    # Self-play and tests run on this copy so the learner thread can update `online` meanwhile;
    # it is refreshed after every round, so self-play lags the learner by one round.
    actor = copy.deepcopy(online).to(device).eval()
    # What the tests play and the saved files hold: the live weights, or their running average.
    averaged = copy.deepcopy(online).to(device).eval() if args.average_decay > 0 else None
    reported = averaged if averaged is not None else actor
    # Who plays the self-play games: the student itself, or a fixed teacher ensemble.
    teacher = load_teacher(args.teacher_models, device, online.layout)
    selfplay_network = teacher if teacher is not None else actor

    reward = RewardConfig(score_weight=args.score_weight, clutter_penalty=args.clutter_penalty)
    td_cfg = TdConfig(
        learning_rate=args.lr,
        updates_per_round=args.updates_per_round,
        gm_share=args.gm_share,
        n_step=args.n_step,
        expectile=args.expectile,
        kl_weight=args.kl_weight,
        policy_weight=args.policy_weight,
        reward=reward,
        melon_weight=args.melon_weight,
        melon_horizon=args.melon_horizon if args.melon_weight > 0 else 0,
    )
    search_cfg = SearchConfig(
        top_k=args.search_top_k,
        ply2_top_k=args.search_ply2_k,
        exact_planning=args.exact_planning,
        reward=reward,
    )
    search_tag = _search_tag(search_cfg)
    optimizer = torch.optim.AdamW(
        online.parameters(), lr=td_cfg.learning_rate, weight_decay=td_cfg.weight_decay
    )

    data = load(default_dataset(DEFAULT_COLUMNS))
    gm_trans = extract_grandmaster_transitions(
        select_games(data, games_for_mode(data, args.expert_games)),
        td_cfg.reward,
        n_step=args.gm_n_step if args.gm_n_step > 0 else td_cfg.n_step,
        melon_horizon=td_cfg.melon_horizon if td_cfg.melon_weight > 0 else 0,
    )
    gm_trans = repeat_rows(
        gm_trans,
        pair_merge_game_rows(select_games(data, games_for_mode(data, args.expert_games))),
        args.gm_success_repeat,
    )
    gm_pool = TransitionBuffer(
        len(gm_trans.returns_n), online.layout.observation_size, online.layout.columns
    )
    gm_pool.add(gm_trans)
    sp_pool = TransitionBuffer(
        args.buffer_size, online.layout.observation_size, online.layout.columns
    )
    near_death_ring = (
        NearDeathRing(NEAR_DEATH_RING_CAPACITY, online.layout.observation_size)
        if args.near_death_share > 0
        else None
    )
    own_melon_ring = (
        NearDeathRing(MELON_RING_CAPACITY, online.layout.observation_size)
        if args.own_melon_share > 0
        else None
    )
    sampler_rng = np.random.default_rng(args.seed)
    sampler = StartSampler(
        data,
        args.late_share,
        sampler_rng,
        near_death_share=args.near_death_share,
        near_death_ring=near_death_ring,
        melon_share=args.melon_start_share,
        own_melon_ring=own_melon_ring,
        own_melon_share=args.own_melon_share,
    )

    eval_seeds = list(range(EVAL_FIRST_SEED, EVAL_FIRST_SEED + args.eval_seeds))
    live_view = LiveView(run_dir, args.run, patience=args.patience, eval_every=args.eval_every)
    stop = StopRequest()
    persistence = RunPersistence(
        run_dir,
        training_settings(vars(args)),
        online,
        target,
        optimizer,
        sp_pool,
        {"rng": rng, "learner": learner_rng, "sampler": sampler_rng},
        near_death_ring,
    )
    resumed = persistence.restore()
    gate = _gate_policy(args)
    reference_tests = (
        [read_tests(directory) for directory in _reference_directories(args)]
        if gate is not None
        else []
    )
    for directory, tests in zip(_reference_directories(args), reference_tests, strict=True):
        if not tests:
            raise SystemExit(
                f"{directory} has no {TESTS_FILE}; rerun the reference with this version"
            )
    promoted = False
    next_seed = args.seed * 100_000 + 1
    no_gain = 0
    best_mean = 0.0
    first_round = 1
    stop_reason = "round limit"
    paused = False
    run_started = time.monotonic()
    last_round = 0
    pending: Future | None = None

    def counters() -> dict[str, float]:
        return {
            "next_seed": next_seed,
            "no_gain": no_gain,
            "best_mean": best_mean,
            "promoted": float(promoted),
        }

    log.info(
        SOURCE,
        f"starting Afterstate IQL-TD: workers={workers}, games={args.games}, "
        f"search={search_tag}, n_step={args.n_step}, expectile={args.expectile}, "
        f"policy_w={args.policy_weight}, kl_w={args.kl_weight}, "
        f"gm_transitions={gm_pool.size:,}, gm_share={args.gm_share}, "
        f"late_share={args.late_share}, near_death_share={args.near_death_share}, lr={args.lr}, "
        f"eval {args.eval_seeds} games every {args.eval_every} rounds, "
        f"min gain {args.min_gain} points, patience {args.patience}",
    )

    with (
        EnvPool(workers, args.games, online.layout.columns, log) as pool,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="td-learner") as learner,
    ):
        if resumed is not None:
            first_round = resumed[0] + 1
            next_seed = int(resumed[1]["next_seed"])
            no_gain = int(resumed[1]["no_gain"])
            best_mean = _best_value(read_tests(run_dir))
            promoted = bool(resumed[1].get("promoted", 0.0))
            actor.load_state_dict(online.state_dict())
            actor.eval()
            if averaged is not None:
                # The average is not part of a snapshot; it rebuilds over the next few rounds.
                averaged.load_state_dict(online.state_dict())
            log.info(SOURCE, f"resumed after round {resumed[0]}; best consistency {best_mean:.1f}")
        else:
            save_network(online, run_dir / BEST_FILE, {"round": 0, "init": str(args.init)})
            base_recs = _evaluate(pool, reported, device, search_cfg, eval_seeds, args.max_drops)
            first_test = _eval_record(0, eval_seeds, base_recs)
            append_test(run_dir, first_test)
            best_mean = consistency_value(first_test)
            log.info(SOURCE, describe(f"round 0 (init {search_tag})", base_recs))
            live_view.record_evaluation(0, summarise(base_recs, len(eval_seeds)), True, 0)

        seeds = list(range(next_seed, next_seed + pool.size))
        next_seed += pool.size
        observations = pool.reset(
            list(range(pool.size)), seeds, sampler.sample(pool.size), lambda: sampler.sample(1)[0]
        )
        slot_histories: list[deque[np.ndarray]] | None = (
            [deque(maxlen=NEAR_DEATH_MAX_BEFORE) for _ in range(pool.size)]
            if near_death_ring is not None
            else None
        )

        for r in range(first_round, args.rounds + 1):
            last_round = r
            if stop.requested or _pause_requested(args):
                if pending is not None:
                    pending.result()
                persistence.save(r - 1, counters())
                paused = True
                break
            t0 = time.monotonic()
            # Physics and inference for this round overlap the previous round's TD updates.
            sp_batch, observations, next_seed, ep_drops, watched_chunk = _collect_afterstate_steps(
                pool,
                selfplay_network,
                observations,
                sampler,
                device,
                search_cfg,
                args.steps,
                args.n_step,
                args.max_drops,
                args.target_temp,
                args.sample_temp,
                next_seed,
                rng,
                near_death_ring=near_death_ring,
                slot_histories=slot_histories,
                melon_horizon=td_cfg.melon_horizon if td_cfg.melon_weight > 0 else 0,
                own_melon_ring=own_melon_ring,
            )
            stats = pending.result() if pending is not None else _empty_learner_stats()
            if pending is not None and not math.isfinite(stats["valueLoss"]):
                stop_reason = _reject(run_dir, log, r, "non-finite training loss")
                break
            actor.load_state_dict(online.state_dict())
            actor.eval()
            if averaged is not None:
                blend_into(averaged, online, args.average_decay)
            sp_pool.add(sp_batch)
            persistence.record_round(r, sp_batch)
            round_rate = scheduled_learning_rate(
                td_cfg.learning_rate, args.lr_final_fraction, r, args.rounds
            )
            for group in optimizer.param_groups:
                group["lr"] = round_rate
            pending = learner.submit(
                td_update_steps,
                online,
                target,
                anchor,
                optimizer,
                gm_pool,
                sp_pool,
                device,
                td_cfg,
                learner_rng,
            )
            live_view.record_search_chunk(
                chunk_id=r,
                iteration=r,
                elapsed_seconds=time.monotonic() - run_started,
                rate=watched_chunk["rate"],
                median_drops=watched_chunk["median_drops"],
                obs_chunk=watched_chunk["obs_chunk"],
                act_chunk=watched_chunk["act_chunk"],
                prob_chunk=watched_chunk["prob_chunk"],
                gain_chunk=watched_chunk["gain_chunk"],
                done_chunk=watched_chunk["done_chunk"],
                network=actor,
                device=device,
                label=f"Afterstate TD R{r} ({search_tag})",
                critic_r2=stats["tdR2"],
                value_mse=stats["valueLoss"],
            )
            dt = max(time.monotonic() - t0, 1e-4)
            med = float(np.median(ep_drops)) if ep_drops else 0.0
            nd_tag = f", nd_ring {near_death_ring.size:,}" if near_death_ring is not None else ""
            if own_melon_ring is not None:
                nd_tag += f", own_melon_ring {own_melon_ring.size:,}"
            log.info(
                SOURCE,
                f"round {r}/{args.rounds} ({dt:.1f}s): collected {len(sp_batch.returns_n):,} "
                f"(buf {sp_pool.size:,}{nd_tag}), {len(ep_drops)} games (med {med:.0f}); "
                f"v_loss {stats['valueLoss']:.5f}, p_loss {stats['policyLoss']:.4f}, "
                f"td_R2 {stats['tdR2']:.3f}, v_mean {stats['vMean']:.3f}, kl {stats['klLoss']:.4f}"
                + (f", melon {stats['melonLoss']:.4f}" if args.melon_weight > 0 else ""),
            )
            if args.save_every > 0 and r % args.save_every == 0:
                # The in-run tests are too noisy to pick a winner, so keep periodic weights to judge
                # on a large held-out set afterwards.
                save_network(reported, run_dir / f"ckpt-r{r:04d}.pt", {"round": r})
            if r % args.eval_every == 0:
                # The test plays the actor (the learner's weights as of this round) while the
                # learner keeps updating, and saves exactly the weights it tested.
                recs = _evaluate(pool, reported, device, search_cfg, eval_seeds, args.max_drops)
                test = _eval_record(r, eval_seeds, recs)
                append_test(run_dir, test)
                test_value = consistency_value(test)
                improved, best_mean, no_gain = judge_test(
                    args.keep_weights, test_value, best_mean, no_gain, args.min_gain
                )
                if improved:
                    save_network(
                        reported,
                        run_dir / BEST_FILE,
                        {"round": r, "evalMean": float(np.mean(test.drops)), "td": asdict(td_cfg)},
                    )
                live_view.record_evaluation(r, summarise(recs, len(eval_seeds)), improved, no_gain)
                log.info(
                    SOURCE,
                    describe(f"round {r} ({search_tag})", recs)
                    + _test_outcome(args, improved, no_gain),
                )
                seeds = list(range(next_seed, next_seed + pool.size))
                next_seed += pool.size
                observations = pool.reset(
                    list(range(pool.size)),
                    seeds,
                    sampler.sample(pool.size),
                    lambda: sampler.sample(1)[0],
                )
                if slot_histories is not None:
                    for hist in slot_histories:
                        hist.clear()
                if gate is not None and not promoted:
                    verdict = decide(gate, r, read_tests(run_dir), reference_tests)
                    log.info(SOURCE, f"gate at round {r}: {verdict.action}, {verdict.reason}")
                    promoted = verdict.action == "promote"
                    if verdict.stops:
                        write_verdict(run_dir, verdict)
                        stop_reason = f"gate {verdict.action}: {verdict.reason}"
                        break
                    if promoted:
                        write_verdict(run_dir, verdict)
                if plateaued(args.keep_weights, no_gain, args.patience):
                    stop_reason = f"plateau ({no_gain} evals without gain)"
                    break
            if args.checkpoint_every > 0 and r % args.checkpoint_every == 0:
                # Joining keeps the saved networks consistent with the buffer; the future stays
                # usable, so the next round still reads the learner's statistics from it.
                pending.result()
                persistence.save(r, counters())

        if pending is not None:
            pending.result()

    if paused:
        live_view.record_stop("paused", last_round)
        log.info(SOURCE, f"paused before round {last_round}; run the same command to resume")
        return True
    if args.keep_weights == KEEP_FINAL and not stop_reason.startswith("rejected"):
        # The learner's newest weights, which include the updates of the last round.
        final_network = averaged if averaged is not None else online
        save_network(final_network, run_dir / BEST_FILE, {"round": last_round, "final": True})
    live_view.record_stop(stop_reason, last_round)
    log.info(
        SOURCE,
        f"stopped ({stop_reason}); "
        + (
            f"kept the final weights of round {last_round}"
            if args.keep_weights == KEEP_FINAL
            else f"best {search_tag} consistency {best_mean:.1f}"
        )
        + f", saved in {run_dir / BEST_FILE}",
    )
    clear_state(run_dir)
    (run_dir / FINISHED_FILE).write_text(stop_reason + "\n", encoding="utf-8")
    return False


def _reference_directories(args: argparse.Namespace) -> list[Path]:
    if args.gate_reference is None:
        return []
    return [Path(name) for name in args.gate_reference.split(",")]


def _gate_policy(args: argparse.Namespace) -> GatePolicy | None:
    if args.gate_reference is None:
        return None
    return GatePolicy(
        args.gate_grace,
        args.gate_cap,
        args.gate_metric,
        futile_below=args.gate_futile_below,
    )


def _best_value(tests: list[EvalRecord]) -> float:
    """The best consistency value among the tests a run has made, which a resumed run must beat."""
    return max(consistency_value(test) for test in tests)


def _eval_record(round_number: int, seeds: list[int], records: list) -> EvalRecord:
    return EvalRecord(
        round_number,
        list(seeds),
        [float(record.drops) for record in records],
        [float(record.score) for record in records],
    )


def _reject(run_dir: Path, log: Log, round_number: int, reason: str) -> str:
    """Records that the run failed on its own evidence and returns the stop reason."""
    log.error(SOURCE, f"round {round_number}: {reason}; stopping the run")
    write_verdict(run_dir, Verdict("worse", reason, round_number))
    return f"rejected: {reason}"


def _pause_requested(args: argparse.Namespace) -> bool:
    return args.pause_file is not None and args.pause_file.exists()


def main() -> None:
    args = _arguments()
    run_dir = REPO_ROOT / ".cache" / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    log = Log(run_dir / LOG_FILE)
    try:
        paused = _run_afterstate(args, run_dir, log)
    except BaseException:
        log.error(SOURCE, "stopped by an error:\n" + traceback.format_exc())
        raise
    if paused:
        raise SystemExit(PAUSED_EXIT_CODE)


if __name__ == "__main__":
    main()
