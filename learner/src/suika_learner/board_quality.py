"""Measures a network's value and policy on one fixed set of boards, the same for every network.

From each board the network plays on with its full search. The discounted reward it then collects,
counted as training counts it, is what the value predicted: their gap is the value error. On the
starting boards the network's own column is also compared with the column its search chose, and a
single-board search is timed. The boards (board_set.py) are held out: no network trained on them.
A game still alive at the horizon is completed with the network's own value.
Training aims the value at an upper expectile, so some optimism is expected.
Usage: cd learner; uv run suika-board-quality --model <best.pt> --boards <boards.json> \
           --output <quality.json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from suika_learner.env_pool import EnvPool
from suika_learner.evaluate import write_atomically
from suika_learner.log import Log
from suika_learner.model import PolicyValueNet, load_network, pick_device
from suika_learner.rollout import RewardConfig
from suika_learner.search import SearchConfig, search_policy

SOURCE = "board-quality"
# Fruit orders after the boards, outside every training, test, dev and final range.
BOARD_FIRST_SEED = 320_000
# At the training discount the rewards left out beyond this many drops weigh about a twentieth.
HORIZON = 1_000
WORKERS = 16
CALIBRATION_BINS = 10
TIMED_BOARDS = 32
THROWAWAY_SEED = -1
PLAY_SEARCH = SearchConfig(top_k=8, ply2_top_k=4, exact_planning=True, risk_aversion=0.3)


def drop_rewards(
    score_gain: np.ndarray, fruit_count: np.ndarray, died: np.ndarray, reward: RewardConfig
) -> np.ndarray:
    """The reward of each game's drop, as the training targets count it."""
    clutter = np.maximum(fruit_count - reward.clutter_threshold, 0) * reward.clutter_penalty
    alive = 1.0 + reward.score_weight * score_gain - clutter
    return np.where(died, -reward.death_penalty, alive) * reward.reward_scale


def value_accuracy(predicted: np.ndarray, realised: np.ndarray) -> dict:
    """Error, bias, explained variance and calibration of predicted against realised returns."""
    error = predicted - realised
    spread = float(((realised - realised.mean()) ** 2).sum())
    order = np.argsort(predicted, kind="stable")
    bins = [
        {
            "predicted": float(predicted[group].mean()),
            "realised": float(realised[group].mean()),
            "boards": int(len(group)),
        }
        for group in np.array_split(order, min(CALIBRATION_BINS, len(order)))
    ]
    calibration_error = sum(
        abs(item["predicted"] - item["realised"]) * item["boards"] for item in bins
    ) / len(predicted)
    return {
        "mean absolute error": float(np.abs(error).mean()),
        "bias": float(error.mean()),
        "r squared": float(1.0 - (error**2).sum() / spread) if spread > 0 else None,
        "calibration error": float(calibration_error),
        "calibration": bins,
    }


def policy_agreement(logits: np.ndarray, chosen: np.ndarray) -> dict[str, float]:
    """How often the search's column is the network's first, or among its first three."""
    ranked = np.argsort(-logits, axis=1)
    return {
        "search column is the policy's first": float((ranked[:, 0] == chosen).mean()),
        "search column is in the policy's top 3": float(
            (ranked[:, :3] == chosen[:, None]).any(axis=1).mean()
        ),
    }


@torch.no_grad()
def _network_answers(
    network: PolicyValueNet, observations: np.ndarray, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    logits, values = network(torch.from_numpy(observations).to(device))
    return logits.float().cpu().numpy(), values.float().cpu().numpy()


def play_returns(
    pool: EnvPool,
    network: PolicyValueNet,
    device: torch.device,
    choose: Callable[[np.ndarray], np.ndarray],
    starts: list[dict],
    horizon: int,
) -> dict[str, np.ndarray]:
    """Plays one game from each start for up to `horizon` drops; the pool holds one per start."""
    games = list(range(len(starts)))
    seeds = [BOARD_FIRST_SEED + game for game in games]
    first = pool.reset(games, seeds, starts)
    logits, values = _network_answers(network, first, device)
    observations = first
    returns = np.zeros(len(starts))
    running = np.ones(len(starts), dtype=bool)
    first_columns = None
    discount = 1.0
    reward = RewardConfig()
    for _ in range(horizon):
        columns = choose(observations)
        if first_columns is None:
            first_columns = columns.copy()
        batch = pool.step(columns)
        gained = drop_rewards(batch.score_gain, batch.fruit_count, batch.died, reward)
        returns += np.where(running, discount * gained, 0.0)
        discount *= reward.discount
        observations = batch.observations
        running &= ~batch.died
        finished = np.flatnonzero(batch.died).tolist()
        if finished:
            observations[finished] = pool.reset(finished, [THROWAWAY_SEED] * len(finished))
        if not running.any():
            break
    if running.any():
        _, last_values = _network_answers(network, observations, device)
        returns += np.where(running, discount * last_values, 0.0)
    return {
        "logits": logits,
        "values": values,
        "returns": returns,
        "columns": first_columns,
        "alive": running,
    }


def search_milliseconds(
    pool: EnvPool, choose: Callable[[np.ndarray], np.ndarray], starts: list[dict]
) -> float:
    """The median wait for one searched drop, one board at a time; the pool holds one game."""
    waits = []
    for number, start in enumerate(starts):
        observations = pool.reset([0], [BOARD_FIRST_SEED + number], [start])
        started = time.perf_counter()
        choose(observations)
        waits.append(1000.0 * (time.perf_counter() - started))
    # The first search also pays for warming the device up.
    return float(np.median(waits[1:] or waits))


def measure(
    network: PolicyValueNet,
    device: torch.device,
    starts: list[dict],
    horizon: int,
    workers: int,
) -> dict:
    boards = len(starts)
    log = Log(echo=False)
    workers = min(workers, boards)
    if boards % workers:
        raise ValueError(f"{boards} boards do not divide over {workers} workers")
    with EnvPool(workers, boards // workers, network.layout.columns, log) as pool:
        choose = search_policy(pool, network, device, PLAY_SEARCH)
        played = play_returns(pool, network, device, choose, starts, horizon)
    with EnvPool(1, 1, network.layout.columns, log) as pool:
        choose = search_policy(pool, network, device, PLAY_SEARCH)
        wait = search_milliseconds(pool, choose, starts[:TIMED_BOARDS])
    return {
        "boards": boards,
        "horizon": horizon,
        "share alive at the horizon": float(played["alive"].mean()),
        "value": value_accuracy(played["values"], played["returns"]),
        "policy": policy_agreement(played["logits"], played["columns"]),
        "milliseconds per searched drop": wait,
        "parameters": int(sum(weight.numel() for weight in network.parameters())),
        "device": str(device),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--boards", type=Path, required=True, help="the held-out board set")
    parser.add_argument("--horizon", type=int, default=HORIZON)
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()
    if args.horizon < 1 or args.workers < 1:
        parser.error("--horizon and --workers must be at least 1")
    device = pick_device()
    network = load_network(args.model, device)
    board_file = args.boards.read_bytes()
    report = measure(network, device, json.loads(board_file), args.horizon, args.workers)
    report["board set sha256"] = hashlib.sha256(board_file).hexdigest()
    write_atomically(json.dumps(report, indent=2) + "\n", args.output)
    Log().info(SOURCE, f"{report['boards']} boards measured, written to {args.output}")


if __name__ == "__main__":
    main()
