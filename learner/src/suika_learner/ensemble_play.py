"""Plays games with several networks averaged, all the time or only after the first watermelon.

Writes one JSON line per game (the same fields as the barrier suite) and prints the share of games
that pass the second-watermelon barrier, the mean score and the time per game, so the cost of an
ensemble can be read next to its strength.
Usage: cd learner; uv run python -m suika_learner.ensemble_play --models a.pt b.pt --output o.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from suika_learner.ensemble_net import EnsembleNet, LateEnsembleNet
from suika_learner.env_pool import EnvPool
from suika_learner.log import Log
from suika_learner.model import load_network, pick_device
from suika_learner.play_check import play
from suika_learner.rollout import RewardConfig
from suika_learner.search import SearchConfig, search_policy
from suika_learner.seed_ranges import DEV_FIRST_SEED

MAX_DROPS = 2000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-seed", type=int, default=DEV_FIRST_SEED)
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--workers", type=int, default=22)
    parser.add_argument(
        "--late",
        action="store_true",
        help="average the networks only once a watermelon is on the board",
    )
    args = parser.parse_args()
    device = pick_device()
    networks = [load_network(path, device) for path in args.models]
    network = LateEnsembleNet(networks) if args.late else EnsembleNet(networks)
    config = SearchConfig(
        top_k=8, ply2_top_k=4, exact_planning=True, risk_aversion=0.3, reward=RewardConfig()
    )
    seeds = list(range(args.first_seed, args.first_seed + args.count))
    started = time.monotonic()
    with EnvPool(args.workers, 2, network.layout.columns, Log(echo=False)) as pool:
        policy = search_policy(pool, network, device, config)
        records = play(pool, policy, seeds, MAX_DROPS, Log(echo=False))
    elapsed = time.monotonic() - started
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.as_row()) + chr(10))
    passed = sum(1 for record in records if record.max_tier > 11)
    print(
        f"{len(records)} games, barrier passed {passed / len(records):.1%}, "
        f"mean score {sum(r.score for r in records) / len(records):.0f}, "
        f"{elapsed / len(records):.1f} s per game"
    )


if __name__ == "__main__":
    main()
