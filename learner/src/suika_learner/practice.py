"""Practice: actor-critic training (PPO) from the copied expert policy, with stops built in.

Each round every game plays `--steps` drops; the critic and the policy then learn from them. Every
`--eval-every` rounds the greedy policy plays a fixed set of games (empty containers and fixed
recorded boards, identical seeds every time) and the best one so far is saved. The run stops when
that evaluation has not improved for `--patience` evaluations in a row, or at `--minutes` or
`--max-drops`, or when the process is asked to stop (SIGTERM or SIGINT, as a cloud machine being
reclaimed sends). A checkpoint is written every `--checkpoint-minutes` and at the end; `--resume`
continues from it after an interruption. Everything is logged as stamped lines to stdout and
`<run>/log.txt`.
Usage: cd learner; uv run suika-practice --run local-check --minutes 25
"""

from __future__ import annotations

import argparse
import signal
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from suika_learner.env_pool import REPO_ROOT, EnvPool
from suika_learner.expert_data import DEFAULT_COLUMNS, ExpertData, default_dataset, load
from suika_learner.hardware import configure_torch_runtime, plan_resources
from suika_learner.imitation import default_model
from suika_learner.live_view import LiveView
from suika_learner.log import Log
from suika_learner.model import PolicyValueNet, load_network, pick_device, save_network
from suika_learner.play_check import GameRecord, greedy_policy, play
from suika_learner.ppo import PpoConfig, update
from suika_learner.rollout import Collector, RewardConfig, advantages
from suika_learner.starts import StartSampler, fixed_late_starts
from suika_learner.training_progress import summary as progress_summary

SOURCE = "practice"
CHECKPOINT_FILE = "checkpoint.pt"
BEST_FILE = "best.pt"
LOG_FILE = "log.txt"
EVAL_FIRST_SEED = 900_000
EVAL_LATE_SEED = 11
# A new evaluation best must beat the old one by this share, so noise does not reset the patience.
MIN_IMPROVEMENT = 0.02


def evaluation_games(data: ExpertData, empty: int, late: int) -> tuple[list[int], dict[int, dict]]:
    seeds = list(range(EVAL_FIRST_SEED, EVAL_FIRST_SEED + empty + late))
    boards = fixed_late_starts(data, late, EVAL_LATE_SEED) if late else []
    return seeds, dict(zip(seeds[empty:], boards, strict=True))


def summarise(records: list[GameRecord], empty: int) -> dict:
    drops = np.array([record.drops for record in records], dtype=float)
    return {
        "mean": float(drops.mean()),
        "emptyMean": float(drops[:empty].mean()) if empty else 0.0,
        "lateMean": float(drops[empty:].mean()) if len(drops) > empty else 0.0,
        "p10": float(np.percentile(drops, 10)),
        "score": float(np.mean([record.score for record in records])),
    }


class Run:
    """The state a checkpoint holds, so an interrupted run continues where it stopped."""

    def __init__(self, network: PolicyValueNet, optimizer: torch.optim.Optimizer):
        self.network = network
        self.optimizer = optimizer
        self.round = 0
        self.drops = 0
        self.seconds = 0.0
        self.best = -1.0
        self.evals_since_best = 0
        self.next_seed = 0

    def save(self, path: Path) -> None:
        temporary = path.with_suffix(".tmp")
        torch.save(
            {
                "network": self.network.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "progress": {
                    "round": self.round,
                    "drops": self.drops,
                    "seconds": self.seconds,
                    "best": self.best,
                    "evalsSinceBest": self.evals_since_best,
                    "nextSeed": self.next_seed,
                },
            },
            temporary,
        )
        temporary.replace(path)

    def load(self, path: Path, device: torch.device) -> None:
        saved = torch.load(path, map_location=device, weights_only=True)
        self.network.load_state_dict(saved["network"])
        self.optimizer.load_state_dict(saved["optimizer"])
        progress = saved["progress"]
        self.round, self.drops, self.seconds = (
            progress["round"],
            progress["drops"],
            progress["seconds"],
        )
        self.best, self.evals_since_best = progress["best"], progress["evalsSinceBest"]
        self.next_seed = progress["nextSeed"]


def main() -> None:
    args = _arguments()
    run_dir = REPO_ROOT / ".cache" / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    log = Log(run_dir / LOG_FILE)
    try:
        _practice(args, run_dir, log)
    except BaseException:
        # Written to the run's own log, so a crash on a remote machine leaves its reason behind.
        log.error(SOURCE, "stopped by an error:\n" + traceback.format_exc())
        raise


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="run name; files go to .cache/runs/<run>")
    parser.add_argument("--init", type=Path, default=default_model(), help="starting network")
    parser.add_argument("--resume", action="store_true", help="continue from the run's checkpoint")
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--max-drops", type=int, default=50_000_000)
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="physics worker processes (auto-tuned to container CPU/RAM when omitted)",
    )
    parser.add_argument(
        "--games",
        type=int,
        default=None,
        help="games per worker (auto-tuned to GPU/CPU balance when omitted)",
    )
    parser.add_argument("--steps", type=int, default=64, help="drops per game per round")
    parser.add_argument("--late-share", type=float, default=0.75)
    parser.add_argument("--eval-every", type=int, default=10, help="rounds between evaluations")
    parser.add_argument("--eval-empty", type=int, default=24)
    parser.add_argument("--eval-late", type=int, default=40)
    parser.add_argument("--eval-max-drops", type=int, default=600)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--checkpoint-minutes", type=float, default=10)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


class StopRequest:
    """Set by SIGTERM or SIGINT; the loop finishes its round, saves and stops.

    A second signal stops at once without the final save, for when waiting is not an option.
    """

    def __init__(self) -> None:
        self.requested = False
        for signal_number in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signal_number, self._request)

    def _request(self, signal_number: int, _frame: object) -> None:
        if self.requested:
            raise KeyboardInterrupt(f"second stop signal ({signal.Signals(signal_number).name})")
        self.requested = True


def _practice(args: argparse.Namespace, run_dir: Path, log: Log) -> None:
    torch.manual_seed(args.seed)
    resources = plan_resources()
    configure_torch_runtime(resources)
    if args.workers is None:
        args.workers = resources.workers
    if args.games is None:
        args.games = resources.games_per_worker
    device = pick_device()
    anchor = load_network(args.init, device)
    network = load_network(args.init, device)
    ppo, reward = PpoConfig(), RewardConfig()
    optimizer = torch.optim.Adam(network.parameters(), lr=ppo.learning_rate)
    run = Run(network, optimizer)
    if args.resume:
        run.load(run_dir / CHECKPOINT_FILE, device)
        log.info(SOURCE, f"resumed at round {run.round}, {run.drops} drops, best {run.best:.1f}")
    log.info(
        SOURCE,
        f"resources {asdict(resources)}; settings {vars(args)}; "
        f"ppo {asdict(ppo)}; reward {asdict(reward)}",
    )

    data = load(default_dataset(DEFAULT_COLUMNS))
    eval_seeds, eval_starts = evaluation_games(data, args.eval_empty, args.eval_late)
    sampler = StartSampler(data, args.late_share, np.random.default_rng(args.seed + run.round))
    live_view = LiveView(run_dir, args.run)
    stop_reason = "drop limit"
    stop = StopRequest()
    with EnvPool(args.workers, args.games, network.layout.columns, log) as pool:
        collector = Collector(pool, network, sampler, reward, device, seed=run.next_seed)
        started = time.monotonic() - run.seconds
        last_checkpoint = time.monotonic()
        while run.drops < args.max_drops:
            if (time.monotonic() - started) / 60 >= args.minutes:
                stop_reason = "time limit"
                break
            if stop.requested:
                stop_reason = "stop signal"
                break
            round_started = time.monotonic()
            rollout = collector.collect(args.steps)
            advantage, returns = advantages(rollout, reward)
            stats = update(network, optimizer, anchor, rollout, advantage, returns, ppo, run.round)
            run.round += 1
            run.drops += args.steps * pool.size
            run.next_seed = collector.next_seed
            run.seconds = time.monotonic() - started
            episodes = collector.episodes.take()
            lengths = np.array(episodes.drops or [0])
            rate = args.steps * pool.size / (time.monotonic() - round_started) * 3600
            live_view.record_round(
                run.round,
                run.seconds,
                args.minutes,
                rate,
                float(np.median(lengths)),
                stats,
                rollout,
                network,
                reward,
            )
            progress = progress_summary(
                run.seconds,
                args.minutes,
                run.drops,
                args.max_drops,
                rate,
            )
            log.info(
                SOURCE,
                f"round {run.round}: {progress}; "
                f"{len(episodes.drops)} "
                f"games ended, median {np.median(lengths):.0f} drops; critic explains "
                f"{stats['explainedVariance']:.2f}; entropy {stats['entropy']:.2f}; expert pull "
                f"{stats['anchorWeight']:.2f} (gap {stats['anchor']:.3f}); clipped "
                f"{stats['clipped']:.2f}; value loss {stats['value']:.4f}; lost starts replaced "
                f"{pool.replaced_starts}" + ("" if stats["learnsPolicy"] else "; critic warm-up"),
            )
            if run.round % args.eval_every == 0:
                records = play(
                    pool,
                    greedy_policy(network, device),
                    eval_seeds,
                    args.eval_max_drops,
                    Log(echo=False),
                    eval_starts,
                )
                result = summarise(records, args.eval_empty)
                collector.restart()
                improved = result["mean"] > run.best * (1 + MIN_IMPROVEMENT)
                if improved:
                    run.best, run.evals_since_best = result["mean"], 0
                    save_network(network, run_dir / BEST_FILE, {"round": run.round, "eval": result})
                else:
                    run.evals_since_best += 1
                live_view.record_evaluation(run.round, result, improved, run.evals_since_best)
                log.info(
                    SOURCE,
                    f"evaluation at round {run.round}: drops survived mean {result['mean']:.1f} "
                    f"(empty {result['emptyMean']:.1f}, late {result['lateMean']:.1f}), 10th "
                    f"percentile {result['p10']:.0f}, score {result['score']:.0f}; "
                    + ("new best, saved" if improved else f"no gain for {run.evals_since_best}"),
                )
                if run.evals_since_best >= args.patience:
                    stop_reason = "plateau"
                    break
            if time.monotonic() - last_checkpoint >= args.checkpoint_minutes * 60:
                run.save(run_dir / CHECKPOINT_FILE)
                last_checkpoint = time.monotonic()
    run.save(run_dir / CHECKPOINT_FILE)
    live_view.record_stop(stop_reason, run.round)
    log.info(
        SOURCE,
        f"stopped ({stop_reason}) at round {run.round} after {run.drops:,} drops in "
        f"{run.seconds / 60:.1f} min; best evaluation {run.best:.1f} drops, "
        f"saved in {run_dir / BEST_FILE}",
    )


if __name__ == "__main__":
    main()
