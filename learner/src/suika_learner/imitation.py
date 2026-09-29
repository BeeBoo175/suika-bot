"""Copies the top players: trains the policy head to pick the column the expert picked.

Whole games are held out (consecutive drops of one game are near copies of each other, so a split
by drop would flatter the score), the training games are doubled with their mirror images, and
each epoch logs held-out accuracy against the one-in-`columns` guess. The value head is left
untrained here; the practice loop teaches it.
Usage: cd learner; uv run suika-imitate
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from suika_learner.env_pool import REPO_ROOT
from suika_learner.expert_data import DEFAULT_COLUMNS, ExpertData, default_dataset, load, mirrored
from suika_learner.log import Log
from suika_learner.model import NetworkConfig, PolicyValueNet, pick_device, save_network

SOURCE = "imitate"
HELD_OUT_SHARE = 0.2
# A column one either side of the expert's is a near miss: columns are 1/31 of the range apart.
NEAR_COLUMNS = 1


def default_model() -> Path:
    return REPO_ROOT / ".cache" / "models" / "imitation.pt"


def split_games(data: ExpertData, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Row indices of training and held-out examples, whole games on one side only."""
    games = np.unique(data.games)
    held = np.random.default_rng(seed).permutation(games)[: int(len(games) * HELD_OUT_SHARE)]
    is_held = np.isin(data.games, held)
    return np.flatnonzero(~is_held), np.flatnonzero(is_held)


@torch.no_grad()
def evaluate(
    network: PolicyValueNet, observations: torch.Tensor, columns: torch.Tensor, batch: int
) -> dict:
    network.eval()
    hits = near = loss_sum = 0.0
    for start in range(0, len(columns), batch):
        rows = observations[start : start + batch]
        target = columns[start : start + batch]
        logits, _ = network(rows)
        loss_sum += nn.functional.cross_entropy(logits, target, reduction="sum").item()
        picked = logits.argmax(-1)
        hits += (picked == target).sum().item()
        near += ((picked - target).abs() <= NEAR_COLUMNS).sum().item()
    count = len(columns)
    return {"loss": loss_sum / count, "accuracy": hits / count, "near": near / count}


def train(
    data: ExpertData,
    epochs: int,
    batch: int,
    learning_rate: float,
    seed: int,
    log: Log,
) -> tuple[PolicyValueNet, dict]:
    torch.manual_seed(seed)
    device = pick_device()
    train_rows, held_rows = split_games(data, seed)
    train_observations, train_columns = data.observations[train_rows], data.columns[train_rows]
    train_drops = data.drops[train_rows]
    flipped, flipped_columns = mirrored(
        train_observations, train_columns, data.layout, data.mirror_axis_x
    )
    train_x = torch.from_numpy(np.concatenate([train_observations, flipped])).to(device)
    train_y = torch.from_numpy(np.concatenate([train_columns, flipped_columns])).to(device)
    raw_weights = np.where(np.concatenate([train_drops, train_drops]) >= 100, 1.5, 1.0).astype(
        np.float32
    )
    train_w = torch.from_numpy(raw_weights).to(device)
    held_x = torch.from_numpy(data.observations[held_rows]).to(device)
    held_y = torch.from_numpy(data.columns[held_rows]).to(device)
    log.info(
        SOURCE,
        f"{len(train_rows)} training examples (doubled by mirroring), {len(held_rows)} held out "
        f"from {len(np.unique(data.games[held_rows]))} whole games; device {device}",
    )
    network = PolicyValueNet(data.layout, NetworkConfig()).to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=learning_rate * 0.1
    )
    generator = torch.Generator(device=device).manual_seed(seed)
    report = {}
    for epoch in range(1, epochs + 1):
        network.train()
        order = torch.randperm(len(train_y), device=device, generator=generator)
        loss_sum = 0.0
        for start in range(0, len(order), batch):
            index = order[start : start + batch]
            logits, _ = network(train_x[index])
            per_example = nn.functional.cross_entropy(logits, train_y[index], reduction="none")
            weights = train_w[index]
            loss = (per_example * weights).sum() / weights.sum().clamp(min=1e-5)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(index)
        scheduler.step()
        report = evaluate(network, held_x, held_y, batch)
        report["trainLoss"] = loss_sum / len(order)
        log.info(
            SOURCE,
            f"epoch {epoch}/{epochs}: train loss {report['trainLoss']:.3f}, held-out loss "
            f"{report['loss']:.3f}, exact column {report['accuracy']:.1%}, within one column "
            f"{report['near']:.1%} (a guess: {1 / data.layout.columns:.1%})",
        )
    return network, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--columns", type=int, default=DEFAULT_COLUMNS)
    parser.add_argument(
        "--dataset", type=Path, help="defaults to .cache/datasets/expert-c<columns>"
    )
    parser.add_argument("--output", type=Path, help="defaults to .cache/models/imitation.pt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log", type=Path, help="also append the log to this file")
    args = parser.parse_args()
    log = Log(args.log)
    data = load(args.dataset or default_dataset(args.columns))
    network, report = train(data, args.epochs, args.batch, args.learning_rate, args.seed, log)
    output = args.output or default_model()
    save_network(network, output, {"heldOut": report, "seed": args.seed})
    log.info(SOURCE, f"saved {output}")


if __name__ == "__main__":
    main()
