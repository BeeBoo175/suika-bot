"""Compares trained networks on recorded expert boards, split by how far the game has got.

For each game stage (no, one, two or more watermelons on the board) the report gives how often the
policy matches the expert, how far each network's value moves between left-right mirror images,
and how much the networks disagree about the value. The expert boards were part of every network's
training data, so accuracy is an in-sample figure; disagreement and mirror gaps are not affected.
Usage: cd learner; uv run suika-model-metrics --models a.pt b.pt c.pt --output metrics.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from suika_learner.expert_data import DEFAULT_COLUMNS, ExpertData, default_dataset, load, mirrored
from suika_learner.model import WATERMELON_TYPE, PolicyValueNet, load_network, pick_device

SAMPLE_SEED = 11
DEFAULT_ROWS = 20_000
BATCH_ROWS = 2_048
STAGES = ("no watermelon", "one watermelon", "two or more")


@dataclass(frozen=True)
class NetworkOutputs:
    log_probs: np.ndarray  # [rows, columns]
    values: np.ndarray  # [rows]
    mirror_values: np.ndarray  # [rows]


def stage_of_rows(observations: np.ndarray, data: ExpertData) -> np.ndarray:
    """0, 1 or 2 for no, one, or two or more watermelons on each board."""
    layout = data.layout
    slots = observations[:, : layout.max_fruits * layout.fruit_fields]
    types = slots.reshape(len(observations), layout.max_fruits, layout.fruit_fields)[:, :, 0]
    return np.minimum((types == WATERMELON_TYPE).sum(axis=1), 2)


def sample_rows(data: ExpertData, rows: int) -> np.ndarray:
    generator = np.random.default_rng(SAMPLE_SEED)
    count = min(rows, len(data.observations))
    return np.sort(generator.choice(len(data.observations), size=count, replace=False))


@torch.no_grad()
def network_outputs(
    network: PolicyValueNet,
    observations: np.ndarray,
    mirrored_observations: np.ndarray,
    device: torch.device,
) -> NetworkOutputs:
    network.eval()
    log_probs, values, mirror_values = [], [], []
    for start in range(0, len(observations), BATCH_ROWS):
        rows = torch.from_numpy(observations[start : start + BATCH_ROWS]).to(device)
        flipped = torch.from_numpy(mirrored_observations[start : start + BATCH_ROWS]).to(device)
        logits, value = network(rows)
        _, flipped_value = network(flipped)
        log_probs.append(torch.log_softmax(logits.float(), dim=-1).cpu().numpy())
        values.append(value.float().cpu().numpy())
        mirror_values.append(flipped_value.float().cpu().numpy())
    return NetworkOutputs(
        np.concatenate(log_probs), np.concatenate(values), np.concatenate(mirror_values)
    )


def policy_scores(log_probs: np.ndarray, expert: np.ndarray) -> dict[str, float]:
    ranked = np.argsort(-log_probs, axis=1)
    picked = log_probs[np.arange(len(expert)), expert]
    probabilities = np.exp(log_probs)
    return {
        "top1": float((ranked[:, 0] == expert).mean()),
        "top3": float((ranked[:, :3] == expert[:, None]).any(axis=1).mean()),
        "cross_entropy": float(-picked.mean()),
        "entropy": float(-(probabilities * log_probs).sum(axis=1).mean()),
    }


def mean_pairwise_correlation(values: np.ndarray) -> float:
    """Average Pearson correlation between the networks' values; values is [nets, rows]."""
    if len(values) < 2 or values.shape[1] < 2:
        return float("nan")
    correlations = np.corrcoef(values)
    upper = correlations[np.triu_indices(len(values), k=1)]
    return float(np.nanmean(upper))


def stage_report(
    outputs: list[NetworkOutputs], expert: np.ndarray, rows: np.ndarray
) -> dict[str, object]:
    ensemble_log_probs = np.mean([o.log_probs[rows] for o in outputs], axis=0)
    values = np.stack([o.values[rows] for o in outputs])
    mirror_gap = np.mean([np.abs(o.values[rows] - o.mirror_values[rows]).mean() for o in outputs])
    return {
        "rows": int(len(rows)),
        "single_policy": [policy_scores(o.log_probs[rows], expert[rows]) for o in outputs],
        "ensemble_policy": policy_scores(ensemble_log_probs, expert[rows]),
        "value_mean": float(values.mean()),
        "value_member_std": float(values.std(axis=0).mean()),
        "value_pairwise_correlation": mean_pairwise_correlation(values),
        "value_mirror_gap": float(mirror_gap),
    }


def build_report(
    networks: list[PolicyValueNet], data: ExpertData, rows: int, device: torch.device
) -> dict[str, object]:
    chosen = sample_rows(data, rows)
    observations = data.observations[chosen]
    expert = data.columns[chosen]
    flipped, _ = mirrored(observations, expert, data.layout, data.mirror_axis_x)
    outputs = [network_outputs(net, observations, flipped, device) for net in networks]
    stages = stage_of_rows(observations, data)
    report: dict[str, object] = {"all": stage_report(outputs, expert, np.arange(len(chosen)))}
    for stage, name in enumerate(STAGES):
        in_stage = np.flatnonzero(stages == stage)
        if len(in_stage) > 0:
            report[name] = stage_report(outputs, expert, in_stage)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    args = parser.parse_args()
    device = pick_device()
    networks = [load_network(path, device) for path in args.models]
    data = load(default_dataset(DEFAULT_COLUMNS))
    report = build_report(networks, data, args.rows, device)
    report["models"] = [str(path) for path in args.models]
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name in ("all", *STAGES):
        if name in report:
            stage = report[name]
            ensemble = stage["ensemble_policy"]
            print(
                f"{name}: rows {stage['rows']}, ensemble top1 {ensemble['top1']:.3f}, "
                f"value member std {stage['value_member_std']:.3f}, "
                f"corr {stage['value_pairwise_correlation']:.3f}, "
                f"mirror gap {stage['value_mirror_gap']:.3f}"
            )


if __name__ == "__main__":
    main()
