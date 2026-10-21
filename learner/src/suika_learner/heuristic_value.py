"""A hand-featured linear board value, the alternative to the network's value head.

The features are the ones a human player would read off a board: how much merge score the fruit
embody, how many fruit there are, how many same-type pairs touch, how close the pile is to the
kill line and how uneven its surface is. Weights come from a least-squares fit to the experts' own
discounted returns, so the value is on the same scale as the network's. It tests how much of the
search's strength the learned value actually carries.
Usage: cd learner; uv run python -m suika_learner.heuristic_value --output .cache/heuristic.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from suika_learner.expert_data import (
    DEFAULT_COLUMNS,
    ExpertData,
    ObservationLayout,
    default_dataset,
    load,
)
from suika_learner.model import (
    DANGER_LINE_Y,
    FLOOR_TOP_Y,
    FRUIT_RADII,
    LEFT_WALL_INNER_X,
    RIGHT_WALL_INNER_X,
    WATERMELON_TYPE,
)
from suika_learner.rollout import RewardConfig
from suika_learner.transitions import _CUMULATIVE_SCORE, extract_grandmaster_transitions

FEATURE_NAMES = (
    "bias",
    "score_potential",
    "fruit_count",
    "touching_pairs",
    "kill_line_clearance",
    "bumpiness",
    "highest_tier",
    "watermelons",
)
CONTAINER_SPAN_Y = FLOOR_TOP_Y - DANGER_LINE_Y
CONTAINER_WIDTH = RIGHT_WALL_INNER_X - LEFT_WALL_INNER_X
SURFACE_BINS = 8
TOUCH_SLACK = 1.15
RIDGE = 1e-3
SCORE_SCALE = 1000.0
COUNT_SCALE = 32.0
RETURN_HORIZON = 4000


def board_features(rows: np.ndarray, layout: ObservationLayout) -> np.ndarray:
    """Features of the fruit on each board, [rows, features]; held and next are ignored."""
    count = len(rows)
    slots = rows[:, : layout.max_fruits * layout.fruit_fields].reshape(
        count, layout.max_fruits, layout.fruit_fields
    )
    types = slots[:, :, 0].astype(np.int64)
    x, y = slots[:, :, 1], slots[:, :, 2]
    present = types > 0
    radii = np.asarray(FRUIT_RADII)[np.clip(types, 0, len(FRUIT_RADII) - 1)]

    potential = _CUMULATIVE_SCORE[np.clip(types, 0, len(_CUMULATIVE_SCORE) - 1)].sum(axis=1)
    gap = np.hypot(x[:, :, None] - x[:, None, :], y[:, :, None] - y[:, None, :])
    reach = TOUCH_SLACK * (radii[:, :, None] + radii[:, None, :])
    same = (types[:, :, None] == types[:, None, :]) & present[:, :, None] & present[:, None, :]
    upper = np.triu(np.ones((layout.max_fruits, layout.max_fruits), dtype=bool), k=1)
    touching = (same & (gap < reach) & upper).sum(axis=(1, 2))

    tops = np.where(present, y - radii, np.inf)
    clearance = (tops.min(axis=1) - DANGER_LINE_Y) / CONTAINER_SPAN_Y
    clearance = np.where(present.any(axis=1), clearance, 1.0)

    bins = np.clip(
        ((x - LEFT_WALL_INNER_X) / CONTAINER_WIDTH * SURFACE_BINS).astype(np.int64),
        0,
        SURFACE_BINS - 1,
    )
    surface = np.full((count, SURFACE_BINS), np.nan)
    for column in range(SURFACE_BINS):
        in_bin = present & (bins == column)
        column_tops = np.where(in_bin, y - radii, np.inf).min(axis=1)
        surface[:, column] = np.where(in_bin.any(axis=1), column_tops, np.nan)
    bumpiness = np.nan_to_num(np.nanstd(surface, axis=1) / CONTAINER_SPAN_Y)

    return np.stack(
        [
            np.ones(count),
            potential / SCORE_SCALE,
            present.sum(axis=1) / COUNT_SCALE,
            touching / COUNT_SCALE,
            clearance,
            bumpiness,
            types.max(axis=1) / WATERMELON_TYPE,
            (types == WATERMELON_TYPE).sum(axis=1),
        ],
        axis=1,
    )


def fit_weights(data: ExpertData, reward: RewardConfig | None = None) -> np.ndarray:
    """Ridge least squares of the experts' full discounted returns on the board features."""
    reward = reward or RewardConfig()
    transitions = extract_grandmaster_transitions(data, reward, n_step=RETURN_HORIZON)
    features = board_features(transitions.obs, data.layout)
    targets = transitions.returns_n.astype(np.float64)
    gram = features.T @ features + RIDGE * np.eye(features.shape[1])
    return np.linalg.solve(gram, features.T @ targets)


def heuristic_values(
    rows: np.ndarray, layout: ObservationLayout, weights: np.ndarray
) -> np.ndarray:
    return (board_features(rows, layout) @ weights).astype(np.float32)


def load_weights(path: Path) -> np.ndarray:
    return np.asarray(json.loads(path.read_text(encoding="utf-8"))["weights"], dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = load(default_dataset(DEFAULT_COLUMNS))
    weights = fit_weights(data)
    named = dict(zip(FEATURE_NAMES, weights.round(4).tolist(), strict=True))
    args.output.write_text(
        json.dumps({"weights": weights.tolist(), "named": named}, indent=2) + "\n", encoding="utf-8"
    )
    print(named)


if __name__ == "__main__":
    main()
