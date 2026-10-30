"""Averages the weights of several networks that started from the same warm-up into one network.

The four-model ensemble beats a single model by about six points, but the browser can only run one
network. Models trained from the same starting weights usually stay in one basin of the loss, so
their weight average is a single network that keeps part of the ensemble's gain with no extra play
cost (a "model soup"). This is not distillation: no network is trained on another's outputs.
Usage: cd learner; uv run suika-soup --output ../.cache/runs/soup-distill/best.pt a.pt b.pt c.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from suika_learner.log import Log
from suika_learner.model import NetworkConfig

SOURCE = "soup"
MIN_NETWORKS = 2


def same_config(left: dict, right: dict) -> bool:
    """Whether two saved networks have one config; keys an older file lacks read as defaults."""
    return NetworkConfig(**left["config"]) == NetworkConfig(**right["config"])


def average_checkpoints(paths: list[Path], weights: list[float] | None = None) -> dict:
    """The saved-network dict whose floating-point weights are the average of `paths`.

    Every network must share its layout, config and tensor shapes; integer buffers are copied from
    the first network. `weights` (one per network, any positive scale) defaults to equal shares.
    """
    if len(paths) < MIN_NETWORKS:
        raise ValueError(f"a soup needs at least {MIN_NETWORKS} networks, got {len(paths)}")
    shares = weights if weights is not None else [1.0] * len(paths)
    if len(shares) != len(paths) or any(share <= 0 for share in shares):
        raise ValueError("weights need one positive share per network")
    saved = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
    first = saved[0]
    for path, other in zip(paths[1:], saved[1:], strict=True):
        if other["layout"] != first["layout"] or not same_config(other, first):
            raise ValueError(f"{path} has a different layout or config than {paths[0]}")
        if other["state"].keys() != first["state"].keys():
            raise ValueError(f"{path} has different tensors than {paths[0]}")
    total = sum(shares)
    state = {}
    for name, tensor in first["state"].items():
        if not tensor.is_floating_point():
            state[name] = tensor.clone()
            continue
        mixed = torch.zeros_like(tensor, dtype=torch.float32)
        for share, network in zip(shares, saved, strict=True):
            other = network["state"][name]
            if other.shape != tensor.shape:
                raise ValueError(f"tensor {name} changes shape between networks")
            mixed += (share / total) * other.float()
        state[name] = mixed.to(tensor.dtype)
    return {
        "layout": first["layout"],
        "config": first["config"],
        "state": state,
        "extra": {"soup": [str(path) for path in paths], "shares": [s / total for s in shares]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=float, nargs="+", default=None)
    parser.add_argument("networks", type=Path, nargs="+")
    args = parser.parse_args()
    log = Log()
    soup = average_checkpoints(args.networks, args.weights)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(soup, args.output)
    log.info(SOURCE, f"averaged {len(args.networks)} networks into {args.output}")


if __name__ == "__main__":
    main()
