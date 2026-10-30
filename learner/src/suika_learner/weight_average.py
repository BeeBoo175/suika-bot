"""Steadier weights for a run: a running average, a decaying learning rate and soft resets.

Two runs that differ only by seed end at very different strengths because the learner keeps moving
when training stops. Averaging the weights over the last few rounds and shrinking the step size
near the end both reduce that spread without changing what the run learns from.
"""

import math

import torch


def blend_into(average: torch.nn.Module, online: torch.nn.Module, decay: float) -> None:
    """Moves `average` toward `online`: average = decay * average + (1 - decay) * online.

    Integer buffers cannot be averaged, so they are copied.
    """
    with torch.no_grad():
        for averaged, current in zip(
            average.state_dict().values(), online.state_dict().values(), strict=True
        ):
            if averaged.is_floating_point():
                averaged.mul_(decay).add_(current, alpha=1.0 - decay)
            else:
                averaged.copy_(current)


def soft_reset(network: torch.nn.Module, fresh: torch.nn.Module, retain: float) -> None:
    """Moves `network` toward a freshly initialised `fresh`.

    weight = retain * weight + (1 - retain) * fresh.

    Long runs lose the ability to learn (dormant units, growing weights), which shows as a model
    that peaks and then slides. Pulling the weights part of the way back toward a random start
    restores it while the replay buffer keeps what was learned. Integer buffers are left alone.
    """
    with torch.no_grad():
        for current, initial in zip(
            network.state_dict().values(), fresh.state_dict().values(), strict=True
        ):
            if current.is_floating_point():
                current.mul_(retain).add_(initial, alpha=1.0 - retain)


def scheduled_learning_rate(
    base: float, final_fraction: float, round_number: int, rounds: int
) -> float:
    """Cosine decay from `base` in round 1 to `base * final_fraction` in the last round."""
    if rounds <= 1:
        return base
    progress = (round_number - 1) / (rounds - 1)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base * (final_fraction + (1.0 - final_fraction) * cosine)
