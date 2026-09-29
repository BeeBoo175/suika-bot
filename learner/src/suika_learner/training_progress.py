"""Progress and ETA calculations for time-bounded training runs."""

from __future__ import annotations

import math

SECONDS_PER_MINUTE = 60
SECONDS_PER_HOUR = 60 * SECONDS_PER_MINUTE


def remaining_seconds(completed_seconds: float, target_minutes: float) -> float:
    """Return the remaining configured practice budget without going below zero."""
    return max(target_minutes * SECONDS_PER_MINUTE - completed_seconds, 0.0)


def completion_percent(completed_seconds: float, target_minutes: float) -> float:
    """Return the completed share of the configured practice budget."""
    target_seconds = target_minutes * SECONDS_PER_MINUTE
    if target_seconds <= 0:
        return 100.0
    return min(completed_seconds / target_seconds * 100, 100.0)


def projected_total_drops(drops: int, drops_per_hour: float, remaining: float) -> int:
    """Project the final drop count from the latest hardware-measured round rate."""
    projected_remaining = drops_per_hour * remaining / SECONDS_PER_HOUR
    return drops + max(round(projected_remaining), 0)


def drop_limit_eta_seconds(drops: int, max_drops: int, drops_per_hour: float) -> float:
    """Estimate the time to the drop limit from the latest measured round rate."""
    if drops_per_hour <= 0:
        return math.inf
    remaining_drops = max(max_drops - drops, 0)
    return remaining_drops / drops_per_hour * SECONDS_PER_HOUR


def format_duration(seconds: float) -> str:
    """Format a duration for logs, rounding up so a nonzero ETA never says zero."""
    rounded_seconds = max(math.ceil(seconds), 0)
    minutes, seconds_part = divmod(rounded_seconds, SECONDS_PER_MINUTE)
    hours, minutes_part = divmod(minutes, SECONDS_PER_MINUTE)
    if hours:
        return f"{hours}h {minutes_part}m {seconds_part}s"
    if minutes:
        return f"{minutes}m {seconds_part}s"
    return f"{seconds_part}s"


def summary(
    completed_seconds: float,
    target_minutes: float,
    drops: int,
    max_drops: int,
    drops_per_hour: float,
) -> str:
    """Describe each deterministic stop condition and the earliest run ETA."""
    time_remaining = remaining_seconds(completed_seconds, target_minutes)
    drops_remaining = drop_limit_eta_seconds(drops, max_drops, drops_per_hour)
    stop_reason = "time budget" if time_remaining <= drops_remaining else "drop limit"
    run_remaining = min(time_remaining, drops_remaining)
    projected_drops = projected_total_drops(drops, drops_per_hour, time_remaining)
    drop_eta = "unknown" if math.isinf(drops_remaining) else format_duration(drops_remaining)
    return (
        f"progress {completed_seconds / SECONDS_PER_MINUTE:.1f}/{target_minutes:.1f} min "
        f"({completion_percent(completed_seconds, target_minutes):.1f}%); time ETA "
        f"{format_duration(time_remaining)}; drop-limit ETA {drop_eta}; run ETA "
        f"{format_duration(run_remaining)} ({stop_reason}); current {drops_per_hour:,.0f} drops/h; "
        f"projected {projected_drops:,} drops"
    )
