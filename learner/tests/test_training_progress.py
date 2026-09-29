from suika_learner.training_progress import (
    completion_percent,
    format_duration,
    remaining_seconds,
    summary,
)


def test_remaining_time_is_based_on_persisted_practice_seconds_after_a_resume():
    completed_before_restart = 180.0
    completed_after_restart = completed_before_restart + 120.0

    assert remaining_seconds(completed_before_restart, 10) == 420.0
    assert remaining_seconds(completed_after_restart, 10) == 300.0
    assert completion_percent(completed_after_restart, 10) == 50.0


def test_progress_summary_reports_a_hardware_measured_drop_projection():
    result = summary(
        completed_seconds=90,
        target_minutes=10,
        drops=150_000,
        max_drops=1_000_000,
        drops_per_hour=6_000_000,
    )

    assert result == (
        "progress 1.5/10.0 min (15.0%); time ETA 8m 30s; drop-limit ETA 8m 30s; "
        "run ETA 8m 30s (time budget); current 6,000,000 drops/h; projected 1,000,000 drops"
    )


def test_progress_summary_uses_the_drop_limit_when_current_hardware_reaches_it_first():
    result = summary(
        completed_seconds=60,
        target_minutes=30,
        drops=900_000,
        max_drops=1_000_000,
        drops_per_hour=6_000_000,
    )

    assert "time ETA 29m 0s" in result
    assert "drop-limit ETA 1m 0s" in result
    assert "run ETA 1m 0s (drop limit)" in result


def test_duration_formatting_handles_subminute_and_multihour_etas():
    assert format_duration(0) == "0s"
    assert format_duration(0.1) == "1s"
    assert format_duration(3_661) == "1h 1m 1s"
