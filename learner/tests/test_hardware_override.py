"""Tests for declaring the CPUs of a rented container whose own detection cannot be trusted."""

import pytest

from suika_learner.hardware import effective_cpu_count, plan_resources


def test_a_declared_cpu_count_replaces_detection(monkeypatch):
    monkeypatch.setenv("SUIKA_CPUS", "28")

    assert effective_cpu_count() == 28
    assert plan_resources(ram_mb=65536, has_cuda=True).workers == 27


@pytest.mark.parametrize("value", ["0", "-3", "many", ""])
def test_an_unusable_declared_cpu_count_is_rejected(monkeypatch, value):
    monkeypatch.setenv("SUIKA_CPUS", value)

    with pytest.raises(ValueError, match="SUIKA_CPUS"):
        effective_cpu_count()


def test_without_a_declaration_detection_is_used(monkeypatch):
    monkeypatch.delenv("SUIKA_CPUS", raising=False)

    assert effective_cpu_count() >= 1
