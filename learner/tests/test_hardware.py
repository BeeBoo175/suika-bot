"""Tests for container/EC2 resource auto-tuning."""

from suika_learner.hardware import plan_resources


def test_small_ec2_gpu_box_scales_games_up_without_oom():
    # e.g., g4dn.xlarge: 4 vCPU, 16 GB RAM, 1 GPU
    plan = plan_resources(cpus=4, ram_mb=16384, has_cuda=True)
    assert plan.workers == 3
    assert plan.games_per_worker == 16
    assert plan.torch_threads == 4


def test_local_workstation_saturates_gpu_and_cpu():
    # 24 logical threads, 32 GB RAM, RTX 4080 SUPER
    plan = plan_resources(cpus=24, ram_mb=32768, has_cuda=True)
    assert plan.workers == 23
    assert plan.games_per_worker == 12
    assert plan.workers * plan.games_per_worker >= 256
    assert plan.torch_threads == 4


def test_low_ram_container_caps_workers_to_prevent_oom():
    # 32 vCPU container with only 4 GB RAM quota
    plan = plan_resources(cpus=32, ram_mb=4096, has_cuda=True)
    assert plan.workers < 10
    assert plan.workers >= 1


def test_large_cpu_only_ec2_instance_scales_workers_and_threads():
    # e.g., c7i.24xlarge: 96 vCPU, 192 GB RAM, no GPU
    plan = plan_resources(cpus=96, ram_mb=196608, has_cuda=False)
    assert plan.workers == 94
    assert plan.games_per_worker == 8
    assert plan.torch_threads == 48
