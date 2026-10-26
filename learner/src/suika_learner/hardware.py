"""Machine and container resource detection for auto-tuning worker pools and PyTorch runtime.

Reads Linux cgroup v1/v2 CPU and memory limits when running inside Docker/EC2 containers so
`suika-practice` scales cleanly across any instance size (from 4-vCPU GPU boxes to 96-vCPU CPU
machines) without OOM-killing Node physics workers or fighting over OpenMP threads.
"""

from __future__ import annotations

import ctypes
import math
import os
from dataclasses import dataclass
from pathlib import Path

import torch

# Estimated steady-state resident memory per Node/V8 + Box2D worker process (MB).
WORKER_RAM_MB = 360
# Reserve memory for Python, PyTorch, datasets, and OS page cache (MB).
HEADROOM_RAM_MB = 2048
# Keep 1-2 cores free for Python orchestration, CUDA kernel submission, and OS/S3 sync.
GPU_SPARE_CORES = 1
CPU_SPARE_CORES = 2
# Set it to the CPUs you are entitled to; the Rust pool's threads follow RAYON_NUM_THREADS.
CPUS_ENVIRONMENT_VARIABLE = "SUIKA_CPUS"


@dataclass(frozen=True)
class ResourcePlan:
    cpus: int
    ram_mb: int
    has_cuda: bool
    workers: int
    games_per_worker: int
    torch_threads: int


def effective_cpu_count() -> int:
    """Available logical CPUs, respecting Linux affinity masks and Docker cgroup v1/v2 quotas.

    `SUIKA_CPUS` overrides detection: a rented container may report every CPU of its host while
    only its GPU share of them is guaranteed, and nothing in the container says which.
    """
    declared = os.environ.get(CPUS_ENVIRONMENT_VARIABLE)
    if declared is not None:
        if not declared.isdigit() or int(declared) < 1:
            raise ValueError(f"{CPUS_ENVIRONMENT_VARIABLE} must be a positive whole number")
        return int(declared)
    host = os.cpu_count() or 4
    if hasattr(os, "sched_getaffinity"):
        try:
            host = min(host, len(os.sched_getaffinity(0)))
        except OSError:
            pass

    # cgroup v2: "<quota> <period>" or "max <period>"
    cgroup_v2 = Path("/sys/fs/cgroup/cpu.max")
    if cgroup_v2.exists():
        try:
            parts = cgroup_v2.read_text(encoding="utf-8").strip().split()
            if len(parts) == 2 and parts[0] != "max":
                quota, period = int(parts[0]), int(parts[1])
                if quota > 0 and period > 0:
                    host = min(host, max(1, math.floor(quota / period)))
        except (OSError, ValueError):
            pass

    # cgroup v1: cpu.cfs_quota_us / cpu.cfs_period_us
    quota_v1 = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    period_v1 = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if quota_v1.exists() and period_v1.exists():
        try:
            quota = int(quota_v1.read_text(encoding="utf-8").strip())
            period = int(period_v1.read_text(encoding="utf-8").strip())
            if quota > 0 and period > 0:
                host = min(host, max(1, math.floor(quota / period)))
        except (OSError, ValueError):
            pass

    return max(1, host)


def effective_ram_mb() -> int:
    """Usable RAM in MB, respecting container cgroup memory limits when set."""
    host_mb = _host_ram_mb()
    for path in (
        Path("/sys/fs/cgroup/memory.max"),
        Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    ):
        if path.exists():
            try:
                raw = path.read_text(encoding="utf-8").strip()
                if raw != "max":
                    limit_mb = int(raw) // (1024 * 1024)
                    # Ignore sentinel "unlimited" values (~8 EB).
                    if 0 < limit_mb < 10_000_000:
                        host_mb = min(host_mb, limit_mb)
            except (OSError, ValueError):
                pass
    return max(1024, host_mb)


def _host_ram_mb() -> int:
    if os.name == "nt":

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys // (1024 * 1024))
        return 16384

    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return max(1024, kb // 1024)
        except (OSError, ValueError):
            pass
    return 16384


def plan_resources(
    cpus: int | None = None,
    ram_mb: int | None = None,
    has_cuda: bool | None = None,
) -> ResourcePlan:
    """Computes high-utilization, OOM-safe defaults for workers, games/worker, and torch threads."""
    detected_cpus = cpus if cpus is not None else effective_cpu_count()
    detected_ram = ram_mb if ram_mb is not None else effective_ram_mb()
    cuda = has_cuda if has_cuda is not None else torch.cuda.is_available()

    spare = GPU_SPARE_CORES if cuda else CPU_SPARE_CORES
    cpu_budget = max(1, detected_cpus - spare)
    ram_budget = max(1, (detected_ram - HEADROOM_RAM_MB) // WORKER_RAM_MB)
    workers = max(1, min(cpu_budget, ram_budget))

    if cuda:
        # Target ~256+ total parallel games so GPU inference/PPO batches stay saturated and
        # per-step Box2D straggler variance averages out across games within each worker.
        games_per_worker = max(8, min(16, math.ceil(256 / workers)))
        torch_threads = min(4, detected_cpus)
    else:
        games_per_worker = 8
        torch_threads = max(1, detected_cpus // 2)

    return ResourcePlan(
        cpus=detected_cpus,
        ram_mb=detected_ram,
        has_cuda=cuda,
        workers=workers,
        games_per_worker=games_per_worker,
        torch_threads=torch_threads,
    )


def configure_torch_runtime(plan: ResourcePlan) -> None:
    """Applies safe thread limits and fast Ampere/Ada TensorFloat-32 matmul precision."""
    torch.set_num_threads(plan.torch_threads)
    if plan.has_cuda:
        torch.set_float32_matmul_precision("high")
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = True
