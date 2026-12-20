"""GPU memory and utilization readings.

Every reader returns (value, reason). When a value cannot be measured it is None and the
reason says why, so a missing number is never confused with zero.
"""

import threading
import time
from collections.abc import Callable

import torch

MB = 1024**2
SAMPLE_INTERVAL_S = 0.1
# NVML reports utilization averaged over a window of up to one second, so readings
# from the first second still include the idle time before the workload started.
SETTLE_S = 1.0


def synchronize(device: str) -> None:
    """Wait for queued GPU work. Without this a timer only measures how fast work is submitted."""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def release_memory(device: str) -> None:
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()


def reset_peak_memory(device: str) -> None:
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()


def peak_memory_mb(device: str) -> tuple[float | None, str | None]:
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / MB, None
    if device == "mps":
        return None, "PyTorch has no peak memory counter for MPS"
    return None, "not a GPU device"


def allocated_memory_mb(device: str) -> tuple[float | None, str | None]:
    """Memory held by live tensors right now. Lower than the peak when temporaries were freed."""
    if device == "cuda":
        return torch.cuda.memory_allocated() / MB, None
    if device == "mps":
        return torch.mps.current_allocated_memory() / MB, None
    return None, "not a GPU device"


def measure_utilization(
    device: str, step: Callable[[], object], seconds: float
) -> tuple[float | None, str | None]:
    """Run the workload continuously and average GPU utilization once it has settled.

    This is a separate pass after timing, so the sampling thread cannot slow the timed runs.
    """
    if device != "cuda":
        return None, "only NVIDIA GPUs expose utilization through NVML"
    if seconds <= SETTLE_S:
        return None, f"utilization pass must be longer than {SETTLE_S:g} s"
    try:
        torch.cuda.utilization()
    except Exception as error:  # NVML raises its own error types when the driver is unreachable
        return None, f"NVML unavailable: {error}"

    readings: list[float] = []
    errors: list[str] = []
    stop = threading.Event()
    started = time.perf_counter()

    def sample() -> None:
        while not stop.wait(SAMPLE_INTERVAL_S):
            if time.perf_counter() - started < SETTLE_S:
                continue
            try:
                readings.append(torch.cuda.utilization())
            except Exception as error:
                errors.append(str(error))
                return

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        while time.perf_counter() - started < seconds:
            step()
            synchronize(device)
    finally:
        stop.set()
        sampler.join()

    if errors:
        return None, f"NVML sampling failed: {errors[0]}"
    if not readings:
        return None, "no utilization samples were collected"
    return sum(readings) / len(readings), None
