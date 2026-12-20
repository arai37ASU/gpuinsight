"""Run one case on one device and return a complete record, whatever happens."""

import psutil
import torch

from gpuinsight.benchmarks.config import BenchmarkConfig, Case
from gpuinsight.benchmarks.timing import summarize_samples, throughput, time_samples
from gpuinsight.benchmarks.workloads import build_workload, required_bytes
from gpuinsight.monitoring import gpu
from gpuinsight.monitoring.environment import available_devices, device_name

TIMING_FIELDS = ("median_ms", "mean_ms", "std_ms", "min_ms", "max_ms", "p95_ms", "cv")
GPU_FIELDS = ("peak_memory_mb", "allocated_memory_mb", "gpu_utilization_pct")


class InsufficientMemory(RuntimeError):
    pass


def check_memory(case: Case) -> None:
    """Refuse a case that cannot fit, before allocating anything.

    Inputs are always created in system memory first, so this applies to every device.
    Without it an oversized CPU case would push the machine into swap instead of failing.
    """
    needed, available = required_bytes(case), psutil.virtual_memory().available
    if needed > available:
        raise InsufficientMemory(
            f"needs at least {needed / 1024**3:.1f} GB, "
            f"{available / 1024**3:.1f} GB of system memory is available"
        )


def empty_record(case: Case, device: str, environment: dict) -> dict:
    record = {
        "case_key": case.key,
        "workload": case.workload,
        "params": dict(case.params),
        "iterations": case.iterations,
        "device": device,
        "device_name": device_name(environment, device),
        "status": None,
        "error_type": None,
        "error_message": None,
        "throughput": None,
        "throughput_unit": None,
        "samples_ms": [],
        "unavailable": {},
    }
    record.update(dict.fromkeys(TIMING_FIELDS + GPU_FIELDS))
    return record


def store_reading(record: dict, name: str, reading: tuple[float | None, str | None]) -> None:
    value, reason = reading
    record[name] = value
    if value is None:
        record["unavailable"][name] = reason


def measure_case(record: dict, case: Case, device: str, config: BenchmarkConfig) -> None:
    check_memory(case)
    gpu.reset_peak_memory(device)
    workload = build_workload(case, device, config.seed)

    samples = time_samples(
        workload.step,
        lambda: gpu.synchronize(device),
        config.warmup,
        config.repeats,
        case.iterations,
    )
    # Keep the last output alive so it is counted in the allocated memory reading.
    output = workload.step()
    gpu.synchronize(device)
    store_reading(record, "peak_memory_mb", gpu.peak_memory_mb(device))
    store_reading(record, "allocated_memory_mb", gpu.allocated_memory_mb(device))

    if not torch.isfinite(output).all().item():
        raise ArithmeticError("workload produced NaN or infinite values")

    store_reading(
        record,
        "gpu_utilization_pct",
        gpu.measure_utilization(device, workload.step, config.utilization_seconds),
    )
    stats = summarize_samples(samples)
    record.update(stats)
    record["samples_ms"] = [sample * 1000 for sample in samples]
    record["throughput"] = throughput(workload.work_per_step, stats["median_ms"])
    record["throughput_unit"] = workload.work_unit


def run_case(case: Case, device: str, config: BenchmarkConfig, environment: dict) -> dict:
    """One failing case must not stop the rest, so errors are recorded instead of raised."""
    record = empty_record(case, device, environment)
    if device not in available_devices():
        record.update(
            status="skipped",
            error_type="DeviceUnavailable",
            error_message=f"{device} is not available on this machine",
        )
        return record
    try:
        measure_case(record, case, device, config)
        record["status"] = "completed"
    except Exception as error:
        # A failed case must not leave a partial measurement behind.
        failed = empty_record(case, device, environment)
        failed.update(
            status="failed",
            error_type=type(error).__name__,
            error_message=(str(error).strip().splitlines() or ["no message"])[0][:500],
        )
        record = failed
    gpu.release_memory(device)
    return record
