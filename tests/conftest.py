import pytest
import torch

from gpuinsight.benchmarks.config import parse_config


def pytest_collection_modifyitems(items):
    for item in items:
        if "cuda" in item.keywords and not torch.cuda.is_available():
            item.add_marker(pytest.mark.skip(reason="CUDA is not available"))
        if "mps" in item.keywords and not torch.backends.mps.is_available():
            item.add_marker(pytest.mark.skip(reason="MPS is not available"))


@pytest.fixture
def small_config():
    """One tiny case per workload, CPU only."""
    return parse_config({
        "name": "test",
        "devices": ["cpu"],
        "warmup": 1,
        "repeats": 3,
        "workloads": [
            {"type": "matmul", "size": 16},
            {"type": "tensor_ops", "operation": ["elementwise", "reduction", "sort"],
             "elements": 100},
            {"type": "inference", "model": ["mlp", "cnn"], "batch_size": 2},
            {"type": "training", "model": ["mlp", "cnn"], "batch_size": 2},
        ],
    })


@pytest.fixture
def make_record():
    """Build a stored result with chosen timings. The numbers are test inputs, not benchmarks."""

    def build(device="cpu", median_ms=10.0, workload="inference", cv=0.01, **changes):
        params = changes.pop("params", {"model": "cnn", "batch_size": 8, "dtype": "float32"})
        settings = "|".join(f"{name}={params[name]}" for name in sorted(params))
        record = {
            "case_key": f"{workload}|{settings}|iterations=1",
            "workload": workload,
            "params": params,
            "iterations": 1,
            "device": device,
            "device_name": f"test {device}",
            "status": "completed",
            "error_type": None,
            "error_message": None,
            "samples_ms": [median_ms] * 3,
            "median_ms": median_ms, "mean_ms": median_ms, "std_ms": cv * median_ms,
            "min_ms": median_ms, "max_ms": median_ms, "p95_ms": median_ms, "cv": cv,
            "throughput": params.get("batch_size", 1) / (median_ms / 1000),
            "throughput_unit": "samples/s",
            "peak_memory_mb": None, "allocated_memory_mb": None, "gpu_utilization_pct": None,
            "unavailable": {
                "peak_memory_mb": "test", "allocated_memory_mb": "test",
                "gpu_utilization_pct": "test",
            },
        }
        return record | changes

    return build


@pytest.fixture
def make_run():
    def build(results, run_id="run-1", started_at="2026-01-01T00:00:00+00:00"):
        return {
            "run_id": run_id,
            "started_at": started_at,
            "finished_at": started_at,
            "status": "completed",
            "environment": {
                "processor": "test cpu", "system_memory_gb": 8.0, "operating_system": "Linux",
                "python_version": "3.13", "torch_version": "2", "cuda_available": False,
                "available_devices": ["cpu"], "torch_cpu_threads": 4, "cuda": None, "mps": None,
            },
            "config": {"name": "test", "warmup": 1, "repeats": 3, "seed": 42},
            "results": results,
        }

    return build
