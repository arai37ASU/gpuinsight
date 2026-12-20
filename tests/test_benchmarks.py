import pytest
import torch

from gpuinsight.benchmarks import runner, workloads
from gpuinsight.benchmarks.config import parse_config
from gpuinsight.benchmarks.timing import summarize_samples, throughput, time_samples
from gpuinsight.monitoring import gpu
from gpuinsight.monitoring.environment import available_devices, collect_environment


def test_summary_statistics():
    stats = summarize_samples([0.001, 0.002, 0.003, 0.004])
    assert stats["median_ms"] == pytest.approx(2.5)
    assert stats["mean_ms"] == pytest.approx(2.5)
    assert stats["std_ms"] == pytest.approx(1.29099, rel=1e-4)
    assert stats["p95_ms"] == pytest.approx(3.85)
    assert (stats["min_ms"], stats["max_ms"]) == pytest.approx((1, 4))


@pytest.mark.parametrize("samples", [[], [0.1], [0.1, 0.0], [0.1, float("nan")]])
def test_unusable_samples_are_rejected(samples):
    with pytest.raises(ValueError, match="positive, finite"):
        summarize_samples(samples)


def test_throughput():
    assert throughput(work_per_step=32, median_ms=8) == pytest.approx(4000)
    with pytest.raises(ValueError, match="positive"):
        throughput(32, 0)


def test_warmup_is_not_timed_and_every_sample_is_synchronized():
    calls = []
    samples = time_samples(
        lambda: calls.append("step"), lambda: calls.append("sync"),
        warmup=2, repeats=3, iterations=4,
    )
    assert len(samples) == 3
    assert calls == ["step"] * 8 + ["sync"] + (["sync"] + ["step"] * 4 + ["sync"]) * 3


def test_matmul_work_counts_multiplications_and_additions():
    case = parse_config({"workloads": [{"type": "matmul", "size": 10}]}).cases[0]
    assert workloads.build_workload(case, "cpu", 1).work_per_step == pytest.approx(1900 / 1e9)


def test_same_seed_gives_same_output(small_config):
    for case in small_config.cases:
        first = workloads.build_workload(case, "cpu", 7).step()
        again = workloads.build_workload(case, "cpu", 7).step()
        assert torch.equal(first, again), case.key


def test_training_reduces_loss():
    case = parse_config({"workloads": [
        {"type": "training", "model": "mlp", "batch_size": 16}]}).cases[0]
    step = workloads.build_workload(case, "cpu", 1).step
    losses = [step().item() for _ in range(20)]
    assert losses[-1] < losses[0]


def test_every_workload_completes_on_cpu(small_config):
    environment = collect_environment()
    for case in small_config.cases:
        record = runner.run_case(case, "cpu", small_config, environment)
        assert record["status"] == "completed", record["error_message"]
        assert len(record["samples_ms"]) == 3
        assert record["throughput"] > 0


def test_cpu_results_mark_gpu_metrics_unavailable(small_config):
    record = runner.run_case(small_config.cases[0], "cpu", small_config, collect_environment())
    for name in runner.GPU_FIELDS:
        assert record[name] is None
        assert record["unavailable"][name]


def test_missing_device_is_skipped_without_measurements(small_config, monkeypatch):
    monkeypatch.setattr(runner, "available_devices", lambda: ["cpu"])
    record = runner.run_case(small_config.cases[0], "cuda", small_config, collect_environment())
    assert record["status"] == "skipped"
    assert record["error_type"] == "DeviceUnavailable"
    assert record["median_ms"] is None


def test_oversized_case_is_refused_before_allocating(small_config, monkeypatch):
    def must_not_run(*args):
        raise AssertionError("tried to allocate")

    monkeypatch.setattr(runner, "build_workload", must_not_run)
    case = parse_config({"workloads": [{"type": "matmul", "size": 10_000_000}]}).cases[0]
    record = runner.run_case(case, "cpu", small_config, collect_environment())
    assert (record["status"], record["error_type"]) == ("failed", "InsufficientMemory")


@pytest.mark.parametrize(
    ("step", "error_type"),
    [
        (lambda: (_ for _ in ()).throw(torch.OutOfMemoryError("out of memory")),
         "OutOfMemoryError"),
        (lambda: torch.tensor([float("nan")]), "ArithmeticError"),
    ],
)
def test_failing_workloads_are_recorded(small_config, monkeypatch, step, error_type):
    monkeypatch.setattr(
        runner, "build_workload", lambda *args: workloads.Workload(step, 1, "samples/s")
    )
    record = runner.run_case(small_config.cases[0], "cpu", small_config, collect_environment())
    assert (record["status"], record["error_type"]) == ("failed", error_type)
    assert record["error_message"]
    assert record["median_ms"] is None
    assert record["samples_ms"] == []


def test_utilization_ignores_readings_before_it_settles(monkeypatch):
    """Uses a fake NVML reading, so the sampling logic is checked without a GPU."""
    import time

    start = time.perf_counter()
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        torch.cuda, "utilization", lambda: 5 if time.perf_counter() - start < 0.2 else 80
    )
    monkeypatch.setattr(gpu, "SETTLE_S", 0.3)
    monkeypatch.setattr(gpu, "SAMPLE_INTERVAL_S", 0.02)
    value, reason = gpu.measure_utilization("cuda", lambda: time.sleep(0.005), 0.6)
    assert value == 80
    assert reason is None


def test_utilization_reports_why_it_is_missing(monkeypatch):
    def broken():
        raise RuntimeError("driver not loaded")

    monkeypatch.setattr(torch.cuda, "utilization", broken)
    assert gpu.measure_utilization("cuda", lambda: None, 3) == (
        None, "NVML unavailable: driver not loaded")
    assert gpu.measure_utilization("cpu", lambda: None, 3)[0] is None
    assert gpu.measure_utilization("cuda", lambda: None, 0.5)[0] is None


@pytest.mark.parametrize("device", [
    pytest.param("cuda", marks=pytest.mark.cuda),
    pytest.param("mps", marks=pytest.mark.mps),
])
def test_gpu_agrees_with_cpu(small_config, device):
    """Same seed, same inputs, so both devices should compute the same answer."""
    assert device in available_devices()
    for case in small_config.cases:
        if case.workload == "training":
            continue
        cpu = workloads.build_workload(case, "cpu", 3).step()
        other = workloads.build_workload(case, device, 3).step().cpu()
        assert torch.allclose(cpu, other, atol=1e-3, rtol=1e-3), case.key


@pytest.mark.cuda
def test_cuda_reports_peak_memory(small_config):
    record = runner.run_case(small_config.cases[0], "cuda", small_config, collect_environment())
    assert record["status"] == "completed"
    assert record["peak_memory_mb"] >= record["allocated_memory_mb"] > 0


@pytest.mark.mps
def test_mps_reports_allocated_but_not_peak_memory(small_config):
    record = runner.run_case(small_config.cases[0], "mps", small_config, collect_environment())
    assert record["status"] == "completed"
    assert record["allocated_memory_mb"] > 0
    assert record["peak_memory_mb"] is None
    assert "MPS" in record["unavailable"]["peak_memory_mb"]
