import pytest

from gpuinsight.analytics.analysis import (
    batch_scaling,
    findings,
    precision_effect,
    speedups,
    unsuccessful,
)
from gpuinsight.analytics.report import render_report
from gpuinsight.pipeline.storage import results_frame

FAILURE = {
    "status": "failed", "error_type": "OutOfMemoryError", "error_message": "out of memory",
    "median_ms": None, "throughput": None, "cv": None,
}


def batch(size, dtype="float32"):
    return {"model": "cnn", "batch_size": size, "dtype": dtype}


def test_speedup_is_cpu_time_over_gpu_time(make_run, make_record):
    frame = results_frame([make_run([make_record("cpu", 10), make_record("cuda", 2)])])
    (pair,) = speedups(frame).to_dict("records")
    assert pair["speedup"] == pytest.approx(5)
    assert pair["device"] == "cuda"


def test_no_speedup_without_a_comparable_pair(make_run, make_record):
    only_gpu = make_run([make_record("cuda", 2)])
    failed_gpu = make_run([make_record("cpu", 10), make_record("cuda") | FAILURE])
    other_case = make_run([make_record("cpu", 10), make_record("cuda", 2, params=batch(16))])
    for run in (only_gpu, failed_gpu, other_case):
        assert speedups(results_frame([run])).empty


def test_results_from_different_runs_are_never_paired(make_run, make_record):
    frame = results_frame([
        make_run([make_record("cpu", 10)], "laptop"),
        make_run([make_record("cuda", 2)], "colab"),
    ])
    assert speedups(frame).empty


def test_noisy_pairs_are_flagged(make_run, make_record):
    frame = results_frame([make_run([make_record("cpu", 10, cv=0.5), make_record("mps", 2)])])
    assert speedups(frame)["noisy"].tolist() == [True]


def test_batch_scaling_finds_the_efficient_batch(make_run, make_record):
    # throughput: 100, 950 and 1000 samples/s
    frame = results_frame([make_run([
        make_record(params=batch(1), median_ms=10),
        make_record(params=batch(19), median_ms=20),
        make_record(params=batch(100), median_ms=100),
    ])])
    (row,) = batch_scaling(frame).to_dict("records")
    assert (row["efficient_batch"], row["best_batch"]) == (19, 100)
    assert row["latency_at_best_ms"] / row["latency_at_efficient_ms"] == pytest.approx(5)


def test_batch_scaling_needs_more_than_one_size(make_run, make_record):
    assert batch_scaling(results_frame([make_run([make_record()])])).empty


def test_precision_pairs_match_on_everything_else(make_run, make_record):
    frame = results_frame([make_run([
        make_record("mps", 12),
        make_record("mps", 8, params=batch(8, "float16")),
        make_record("cpu", 99),
    ])])
    (row,) = precision_effect(frame).to_dict("records")
    assert row["device"] == "mps"
    assert row["float16_speedup"] == pytest.approx(1.5)


def test_failures_keep_their_reason(make_run, make_record):
    frame = results_frame([make_run([make_record(), make_record("cuda") | FAILURE])])
    (row,) = unsuccessful(frame).to_dict("records")
    assert (row["device"], row["error_message"]) == ("cuda", "out of memory")


def test_findings_report_both_wins_and_losses(make_run, make_record):
    run = make_run([
        make_record("cpu", 1, params=batch(1)), make_record("mps", 4, params=batch(1)),
        make_record("cpu", 90, params=batch(64)), make_record("mps", 30, params=batch(64)),
    ])
    text = " ".join(findings(results_frame([run])))
    assert "faster than the CPU in 1 of 2 comparable cases, slower in 1" in text
    assert "3.0× the CPU" in text
    assert "CPU was 4.0× faster" in text


def test_analysis_handles_runs_with_nothing_completed(make_run, make_record):
    for results in ([], [make_record("cuda") | FAILURE]):
        run = make_run(results)
        frame = results_frame([run])
        assert speedups(frame).empty
        assert batch_scaling(frame).empty
        assert precision_effect(frame).empty
        assert findings(frame) == []
        assert "no speedup is reported" in render_report(run)
