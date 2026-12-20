"""Run the whole dashboard script without a browser."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from gpuinsight.pipeline.storage import save_run

APP = str(Path(__file__).parents[1] / "dashboard" / "app.py")


@pytest.fixture
def open_dashboard(monkeypatch, tmp_path):
    def open_with(*runs):
        for run in runs:
            save_run(run, tmp_path)
        monkeypatch.setenv("GPUINSIGHT_RUNS_DIR", str(tmp_path))
        app = AppTest.from_file(APP, default_timeout=30).run()
        assert not app.exception, app.exception
        return app

    return open_with


def test_no_runs_yet(open_dashboard):
    assert "No benchmark runs yet" in open_dashboard().info[0].value


def test_cpu_only_run_shows_no_speedup(open_dashboard, make_run, make_record):
    app = open_dashboard(make_run([make_record()]))
    assert any("no speedup to show" in info.value for info in app.info)


def test_cuda_run_shows_peak_memory_and_utilization(open_dashboard, make_run, make_record):
    sizes = [{"model": "cnn", "batch_size": size, "dtype": "float32"} for size in (8, 64)]
    results = []
    for params in sizes:
        results.append(make_record("cpu", 10, workload="training", params=params))
        results.append(make_record(
            "cuda", 2, workload="training", params=params,
            peak_memory_mb=50.0, allocated_memory_mb=30.0, gpu_utilization_pct=70.0))
    app = open_dashboard(make_run(results))
    assert "Peak allocated memory" in [heading.value for heading in app.subheader]


def test_filters_and_failed_runs(open_dashboard, make_run, make_record):
    failure = {"status": "failed", "error_type": "OutOfMemoryError", "error_message": "too big",
               "median_ms": None, "throughput": None, "cv": None}
    app = open_dashboard(
        make_run([make_record("cpu"), make_record("mps", 2)], "good"),
        make_run([make_record("cuda") | failure], "bad", "2026-01-02T00:00:00+00:00"),
    )
    assert app.selectbox[0].value["run_id"] == "good"
    app.multiselect[1].select("cpu").run()
    assert not app.exception
    app.multiselect[1].select("cuda").run()
    app.selectbox[0].select_index(0).run()
    assert not app.exception
    assert any("No completed measurements" in info.value for info in app.info)
