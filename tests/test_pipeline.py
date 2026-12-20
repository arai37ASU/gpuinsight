import json
from dataclasses import replace

import pandas as pd
import pytest

from gpuinsight.benchmarks.config import parse_config
from gpuinsight.cli import main
from gpuinsight.pipeline import execute as pipeline
from gpuinsight.pipeline.storage import COLUMNS, load_runs, new_run_id, save_run
from gpuinsight.pipeline.validation import find_problems, validated


def test_a_good_record_has_no_problems(make_record):
    assert find_problems(make_record(), repeats=3) == []


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"samples_ms": [1.0]}, "expected 3 samples"),
        ({"samples_ms": [1.0, -1.0, 1.0]}, "not positive"),
        ({"median_ms": float("nan")}, "median_ms"),
        ({"throughput": None}, "throughput"),
        ({"min_ms": 50.0}, "outside the minimum"),
        ({"gpu_utilization_pct": 140}, "utilization"),
        ({"unavailable": {}}, "without a reason"),
        ({"status": "great"}, "unknown status"),
        ({"status": "failed"}, "without an error reason"),
        ({"status": "failed", "error_type": "X", "error_message": "y"}, "has measurements"),
    ],
)
def test_inconsistent_records_become_failures(make_record, changes, message):
    result = validated(make_record(**changes), repeats=3)
    assert (result["status"], result["error_type"]) == ("failed", "ValidationError")
    assert message in result["error_message"]
    assert result["median_ms"] is None


def test_run_ids_are_unique():
    assert len({new_run_id("My config!") for _ in range(50)}) == 50
    assert "my-config-" in new_run_id("My config!")


def test_run_is_exported_to_json_and_csv(small_config, tmp_path):
    run = pipeline.execute(small_config, tmp_path)
    folder = tmp_path / run["run_id"]
    assert json.loads((folder / "run.json").read_text()) == run
    assert run["status"] == "completed"
    assert run["environment"]["processor"]
    assert run["config"]["seed"] == 42

    table = pd.read_csv(folder / "results.csv")
    assert list(table.columns) == list(COLUMNS)
    assert len(table) == len(small_config.cases)
    assert table["median_ms"].tolist() == pytest.approx(
        [record["median_ms"] for record in run["results"]]
    )
    assert table["peak_memory_mb"].isna().all()
    assert not list(folder.glob("*.tmp"))


def test_rerunning_adds_a_run_and_keeps_the_old_one(small_config, tmp_path):
    config = replace(small_config, cases=small_config.cases[:1])
    first = pipeline.execute(config, tmp_path)
    before = (tmp_path / first["run_id"] / "run.json").read_bytes()
    pipeline.execute(config, tmp_path)
    assert (tmp_path / first["run_id"] / "run.json").read_bytes() == before
    runs, problems = load_runs(tmp_path)
    assert len(runs) == 2
    assert problems == []


def test_interrupted_run_keeps_finished_work(small_config, tmp_path):
    def stop_after_two(record, seen=[]):  # noqa: B006
        seen.append(record)
        if len(seen) == 2:
            raise KeyboardInterrupt

    pipeline.execute(small_config, tmp_path, stop_after_two)
    (run,), _ = load_runs(tmp_path)
    assert run["status"] == "interrupted"
    assert len(run["results"]) == 2


def test_gpu_only_cases_do_not_run_on_cpu(tmp_path):
    config = parse_config({"devices": ["cpu"], "repeats": 2, "workloads": [
        {"type": "matmul", "size": 8, "gpu_only": True}]})
    assert pipeline.execute(config, tmp_path)["results"] == []


def test_damaged_runs_are_reported_not_fatal(tmp_path, make_run, make_record):
    save_run(make_run([make_record()]), tmp_path)
    for name, content in {"cut-off": '{"run_id": ', "wrong-shape": "[]", "empty": "{}"}.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "run.json").write_text(content)
    runs, problems = load_runs(tmp_path)
    assert [run["run_id"] for run in runs] == ["run-1"]
    assert len(problems) == 3


def test_command_line(tmp_path, capsys):
    config = tmp_path / "tiny.yaml"
    config.write_text("name: tiny\nrepeats: 2\nwarmup: 0\n"
                      "workloads: [{type: matmul, size: 8}]\n")
    runs, reports = str(tmp_path / "runs"), tmp_path / "reports"
    assert main(["run", "--config", str(config), "--device", "cpu", "--runs-dir", runs]) == 0
    assert main(["report", "--runs-dir", runs, "--output-dir", str(reports)]) == 0
    (report,) = reports.glob("*.md")
    assert "no speedup is reported" in report.read_text()
    assert main(["report", "--runs-dir", runs, "--run", "absent"]) == 1
    assert main(["run", "--config", str(tmp_path / "absent.yaml")]) == 2
    assert "Config error" in capsys.readouterr().err
