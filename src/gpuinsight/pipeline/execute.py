"""Run a whole config: detect hardware, run every case, validate and save."""

from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from gpuinsight.benchmarks.config import BenchmarkConfig
from gpuinsight.benchmarks.runner import run_case
from gpuinsight.monitoring.environment import collect_environment
from gpuinsight.pipeline.storage import new_run_id, save_run
from gpuinsight.pipeline.validation import validated


def timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def execute(
    config: BenchmarkConfig, runs_dir: Path, report: Callable[[dict], None] = lambda record: None
) -> dict:
    environment = collect_environment()
    run = {
        "run_id": new_run_id(config.name),
        "started_at": timestamp(),
        "finished_at": None,
        "status": "running",
        "environment": environment,
        "config": asdict(config),
        "results": [],
    }
    save_run(run, runs_dir)
    try:
        for case in config.cases:
            # Devices run back to back for each case, so slow drift in machine
            # load or temperature affects both sides of a comparison alike.
            for device in config.devices:
                if case.gpu_only and device == "cpu":
                    continue
                record = validated(run_case(case, device, config, environment), config.repeats)
                run["results"].append(record)
                save_run(run, runs_dir)  # finished work survives a crash later on
                report(record)
        run["status"] = "completed"
    except KeyboardInterrupt:
        run["status"] = "interrupted"
    run["finished_at"] = timestamp()
    save_run(run, runs_dir)
    return run
