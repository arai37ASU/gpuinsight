"""Save and load runs.

Each run gets its own folder with run.json (everything, including raw samples) and
results.csv (one flat row per case and device). Existing runs are never overwritten.
"""

import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from gpuinsight.benchmarks.config import WORKLOAD_PARAMS
from gpuinsight.benchmarks.runner import GPU_FIELDS, TIMING_FIELDS

DEFAULT_RUNS_DIR = Path("data/runs")
PARAM_NAMES = tuple(dict.fromkeys(name for rules in WORKLOAD_PARAMS.values() for name in rules))
COLUMNS = (
    "run_id", "started_at", "config_name", "case_key", "workload", *PARAM_NAMES, "iterations",
    "device", "device_name", "status", "error_type", "error_message",
    *TIMING_FIELDS, "throughput", "throughput_unit", *GPU_FIELDS,
)
NUMERIC_COLUMNS = (
    "size", "elements", "batch_size", "iterations", *TIMING_FIELDS, "throughput", *GPU_FIELDS,
)


def new_run_id(config_name: str, now: datetime | None = None) -> str:
    now = now or datetime.now(UTC)
    safe_name = "".join(c if c.isalnum() else "-" for c in config_name.lower())
    return f"{now:%Y%m%dT%H%M%SZ}-{safe_name}-{uuid.uuid4().hex[:6]}"


def results_frame(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for run in runs:
        shared = {
            "run_id": run["run_id"],
            "started_at": run["started_at"],
            "config_name": run["config"]["name"],
        }
        for result in run["results"]:
            rows.append({**shared, **result["params"], **result})
    frame = pd.DataFrame(rows).reindex(columns=list(COLUMNS))
    for name in NUMERIC_COLUMNS:
        frame[name] = pd.to_numeric(frame[name])
    frame["started_at"] = pd.to_datetime(frame["started_at"], utc=True)
    return frame


def _replace_file(path: Path, text: str) -> None:
    """Write to a temporary file and rename it, so a crash never leaves half a file."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    os.replace(temporary, path)


def save_run(run: dict, runs_dir: Path) -> Path:
    folder = runs_dir / run["run_id"]
    folder.mkdir(parents=True, exist_ok=True)
    # allow_nan=False: NaN is not valid JSON, and a missing value should be null with a reason
    _replace_file(folder / "run.json", json.dumps(run, indent=2, allow_nan=False) + "\n")
    _replace_file(folder / "results.csv", results_frame([run]).to_csv(index=False))
    return folder


def load_runs(runs_dir: Path) -> tuple[list[dict], list[str]]:
    """Load every readable run, oldest first, plus a message for each one that was skipped."""
    runs, problems = [], []
    for path in sorted(runs_dir.glob("*/run.json")):
        try:
            run = json.loads(path.read_text())
            results_frame([run])  # fails here if required parts are missing
            run["environment"]["processor"]
            runs.append(run)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            problems.append(f"{path.parent.name}: {type(error).__name__}: {error}")
    return sorted(runs, key=lambda run: run["started_at"]), problems
