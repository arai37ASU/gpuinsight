"""Command line: env, run and report."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from gpuinsight.analytics.report import render_report
from gpuinsight.benchmarks.config import ConfigError, load_config
from gpuinsight.monitoring.environment import DEVICE_TYPES, collect_environment
from gpuinsight.pipeline.execute import execute
from gpuinsight.pipeline.storage import DEFAULT_RUNS_DIR, load_runs


def print_record(record: dict) -> None:
    settings = " ".join(f"{name}={value}" for name, value in record["params"].items())
    line = f"{record['status']:<10}{record['device']:<6}{record['workload']:<11}{settings:<45}"
    if record["status"] == "completed":
        line += f"{record['median_ms']:>11.3f} ms {record['throughput']:>12,.1f} "
        line += record["throughput_unit"]
    else:
        line += f"{record['error_type']}: {record['error_message']}"
    print(line, flush=True)


def command_run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if args.device:
        config = replace(config, devices=list(dict.fromkeys(args.device)))
    print(f"{config.name}: {len(config.cases)} cases on {', '.join(config.devices)}")
    run = execute(config, args.runs_dir, print_record)
    statuses = [record["status"] for record in run["results"]]
    print(
        f"\nRun {run['status']}: "
        + ", ".join(f"{statuses.count(s)} {s}" for s in ("completed", "failed", "skipped"))
    )
    print(f"Saved to {args.runs_dir / run['run_id']}")
    # Individual failures are recorded results. Only a run with nothing usable is an error.
    return 0 if run["status"] == "completed" and "completed" in statuses else 1


def command_report(args: argparse.Namespace) -> int:
    runs, problems = load_runs(args.runs_dir)
    for problem in problems:
        print(f"Skipped unreadable run {problem}", file=sys.stderr)
    if args.run:
        runs = [run for run in runs if run["run_id"] == args.run]
    if not runs:
        print("No matching run found.", file=sys.stderr)
        return 1
    run = runs[-1]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / f"{run['run_id']}.md"
    path.write_text(render_report(run))
    print(f"Wrote {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gpuinsight", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("env", help="show detected hardware and software")

    run = commands.add_parser("run", help="run the benchmarks in a config file")
    run.add_argument("--config", type=Path, default=Path("config/quick.yaml"))
    run.add_argument("--device", action="append", choices=DEVICE_TYPES, help="repeatable")
    run.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)

    report = commands.add_parser("report", help="write a Markdown report for a run")
    report.add_argument("--run", help="run ID, default is the most recent")
    report.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    report.add_argument("--output-dir", type=Path, default=Path("outputs"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "env":
        print(json.dumps(collect_environment(), indent=2))
        return 0
    try:
        return command_run(args) if args.command == "run" else command_report(args)
    except ConfigError as error:
        print(f"Config error: {error}", file=sys.stderr)
        return 2
