"""Write a Markdown summary of one run."""

from gpuinsight.analytics.analysis import (
    DEVICE_LABELS,
    describe_case,
    findings,
    precision_effect,
    speedups,
    unsuccessful,
)
from gpuinsight.pipeline.storage import results_frame


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    cells = [[cell.replace("|", "\\|") for cell in row] for row in rows]
    return [
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
        *("| " + " | ".join(row) + " |" for row in cells),
        "",
    ]


def _number(value, decimals: int = 2) -> str:
    return "unavailable" if value is None or value != value else f"{value:,.{decimals}f}"


def render_report(run: dict) -> str:
    frame = results_frame([run])
    environment = run["environment"]
    cuda, mps = environment["cuda"], environment["mps"]
    gpu = cuda["name"] if cuda else mps["name"] if mps else "none"
    cuda_text = f"available, version {cuda['cuda_version']}" if cuda else "not available"
    counts = frame["status"].value_counts()

    lines = [
        f"# Benchmark report: {run['config']['name']}", "",
        f"Run `{run['run_id']}`, started {run['started_at']}, status: {run['status']}.", "",
        "## Environment", "",
        f"- Processor: {environment['processor']}, {environment['system_memory_gb']:g} GB memory",
        f"- GPU: {gpu}",
        f"- CUDA: {cuda_text}",
        f"- {environment['operating_system']}, Python {environment['python_version']}, "
        f"PyTorch {environment['torch_version']}", "",
        "## Outcome", "",
        ", ".join(f"{counts.get(s, 0)} {s}" for s in ("completed", "failed", "skipped")) + ".", "",
    ]
    notes = findings(frame)
    if notes:
        lines += ["## Findings", "", *(f"- {note}" for note in notes), ""]

    pairs = speedups(frame)
    lines += ["## CPU and GPU comparison", ""]
    if pairs.empty:
        lines += ["No case completed on both the CPU and a GPU, so no speedup is reported.", ""]
    else:
        lines += _table(
            ["Case", "GPU", "CPU ms", "GPU ms", "Speedup", "Noisy"],
            [[p["case"], DEVICE_LABELS[p["device"]], _number(p["cpu_median_ms"], 3),
              _number(p["gpu_median_ms"], 3), f"{p['speedup']:.2f}×", "yes" if p["noisy"] else ""]
             for p in pairs.to_dict("records")],
        )

    precision = precision_effect(frame)
    if not precision.empty:
        lines += ["## Half precision", ""]
        lines += _table(
            ["Case", "Device", "float32 ms", "float16 ms", "float16 speedup"],
            [[p["case"], DEVICE_LABELS[p["device"]], _number(p["float32_ms"], 3),
              _number(p["float16_ms"], 3), f"{p['float16_speedup']:.2f}×"]
             for p in precision.to_dict("records")],
        )

    done = frame[frame["status"] == "completed"]
    if len(done):
        lines += ["## All measurements", ""]
        lines += _table(
            ["Case", "Device", "Median ms", "p95 ms", "Throughput", "Peak memory MB",
             "Allocated memory MB", "GPU utilization %"],
            [[describe_case(r), DEVICE_LABELS[r["device"]], _number(r["median_ms"], 3),
              _number(r["p95_ms"], 3), f"{_number(r['throughput'], 1)} {r['throughput_unit']}",
              _number(r["peak_memory_mb"], 1), _number(r["allocated_memory_mb"], 1),
              _number(r["gpu_utilization_pct"], 0)]
             for r in done.to_dict("records")],
        )

    problems = unsuccessful(frame)
    if len(problems):
        lines += ["## Failed and skipped", ""]
        lines += _table(
            ["Case", "Device", "Status", "Reason"],
            [[p["case"], DEVICE_LABELS[p["device"]], p["status"],
              f"{p['error_type']}: {p['error_message']}"] for p in problems.to_dict("records")],
        )
    return "\n".join(lines)
