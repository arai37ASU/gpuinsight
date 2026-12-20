"""GPUInsight dashboard. Run with: streamlit run dashboard/app.py"""

import os
from pathlib import Path

import pandas as pd
import streamlit as st
from charts import crossover_panels, history_chart, scaling_chart, tradeoff_chart

from gpuinsight.analytics.analysis import (
    DEVICE_LABELS,
    batch_scaling,
    completed,
    describe_case,
    findings,
    precision_effect,
    speedups,
    unsuccessful,
)
from gpuinsight.pipeline.storage import load_runs, results_frame

RUNS_DIR = Path(
    os.environ.get("GPUINSIGHT_RUNS_DIR", Path(__file__).resolve().parents[1] / "data" / "runs")
)
WORKLOAD_LABELS = {
    "matmul": "Matrix multiplication",
    "tensor_ops": "Tensor operations",
    "inference": "Inference",
    "training": "Training",
}
STYLE = """
<style>
.block-container {max-width: 1180px; padding-top: 2.2rem; padding-bottom: 4rem;}
h1 {font-size: 1.5rem !important; font-weight: 600 !important; letter-spacing: -0.01em;
    padding: 1.55rem 0 0 !important;}
h3 {font-size: 1.02rem !important; font-weight: 600 !important;
    padding: 1.1rem 0 0 !important;}
.note {color: #5f666e; font-size: 0.88rem; line-height: 1.45; max-width: 46rem; margin: 0;}
.spec {display: flex; flex-wrap: wrap; gap: 0.3rem 2.4rem; border-top: 2px solid #16191d;
       padding: 0.6rem 0 0.2rem; font-size: 0.88rem;}
.spec span span {color: #5f666e; margin-right: 0.4rem;}
.findings {border-top: 1px solid #d5d9dd; margin-top: 0.3rem;}
.findings p {margin: 0; padding: 0.55rem 0; border-bottom: 1px solid #eceef0;
             font-size: 0.92rem; line-height: 1.45;}
.scroll {overflow-x: auto;}
.ruled {border-collapse: collapse; width: 100%; font-size: 0.88rem;
        font-variant-numeric: tabular-nums;}
.ruled th, .ruled td {border: 0 !important; text-align: left; padding: 0.42rem 1.2rem 0.42rem 0;
                      vertical-align: top; white-space: nowrap;}
.ruled th:last-child, .ruled td:last-child {padding-right: 0;}
.ruled .wrap {white-space: normal; min-width: 14rem;}
.ruled th {color: #5f666e; font-weight: 500; border-bottom: 1px solid #16191d !important;}
.ruled td {border-bottom: 1px solid #eceef0 !important;}
.ruled .n {text-align: right;}
@media (max-width: 800px) {
    h1 {padding-top: 0 !important;}
    .st-key-crossover {overflow-x: auto;}
    .st-key-crossover > div {min-width: 760px;}
}
</style>
"""


def escape(text) -> str:
    """Run files may come from another machine, so their text is not trusted as HTML."""
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def note(text: str) -> None:
    st.html(f'<p class="note">{escape(text)}</p>')


def table(
    columns: dict[str, list], numeric: set[str] = frozenset(), wrap: set[str] = frozenset()
) -> None:
    """A plain ruled table for short results. Numeric columns are right-aligned."""
    css = {name: ' class="n"' if name in numeric else ' class="wrap"' if name in wrap else ""
           for name in columns}
    head = "".join(f"<th{css[name]}>{escape(name)}</th>" for name in columns)
    body = "".join(
        "<tr>" + "".join(
            f"<td{css[name]}>{escape(value)}</td>" for name, value in zip(columns, row, strict=True)
        ) + "</tr>"
        for row in zip(*columns.values(), strict=True)
    )
    st.html(f'<div class="scroll"><table class="ruled"><thead><tr>{head}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


def show(figure, key: str) -> None:
    st.plotly_chart(figure, width="stretch", theme=None, key=key, config={"displayModeBar": False})


def fixed(values, decimals: int) -> list[str]:
    return [f"{value:,.{decimals}f}" for value in values]


def run_label(run: dict) -> str:
    started = pd.Timestamp(run["started_at"]).strftime("%d %b %Y %H:%M:%S")
    return f"{started} UTC, {run['config']['name']}, {run['environment']['processor']}"


def default_run(runs: list[dict]) -> int:
    """Open on the run with the most completed results. runs is newest first, so ties go to new."""
    counts = [sum(r["status"] == "completed" for r in run["results"]) for run in runs]
    return counts.index(max(counts))


def gpu_name(environment: dict) -> str:
    return (environment["cuda"] or environment["mps"] or {}).get("name", "none detected")


def machine_line(run: dict) -> None:
    environment, cuda = run["environment"], run["environment"]["cuda"]
    gpu = gpu_name(environment) + (f", {cuda['memory_gb']:g} GB" if cuda else "")
    items = {
        "Processor": f"{environment['processor']}, {environment['system_memory_gb']:g} GB",
        "GPU": gpu,
        "CUDA": cuda["cuda_version"] if cuda else "not available",
        "PyTorch": environment["torch_version"],
        "Python": environment["python_version"],
        "System": environment["operating_system"],
    }
    cells = "".join(f"<span><span>{escape(k)}</span>{escape(v)}</span>" for k, v in items.items())
    st.html(f'<div class="spec">{cells}</div>')


def overview_tab(run: dict, frame: pd.DataFrame) -> None:
    pairs = speedups(frame)
    st.subheader("Where the GPU starts to win")
    if pairs.empty:
        note("No case completed on both the CPU and a GPU in this selection, so there is no "
             "speedup to show.")
    else:
        note("GPU speed relative to the CPU as the work gets larger, on a log scale. In the shaded "
             "area the CPU is faster. Hollow points varied by more than 15% between repeats. The "
             "horizontal axis is matrix size, number of elements or batch size.")
        with st.container(key="crossover"):
            show(crossover_panels(pairs), "crossover-chart")

    notes = findings(frame)
    if notes:
        st.subheader("What this run shows")
        st.html('<div class="findings">' + "".join(f"<p>{escape(n)}</p>" for n in notes) + "</div>")

    done = completed(frame)
    matmul = done[done["workload"] == "matmul"]
    if matmul["size"].nunique() > 1:
        left, right = st.columns(2, gap="large")
        with left:
            st.subheader("Matrix multiply: time")
            show(scaling_chart(matmul, "size", "median_ms", "Matrix size", "ms (log scale)",
                               log_y=True), "matmul-time")
        with right:
            st.subheader("Matrix multiply: throughput")
            show(scaling_chart(matmul, "size", "throughput", "Matrix size", "GFLOP/s"),
                 "matmul-throughput")

    precision = precision_effect(frame)
    if not precision.empty:
        st.subheader("What half precision gains")
        table({
            "Case": precision["case"],
            "Device": precision["device"].map(DEVICE_LABELS),
            "float32, ms": fixed(precision["float32_ms"], 3),
            "float16, ms": fixed(precision["float16_ms"], 3),
            "Speedup": [f"{value:.2f}×" for value in precision["float16_speedup"]],
        }, numeric={"float32, ms", "float16, ms", "Speedup"})


def batch_tab(frame: pd.DataFrame) -> None:
    done = completed(frame)
    models = done[done["workload"].isin(["inference", "training"])]
    if models.empty:
        note("No inference or training results match the filters.")
        return
    options = list(models[["model", "workload"]].drop_duplicates().itertuples(index=False))
    options.sort(key=lambda o: (o.model != "cnn", o.workload))
    choice = st.radio("Model workload", options, horizontal=True, label_visibility="collapsed",
                      format_func=lambda o: f"{o.model.upper()} {o.workload}")
    chosen = models[(models["model"] == choice.model) & (models["workload"] == choice.workload)]
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Throughput by batch size")
        show(scaling_chart(chosen, "batch_size", "throughput", "Batch size", "Samples per second"),
             "batch-throughput")
    with right:
        st.subheader("What that throughput costs in waiting time")
        show(tradeoff_chart(chosen), "tradeoff")
    note("Both charts use the same colours. On the right, the numbers beside the points are batch "
         "sizes. Where a line flattens, a larger batch adds waiting time for little extra "
         "throughput.")

    scaling = batch_scaling(chosen)
    if not scaling.empty:
        scaling = scaling.sort_values(["device", "dtype"], ascending=[True, False])
        st.subheader("Smallest batch that reaches 90% of peak throughput")
        columns = {
            "Device": scaling["device"].map(DEVICE_LABELS),
            "Precision": scaling["dtype"].fillna("float32"),
            "Batch": scaling["efficient_batch"],
            "Samples/s": fixed(scaling["efficient_throughput"], 0),
            "ms per batch": fixed(scaling["latency_at_efficient_ms"], 2),
            "Peak batch": scaling["best_batch"],
            "Peak samples/s": fixed(scaling["best_throughput"], 0),
            "Peak ms per batch": fixed(scaling["latency_at_best_ms"], 2),
        }
        table(columns, numeric=set(columns) - {"Device", "Precision"})


def memory_tab(frame: pd.DataFrame) -> None:
    gpu = completed(frame)
    gpu = gpu[gpu["device"] != "cpu"]
    if gpu.empty:
        note("No completed GPU results match the filters. GPU memory is not tracked for CPU runs.")
        return
    if gpu["peak_memory_mb"].notna().any():
        column, title = "peak_memory_mb", "Peak allocated memory"
        text = "The most memory PyTorch had allocated at any point during the case."
    else:
        column, title = "allocated_memory_mb", "Memory held by live tensors"
        text = ("Read right after the timed runs, so temporary buffers are left out. Peak memory "
                "is unavailable here because PyTorch only tracks it on CUDA.")
    st.subheader(title)
    note(text)
    matmul = gpu[gpu["workload"] == "matmul"]
    training = gpu[(gpu["workload"] == "training") & (gpu["model"] == "cnn")]
    left, right = st.columns(2, gap="large")
    for place, rows, x, label in (
        (left, matmul, "size", "Matrix size"),
        (right, training, "batch_size", "CNN training batch size"),
    ):
        if rows[column].notna().any():
            with place:
                show(scaling_chart(rows, x, column, label, "MB"), f"memory-{x}")

    st.subheader("GPU utilization")
    used = gpu.dropna(subset=["gpu_utilization_pct"])
    if used.empty:
        note("Unavailable for this run. Utilization is read from NVIDIA's driver (NVML), and "
             "PyTorch has no equivalent for Apple GPUs.")
        return
    note("Share of time the GPU was busy at all. It does not say how much of its capacity was "
         "used, so read it next to throughput.")
    table({
        "Case": [describe_case(row) for _, row in used.iterrows()],
        "Utilization": [f"{value:.0f}%" for value in used["gpu_utilization_pct"]],
        "Throughput": fixed(used["throughput"], 1),
        "Unit": used["throughput_unit"],
    }, numeric={"Utilization", "Throughput"})


def history_tab(runs: list[dict], everything: pd.DataFrame) -> None:
    done = completed(everything)
    st.subheader("One case across runs")
    if done.empty:
        note("No completed measurements match the filters.")
    else:
        names = {row["case_key"]: describe_case(row) for _, row in done.iterrows()}
        keys = list(names)
        usual = [key for key in keys if "size=1024|" in key and "float32" in key]
        key = st.selectbox("Case", keys, format_func=names.get, width=420,
                           index=keys.index(usual[0]) if usual else 0)
        show(history_chart(done[done["case_key"] == key]), "history")
        note("Points are medians. Bars run from the fastest repeat to the 95th percentile.")
    st.subheader("All runs")
    counts = {
        status: [sum(r["status"] == status for r in run["results"]) for run in runs]
        for status in ("completed", "failed", "skipped")
    }
    table({
        "Started (UTC)": [pd.Timestamp(run["started_at"]).strftime("%Y-%m-%d %H:%M")
                          for run in runs],
        "Config": [run["config"]["name"] for run in runs],
        "Processor": [run["environment"]["processor"] for run in runs],
        "GPU": [gpu_name(run["environment"]) for run in runs],
        "Status": [run["status"] for run in runs],
        "Completed": counts["completed"], "Failed": counts["failed"], "Skipped": counts["skipped"],
    }, numeric={"Completed", "Failed", "Skipped"})


def results_tab(run: dict, frame: pd.DataFrame) -> None:
    config = run["config"]
    done = completed(frame)
    st.subheader("Every completed measurement")
    if done.empty:
        note("No completed measurements match the filters.")
        return
    note(f"{config['repeats']} timed repeats per case after {config['warmup']} warm-up rounds, "
         f"random seed {config['seed']}. Variation is the standard deviation divided by the mean.")
    rows = pd.DataFrame({
        "Case": [describe_case(row) for _, row in done.iterrows()],
        "Device": done["device"].map(DEVICE_LABELS),
        "Median, ms": done["median_ms"],
        "p95, ms": done["p95_ms"],
        "Variation": done["cv"] * 100,
        "Throughput": done["throughput"],
        "Unit": done["throughput_unit"],
        "Peak MB": done["peak_memory_mb"],
        "Allocated MB": done["allocated_memory_mb"],
        "Utilization": done["gpu_utilization_pct"],
    }).dropna(axis="columns", how="all")
    number = st.column_config.NumberColumn
    st.dataframe(rows, hide_index=True, width="stretch", height=560,
                 placeholder="unavailable", column_config={
        "Case": st.column_config.TextColumn(width=290),
        "Median, ms": number(format="%.3f"), "p95, ms": number(format="%.3f"),
        "Variation": number(format="%.0f%%"), "Throughput": number(format="%,.1f"),
        "Peak MB": number(format="%,.1f"), "Allocated MB": number(format="%,.1f"),
        "Utilization": number(format="%.0f%%"),
    })


def failures_tab(everything: pd.DataFrame) -> None:
    rows = unsuccessful(everything)
    started = everything.drop_duplicates("run_id").set_index("run_id")["started_at"]
    started = started.dt.strftime("%Y-%m-%d %H:%M")
    st.subheader("Failed and skipped cases, all runs")
    if rows.empty:
        note("Nothing failed or was skipped in this selection.")
        return
    note("Failed: attempted, or refused because it could not fit in memory. Skipped: the requested "
         "device does not exist on that machine.")
    table({
        "Status": rows["status"],
        "Case": rows["case"],
        "Device": rows["device"].map(DEVICE_LABELS),
        "Error": rows["error_type"],
        "Reason": rows["error_message"],
        "Run started (UTC)": rows["run_id"].map(started),
    }, wrap={"Reason"})


def main() -> None:
    st.set_page_config(page_title="GPUInsight", layout="wide")
    st.html(STYLE)
    runs, problems = load_runs(RUNS_DIR)
    if not runs:
        st.title("GPUInsight")
        note("No benchmark runs yet. Create one with: gpuinsight run --config config/quick.yaml")
        return
    runs = runs[::-1]
    everything = results_frame(runs)

    title, run_column, workload_column, device_column = st.columns([1.5, 2.6, 1.6, 1.4])
    title.title("GPUInsight", anchor=False)
    run = run_column.selectbox("Run", runs, index=default_run(runs), format_func=run_label)
    workloads = workload_column.multiselect(
        "Workload", [w for w in WORKLOAD_LABELS if w in set(everything["workload"])],
        format_func=WORKLOAD_LABELS.get, placeholder="All")
    devices = device_column.multiselect(
        "Device", [d for d in DEVICE_LABELS if d in set(everything["device"])],
        format_func=DEVICE_LABELS.get, placeholder="All")
    for problem in problems:
        st.warning(f"Could not read run {problem}")
    if workloads:
        everything = everything[everything["workload"].isin(workloads)]
    if devices:
        everything = everything[everything["device"].isin(devices)]
    frame = everything[everything["run_id"] == run["run_id"]]

    machine_line(run)
    overview, batch, memory, history, results, failures = st.tabs(
        ["Overview", "Batch size", "Memory and utilization", "History", "Results", "Failures"])
    with overview:
        overview_tab(run, frame)
    with batch:
        batch_tab(frame)
    with memory:
        memory_tab(frame)
    with history:
        history_tab(runs, everything)
    with results:
        results_tab(run, frame)
    with failures:
        failures_tab(everything)


main()
