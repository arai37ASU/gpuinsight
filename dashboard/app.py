"""GPUInsight dashboard. Run with: streamlit run dashboard/app.py"""

import os
from pathlib import Path

import pandas as pd
import streamlit as st
from charts import history_chart, scaling_chart, speedup_chart, tradeoff_chart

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
.block-container {max-width: 1240px; padding-top: 2.5rem;}
h1 {font-size: 1.6rem !important; padding: 0 !important;}
h3 {font-size: 1.05rem !important; padding: 1.2rem 0 0.2rem !important;}
.facts {display: grid; grid-template-columns: repeat(var(--columns), 1fr);
        border-top: 1px solid #c2c2c2; border-bottom: 1px solid #e7e7e7; margin: 0.4rem 0 1rem;
        padding: 0 !important;}
@media (max-width: 800px) {.facts {grid-template-columns: repeat(2, 1fr);}}
.facts div {padding: 0.6rem 0.8rem 0.6rem 0;}
.facts dt {margin: 0 !important; padding: 0 !important; color: #666; font-size: 0.8rem;
           font-weight: 400;}
.facts dd {margin: 0 !important; padding: 0 !important; font-size: 0.95rem; font-weight: 600;}
</style>
"""


def escape(text) -> str:
    """Run files may come from another machine, so their text is not trusted as HTML."""
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def facts(items: dict, columns: int) -> None:
    cells = "".join(
        f"<div><dt>{escape(k)}</dt><dd>{escape(v)}</dd></div>" for k, v in items.items()
    )
    st.html(f'<dl class="facts" style="--columns: {columns}">{cells}</dl>')


def show_chart(figure, data: pd.DataFrame, key: str) -> None:
    st.plotly_chart(figure, width="stretch", theme=None, key=key, config={"displaylogo": False})
    with st.expander("Show the numbers"):
        st.dataframe(data, hide_index=True, width="stretch")


def run_label(run: dict) -> str:
    started = pd.Timestamp(run["started_at"]).strftime("%d %b %Y, %H:%M:%S")
    return f"{started} UTC · {run['config']['name']} · {run['environment']['processor']}"


def default_run(runs: list[dict]) -> int:
    """Open on the run with the most completed results. runs is newest first, so ties go to new."""
    counts = [sum(r["status"] == "completed" for r in run["results"]) for run in runs]
    return counts.index(max(counts))


def environment_section(run: dict) -> None:
    environment = run["environment"]
    cuda, mps = environment["cuda"], environment["mps"]
    if cuda:
        gpu, memory = cuda["name"], f"{cuda['memory_gb']:g} GB"
    elif mps:
        gpu, memory = mps["name"], "Shared with system"
    else:
        gpu, memory = "None detected", "Unavailable"
    facts({
        "Processor": environment["processor"],
        "System memory": f"{environment['system_memory_gb']:g} GB",
        "GPU": gpu,
        "GPU memory": memory,
        "CUDA": cuda["cuda_version"] if cuda else "Not available",
        "PyTorch": environment["torch_version"],
        "Python": environment["python_version"],
        "Operating system": environment["operating_system"],
    }, columns=4)


def summary_tab(run: dict, frame: pd.DataFrame) -> None:
    counts = frame["status"].value_counts()
    facts({
        "Run status": run["status"].capitalize(),
        "Completed": counts.get("completed", 0),
        "Failed": counts.get("failed", 0),
        "Skipped": counts.get("skipped", 0),
        "Repeats per case": run["config"]["repeats"],
        "Warm-up rounds": run["config"]["warmup"],
        "Random seed": run["config"]["seed"],
    }, columns=7)
    st.subheader("Findings")
    notes = findings(frame)
    st.markdown("\n".join(f"- {note}" for note in notes) or "Nothing to compare in this selection.")

    done = completed(frame)
    st.subheader("Results")
    if done.empty:
        st.info("No completed measurements match the filters.")
        return
    table = pd.DataFrame({
        "Case": [describe_case(row) for _, row in done.iterrows()],
        "Device": done["device"].map(DEVICE_LABELS),
        "Median ms": done["median_ms"],
        "p95 ms": done["p95_ms"],
        "Variation": done["cv"] * 100,
        "Throughput": done["throughput"],
        "Unit": done["throughput_unit"],
    })
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Median ms": st.column_config.NumberColumn(format="%.3f"),
        "p95 ms": st.column_config.NumberColumn(format="%.3f"),
        "Variation": st.column_config.NumberColumn(
            format="%.0f%%", help="Standard deviation divided by the mean, across repeats"),
        "Throughput": st.column_config.NumberColumn(format="%,.1f"),
    })


def comparison_tab(frame: pd.DataFrame) -> None:
    pairs = speedups(frame)
    st.subheader("Speed relative to the CPU")
    if pairs.empty:
        st.info("No case completed on both the CPU and a GPU in this selection, "
                "so there is no speedup to show.")
    else:
        st.caption("Right of the line, the GPU was faster. Hollow markers are noisy: one side "
                   "varied by more than 15% between repeats.")
        show_chart(speedup_chart(pairs), pairs.drop(columns=["run_id", "case_key"]), "speedup")

    done = completed(frame)
    matmul = done[done["workload"] == "matmul"]
    if not matmul.empty:
        st.subheader("Matrix multiplication by size")
        columns = ["size", "dtype", "device", "median_ms", "throughput"]
        left, right = st.columns(2)
        with left:
            show_chart(scaling_chart(matmul, "size", "median_ms", "Matrix size",
                                     "Median time, ms (log scale)", log_y=True),
                       matmul[columns], "matmul-time")
        with right:
            show_chart(scaling_chart(matmul, "size", "throughput", "Matrix size", "GFLOP/s"),
                       matmul[columns], "matmul-throughput")

    precision = precision_effect(frame)
    if not precision.empty:
        st.subheader("Effect of half precision")
        st.caption("float32 time divided by float16 time. Above 1 means half precision was faster.")
        table = precision.drop(columns="run_id")
        table["device"] = table["device"].map(DEVICE_LABELS)
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "case": "Case", "device": "Device",
            "float32_ms": st.column_config.NumberColumn("float32 ms", format="%.3f"),
            "float16_ms": st.column_config.NumberColumn("float16 ms", format="%.3f"),
            "float16_speedup": st.column_config.NumberColumn("Speedup", format="%.2f×"),
        })


def batch_tab(frame: pd.DataFrame) -> None:
    done = completed(frame)
    models = done[done["workload"].isin(["inference", "training"])]
    if models.empty:
        st.info("No inference or training results match the filters.")
        return
    options = list(models[["model", "workload"]].drop_duplicates().itertuples(index=False))
    options.sort(key=lambda o: (o.model != "cnn", o.workload))
    choice = st.selectbox("Model workload", options,
                          format_func=lambda o: f"{o.model.upper()} {o.workload}")
    chosen = models[(models["model"] == choice.model) & (models["workload"] == choice.workload)]
    columns = ["batch_size", "dtype", "device", "median_ms", "p95_ms", "throughput"]
    left, right = st.columns(2)
    with left:
        st.subheader("Throughput")
        show_chart(scaling_chart(chosen, "batch_size", "throughput", "Batch size",
                                 "Samples per second"), chosen[columns], "batch-throughput")
    with right:
        st.subheader("Time per batch")
        show_chart(scaling_chart(chosen, "batch_size", "median_ms", "Batch size",
                                 "Median time, ms (log scale)", log_y=True),
                   chosen[columns], "batch-latency")

    st.subheader("What extra throughput costs in latency")
    st.caption("Each point is a batch size. Where a line flattens, larger batches add waiting "
               "time for little extra throughput.")
    show_chart(tradeoff_chart(chosen), chosen[columns], "tradeoff")

    scaling = batch_scaling(chosen)
    if not scaling.empty:
        st.subheader("Smallest batch that reaches 90% of peak throughput")
        table = scaling.drop(columns=["run_id", "workload", "model"])
        table["device"] = table["device"].map(DEVICE_LABELS)
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "dtype": "Precision", "device": "Device", "efficient_batch": "Efficient batch",
            "best_batch": "Peak batch",
            "best_throughput": st.column_config.NumberColumn("Peak samples/s", format="%,.0f"),
            "efficient_throughput": st.column_config.NumberColumn(
                "Samples/s at efficient batch", format="%,.0f"),
            "latency_at_efficient_ms": st.column_config.NumberColumn(
                "ms at efficient batch", format="%.2f"),
            "latency_at_best_ms": st.column_config.NumberColumn("ms at peak", format="%.2f"),
        })


def memory_tab(frame: pd.DataFrame) -> None:
    gpu = completed(frame)
    gpu = gpu[gpu["device"] != "cpu"]
    if gpu.empty:
        st.info("No completed GPU results match the filters. GPU memory is not tracked for CPU "
                "runs.")
        return
    measures = {"allocated_memory_mb": "Memory held by live tensors"}
    if gpu["peak_memory_mb"].notna().any():
        measures = {"peak_memory_mb": "Peak allocated memory", **measures}
    else:
        st.caption("Peak memory is unavailable for this run: PyTorch only tracks it on CUDA. The "
                   "charts show memory held by live tensors right after the timed runs, which "
                   "leaves out temporary buffers.")
    for column, title in measures.items():
        st.subheader(title)
        left, right = st.columns(2)
        matmul = gpu[gpu["workload"] == "matmul"]
        training = gpu[(gpu["workload"] == "training") & (gpu["model"] == "cnn")]
        for place, rows, x, label in (
            (left, matmul, "size", "Matrix size"),
            (right, training, "batch_size", "CNN training batch size"),
        ):
            if not rows.empty:
                with place:
                    show_chart(scaling_chart(rows, x, column, label, "MB"),
                               rows[[x, "dtype", "device", column]], f"{column}-{x}")

    st.subheader("GPU utilization")
    used = gpu.dropna(subset=["gpu_utilization_pct"])
    if used.empty:
        st.info("Unavailable for this run. Utilization is read from NVIDIA's driver (NVML) and "
                "has no equivalent in PyTorch for Apple GPUs.")
    else:
        st.dataframe(pd.DataFrame({
            "Case": [describe_case(row) for _, row in used.iterrows()],
            "Average utilization": used["gpu_utilization_pct"],
            "Throughput": used["throughput"],
            "Unit": used["throughput_unit"],
        }), hide_index=True, width="stretch", column_config={
            "Average utilization": st.column_config.ProgressColumn(
                min_value=0, max_value=100, format="%.0f%%"),
            "Throughput": st.column_config.NumberColumn(format="%,.1f"),
        })


def history_tab(runs: list[dict], everything: pd.DataFrame) -> None:
    done = completed(everything)
    st.subheader("One case across runs")
    if done.empty:
        st.info("No completed measurements match the filters.")
    else:
        names = {row["case_key"]: describe_case(row) for _, row in done.iterrows()}
        keys = list(names)
        largest = [key for key in keys if "size=1024|" in key and "float32" in key]
        key = st.selectbox("Case", keys, format_func=names.get,
                           index=keys.index(largest[0]) if largest else 0)
        chosen = done[done["case_key"] == key]
        st.caption("Bars run from the fastest repeat to the 95th percentile.")
        show_chart(history_chart(chosen),
                   chosen[["started_at", "run_id", "device_name", "median_ms", "p95_ms"]],
                   "history")
    st.subheader("All runs")
    st.dataframe(pd.DataFrame([{
        "Started (UTC)": pd.Timestamp(run["started_at"]).strftime("%Y-%m-%d %H:%M"),
        "Config": run["config"]["name"],
        "Processor": run["environment"]["processor"],
        "GPU": (run["environment"]["cuda"] or run["environment"]["mps"] or {}).get("name", "None"),
        "Status": run["status"],
        "Completed": sum(r["status"] == "completed" for r in run["results"]),
        "Failed": sum(r["status"] == "failed" for r in run["results"]),
        "Skipped": sum(r["status"] == "skipped" for r in run["results"]),
        "Run ID": run["run_id"],
    } for run in runs]), hide_index=True, width="stretch")


def failures_tab(everything: pd.DataFrame, run_id: str) -> None:
    scope = st.radio("Show", ["All runs", "Selected run"], horizontal=True)
    rows = unsuccessful(everything)
    if scope == "Selected run":
        rows = rows[rows["run_id"] == run_id]
    if rows.empty:
        st.info("Nothing failed or was skipped in this selection.")
        return
    st.caption("Failed means the workload was attempted or refused for lack of memory. Skipped "
               "means the requested device does not exist on that machine.")
    table = rows.assign(device=rows["device"].map(DEVICE_LABELS))
    st.dataframe(table, hide_index=True, width="stretch", column_order=[
        "status", "case", "device", "error_type", "error_message", "run_id",
    ], column_config={
        "status": "Status", "case": "Case", "device": "Device", "error_type": "Error",
        "error_message": st.column_config.TextColumn("Reason", width="large"), "run_id": "Run ID",
    })


def main() -> None:
    st.set_page_config(page_title="GPUInsight", layout="wide")
    st.html(STYLE)
    st.title("GPUInsight")
    st.caption("CPU and GPU workload benchmarks, measured on the machines listed below")

    runs, problems = load_runs(RUNS_DIR)
    for problem in problems:
        st.warning(f"Could not read run {problem}")
    if not runs:
        st.info("No benchmark runs yet. Create one with: gpuinsight run --config config/quick.yaml")
        return
    runs = runs[::-1]
    everything = results_frame(runs)

    run_column, workload_column, device_column = st.columns([2, 1.5, 1.5])
    run = run_column.selectbox("Run", runs, index=default_run(runs), format_func=run_label)
    workloads = workload_column.multiselect(
        "Workload", [w for w in WORKLOAD_LABELS if w in set(everything["workload"])],
        format_func=WORKLOAD_LABELS.get, placeholder="All workloads")
    devices = device_column.multiselect(
        "Device", [d for d in DEVICE_LABELS if d in set(everything["device"])],
        format_func=DEVICE_LABELS.get, placeholder="All devices")
    if workloads:
        everything = everything[everything["workload"].isin(workloads)]
    if devices:
        everything = everything[everything["device"].isin(devices)]
    frame = everything[everything["run_id"] == run["run_id"]]

    environment_section(run)
    tabs = st.tabs(["Summary", "CPU and GPU", "Batch size", "Memory and utilization",
                    "History", "Failures"])
    with tabs[0]:
        summary_tab(run, frame)
    with tabs[1]:
        comparison_tab(frame)
    with tabs[2]:
        batch_tab(frame)
    with tabs[3]:
        memory_tab(frame)
    with tabs[4]:
        history_tab(runs, everything)
    with tabs[5]:
        failures_tab(everything, run["run_id"])


main()
