"""Comparisons computed from stored results. Nothing here runs a benchmark."""

import pandas as pd

from gpuinsight.benchmarks.config import DTYPES

# Above this spread (standard deviation / mean) a result is reported as noisy.
NOISY_CV = 0.15
# Differences smaller than this are treated as a tie.
TIE_MARGIN = 0.10
SATURATION_SHARE = 0.90

DEVICE_LABELS = {"cpu": "CPU", "cuda": "CUDA GPU", "mps": "Apple GPU (MPS)"}
SPEEDUP_COLUMNS = [
    "run_id", "case_key", "workload", "case", "family", "scale", "device", "device_name",
    "cpu_median_ms", "gpu_median_ms", "speedup", "noisy",
]
BATCH_COLUMNS = [
    "run_id", "workload", "model", "dtype", "device", "best_batch", "best_throughput",
    "efficient_batch", "efficient_throughput", "latency_at_efficient_ms", "latency_at_best_ms",
]


def describe_case(row) -> str:
    """Short readable name for a result row."""
    if row["workload"] == "matmul":
        text = f"Matmul {int(row['size']):,} × {int(row['size']):,}"
    elif row["workload"] == "tensor_ops":
        text = f"{row['operation'].capitalize()}, {int(row['elements']):,} elements"
    else:
        text = f"{row['model'].upper()} {row['workload']}, batch {int(row['batch_size'])}"
    return f"{text}, half precision" if row["dtype"] == "float16" else text


def describe_family(row) -> str:
    """The kind of work, without its size."""
    if row["workload"] == "matmul":
        name = "Matrix multiply"
    elif row["workload"] == "tensor_ops":
        name = row["operation"].capitalize()
    else:
        name = f"{row['model'].upper()} {row['workload']}"
    return f"{name}, float16" if row["dtype"] == "float16" else name


def completed(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame["status"] == "completed"]


def speedups(frame: pd.DataFrame) -> pd.DataFrame:
    """CPU time divided by GPU time, for pairs that can be compared fairly.

    Both sides must have completed the same case in the same run, which means the same
    machine, seed, library versions and configuration. Nothing is paired across runs.
    """
    done = completed(frame)
    cpu = done[done["device"] == "cpu"][["run_id", "case_key", "median_ms", "cv"]]
    gpu = done[done["device"] != "cpu"]
    pairs = gpu.merge(
        cpu, on=["run_id", "case_key"], suffixes=("", "_cpu"), validate="many_to_one"
    )
    if pairs.empty:
        return pd.DataFrame(columns=SPEEDUP_COLUMNS)
    pairs["case"] = pairs.apply(describe_case, axis=1)
    pairs["family"] = pairs.apply(describe_family, axis=1)
    # Each workload has exactly one size parameter, so the others are empty.
    pairs["scale"] = pairs["size"].fillna(pairs["elements"]).fillna(pairs["batch_size"])
    pairs["speedup"] = pairs["median_ms_cpu"] / pairs["median_ms"]
    pairs["noisy"] = (pairs["cv"] > NOISY_CV) | (pairs["cv_cpu"] > NOISY_CV)
    pairs = pairs.rename(columns={"median_ms_cpu": "cpu_median_ms", "median_ms": "gpu_median_ms"})
    return pairs[SPEEDUP_COLUMNS].reset_index(drop=True)


def batch_scaling(frame: pd.DataFrame) -> pd.DataFrame:
    """For each model and device, find the batch size after which throughput stops improving much.

    "Efficient" is the smallest batch reaching 90% of the best measured throughput.
    """
    done = completed(frame)
    done = done[done["workload"].isin(["inference", "training"])]
    rows = []
    groups = ["run_id", "workload", "model", "dtype", "device"]
    for names, group in done.groupby(groups, dropna=False):
        if group["batch_size"].nunique() < 2:
            continue
        group = group.sort_values("batch_size")
        best = group.loc[group["throughput"].idxmax()]
        efficient = group[group["throughput"] >= SATURATION_SHARE * best["throughput"]].iloc[0]
        rows.append({
            **dict(zip(groups, names, strict=True)),
            "best_batch": int(best["batch_size"]),
            "best_throughput": best["throughput"],
            "efficient_batch": int(efficient["batch_size"]),
            "efficient_throughput": efficient["throughput"],
            "latency_at_efficient_ms": efficient["median_ms"],
            "latency_at_best_ms": best["median_ms"],
        })
    return pd.DataFrame(rows, columns=BATCH_COLUMNS)


def precision_effect(frame: pd.DataFrame) -> pd.DataFrame:
    """Full precision time divided by half precision time. Above 1 means float16 was faster."""
    done = completed(frame).copy()
    done = done[done["dtype"].isin(DTYPES)]
    columns = ["run_id", "case", "device", "float32_ms", "float16_ms", "float16_speedup"]
    if done.empty:
        return pd.DataFrame(columns=columns)
    done["pair"] = done["case_key"].str.replace(r"dtype=\w+", "dtype=*", regex=True)
    full = done[done["dtype"] == "float32"]
    half = done[done["dtype"] == "float16"][["run_id", "pair", "device", "median_ms"]]
    pairs = full.merge(half, on=["run_id", "pair", "device"], suffixes=("", "_half"))
    if pairs.empty:
        return pd.DataFrame(columns=columns)
    pairs["case"] = pairs.apply(describe_case, axis=1)
    pairs["float16_speedup"] = pairs["median_ms"] / pairs["median_ms_half"]
    pairs = pairs.rename(columns={"median_ms": "float32_ms", "median_ms_half": "float16_ms"})
    return pairs[columns].reset_index(drop=True)


def unsuccessful(frame: pd.DataFrame) -> pd.DataFrame:
    rows = frame[frame["status"] != "completed"].copy()
    rows["case"] = [describe_case(row) for _, row in rows.iterrows()]
    return rows[["run_id", "case", "device", "status", "error_type", "error_message"]]


def findings(frame: pd.DataFrame) -> list[str]:
    """Plain statements about one run, each computed from its stored measurements."""
    notes = []
    pairs = speedups(frame)
    for device, group in pairs.groupby("device"):
        label = DEVICE_LABELS[device]
        faster = (group["speedup"] > 1 + TIE_MARGIN).sum()
        slower = (group["speedup"] < 1 / (1 + TIE_MARGIN)).sum()
        tied = len(group) - faster - slower
        notes.append(
            f"{label} was faster than the CPU in {faster} of {len(group)} comparable cases, "
            f"slower in {slower} and within 10% in {tied}."
        )
        best = group.loc[group["speedup"].idxmax()]
        worst = group.loc[group["speedup"].idxmin()]
        if best["speedup"] > 1 + TIE_MARGIN:
            notes.append(f"Largest {label} gain: {best['case']}, {best['speedup']:.1f}× the CPU.")
        if worst["speedup"] < 1 / (1 + TIE_MARGIN):
            notes.append(
                f"Weakest {label} result: {worst['case']}, where the CPU was "
                f"{1 / worst['speedup']:.1f}× faster."
            )

    for row in batch_scaling(frame).to_dict("records"):
        if row["efficient_batch"] < row["best_batch"]:
            precision = ", half precision" if row["dtype"] == "float16" else ""
            extra = row["latency_at_best_ms"] / row["latency_at_efficient_ms"]
            notes.append(
                f"{row['model'].upper()} {row['workload']}{precision} on "
                f"{DEVICE_LABELS[row['device']]}: batch {row['efficient_batch']} already reaches "
                f"90% of peak throughput. Batch {row['best_batch']} takes {extra:.1f}× as long "
                "per batch for the rest."
            )

    noisy = completed(frame)
    noisy = noisy[noisy["cv"] > NOISY_CV]
    if len(noisy):
        notes.append(
            f"{len(noisy)} of {len(completed(frame))} completed measurements varied by more than "
            f"{NOISY_CV:.0%} between repeats and should be read with caution."
        )
    return notes
