"""Check a result record before it is stored."""

import math

STATUSES = ("completed", "failed", "skipped")


def _positive(value) -> bool:
    return isinstance(value, int | float) and math.isfinite(value) and value > 0


def find_problems(record: dict, repeats: int) -> list[str]:
    """Return what is wrong with a record. An empty list means it can be trusted."""
    problems = []
    status = record.get("status")
    if status not in STATUSES:
        return [f"unknown status {status!r}"]

    if status != "completed":
        if not record.get("error_type") or not record.get("error_message"):
            problems.append(f"{status} without an error reason")
        if record.get("median_ms") is not None or record.get("throughput") is not None:
            problems.append(f"{status} but has measurements")
        return problems

    samples = record.get("samples_ms") or []
    if len(samples) != repeats:
        problems.append(f"expected {repeats} samples, found {len(samples)}")
    if not all(_positive(sample) for sample in samples):
        problems.append("a timing sample is not positive and finite")
    for name in ("median_ms", "p95_ms", "throughput"):
        if not _positive(record.get(name)):
            problems.append(f"{name} is not positive and finite")
    if not problems and not record["min_ms"] <= record["median_ms"] <= record["max_ms"]:
        problems.append("median lies outside the minimum and maximum")

    utilization = record.get("gpu_utilization_pct")
    if utilization is not None and not 0 <= utilization <= 100:
        problems.append("GPU utilization is outside 0 to 100")
    for name in ("peak_memory_mb", "allocated_memory_mb", "gpu_utilization_pct"):
        if record.get(name) is None and not record.get("unavailable", {}).get(name):
            problems.append(f"{name} is missing without a reason")
    return problems


def validated(record: dict, repeats: int) -> dict:
    """Turn an inconsistent record into a failed one, so it cannot reach the analysis."""
    problems = find_problems(record, repeats)
    if not problems:
        return record
    rejected = dict.fromkeys(record)
    for name in ("case_key", "workload", "params", "iterations", "device", "device_name"):
        rejected[name] = record.get(name)
    rejected.update(
        status="failed",
        error_type="ValidationError",
        error_message="; ".join(problems),
        samples_ms=[],
        unavailable={},
    )
    return rejected
