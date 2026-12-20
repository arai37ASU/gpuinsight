"""Timing loop and the statistics computed from its samples."""

import gc
import time
from collections.abc import Callable

import numpy as np


def time_samples(
    step: Callable[[], object],
    sync: Callable[[], None],
    warmup: int,
    repeats: int,
    iterations: int,
) -> list[float]:
    """Return seconds per iteration, one value per repeat.

    Warm-up runs are discarded. They absorb one-off costs such as kernel compilation,
    memory allocation and cold caches.
    """
    for _ in range(warmup * iterations):
        step()
    sync()

    samples = []
    gc.collect()
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(repeats):
            sync()
            start = time.perf_counter()
            for _ in range(iterations):
                step()
            sync()
            samples.append((time.perf_counter() - start) / iterations)
    finally:
        if gc_was_enabled:
            gc.enable()
    return samples


def summarize_samples(samples: list[float]) -> dict:
    values = np.asarray(samples, dtype=float) * 1000
    if values.size < 2 or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("timing needs at least two positive, finite samples")
    mean = values.mean()
    return {
        "median_ms": float(np.median(values)),
        "mean_ms": float(mean),
        "std_ms": float(values.std(ddof=1)),
        "min_ms": float(values.min()),
        "max_ms": float(values.max()),
        "p95_ms": float(np.percentile(values, 95)),
        "cv": float(values.std(ddof=1) / mean),
    }


def throughput(work_per_step: float, median_ms: float) -> float:
    """Work per second. The median is used so one slow outlier does not drag the figure down."""
    if median_ms <= 0:
        raise ValueError("median time must be positive")
    return work_per_step / (median_ms / 1000)
