"""Load a benchmark config and expand it into individual cases."""

from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import yaml

from gpuinsight.monitoring.environment import resolve_devices

DTYPES = ("float32", "float16")
MODELS = ("mlp", "cnn")

# For each workload: the parameters it takes. A tuple lists the allowed values,
# and int means any positive whole number.
WORKLOAD_PARAMS = {
    "matmul": {"size": int, "dtype": DTYPES},
    "tensor_ops": {"operation": ("elementwise", "reduction", "sort"), "elements": int},
    "inference": {"model": MODELS, "batch_size": int, "dtype": DTYPES},
    "training": {"model": MODELS, "batch_size": int},
}
DEFAULTS = {"dtype": "float32"}
TOP_LEVEL_KEYS = {
    "name", "seed", "devices", "warmup", "repeats", "utilization_seconds", "workloads",
}


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Case:
    """One workload with one exact set of parameters."""

    workload: str
    params: dict = field(hash=False)
    iterations: int = 1
    gpu_only: bool = False

    @property
    def key(self) -> str:
        """Identifies the same work on different devices and in different runs."""
        settings = [f"{name}={self.params[name]}" for name in sorted(self.params)]
        return "|".join([self.workload, *settings, f"iterations={self.iterations}"])


@dataclass(frozen=True)
class BenchmarkConfig:
    name: str
    seed: int
    devices: list[str]
    warmup: int
    repeats: int
    utilization_seconds: float
    cases: list[Case]


def _whole_number(value, name: str, minimum: int) -> int:
    # bool is a subclass of int, so "repeats: true" would otherwise pass as 1
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"{name} must be a whole number of at least {minimum}, got {value!r}")
    return value


def expand_workload(entry: dict) -> list[Case]:
    """Turn lists such as batch_size: [1, 8] into one case per combination."""
    if not isinstance(entry, dict):
        raise ConfigError(f"each workload must be a mapping, got {entry!r}")
    entry = dict(entry)
    workload = entry.pop("type", None)
    if workload not in WORKLOAD_PARAMS:
        raise ConfigError(f"unknown workload type {workload!r}, use {sorted(WORKLOAD_PARAMS)}")
    iterations = _whole_number(entry.pop("iterations", 1), f"{workload}.iterations", 1)
    if workload == "inference" and iterations != 1:
        raise ConfigError("inference.iterations must be 1, so percentiles describe single requests")

    gpu_only = entry.pop("gpu_only", False)
    if not isinstance(gpu_only, bool):
        raise ConfigError(f"{workload}.gpu_only must be true or false, got {gpu_only!r}")

    rules = WORKLOAD_PARAMS[workload]
    unknown = sorted(set(entry) - set(rules))
    if unknown:
        raise ConfigError(f"{workload} does not take {unknown}")

    choices = []
    for name, rule in rules.items():
        values = entry.get(name, DEFAULTS.get(name))
        if values is None:
            raise ConfigError(f"{workload} needs '{name}'")
        values = values if isinstance(values, list) else [values]
        if not values:
            raise ConfigError(f"{workload}.{name} is an empty list")
        for value in values:
            if rule is int:
                _whole_number(value, f"{workload}.{name}", 1)
            elif value not in rule:
                raise ConfigError(f"{workload}.{name} must be one of {rule}, got {value!r}")
        choices.append(values)
    return [
        Case(workload, dict(zip(rules, combination, strict=True)), iterations, gpu_only)
        for combination in product(*choices)
    ]


def parse_config(raw: dict) -> BenchmarkConfig:
    if not isinstance(raw, dict):
        raise ConfigError("config must be a mapping")
    unknown = sorted(set(raw) - TOP_LEVEL_KEYS)
    if unknown:
        raise ConfigError(f"unknown settings {unknown}")
    if not isinstance(raw.get("workloads"), list) or not raw["workloads"]:
        raise ConfigError("config needs a non-empty list of workloads")

    cases = [case for entry in raw["workloads"] for case in expand_workload(entry)]
    keys = [case.key for case in cases]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ConfigError(f"the same case is listed more than once: {duplicates}")

    utilization_seconds = raw.get("utilization_seconds", 3)
    if isinstance(utilization_seconds, bool) or not isinstance(utilization_seconds, int | float):
        raise ConfigError("utilization_seconds must be a number")
    try:
        devices = resolve_devices(raw.get("devices", "auto"))
    except (TypeError, ValueError) as error:
        raise ConfigError(str(error)) from error

    return BenchmarkConfig(
        name=str(raw.get("name", "unnamed")),
        seed=_whole_number(raw.get("seed", 42), "seed", 0),
        devices=devices,
        warmup=_whole_number(raw.get("warmup", 3), "warmup", 0),
        # One sample has no spread, so there would be no way to tell signal from noise.
        repeats=_whole_number(raw.get("repeats", 20), "repeats", 2),
        utilization_seconds=float(utilization_seconds),
        cases=cases,
    )


def load_config(path: str | Path) -> BenchmarkConfig:
    try:
        raw = yaml.safe_load(Path(path).read_text())
    except OSError as error:
        raise ConfigError(f"cannot read config: {error}") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"{path} is not valid YAML: {error}") from error
    return parse_config(raw)
