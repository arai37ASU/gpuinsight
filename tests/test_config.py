from pathlib import Path

import pytest

from gpuinsight.benchmarks.config import ConfigError, load_config, parse_config

MATMUL = {"type": "matmul", "size": 8}


def test_lists_expand_to_every_combination():
    config = parse_config({"workloads": [
        {"type": "inference", "model": ["mlp", "cnn"], "batch_size": [1, 8, 32]},
    ]})
    assert len(config.cases) == 6
    assert len({case.key for case in config.cases}) == 6
    assert all(case.params["dtype"] == "float32" for case in config.cases)


def test_case_key_depends_on_everything_that_changes_the_work():
    def key(**entry):
        return parse_config({"workloads": [{"type": "matmul", **entry}]}).cases[0].key

    assert key(size=8) == key(size=8, dtype="float32")
    assert len({key(size=8), key(size=9), key(size=8, dtype="float16"),
                key(size=8, iterations=2)}) == 4


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ([], "must be a mapping"),
        ({}, "non-empty list of workloads"),
        ({"workloads": []}, "non-empty list of workloads"),
        ({"workloads": ["matmul"]}, "must be a mapping"),
        ({"workloads": [{"type": "mining"}]}, "unknown workload type"),
        ({"workloads": [{"type": "matmul"}]}, "needs 'size'"),
        ({"workloads": [{"type": "matmul", "size": 0}]}, "at least 1"),
        ({"workloads": [{"type": "matmul", "size": True}]}, "whole number"),
        ({"workloads": [{"type": "matmul", "size": []}]}, "empty list"),
        ({"workloads": [{"type": "matmul", "size": 8, "sise": 9}]}, "does not take"),
        ({"workloads": [{"type": "matmul", "size": 8, "dtype": "int8"}]}, "must be one of"),
        ({"workloads": [{"type": "matmul", "size": 8, "gpu_only": "yes"}]}, "true or false"),
        ({"workloads": [{"type": "inference", "model": "cnn", "batch_size": 1,
                         "iterations": 5}]}, "iterations must be 1"),
        ({"workloads": [MATMUL, MATMUL]}, "more than once"),
        ({"workloads": [MATMUL], "repeats": 1}, "at least 2"),
        ({"workloads": [MATMUL], "warmup": -1}, "at least 0"),
        ({"workloads": [MATMUL], "devices": ["tpu"]}, "devices must be"),
        ({"workloads": [MATMUL], "devices": 3}, "not iterable"),
        ({"workloads": [MATMUL], "repeat": 5}, "unknown settings"),
        ({"workloads": [MATMUL], "utilization_seconds": "long"}, "must be a number"),
    ],
)
def test_bad_configs_are_rejected_with_a_clear_message(raw, message):
    with pytest.raises(ConfigError, match=message):
        parse_config(raw)


@pytest.mark.parametrize("path", sorted(Path("config").glob("*.yaml")), ids=lambda p: p.name)
def test_shipped_configs_are_valid(path):
    assert load_config(path).cases


def test_missing_and_malformed_files(tmp_path):
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "absent.yaml")
    broken = tmp_path / "broken.yaml"
    broken.write_text("workloads: [")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(broken)
