import json
from types import SimpleNamespace

import pytest
import torch

from gpuinsight.monitoring import environment


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [
        (False, False, ["cpu"]),
        (True, False, ["cpu", "cuda"]),
        (False, True, ["cpu", "mps"]),
    ],
)
def test_only_devices_that_exist_are_listed(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert environment.available_devices() == expected
    assert environment.resolve_devices("auto") == expected


def test_explicit_devices_are_kept_even_when_missing():
    assert environment.resolve_devices(["cpu", "cuda", "cpu"]) == ["cpu", "cuda"]


@pytest.mark.parametrize("value", ["gpu", ["cpu", "tpu"], []])
def test_unknown_devices_are_rejected(value):
    with pytest.raises(ValueError, match="devices must be"):
        environment.resolve_devices(value)


def test_no_gpu_details_without_a_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    found = environment.collect_environment()
    assert found["cuda"] is None
    assert found["mps"] is None
    assert found["cuda_available"] is False
    assert environment.device_name(found, "cuda") is None


def test_cuda_details_come_from_the_driver(monkeypatch):
    card = SimpleNamespace(name="Test GPU", total_memory=16 * 1024**3)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: card)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 90000)
    details = environment.cuda_details()
    assert details["name"] == "Test GPU"
    assert details["memory_gb"] == 16


def test_environment_is_json_ready_and_has_no_hostname():
    found = environment.collect_environment()
    json.dumps(found)
    assert found["processor"]
    assert found["torch_version"] == torch.__version__
    assert not {"hostname", "node", "user"} & set(found)
