"""The workloads themselves.

Inputs and weights are created on the CPU from a fixed seed and then moved, because the
CPU and GPU random generators give different numbers for the same seed.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn

from gpuinsight.benchmarks.config import Case

IMAGE_SHAPE = {"mlp": (784,), "cnn": (3, 32, 32)}
CLASSES = 10


@dataclass
class Workload:
    step: Callable[[], torch.Tensor]
    work_per_step: float
    work_unit: str


def build_model(name: str) -> nn.Module:
    if name == "mlp":
        return nn.Sequential(
            nn.Linear(784, 1024), nn.ReLU(),
            nn.Linear(1024, 512), nn.ReLU(),
            nn.Linear(512, CLASSES),
        )
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, CLASSES),
    )


def required_bytes(case: Case) -> int:
    """Lower bound on the memory the case's main tensors need. Used to refuse hopeless cases."""
    params = case.params
    width = 2 if params.get("dtype") == "float16" else 4
    if case.workload == "matmul":
        return 3 * params["size"] ** 2 * width  # two inputs and one output
    if case.workload == "tensor_ops":
        return 2 * params["elements"] * width
    values_per_item = torch.Size(IMAGE_SHAPE[params["model"]]).numel()
    return params["batch_size"] * values_per_item * width


def matmul(params: dict, device: str, generator: torch.Generator) -> Workload:
    size, dtype = params["size"], getattr(torch, params["dtype"])
    a = torch.randn(size, size, generator=generator).to(device, dtype)
    b = torch.randn(size, size, generator=generator).to(device, dtype)
    # Each output element takes `size` multiplications and `size - 1` additions.
    gflop = size * size * (2 * size - 1) / 1e9
    return Workload(lambda: a @ b, gflop, "GFLOP/s")


def tensor_ops(params: dict, device: str, generator: torch.Generator) -> Workload:
    x = torch.randn(params["elements"], generator=generator).to(device)
    operations = {
        "elementwise": lambda: torch.sin(x) * x + x,
        "reduction": lambda: x.sum() + x.max(),
        "sort": lambda: torch.sort(x).values,
    }
    return Workload(operations[params["operation"]], params["elements"] / 1e6, "M elements/s")


def inference(params: dict, device: str, generator: torch.Generator) -> Workload:
    dtype = getattr(torch, params["dtype"])
    model = build_model(params["model"]).to(device, dtype).eval()
    batch = torch.randn(params["batch_size"], *IMAGE_SHAPE[params["model"]], generator=generator)
    batch = batch.to(device, dtype)

    def step() -> torch.Tensor:
        with torch.inference_mode():
            return model(batch)

    return Workload(step, params["batch_size"], "samples/s")


def training(params: dict, device: str, generator: torch.Generator) -> Workload:
    size = params["batch_size"]
    model = build_model(params["model"]).to(device).train()
    batch = torch.randn(size, *IMAGE_SHAPE[params["model"]], generator=generator).to(device)
    labels = torch.randint(0, CLASSES, (size,), generator=generator).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    loss_function = nn.CrossEntropyLoss()

    def step() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        loss = loss_function(model(batch), labels)
        loss.backward()
        optimizer.step()
        return loss.detach()

    return Workload(step, size, "samples/s")


BUILDERS = {
    "matmul": matmul,
    "tensor_ops": tensor_ops,
    "inference": inference,
    "training": training,
}


def build_workload(case: Case, device: str, seed: int) -> Workload:
    torch.manual_seed(seed)  # model weights use the global generator
    generator = torch.Generator().manual_seed(seed)
    return BUILDERS[case.workload](case.params, device, generator)
