"""Describe the machine a benchmark runs on.

Hostname and username are left out on purpose, because run files are meant to be shared.
"""

import os
import platform
import subprocess
from pathlib import Path

import psutil
import torch

DEVICE_TYPES = ("cpu", "cuda", "mps")


def available_devices() -> list[str]:
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    if torch.backends.mps.is_available():
        devices.append("mps")
    return devices


def resolve_devices(requested: str | list[str]) -> list[str]:
    """Turn the config's device setting into a list. "auto" means everything present.

    Devices named explicitly are kept even if missing, so the run can record them as skipped.
    """
    if requested == "auto":
        return available_devices()
    names = [requested] if isinstance(requested, str) else list(requested)
    unknown = [name for name in names if name not in DEVICE_TYPES]
    if unknown or not names:
        raise ValueError(f"devices must be 'auto' or a list from {DEVICE_TYPES}, got {requested!r}")
    return list(dict.fromkeys(names))


def processor_name() -> str:
    """platform.processor() only returns "arm" or "x86_64" on most systems, so ask the OS."""
    system = platform.system()
    if system == "Darwin":
        try:
            result = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, timeout=5, check=True,
            )
            return result.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    elif system == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def cuda_details() -> dict | None:
    if not torch.cuda.is_available():
        return None
    properties = torch.cuda.get_device_properties(0)
    return {
        "name": properties.name,
        "memory_gb": round(properties.total_memory / 1024**3, 2),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "visible_gpus": torch.cuda.device_count(),
    }


def mps_details(processor: str) -> dict | None:
    if not torch.backends.mps.is_available():
        return None
    return {
        "name": f"{processor} GPU (Metal)",
        # Apple GPUs share system memory. This is Metal's recommended working-set limit.
        "recommended_memory_gb": round(torch.mps.recommended_max_memory() / 1024**3, 2),
    }


def collect_environment() -> dict:
    processor = processor_name()
    return {
        "processor": processor,
        "architecture": platform.machine(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": os.cpu_count(),
        "system_memory_gb": round(psutil.virtual_memory().total / 1024**3, 2),
        "operating_system": f"{platform.system()} {platform.release()}",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torch_cpu_threads": torch.get_num_threads(),
        "available_devices": available_devices(),
        "cuda_available": torch.cuda.is_available(),
        "cuda": cuda_details(),
        "mps": mps_details(processor),
    }


def device_name(environment: dict, device: str) -> str | None:
    if device == "cpu":
        return environment["processor"]
    details = environment.get(device)
    return details["name"] if details else None
