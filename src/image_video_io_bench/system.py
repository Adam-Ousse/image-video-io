from __future__ import annotations

import importlib
import importlib.metadata
import shutil
import subprocess
from dataclasses import dataclass


PACKAGE_NAMES = [
    "numpy",
    "pillow",
    "opencv-python",
    "torch",
    "torchvision",
    "torchcodec",
    "av",
    "decord",
    "imageio",
    "imageio-ffmpeg",
    "pypng",
]


@dataclass(frozen=True)
class BackendAvailability:
    available: bool
    message: str = ""


def optional_import(module_name: str) -> BackendAvailability:
    try:
        importlib.import_module(module_name)
    except Exception as exc:
        return BackendAvailability(False, _compact_message(f"{type(exc).__name__}: {exc}"))
    return BackendAvailability(True, "")


def _compact_message(message: str, limit: int = 400) -> str:
    compact = " ".join(message.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def package_versions() -> str:
    values: list[str] = []
    for package in PACKAGE_NAMES:
        try:
            values.append(f"{package}={importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            values.append(f"{package}=missing")
    return "; ".join(values)


def cuda_info() -> str:
    torch_status = optional_import("torch")
    if not torch_status.available:
        return "torch=missing"
    import torch

    parts = [
        f"torch_cuda={torch.version.cuda}",
        f"available={torch.cuda.is_available()}",
        f"device_count={torch.cuda.device_count()}",
    ]
    if torch.cuda.is_available():
        parts.append(f"device={torch.cuda.get_device_name(0)}")
    return "; ".join(parts)


def command_exists(command: str) -> bool:
    return shutil.which(command) is not None


def ffmpeg_decoder_available(decoder_name: str) -> bool:
    if not command_exists("ffmpeg"):
        return False
    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-decoders"],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except Exception:
        return False
    return decoder_name in proc.stdout
