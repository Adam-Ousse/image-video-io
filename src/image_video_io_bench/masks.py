from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from .system import BackendAvailability, optional_import
from .timing import skipped_result, timed_result
from .types import BenchmarkResult, WorkStats


@dataclass(frozen=True)
class MaskBackend:
    name: str
    device: str
    concurrency_modes: tuple[str, ...]
    loader: Callable[[str], object]
    availability: Callable[[], BackendAvailability]


def load_pil_numpy(path: str) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image)


def load_cv2(path: str) -> np.ndarray:
    import cv2

    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"OpenCV failed to read {path}")
    return image


def load_torchvision(path: str):
    from torchvision.io import ImageReadMode, decode_png, read_file

    return decode_png(read_file(path), mode=ImageReadMode.GRAY)


def load_pypng(path: str) -> np.ndarray:
    import png

    reader = png.Reader(filename=path)
    width, height, rows, info = reader.read()
    planes = int(info.get("planes", 1))
    bitdepth = int(info.get("bitdepth", 8))
    if planes != 1 or bitdepth != 16:
        raise ValueError(f"expected single-channel 16-bit PNG, got planes={planes}, bitdepth={bitdepth}")
    return np.vstack([np.asarray(row, dtype=np.uint16) for row in rows]).reshape(height, width)


def load_pil_numpy_cuda(path: str):
    import torch

    return torch.as_tensor(load_pil_numpy(path)).to("cuda")


def load_cv2_cuda(path: str):
    import torch

    return torch.as_tensor(load_cv2(path)).to("cuda")


def load_torchvision_cuda(path: str):
    return load_torchvision(path).to("cuda")


def available_cuda() -> BackendAvailability:
    torch_status = optional_import("torch")
    if not torch_status.available:
        return torch_status
    import torch

    if not torch.cuda.is_available():
        return BackendAvailability(False, "torch.cuda.is_available() is false")
    return BackendAvailability(True, "")


def mask_backends(include_gpu_transfer: bool = True) -> list[MaskBackend]:
    backends = [
        MaskBackend("pil_numpy", "cpu", ("serial", "threads", "processes"), load_pil_numpy, lambda: optional_import("PIL")),
        MaskBackend("opencv", "cpu", ("serial", "threads", "processes"), load_cv2, lambda: optional_import("cv2")),
        MaskBackend("torchvision_png", "cpu", ("serial", "threads"), load_torchvision, lambda: optional_import("torchvision")),
        MaskBackend("pypng", "cpu", ("serial", "threads", "processes"), load_pypng, lambda: optional_import("png")),
    ]
    if include_gpu_transfer:
        backends.extend(
            [
                MaskBackend("pil_numpy_cuda_transfer", "cuda", ("serial", "threads"), load_pil_numpy_cuda, available_cuda),
                MaskBackend("opencv_cuda_transfer", "cuda", ("serial", "threads"), load_cv2_cuda, available_cuda),
                MaskBackend(
                    "torchvision_png_cuda_transfer",
                    "cuda",
                    ("serial", "threads"),
                    load_torchvision_cuda,
                    available_cuda,
                ),
            ]
        )
    return backends


def discover_mask_files(mask_dir: Path, limit: int | None = None) -> list[str]:
    files = sorted(str(path) for path in mask_dir.glob("*.png"))
    if limit is not None:
        files = files[:limit]
    if not files:
        raise FileNotFoundError(f"no PNG masks found in {mask_dir}")
    return files


def pil_baseline(files: list[str]) -> list[np.ndarray]:
    return [load_pil_numpy(path) for path in files]


def validate_mask_loader(files: list[str], loader: Callable[[str], object], baseline: list[np.ndarray]) -> None:
    for path, expected in zip(files, baseline, strict=True):
        actual = _to_numpy(loader(path))
        if actual.ndim == 3 and actual.shape[0] == 1:
            actual = actual[0]
        if actual.shape != expected.shape:
            raise AssertionError(f"{path}: expected shape {expected.shape}, got {actual.shape}")
        if actual.dtype != expected.dtype:
            raise AssertionError(f"{path}: expected dtype {expected.dtype}, got {actual.dtype}")
        if not np.array_equal(actual, expected):
            raise AssertionError(f"{path}: values differ from PIL baseline")


def benchmark_masks(
    *,
    mask_dir: Path,
    workers: list[int],
    repeats: int,
    warmups: int,
    limit: int | None,
    versions: str,
    cuda: str,
    include_gpu_transfer: bool,
) -> list[BenchmarkResult]:
    files = discover_mask_files(mask_dir, limit)
    validation_files = files[: min(5, len(files))]
    baseline = pil_baseline(validation_files)
    results: list[BenchmarkResult] = []

    for backend in mask_backends(include_gpu_transfer):
        availability = backend.availability()
        if availability.available:
            try:
                validate_mask_loader(validation_files, backend.loader, baseline)
            except Exception as exc:
                availability = BackendAvailability(False, f"correctness failed: {type(exc).__name__}: {exc}")

        for concurrency in backend.concurrency_modes:
            for worker_count in _worker_values(concurrency, workers):
                if not availability.available:
                    results.append(
                        skipped_result(
                            workload="masks",
                            backend=backend.name,
                            device=backend.device,
                            concurrency=concurrency,
                            workers=worker_count,
                            repeats=repeats,
                            warmups=warmups,
                            versions=versions,
                            cuda=cuda,
                            message=availability.message,
                        )
                    )
                    continue

                results.append(
                    timed_result(
                        workload="masks",
                        backend=backend.name,
                        device=backend.device,
                        concurrency=concurrency,
                        workers=worker_count,
                        repeats=repeats,
                        warmups=warmups,
                        versions=versions,
                        cuda=cuda,
                        fn=lambda b=backend, c=concurrency, w=worker_count: _load_all(files, b.loader, c, w),
                    )
                )
    return results


def _worker_values(concurrency: str, workers: list[int]) -> list[int]:
    if concurrency == "serial":
        return [1]
    return sorted({worker for worker in workers if worker > 0})


def _load_all(files: list[str], loader: Callable[[str], object], concurrency: str, workers: int) -> WorkStats:
    if concurrency == "serial":
        loaded = [loader(path) for path in files]
    elif concurrency == "threads":
        with ThreadPoolExecutor(max_workers=workers) as executor:
            loaded = list(executor.map(loader, files))
    elif concurrency == "processes":
        with ProcessPoolExecutor(max_workers=workers) as executor:
            loaded = list(executor.map(loader, files))
    else:
        raise ValueError(f"unknown concurrency mode {concurrency}")

    first = loaded[0]
    shape, dtype, pixels = _shape_dtype_pixels(first)
    return WorkStats(item_count=len(loaded), pixels_per_item=pixels, dtype=dtype, shape=shape)


def _shape_dtype_pixels(value: object) -> tuple[str, str, int]:
    if hasattr(value, "detach"):
        tensor = value.detach()
        shape_tuple = tuple(int(dim) for dim in tensor.shape)
        dtype = str(tensor.dtype).replace("torch.", "")
    else:
        arr = np.asarray(value)
        shape_tuple = arr.shape
        dtype = str(arr.dtype)
    pixels = int(np.prod(shape_tuple[-2:])) if len(shape_tuple) >= 2 else int(np.prod(shape_tuple))
    return str(shape_tuple), dtype, pixels


def _to_numpy(value: object) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if str(value.dtype) == "torch.uint16":
            return value.view(dtype=getattr(__import__("torch"), "int16")).numpy().view(np.uint16)
        return value.numpy()
    return np.asarray(value)
