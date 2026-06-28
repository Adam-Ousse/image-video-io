from __future__ import annotations

import gc
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import TypeVar

from .types import BenchmarkResult, WorkStats

T = TypeVar("T")


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def timed_result(
    *,
    workload: str,
    backend: str,
    device: str,
    concurrency: str,
    workers: int,
    repeats: int,
    warmups: int,
    versions: str,
    cuda: str,
    fn: Callable[[], WorkStats],
) -> BenchmarkResult:
    result = BenchmarkResult(
        timestamp=utc_timestamp(),
        workload=workload,
        backend=backend,
        device=device,
        concurrency=concurrency,
        workers=workers,
        repeats=repeats,
        warmups=warmups,
        versions=versions,
        cuda=cuda,
    )
    try:
        stats: WorkStats | None = None
        for _ in range(warmups):
            stats = fn()
            _sync_cuda_if_needed(device)
            gc.collect()
        for _ in range(repeats):
            start = time.perf_counter()
            stats = fn()
            _sync_cuda_if_needed(device)
            result.durations.append(time.perf_counter() - start)
            gc.collect()
        result.stats = stats
    except Exception as exc:
        result.status = "error"
        result.message = f"{type(exc).__name__}: {exc}"
    return result


def skipped_result(
    *,
    workload: str,
    backend: str,
    device: str,
    concurrency: str,
    workers: int,
    repeats: int,
    warmups: int,
    versions: str,
    cuda: str,
    message: str,
) -> BenchmarkResult:
    return BenchmarkResult(
        timestamp=utc_timestamp(),
        workload=workload,
        backend=backend,
        device=device,
        concurrency=concurrency,
        workers=workers,
        repeats=repeats,
        warmups=warmups,
        status="skipped",
        message=message,
        versions=versions,
        cuda=cuda,
    )


def _sync_cuda_if_needed(device: str) -> None:
    if device != "cuda":
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        return
