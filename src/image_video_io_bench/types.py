from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean, median
from typing import Any


RESULT_COLUMNS = [
    "timestamp",
    "workload",
    "backend",
    "device",
    "concurrency",
    "workers",
    "repeats",
    "warmups",
    "seconds",
    "seconds_mean",
    "seconds_min",
    "seconds_max",
    "items_per_sec",
    "megapixels_per_sec",
    "item_count",
    "pixels_per_item",
    "dtype",
    "shape",
    "status",
    "message",
    "versions",
    "cuda",
]


@dataclass(frozen=True)
class WorkStats:
    item_count: int
    pixels_per_item: int
    dtype: str
    shape: str


@dataclass
class BenchmarkResult:
    timestamp: str
    workload: str
    backend: str
    device: str
    concurrency: str
    workers: int
    repeats: int
    warmups: int
    durations: list[float] = field(default_factory=list)
    stats: WorkStats | None = None
    status: str = "ok"
    message: str = ""
    versions: str = ""
    cuda: str = ""

    def as_row(self) -> dict[str, Any]:
        seconds = median(self.durations) if self.durations else 0.0
        item_count = self.stats.item_count if self.stats else 0
        pixels_per_item = self.stats.pixels_per_item if self.stats else 0
        total_megapixels = item_count * pixels_per_item / 1_000_000
        return {
            "timestamp": self.timestamp,
            "workload": self.workload,
            "backend": self.backend,
            "device": self.device,
            "concurrency": self.concurrency,
            "workers": self.workers,
            "repeats": self.repeats,
            "warmups": self.warmups,
            "seconds": seconds,
            "seconds_mean": mean(self.durations) if self.durations else 0.0,
            "seconds_min": min(self.durations) if self.durations else 0.0,
            "seconds_max": max(self.durations) if self.durations else 0.0,
            "items_per_sec": item_count / seconds if seconds else 0.0,
            "megapixels_per_sec": total_megapixels / seconds if seconds else 0.0,
            "item_count": item_count,
            "pixels_per_item": pixels_per_item,
            "dtype": self.stats.dtype if self.stats else "",
            "shape": self.stats.shape if self.stats else "",
            "status": self.status,
            "message": self.message,
            "versions": self.versions,
            "cuda": self.cuda,
        }
