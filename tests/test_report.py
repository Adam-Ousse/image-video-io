from __future__ import annotations

import csv
from pathlib import Path

from image_video_io_bench.report import write_report
from image_video_io_bench.types import RESULT_COLUMNS


def test_mask_scaling_charts_include_all_worker_ticks(tmp_path: Path) -> None:
    csv_path = tmp_path / "benchmark.csv"
    rows = []
    for concurrency in ["threads", "processes"]:
        for workers in [1, 2, 4, 8]:
            row = {column: "" for column in RESULT_COLUMNS}
            row.update(
                {
                    "workload": "masks",
                    "backend": "pil_numpy",
                    "device": "cpu",
                    "concurrency": concurrency,
                    "workers": workers,
                    "seconds": 1.0 / workers,
                    "items_per_sec": workers,
                    "megapixels_per_sec": workers * 10,
                    "status": "ok",
                }
            )
            rows.append(row)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    write_report(csv_path, tmp_path / "latest.md", tmp_path)

    for chart_name in [
        "masks_threads_line_workers_1_2_4_8.svg",
        "masks_processes_line_workers_1_2_4_8.svg",
    ]:
        text = (tmp_path / chart_name).read_text(encoding="utf-8")
        for workers in [1, 2, 4, 8]:
            label = "1 worker" if workers == 1 else f"{workers} workers"
            assert f">{label}</text>" in text
