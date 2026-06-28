from __future__ import annotations

from image_video_io_bench.system import optional_import
from image_video_io_bench.timing import skipped_result


def test_optional_import_reports_missing_backend() -> None:
    status = optional_import("definitely_missing_image_video_io_backend")
    assert not status.available
    assert "ModuleNotFoundError" in status.message


def test_skipped_result_has_stable_status() -> None:
    result = skipped_result(
        workload="video",
        backend="missing_backend",
        device="cpu",
        concurrency="serial",
        workers=1,
        repeats=1,
        warmups=0,
        versions="",
        cuda="",
        message="not installed",
    )
    row = result.as_row()
    assert row["status"] == "skipped"
    assert row["message"] == "not installed"
