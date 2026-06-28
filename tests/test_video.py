from __future__ import annotations

from pathlib import Path

from image_video_io_bench.videos import benchmark_videos


def test_video_smoke_decodes_or_skips() -> None:
    results = benchmark_videos(
        video_path=Path("videos/28889-372617786.mp4"),
        repeats=1,
        warmups=0,
        limit=2,
        versions="",
        cuda="",
    )

    assert results
    assert any(result.status in {"ok", "skipped", "error"} for result in results)
    assert any(result.backend == "opencv_video_capture" and result.status == "ok" for result in results)
    assert any(result.backend == "torchvision_read_video" for result in results)
