from __future__ import annotations

import csv
from pathlib import Path

from typer.testing import CliRunner

from image_video_io_bench.cli import app
from image_video_io_bench.types import RESULT_COLUMNS


def test_cli_smoke_and_csv_schema(tmp_path: Path) -> None:
    out = tmp_path / "benchmark.csv"
    report = tmp_path / "latest.md"
    charts_dir = tmp_path / "charts"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "--limit",
            "3",
            "--repeats",
            "1",
            "--warmups",
            "0",
            "--workers",
            "1",
            "--out",
            str(out),
            "--report",
            str(report),
            "--charts-dir",
            str(charts_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    assert out.exists()
    assert report.exists()

    with out.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == RESULT_COLUMNS
        rows = list(reader)

    assert rows
    assert any(row["workload"] == "masks" and row["status"] == "ok" for row in rows)
    assert any(row["workload"] == "video" for row in rows)
