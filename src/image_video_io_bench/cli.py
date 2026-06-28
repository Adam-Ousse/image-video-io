from __future__ import annotations

import csv
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from .masks import benchmark_masks
from .report import update_readme_results, write_report
from .system import cuda_info, package_versions
from .types import RESULT_COLUMNS, BenchmarkResult
from .videos import benchmark_videos

app = typer.Typer(help="Benchmark image mask and video IO backends.")
console = Console()


@app.callback(invoke_without_command=True)
def main(
    mask_dir: Annotated[Path, typer.Option(help="Directory of 16-bit PNG segmentation masks.")] = Path("instances/0000"),
    video: Annotated[Path, typer.Option(help="Video file to benchmark.")] = Path("videos/28889-372617786.mp4"),
    out: Annotated[Path, typer.Option(help="CSV output path.")] = Path("results/benchmark.csv"),
    report: Annotated[Path, typer.Option(help="Markdown report output path.")] = Path("docs/benchmark/latest.md"),
    charts_dir: Annotated[Path, typer.Option(help="Directory for generated SVG charts.")] = Path("docs/benchmark"),
    update_readme: Annotated[bool, typer.Option(help="Update README latest-results block with generated charts.")] = False,
    repeats: Annotated[int, typer.Option(min=1, help="Timed repeats per backend.")] = 3,
    warmups: Annotated[int, typer.Option(min=0, help="Warmup runs per backend.")] = 1,
    workers: Annotated[str, typer.Option(help="Comma-separated worker counts for threaded/process mask loaders.")] = "1,2,4,8",
    limit: Annotated[int | None, typer.Option(help="Limit number of masks/frames for smoke tests.")] = None,
    masks: Annotated[bool, typer.Option(help="Run mask benchmarks.")] = True,
    videos: Annotated[bool, typer.Option(help="Run video benchmarks.")] = True,
    gpu_transfer: Annotated[bool, typer.Option(help="Include CPU decode plus CUDA transfer mask benchmarks.")] = True,
) -> None:
    worker_values = _parse_workers(workers)
    versions = package_versions()
    cuda = cuda_info()
    results: list[BenchmarkResult] = []

    console.print(f"[bold]Versions:[/bold] {versions}")
    console.print(f"[bold]CUDA:[/bold] {cuda}")

    if masks:
        results.extend(
            benchmark_masks(
                mask_dir=mask_dir,
                workers=worker_values,
                repeats=repeats,
                warmups=warmups,
                limit=limit,
                versions=versions,
                cuda=cuda,
                include_gpu_transfer=gpu_transfer,
            )
        )
    if videos:
        results.extend(
            benchmark_videos(
                video_path=video,
                repeats=repeats,
                warmups=warmups,
                limit=limit,
                versions=versions,
                cuda=cuda,
            )
        )

    rows = [result.as_row() for result in results]
    _write_csv(out, rows)
    write_report(out, report, charts_dir)
    if update_readme:
        update_readme_results(Path("README.md"), report, charts_dir, out)
    _print_tables(results)
    console.print(f"\nWrote [bold]{out}[/bold]")
    console.print(f"Wrote [bold]{report}[/bold]")


def _parse_workers(value: str) -> list[int]:
    try:
        workers = sorted({int(part.strip()) for part in value.split(",") if part.strip()})
    except ValueError as exc:
        raise typer.BadParameter("workers must be a comma-separated list of integers") from exc
    if not workers or any(worker <= 0 for worker in workers):
        raise typer.BadParameter("workers must contain positive integers")
    return workers


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _print_tables(results: list[BenchmarkResult]) -> None:
    for workload in ("masks", "video"):
        workload_results = [result for result in results if result.workload == workload]
        if not workload_results:
            continue
        table = Table(title=f"{workload.title()} Benchmark Results")
        for column in ["backend", "device", "concurrency", "workers", "status", "seconds", "items/s", "MP/s", "shape", "message"]:
            table.add_column(column)

        sorted_results = sorted(
            workload_results,
            key=lambda result: (
                result.status != "ok",
                result.as_row()["seconds"] if result.as_row()["seconds"] else float("inf"),
            ),
        )
        for result in sorted_results:
            row = result.as_row()
            table.add_row(
                result.backend,
                result.device,
                result.concurrency,
                str(result.workers),
                result.status,
                _format_float(row["seconds"]),
                _format_float(row["items_per_sec"]),
                _format_float(row["megapixels_per_sec"]),
                row["shape"],
                result.message[:80],
            )
        console.print(table)


def _format_float(value: float) -> str:
    if value == 0:
        return ""
    return f"{value:.4g}"


if __name__ == "__main__":
    app()
