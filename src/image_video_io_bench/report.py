from __future__ import annotations

import csv
import html
import os
from collections import Counter
from pathlib import Path
from typing import Any


def write_report(csv_path: Path, markdown_path: Path, charts_dir: Path) -> None:
    rows = _read_rows(csv_path)
    charts_dir.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)

    masks = _ok_rows(rows, "masks")
    video = _ok_rows(rows, "video")
    mask_chart = charts_dir / "masks_mpx_per_sec.svg"
    mask_threads_chart = charts_dir / "masks_threads_scaling.svg"
    mask_processes_chart = charts_dir / "masks_processes_scaling.svg"
    mask_threads_line_chart = charts_dir / "masks_threads_line_workers_1_2_4_8.svg"
    mask_processes_line_chart = charts_dir / "masks_processes_line_workers_1_2_4_8.svg"
    video_chart = charts_dir / "video_mpx_per_sec.svg"
    _write_bar_chart(mask_chart, masks[:15], "Mask throughput", "megapixels_per_sec", "MP/s")
    _write_scaling_line_chart(
        mask_threads_line_chart,
        rows,
        title="Mask thread scaling",
        concurrency="threads",
        metric="megapixels_per_sec",
        unit="MP/s",
        expected_workers=[1, 2, 4, 8],
    )
    _write_scaling_line_chart(
        mask_processes_line_chart,
        rows,
        title="Mask process scaling",
        concurrency="processes",
        metric="megapixels_per_sec",
        unit="MP/s",
        expected_workers=[1, 2, 4, 8],
    )
    _write_scaling_matrix_chart(
        mask_threads_chart,
        rows,
        title="Mask thread scaling",
        concurrency="threads",
        metric="megapixels_per_sec",
        unit="MP/s",
    )
    _write_scaling_matrix_chart(
        mask_processes_chart,
        rows,
        title="Mask process scaling",
        concurrency="processes",
        metric="megapixels_per_sec",
        unit="MP/s",
    )
    _write_bar_chart(video_chart, video[:15], "Video throughput", "megapixels_per_sec", "MP/s")

    lines = [
        "# Latest Benchmark Results",
        "",
        f"Source CSV: `{csv_path.as_posix()}`",
        "",
        "## Mask Throughput",
        "",
        f"![Mask throughput]({_markdown_link(markdown_path, mask_chart)})",
        "",
        "## Mask Worker Scaling",
        "",
        f"![Mask thread scaling line plot]({_markdown_link(markdown_path, mask_threads_line_chart)})",
        "",
        f"![Mask process scaling line plot]({_markdown_link(markdown_path, mask_processes_line_chart)})",
        "",
        f"![Mask thread scaling]({_markdown_link(markdown_path, mask_threads_chart)})",
        "",
        f"![Mask process scaling]({_markdown_link(markdown_path, mask_processes_chart)})",
        "",
        _markdown_table(masks[:10]),
        "",
        "## Video Throughput",
        "",
        f"![Video throughput]({_markdown_link(markdown_path, video_chart)})",
        "",
        _markdown_table(video[:10]),
        "",
        "## Backend Status",
        "",
        _status_summary(rows),
        "",
        "## Unavailable Or Error Backends",
        "",
        _non_ok_table(rows),
        "",
    ]
    markdown_path.write_text("\n".join(lines), encoding="utf-8")


def update_readme_results(readme_path: Path, report_path: Path, charts_dir: Path, csv_path: Path) -> None:
    text = readme_path.read_text(encoding="utf-8")
    start_marker = "<!-- BENCHMARK_RESULTS_START -->"
    end_marker = "<!-- BENCHMARK_RESULTS_END -->"
    block = "\n".join(
        [
            start_marker,
            "",
            "## Latest Results",
            "",
            f"Full report: [`{report_path.as_posix()}`]({report_path.as_posix()})",
            "",
            f"CSV: `{csv_path.as_posix()}`",
            "",
            f"![Mask throughput]({(charts_dir / 'masks_mpx_per_sec.svg').as_posix()})",
            "",
            f"![Mask thread scaling line plot]({(charts_dir / 'masks_threads_line_workers_1_2_4_8.svg').as_posix()})",
            "",
            f"![Mask process scaling line plot]({(charts_dir / 'masks_processes_line_workers_1_2_4_8.svg').as_posix()})",
            "",
            f"![Mask thread scaling]({(charts_dir / 'masks_threads_scaling.svg').as_posix()})",
            "",
            f"![Mask process scaling]({(charts_dir / 'masks_processes_scaling.svg').as_posix()})",
            "",
            f"![Video throughput]({(charts_dir / 'video_mpx_per_sec.svg').as_posix()})",
            "",
            end_marker,
        ]
    )
    if start_marker in text and end_marker in text:
        before = text.split(start_marker, 1)[0].rstrip()
        after = text.split(end_marker, 1)[1].lstrip()
        new_text = f"{before}\n\n{block}\n\n{after}"
    else:
        new_text = f"{text.rstrip()}\n\n{block}\n"
    readme_path.write_text(new_text, encoding="utf-8")


def _read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _markdown_link(markdown_path: Path, target_path: Path) -> str:
    relative = os.path.relpath(target_path, markdown_path.parent)
    return Path(relative).as_posix()


def _worker_label(worker: int) -> str:
    return "1 worker" if worker == 1 else f"{worker} workers"


def _ok_rows(rows: list[dict[str, Any]], workload: str) -> list[dict[str, Any]]:
    values = [row for row in rows if row["workload"] == workload and row["status"] == "ok"]
    return sorted(values, key=lambda row: float(row["megapixels_per_sec"] or 0), reverse=True)


def _label(row: dict[str, Any]) -> str:
    suffix = ""
    if row["workload"] == "masks":
        suffix = f" {row['concurrency']} x{row['workers']}"
    return f"{row['backend']} ({row['device']}){suffix}"


def _write_bar_chart(path: Path, rows: list[dict[str, Any]], title: str, metric: str, unit: str) -> None:
    width = 980
    left = 280
    right = 120
    row_height = 34
    top = 58
    bottom = 34
    height = max(170, top + bottom + row_height * max(1, len(rows)))
    max_value = max((float(row[metric] or 0) for row in rows), default=1.0) or 1.0
    bar_width = width - left - right

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="24" y="34" font-family="Segoe UI, Arial, sans-serif" font-size="22" font-weight="700" fill="#18212f">{html.escape(title)}</text>',
    ]
    palette = ["#2563eb", "#059669", "#d97706", "#7c3aed", "#dc2626", "#0891b2"]
    if not rows:
        parts.append('<text x="24" y="88" font-family="Segoe UI, Arial, sans-serif" font-size="16" fill="#64748b">No successful rows.</text>')
    for index, row in enumerate(rows):
        y = top + index * row_height
        value = float(row[metric] or 0)
        current_width = max(1, int(bar_width * value / max_value))
        color = palette[index % len(palette)]
        label = _label(row)
        parts.extend(
            [
                f'<text x="24" y="{y + 20}" font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#334155">{html.escape(label)}</text>',
                f'<rect x="{left}" y="{y + 5}" width="{current_width}" height="20" rx="3" fill="{color}"/>',
                f'<text x="{left + current_width + 8}" y="{y + 20}" font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#0f172a">{value:.1f} {unit}</text>',
            ]
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def _write_scaling_matrix_chart(
    path: Path,
    rows: list[dict[str, Any]],
    *,
    title: str,
    concurrency: str,
    metric: str,
    unit: str,
) -> None:
    values = [
        row
        for row in rows
        if row["workload"] == "masks" and row["status"] == "ok" and row["concurrency"] == concurrency
    ]
    workers = sorted({int(row["workers"]) for row in values})
    backends = sorted({row["backend"] for row in values})
    series = {
        backend: {
            int(row["workers"]): float(row[metric] or 0)
            for row in values
            if row["backend"] == backend
        }
        for backend in backends
    }
    max_value = max((value for points in series.values() for value in points.values()), default=1.0) or 1.0

    width = 980
    left = 250
    top = 86
    cell_width = 155
    row_height = 44
    right = 40
    bottom = 58
    height = max(190, top + bottom + row_height * max(1, len(backends)))
    palette = ["#2563eb", "#059669", "#d97706", "#7c3aed", "#dc2626", "#0891b2", "#4b5563"]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="24" y="34" font-family="Segoe UI, Arial, sans-serif" font-size="22" font-weight="700" fill="#18212f">{html.escape(title)}</text>',
        f'<text x="24" y="58" font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#64748b">Each cell shows {html.escape(unit)} for one backend at one worker count.</text>',
    ]

    if not values:
        parts.append('<text x="24" y="88" font-family="Segoe UI, Arial, sans-serif" font-size="16" fill="#64748b">No successful rows.</text>')
    for worker in workers:
        index = workers.index(worker)
        x = left + index * cell_width
        parts.append(
            f'<text x="{x + cell_width / 2:.1f}" y="{top - 20}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="14" font-weight="700" fill="#334155">{_worker_label(worker)}</text>'
        )

    for index, backend in enumerate(backends):
        color = palette[index % len(palette)]
        y = top + index * row_height
        parts.extend(
            [
                f'<text x="24" y="{y + 27}" font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#334155">{html.escape(backend)}</text>',
                f'<rect x="{left - 12}" y="{y + 5}" width="{len(workers) * cell_width + 12}" height="{row_height - 8}" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>',
            ]
        )
        for worker in workers:
            x = left + workers.index(worker) * cell_width
            value = series[backend].get(worker)
            if value is None:
                parts.append(
                    f'<text x="{x + cell_width / 2:.1f}" y="{y + 27}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#94a3b8">n/a</text>'
                )
                continue
            fill_width = max(2, (cell_width - 26) * value / max_value)
            parts.extend(
                [
                    f'<rect x="{x + 8}" y="{y + 13}" width="{fill_width:.1f}" height="16" rx="3" fill="{color}"/>',
                    f'<text x="{x + cell_width / 2:.1f}" y="{y + 27}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="700" fill="#0f172a">{value:.0f}</text>',
                ]
            )
    parts.append(
        f'<text x="{left + (len(workers) * cell_width) / 2:.1f}" y="{height - 20}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#64748b">Higher is better. Color length is normalized to the fastest cell in this chart: {max_value:.0f} {html.escape(unit)}.</text>'
    )

    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def _write_scaling_line_chart(
    path: Path,
    rows: list[dict[str, Any]],
    *,
    title: str,
    concurrency: str,
    metric: str,
    unit: str,
    expected_workers: list[int] | None = None,
) -> None:
    values = [
        row
        for row in rows
        if row["workload"] == "masks" and row["status"] == "ok" and row["concurrency"] == concurrency
    ]
    workers = sorted({int(row["workers"]) for row in values})
    if expected_workers and len(workers) > 1:
        missing = [worker for worker in expected_workers if worker not in workers]
        if missing:
            raise ValueError(f"{title} is missing worker counts {missing}; found {workers}")
    backends = sorted({row["backend"] for row in values})
    series = {
        backend: {
            int(row["workers"]): float(row[metric] or 0)
            for row in values
            if row["backend"] == backend
        }
        for backend in backends
    }
    max_value = max((value for points in series.values() for value in points.values()), default=1.0) or 1.0

    width = 980
    height = 520
    left = 76
    right = 270
    top = 72
    bottom = 72
    plot_width = width - left - right
    plot_height = height - top - bottom
    palette = ["#2563eb", "#059669", "#d97706", "#7c3aed", "#dc2626", "#0891b2", "#4b5563"]

    def x_for(worker: int) -> float:
        if len(workers) == 1:
            return left + plot_width / 2
        return left + plot_width * workers.index(worker) / (len(workers) - 1)

    def y_for(value: float) -> float:
        return top + plot_height - (plot_height * value / max_value)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="24" y="34" font-family="Segoe UI, Arial, sans-serif" font-size="22" font-weight="700" fill="#18212f">{html.escape(title)}</text>',
        f'<text x="24" y="56" font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#64748b">Throughput across worker counts. Higher lines are better.</text>',
    ]
    if not values:
        parts.append('<text x="24" y="88" font-family="Segoe UI, Arial, sans-serif" font-size="16" fill="#64748b">No successful rows.</text>')

    for fraction in [0, 0.25, 0.5, 0.75, 1.0]:
        value = max_value * fraction
        y = y_for(value)
        parts.extend(
            [
                f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>',
                f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#64748b">{value:.0f}</text>',
            ]
        )
    parts.extend(
        [
            f'<line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" y2="{top + plot_height}" stroke="#94a3b8" stroke-width="1.2"/>',
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" stroke="#94a3b8" stroke-width="1.2"/>',
        ]
    )
    for worker in workers:
        x = x_for(worker)
        parts.extend(
            [
                f'<line x1="{x:.1f}" y1="{top + plot_height}" x2="{x:.1f}" y2="{top + plot_height + 6}" stroke="#94a3b8" stroke-width="1"/>',
                f'<text x="{x:.1f}" y="{top + plot_height + 26}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#334155">{_worker_label(worker)}</text>',
            ]
        )
    parts.extend(
        [
            f'<text x="{left + plot_width / 2:.1f}" y="{height - 20}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#334155">workers</text>',
            f'<text x="20" y="{top + plot_height / 2:.1f}" transform="rotate(-90 20 {top + plot_height / 2:.1f})" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#334155">{html.escape(unit)}</text>',
        ]
    )

    for index, backend in enumerate(backends):
        color = palette[index % len(palette)]
        points = [(worker, series[backend][worker]) for worker in workers if worker in series[backend]]
        polyline = " ".join(f"{x_for(worker):.1f},{y_for(value):.1f}" for worker, value in points)
        if polyline:
            parts.append(f'<polyline points="{polyline}" fill="none" stroke="{color}" stroke-width="3"/>')
        for worker, value in points:
            x = x_for(worker)
            y = y_for(value)
            parts.extend(
                [
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#ffffff" stroke="{color}" stroke-width="3"/>',
                    f'<text x="{x:.1f}" y="{y - 9:.1f}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="#0f172a">{value:.0f}</text>',
                ]
            )
        legend_y = top + index * 24
        legend_x = left + plot_width + 32
        parts.extend(
            [
                f'<line x1="{legend_x}" y1="{legend_y - 4}" x2="{legend_x + 20}" y2="{legend_y - 4}" stroke="{color}" stroke-width="3"/>',
                f'<circle cx="{legend_x + 10}" cy="{legend_y - 4}" r="4" fill="#ffffff" stroke="{color}" stroke-width="3"/>',
                f'<text x="{legend_x + 28}" y="{legend_y}" font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#334155">{html.escape(backend)}</text>',
            ]
        )

    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def _markdown_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "No successful rows."
    lines = [
        "| Rank | Backend | Device | Concurrency | Workers | Seconds | Items/s | MP/s |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, row in enumerate(rows, start=1):
        lines.append(
            "| "
            f"{rank} | {row['backend']} | {row['device']} | {row['concurrency']} | {row['workers']} | "
            f"{float(row['seconds'] or 0):.4f} | {float(row['items_per_sec'] or 0):.2f} | "
            f"{float(row['megapixels_per_sec'] or 0):.2f} |"
        )
    return "\n".join(lines)


def _status_summary(rows: list[dict[str, Any]]) -> str:
    counts = Counter((row["workload"], row["status"]) for row in rows)
    lines = ["| Workload | Status | Count |", "| --- | --- | ---: |"]
    for (workload, status), count in sorted(counts.items()):
        lines.append(f"| {workload} | {status} | {count} |")
    return "\n".join(lines)


def _non_ok_table(rows: list[dict[str, Any]]) -> str:
    non_ok = [row for row in rows if row["status"] != "ok"]
    if not non_ok:
        return "All discovered backends completed successfully."
    lines = [
        "| Workload | Backend | Status | Message |",
        "| --- | --- | --- | --- |",
    ]
    for row in non_ok:
        message = (row["message"] or "").replace("|", "\\|")
        if len(message) > 180:
            message = message[:177] + "..."
        lines.append(f"| {row['workload']} | {row['backend']} | {row['status']} | {message} |")
    return "\n".join(lines)
