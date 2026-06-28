from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .system import BackendAvailability, command_exists, ffmpeg_decoder_available, optional_import
from .timing import skipped_result, timed_result
from .types import BenchmarkResult, WorkStats


@dataclass(frozen=True)
class VideoBackend:
    name: str
    device: str
    loader: Callable[[Path, int | None], WorkStats]
    availability: Callable[[], BackendAvailability]


def video_backends() -> list[VideoBackend]:
    return [
        VideoBackend("opencv_video_capture", "cpu", load_opencv_video, lambda: optional_import("cv2")),
        VideoBackend("ffmpeg_raw_pipe", "cpu", load_ffmpeg_raw_pipe, available_ffmpeg),
        VideoBackend("ffmpeg_h264_cuvid_raw_pipe", "cuda", load_ffmpeg_cuvid_raw_pipe, available_ffmpeg_cuvid),
        VideoBackend("torchvision_read_video", "cpu", load_torchvision_read_video, available_torchvision_read_video),
        VideoBackend("pyav", "cpu", load_pyav_video, lambda: optional_import("av")),
        VideoBackend("decord_cpu", "cpu", load_decord_cpu_video, lambda: optional_import("decord")),
        VideoBackend("decord_gpu", "cuda", load_decord_gpu_video, available_decord_gpu),
        VideoBackend("torchcodec_cpu", "cpu", load_torchcodec_cpu_video, lambda: optional_import("torchcodec")),
        VideoBackend("torchcodec_cuda", "cuda", load_torchcodec_cuda_video, available_torchcodec_cuda),
    ]


def benchmark_videos(
    *,
    video_path: Path,
    repeats: int,
    warmups: int,
    limit: int | None,
    versions: str,
    cuda: str,
) -> list[BenchmarkResult]:
    results: list[BenchmarkResult] = []
    if not video_path.exists():
        message = f"missing video {video_path}"
        return [
            skipped_result(
                workload="video",
                backend=backend.name,
                device=backend.device,
                concurrency="serial",
                workers=1,
                repeats=repeats,
                warmups=warmups,
                versions=versions,
                cuda=cuda,
                message=message,
            )
            for backend in video_backends()
        ]

    for backend in video_backends():
        availability = backend.availability()
        if not availability.available:
            results.append(
                skipped_result(
                    workload="video",
                    backend=backend.name,
                    device=backend.device,
                    concurrency="serial",
                    workers=1,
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
                workload="video",
                backend=backend.name,
                device=backend.device,
                concurrency="serial",
                workers=1,
                repeats=repeats,
                warmups=warmups,
                versions=versions,
                cuda=cuda,
                fn=lambda b=backend: b.loader(video_path, limit),
            )
        )
    return results


def load_opencv_video(path: Path, limit: int | None) -> WorkStats:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV failed to open {path}")
    count = 0
    shape: tuple[int, ...] | None = None
    dtype = ""
    try:
        while limit is None or count < limit:
            ok, frame = cap.read()
            if not ok:
                break
            count += 1
            if shape is None:
                shape = frame.shape
                dtype = str(frame.dtype)
    finally:
        cap.release()
    return _video_stats(count, shape, dtype)


def load_ffmpeg_raw_pipe(path: Path, limit: int | None) -> WorkStats:
    return _load_ffmpeg_pipe(path, limit, [])


def load_ffmpeg_cuvid_raw_pipe(path: Path, limit: int | None) -> WorkStats:
    return _load_ffmpeg_pipe(path, limit, ["-c:v", "h264_cuvid"])


def load_pyav_video(path: Path, limit: int | None) -> WorkStats:
    import av

    count = 0
    shape: tuple[int, ...] | None = None
    dtype = ""
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            arr = frame.to_ndarray(format="rgb24")
            count += 1
            if shape is None:
                shape = arr.shape
                dtype = str(arr.dtype)
            if limit is not None and count >= limit:
                break
    return _video_stats(count, shape, dtype)


def load_torchvision_read_video(path: Path, limit: int | None) -> WorkStats:
    from torchvision.io import read_video

    frames, _audio, _info = read_video(str(path), pts_unit="sec", output_format="TCHW")
    if limit is not None:
        frames = frames[:limit]
    if len(frames) == 0:
        raise ValueError("decoded zero frames")
    shape = tuple(int(dim) for dim in frames[0].shape)
    return WorkStats(
        item_count=int(frames.shape[0]),
        pixels_per_item=int(np.prod(shape[-2:])),
        dtype=str(frames.dtype).replace("torch.", ""),
        shape=str(shape),
    )


def load_decord_cpu_video(path: Path, limit: int | None) -> WorkStats:
    import decord

    reader = decord.VideoReader(str(path), ctx=decord.cpu(0))
    return _load_decord_reader(reader, limit)


def load_decord_gpu_video(path: Path, limit: int | None) -> WorkStats:
    import decord

    reader = decord.VideoReader(str(path), ctx=decord.gpu(0))
    return _load_decord_reader(reader, limit)


def load_torchcodec_cpu_video(path: Path, limit: int | None) -> WorkStats:
    return _load_torchcodec(path, limit, "cpu")


def load_torchcodec_cuda_video(path: Path, limit: int | None) -> WorkStats:
    return _load_torchcodec(path, limit, "cuda")


def available_ffmpeg() -> BackendAvailability:
    if not command_exists("ffmpeg"):
        return BackendAvailability(False, "ffmpeg executable not found")
    return BackendAvailability(True, "")


def available_ffmpeg_cuvid() -> BackendAvailability:
    if not command_exists("ffmpeg"):
        return BackendAvailability(False, "ffmpeg executable not found")
    if not ffmpeg_decoder_available("h264_cuvid"):
        return BackendAvailability(False, "ffmpeg h264_cuvid decoder not available")
    return BackendAvailability(True, "")


def available_torchvision_read_video() -> BackendAvailability:
    status = optional_import("torchvision")
    if not status.available:
        return status
    try:
        import torchvision.io as io
    except Exception as exc:
        return BackendAvailability(False, f"{type(exc).__name__}: {exc}")
    if not hasattr(io, "read_video"):
        return BackendAvailability(False, "torchvision.io.read_video is not available in this torchvision build")
    return BackendAvailability(True, "")


def available_decord_gpu() -> BackendAvailability:
    decord_status = optional_import("decord")
    if not decord_status.available:
        return decord_status
    try:
        import decord

        decord.gpu(0)
    except Exception as exc:
        return BackendAvailability(False, f"{type(exc).__name__}: {exc}")
    return BackendAvailability(True, "")


def available_torchcodec_cuda() -> BackendAvailability:
    codec_status = optional_import("torchcodec")
    if not codec_status.available:
        return codec_status
    torch_status = optional_import("torch")
    if not torch_status.available:
        return torch_status
    import torch

    if not torch.cuda.is_available():
        return BackendAvailability(False, "torch.cuda.is_available() is false")
    return BackendAvailability(True, "")


def _load_ffmpeg_pipe(path: Path, limit: int | None, decoder_args: list[str]) -> WorkStats:
    width, height = _probe_video_size(path)
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        *decoder_args,
        "-i",
        str(path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    frame_bytes = width * height * 3
    count = 0
    try:
        assert proc.stdout is not None
        while limit is None or count < limit:
            data = proc.stdout.read(frame_bytes)
            if not data:
                break
            if len(data) != frame_bytes:
                raise ValueError(f"partial frame from ffmpeg: {len(data)} bytes")
            count += 1
        proc.stdout.close()
        stderr = proc.stderr.read().decode(errors="replace") if proc.stderr is not None else ""
        code = proc.wait(timeout=10)
        if limit is None and code != 0:
            raise ValueError(stderr.strip() or f"ffmpeg exited with {code}")
        if limit is not None and proc.poll() is None:
            proc.terminate()
    finally:
        if proc.poll() is None:
            proc.kill()
    return WorkStats(item_count=count, pixels_per_item=width * height, dtype="uint8", shape=str((height, width, 3)))


def _probe_video_size(path: Path) -> tuple[int, int]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"OpenCV failed to probe {path}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid video dimensions {width}x{height}")
    return width, height


def _load_decord_reader(reader, limit: int | None) -> WorkStats:
    count = len(reader) if limit is None else min(limit, len(reader))
    if count == 0:
        return _video_stats(0, None, "")
    first = reader[0].asnumpy()
    for index in range(1, count):
        _ = reader[index]
    return WorkStats(item_count=count, pixels_per_item=int(np.prod(first.shape[:2])), dtype=str(first.dtype), shape=str(first.shape))


def _load_torchcodec(path: Path, limit: int | None, device: str) -> WorkStats:
    import torch
    from torchcodec.decoders import VideoDecoder

    decoder = VideoDecoder(str(path), device=device)
    total = len(decoder)
    count = total if limit is None else min(limit, total)
    if count == 0:
        return _video_stats(0, None, "")
    first = decoder[0]
    for index in range(1, count):
        _ = decoder[index]
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    shape = tuple(int(dim) for dim in first.shape)
    pixels = int(np.prod(shape[-2:])) if len(shape) >= 3 else int(np.prod(shape[:2]))
    return WorkStats(item_count=count, pixels_per_item=pixels, dtype=str(first.dtype).replace("torch.", ""), shape=str(shape))


def _video_stats(count: int, shape: tuple[int, ...] | None, dtype: str) -> WorkStats:
    if count <= 0 or shape is None:
        raise ValueError("decoded zero frames")
    return WorkStats(item_count=count, pixels_per_item=int(np.prod(shape[:2])), dtype=dtype, shape=str(shape))
