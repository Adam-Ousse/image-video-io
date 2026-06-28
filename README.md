# image-video-io

Benchmarks for loading KITTI-MOTS style 16-bit PNG instance masks and video
frames through several CPU and GPU-capable IO paths.

The default workload is:

- masks: `instances/0000/*.png`
- video: `videos/28889-372617786.mp4`

The mask PNGs are single-channel `uint16` images. Object IDs can be interpreted
with:

```python
class_id = obj_id // 1000
obj_instance_id = obj_id % 1000
```

## Setup

Use `uv` to create the virtual environment and install the benchmark package:

```powershell
.\scripts\setup_uv.ps1
```

The setup script defaults to the PyTorch CUDA 13.2 wheel index because this
machine reports an NVIDIA CUDA 13.2 driver. Override it if needed:

```powershell
$env:TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu130"
.\scripts\setup_uv.ps1
```

If CUDA PyTorch is already installed in the system Python and you want a fast
local benchmark environment, reuse system site packages:

```powershell
.\scripts\setup_uv.ps1 -UseSystemSitePackages
```

Optional loaders such as TorchCodec, PyAV, Decord, imageio, and pypng are
detected at runtime. If a backend is missing or incompatible, the benchmark
marks it as skipped instead of failing the whole run.

## Run Benchmarks

```powershell
uv run image-video-io-bench
```

For a longer run with explicit worker counts and CSV output:

```powershell
uv run image-video-io-bench --repeats 5 --workers 1,2,4,8 --out results/benchmark.csv
```

For a quick smoke test:

```powershell
uv run image-video-io-bench --limit 3 --repeats 1 --warmups 0 --workers 1 --out results/smoke.csv
```

## What Is Measured

Mask backends:

- PIL to NumPy
- OpenCV `cv2.imread(..., IMREAD_UNCHANGED)`
- torchvision `read_file + decode_png`
- pypng if installed
- CPU decode plus CUDA transfer variants for PIL, OpenCV, and torchvision

Video backends:

- OpenCV `VideoCapture`
- FFmpeg raw-frame pipe
- FFmpeg CUDA/NVDEC path with `h264_cuvid` when available
- PyAV if installed
- Decord CPU/GPU if installed and working
- TorchCodec CPU/CUDA if installed and compatible

The CSV includes timing, throughput, dtype/shape, backend status, package
versions, and CUDA metadata.

## Minimal Fast Paths

These snippets replicate the main winning approaches from the current benchmark.

Fastest mask loader in this run: torchvision PNG decode with 8 threads.

```python
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from torchvision.io import ImageReadMode, decode_png, read_file


def load_mask_torchvision(path: str):
    return decode_png(read_file(path), mode=ImageReadMode.GRAY)


paths = sorted(str(path) for path in Path("instances/0000").glob("*.png"))
with ThreadPoolExecutor(max_workers=8) as pool:
    masks = list(pool.map(load_mask_torchvision, paths))
```

PIL and OpenCV baselines:

```python
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def load_mask_pil(path: str) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image)


def load_mask_cv2(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(path)
    return image


paths = sorted(str(path) for path in Path("instances/0000").glob("*.png"))
with ThreadPoolExecutor(max_workers=8) as pool:
    pil_masks = list(pool.map(load_mask_pil, paths))
    cv2_masks = list(pool.map(load_mask_cv2, paths))
```

Fastest video loader in this run: TorchCodec on CUDA.

```python
import torch
from torchcodec.decoders import VideoDecoder


decoder = VideoDecoder("videos/28889-372617786.mp4", device="cuda")
frames = [decoder[index] for index in range(len(decoder))]

if torch.cuda.is_available():
    torch.cuda.synchronize()
```

## Tests

```powershell
uv run pytest
```

<!-- BENCHMARK_RESULTS_START -->

## Latest Results

Full report: [`docs/benchmark/latest.md`](docs/benchmark/latest.md)

CSV: `results/benchmark.csv`

![Mask throughput](docs/benchmark/masks_mpx_per_sec.svg)

![Mask thread scaling line plot](docs/benchmark/masks_threads_line_workers_1_2_4_8.svg)

![Mask process scaling line plot](docs/benchmark/masks_processes_line_workers_1_2_4_8.svg)

![Mask thread scaling](docs/benchmark/masks_threads_scaling.svg)

![Mask process scaling](docs/benchmark/masks_processes_scaling.svg)

![Video throughput](docs/benchmark/video_mpx_per_sec.svg)

<!-- BENCHMARK_RESULTS_END -->

