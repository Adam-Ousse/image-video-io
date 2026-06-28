from __future__ import annotations

from pathlib import Path

import numpy as np

from image_video_io_bench.masks import load_cv2, load_pil_numpy, load_torchvision, pil_baseline, validate_mask_loader


MASK_DIR = Path("instances/0000")


def test_mask_loaders_match_pil_baseline() -> None:
    files = sorted(str(path) for path in MASK_DIR.glob("*.png"))[:3]
    assert files
    baseline = pil_baseline(files)

    validate_mask_loader(files, load_pil_numpy, baseline)
    validate_mask_loader(files, load_cv2, baseline)
    validate_mask_loader(files, load_torchvision, baseline)

    first = baseline[0]
    assert first.dtype == np.uint16
    assert first.shape == (375, 1242)
