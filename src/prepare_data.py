"""Load and validate the 15 paired LOL eval15 low/high BGR images."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import List

import cv2
import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_EVAL15_DIR = ROOT_DIR / "data" / "eval15"
EXPECTED_PAIRS = 15
VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass(frozen=True)
class ImagePair:
    """One validated (low-light, normal-light reference) BGR uint8 pair."""

    name: str
    low_bgr: np.ndarray
    high_bgr: np.ndarray
    low_path: Path
    high_path: Path


def _numeric_sort_key(filename: str) -> tuple:
    stem = Path(filename).stem
    return (0, int(stem), filename) if stem.isdigit() else (1, 0, filename)


def load_eval15_pairs(dataset_dir: Path = DEFAULT_EVAL15_DIR) -> List[ImagePair]:
    """Load and strictly validate all 15 low/high pairs from LOL eval15."""
    low_dir = Path(dataset_dir) / "low"
    high_dir = Path(dataset_dir) / "high"

    if not low_dir.is_dir() or not high_dir.is_dir():
        raise FileNotFoundError(
            f"LOL eval15 directories not found at '{dataset_dir}'. "
            "Run `python data/download_data.py` first."
        )

    low_map = {
        p.name: p
        for p in low_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_EXTS
    }
    high_map = {
        p.name: p
        for p in high_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_EXTS
    }

    if len(low_map) != EXPECTED_PAIRS or len(high_map) != EXPECTED_PAIRS:
        raise ValueError(
            f"Expected {EXPECTED_PAIRS} pairs in eval15; "
            f"found {len(low_map)} low and {len(high_map)} high images."
        )
    if set(low_map.keys()) != set(high_map.keys()):
        raise ValueError(
            "Filename mismatch between eval15/low and eval15/high: "
            f"low-only={sorted(set(low_map) - set(high_map))}, "
            f"high-only={sorted(set(high_map) - set(low_map))}"
        )

    pairs: List[ImagePair] = []
    for name in sorted(low_map.keys(), key=_numeric_sort_key):
        lp, hp = low_map[name], high_map[name]
        low_bgr = cv2.imread(str(lp), cv2.IMREAD_COLOR)
        high_bgr = cv2.imread(str(hp), cv2.IMREAD_COLOR)
        if low_bgr is None or high_bgr is None:
            raise ValueError(f"Failed to read image pair: {name}")
        if low_bgr.dtype != np.uint8 or high_bgr.dtype != np.uint8:
            raise ValueError(f"Unexpected dtype for {name}: {low_bgr.dtype}, {high_bgr.dtype}")
        if low_bgr.ndim != 3 or low_bgr.shape[2] != 3:
            raise ValueError(f"Expected 3-channel BGR image for {name}, got {low_bgr.shape}")
        if low_bgr.shape != high_bgr.shape:
            raise ValueError(
                f"Shape mismatch for {name}: low={low_bgr.shape}, high={high_bgr.shape}"
            )
        pairs.append(
            ImagePair(
                name=name,
                low_bgr=low_bgr,
                high_bgr=high_bgr,
                low_path=lp,
                high_path=hp,
            )
        )

    return pairs


def summarize_dataset(pairs: List[ImagePair]) -> None:
    """Print concise integrity and brightness summary statistics."""
    total_bytes = sum(p.low_path.stat().st_size + p.high_path.stat().st_size for p in pairs)
    resolutions = sorted({f"{p.low_bgr.shape[1]}x{p.low_bgr.shape[0]}" for p in pairs})
    low_v_means = [float(cv2.cvtColor(p.low_bgr, cv2.COLOR_BGR2HSV)[:, :, 2].mean()) for p in pairs]
    high_v_means = [float(cv2.cvtColor(p.high_bgr, cv2.COLOR_BGR2HSV)[:, :, 2].mean()) for p in pairs]

    print(f"Loaded and validated {len(pairs)} LOL eval15 pairs")
    print(f"  Resolutions       : {', '.join(resolutions)}")
    print(f"  Total disk size   : {total_bytes / (1024 * 1024):.2f} MB")
    print(f"  Mean V (low)      : {np.mean(low_v_means):.2f} +/- {np.std(low_v_means):.2f} "
          f"(min={np.min(low_v_means):.2f}, max={np.max(low_v_means):.2f})")
    print(f"  Mean V (high ref) : {np.mean(high_v_means):.2f} +/- {np.std(high_v_means):.2f} "
          f"(min={np.min(high_v_means):.2f}, max={np.max(high_v_means):.2f})")
    print("  Files             :", ", ".join(p.name for p in pairs))


if __name__ == "__main__":
    summarize_dataset(load_eval15_pairs())
