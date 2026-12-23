"""Low-light image enhancement methods (COM404 Lecture L3 - Image Formation).

Implements three deterministic methods on uint8 BGR images:
  1. Baseline: Gamma Correction (gamma = 0.4) applied directly on BGR channels.
  2. Global Histogram Equalisation (Global HE): cv2.equalizeHist strictly on HSV V-channel.
  3. Local Histogram Equalisation (CLAHE): cv2.createCLAHE(clipLimit=2.0,
     tileGridSize=(8, 8)) strictly on HSV V-channel.
"""

from __future__ import annotations

import random
from typing import Dict

import cv2
import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Final locked hyperparameters (reported in README.md and report/report.pdf).
GAMMA = 0.4
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)


def _validate_bgr_uint8(image_bgr: np.ndarray) -> None:
    if image_bgr.dtype != np.uint8 or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(
            f"Expected uint8 BGR image of shape (H, W, 3), got {image_bgr.dtype} {image_bgr.shape}"
        )


def gamma_correction_bgr(image_bgr: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    """Apply power-law gamma correction directly to a BGR uint8 image.

    Mapping: s = 255 * (r / 255)^gamma, implemented via a 256-entry LUT.
    """
    _validate_bgr_uint8(image_bgr)
    if gamma <= 0:
        raise ValueError(f"Gamma must be positive, got {gamma}")
    indices = np.arange(256, dtype=np.float64) / 255.0
    lut = np.clip(np.rint(np.power(indices, gamma) * 255.0), 0, 255).astype(np.uint8)
    return cv2.LUT(image_bgr, lut)


def global_he_v_channel(image_bgr: np.ndarray) -> np.ndarray:
    """Apply global histogram equalisation strictly to the HSV V (Value) channel."""
    _validate_bgr_uint8(image_bgr)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = cv2.equalizeHist(hsv[:, :, 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def clahe_v_channel(
    image_bgr: np.ndarray,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    tile_grid_size: tuple[int, int] = CLAHE_TILE_GRID_SIZE,
) -> np.ndarray:
    """Apply CLAHE strictly to the HSV V (Value) channel."""
    _validate_bgr_uint8(image_bgr)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    hsv[:, :, 2] = clahe.apply(hsv[:, :, 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def enhance_all(image_bgr: np.ndarray) -> Dict[str, np.ndarray]:
    """Run all enhancement methods and return a keyed dictionary of BGR outputs."""
    return {
        "gamma": gamma_correction_bgr(image_bgr, gamma=GAMMA),
        "global_he": global_he_v_channel(image_bgr),
        "clahe": clahe_v_channel(
            image_bgr,
            clip_limit=CLAHE_CLIP_LIMIT,
            tile_grid_size=CLAHE_TILE_GRID_SIZE,
        ),
    }
