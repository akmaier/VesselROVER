"""Minimal, DICOM-free I/O: binary masks as PNG stacks (no clinical formats)."""
from __future__ import annotations

import glob
import os
import re

import numpy as np
from skimage import io as skio


def _numkey(path: str) -> int:
    nums = re.findall(r"\d+", os.path.basename(path))
    return int(nums[-1]) if nums else 0


def load_mask_stack(directory: str, pattern: str = "*.png"):
    """Load a directory of binary mask images as a bool array ``(N, H, W)``."""
    files = sorted(glob.glob(os.path.join(directory, pattern)), key=_numkey)
    if not files:
        raise FileNotFoundError(f"no masks matching {pattern} in {directory}")
    return np.stack([skio.imread(f, as_gray=True) > 0.5 for f in files])


def save_mask(mask, path: str):
    skio.imsave(path, (np.asarray(mask) > 0).astype(np.uint8) * 255,
                check_contrast=False)
