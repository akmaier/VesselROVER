"""Segmentation-accuracy and temporal-stability metrics.

- ``dice``, ``iou``            : overlap vs a reference (needs ground truth).
- ``cl_dice``                  : topology overlap (Shit et al., CVPR 2021).
- ``adjacent_frame_iou``       : temporal stability of a cine (no GT needed).
- ``vessel_fraction``          : how much of the (FOV) area is labelled vessel.
"""
from __future__ import annotations

import numpy as np
from skimage.morphology import skeletonize


def dice(a, b) -> float:
    a, b = np.asarray(a) > 0, np.asarray(b) > 0
    denom = a.sum() + b.sum()
    return 1.0 if denom == 0 else float(2.0 * (a & b).sum() / denom)


def iou(a, b) -> float:
    a, b = np.asarray(a) > 0, np.asarray(b) > 0
    union = (a | b).sum()
    return 1.0 if union == 0 else float((a & b).sum() / union)


def cl_dice(pred, gt) -> float:
    """Hard clDice: harmonic mean of topology precision and sensitivity."""
    pred, gt = np.asarray(pred) > 0, np.asarray(gt) > 0
    sp, sg = skeletonize(pred), skeletonize(gt)
    tprec = 1.0 if sp.sum() == 0 else (sp & gt).sum() / sp.sum()
    tsens = 1.0 if sg.sum() == 0 else (sg & pred).sum() / sg.sum()
    return 0.0 if (tprec + tsens) == 0 else float(2 * tprec * tsens / (tprec + tsens))


def adjacent_frame_iou(masks) -> float:
    """Mean IoU between consecutive frames — the paper's temporal-stability metric."""
    vals = [iou(masks[i], masks[i + 1]) for i in range(len(masks) - 1)]
    return float(np.mean(vals)) if vals else float("nan")


def vessel_fraction(mask, fov=None) -> float:
    m = np.asarray(mask) > 0
    denom = (np.asarray(fov) > 0).sum() if fov is not None else m.size
    return float(m.sum() / denom) if denom else 0.0
