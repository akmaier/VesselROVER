"""ROVER-style fusion of vessel segmentations.

The method is a per-slot vote, repurposing ROVER (Fiscus, ASRU 1997) from speech
recognition and echoing the label-fusion tradition in medical imaging (STAPLE,
Warfield et al. 2004). It has NO trained parameters: the "hypotheses" are the
per-frame masks of several segmenters (and/or the per-frame masks of one segmenter
across a cine); we keep a pixel where a quorum of hypotheses agree, then drop tiny
disconnected islands so the consensus stays a coherent vessel tree.

Note (see the paper): with N = 2 a majority quorum collapses to a *union*, which
accumulates both methods' false positives. A genuine consensus needs N >= 3.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def majority_vote(masks, quorum: int | None = None, min_island: int = 25):
    """Per-pixel vote over ``N`` binary masks of identical shape.

    Parameters
    ----------
    masks : sequence of array_like
        ``N`` binary masks (bool or 0/1), all the same ``H x W``.
    quorum : int, optional
        Votes required to keep a pixel. Default ``floor(N/2) + 1`` (strict
        majority). Use ``quorum=1`` for a union, ``quorum=N`` for an intersection.
    min_island : int
        Drop connected components smaller than this many pixels (0 disables).

    Returns
    -------
    numpy.ndarray of bool
        The consensus mask.
    """
    m = np.asarray(masks) > 0
    if m.ndim != 3:
        raise ValueError("masks must be a stack of N 2-D binary masks (N,H,W)")
    n = m.shape[0]
    if quorum is None:
        quorum = (n // 2) + 1
    consensus = m.sum(axis=0) >= quorum
    if min_island and consensus.any():
        consensus = _drop_small(consensus, min_island)
    return consensus


def fuse_cine(per_frame_masks, **kwargs):
    """Fuse a cine frame-by-frame.

    Parameters
    ----------
    per_frame_masks : sequence
        One entry per frame; each entry is a sequence of ``N`` method-masks.

    Returns
    -------
    list of numpy.ndarray
        One consensus mask per frame.
    """
    return [majority_vote(frame, **kwargs) for frame in per_frame_masks]


def _drop_small(mask, min_size: int):
    labelled, k = ndimage.label(mask)
    if k == 0:
        return mask
    sizes = ndimage.sum(np.ones_like(labelled), labelled, index=np.arange(1, k + 1))
    keep = [i + 1 for i, s in enumerate(sizes) if s >= min_size]
    return np.isin(labelled, keep)
