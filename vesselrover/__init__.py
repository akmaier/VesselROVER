"""VesselROVER — ROVER-style fusion of vessel segmentations.

Pure fusion, no trained weights of its own: given per-frame (and/or per-method)
binary vessel masks from N independent segmenters, produce one temporally stable
consensus vessel — a "virtual single-frame DSA" — by per-slot voting.

Public API:
    majority_vote(masks, ...)  -> consensus mask for one slot (frame or pixel-set)
    fuse_cine(per_frame_masks) -> per-frame consensus over a cine
    metrics: dice, iou, cl_dice, adjacent_frame_iou, vessel_fraction
"""
from .fuse import majority_vote, fuse_cine
from . import metrics

__all__ = ["majority_vote", "fuse_cine", "metrics"]
__version__ = "0.1.0.dev0"
