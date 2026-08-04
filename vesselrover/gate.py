"""FOV/collimator + coronary-region gate.

Removes static non-vessel structure (collimator rim, spine) before/while fusing.
Full port from the ClearStent pipeline (collimator-FOV mask + the coronary-region
gate = largest closed connected component of the vote union) lands in a later
milestone. For now this is a passthrough that only applies an optional FOV mask.
"""
from __future__ import annotations

import numpy as np


def apply_gate(mask, fov=None):
    m = np.asarray(mask) > 0
    if fov is not None:
        m = m & (np.asarray(fov) > 0)
    return m
