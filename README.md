# VesselROVER

**Temporally stable coronary vessel extraction from single-plane X-ray angiography, by ROVER-style fusion.**

VesselROVER fuses the per-frame vessel masks of several segmenters (and/or the per-frame
masks of one segmenter across a cine) into one stable consensus vessel — a *virtual
single-frame DSA*. It repurposes **ROVER** (Fiscus, ASRU 1997) from speech recognition and
echoes medical-imaging label fusion (**STAPLE**, Warfield et al. 2004). The method is **pure
fusion: it has no trained weights of its own** — you bring your own segmenter(s); VesselROVER
votes their outputs into a consensus.

> **No clinical data here.** This repository is code + public/synthetic data only. Our
> clinical results are on a private cohort (Shanghai Chest Hospital) that cannot be shared;
> the paper reports those numbers, and this repo reproduces the *method* on public data. A CI
> data-safety scan (`scripts/leak_scan.py`) blocks any patient-derived file from being committed.

## Install
```bash
pip install -e ".[dev]"
```

## Quickstart
```python
import numpy as np
from vesselrover import majority_vote, fuse_cine, metrics

# three per-frame masks from three segmenters (H x W bool), same frame:
consensus = majority_vote([mask_frunet, mask_deepsa, mask_classical])

# a whole cine (list of frames, each a list of N method-masks):
fused = fuse_cine(per_frame_masks)
print("temporal stability:", metrics.adjacent_frame_iou(fused))
```

## Run on your own angiograms
1. Segment each frame with any segmenter(s) — FR-UNet, DeepSA, SAM2, a classical Frangi
   filter, … (see `adapters/`; the interface is just `frame -> mask`).
2. Stack the per-frame masks and call `fuse_cine` (or `majority_vote` per frame).
3. Evaluate with `vesselrover.metrics` — adjacent-frame IoU for temporal stability;
   Dice / IoU / clDice if you have ground truth.

## Reproduce the paper
- `data/README.md` — fetch a public XCA dataset (e.g. DCA1); **no patient data**.
- `experiments/` — regenerate the public-data figures/tables.
- `paper/` — the SPIE Medical Imaging manuscript sources.

## Cite
See `CITATION.cff` (SPIE Medical Imaging paper — provisional).

## License
MIT (`LICENSE`). Third-party segmenters keep their own licenses (`THIRD_PARTY.md`);
VesselROVER ships **no weights**.
