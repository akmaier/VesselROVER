# Third-party components

VesselROVER ships **no model weights** and redistributes no third-party data. It only
*fuses* the outputs of segmenters you install yourself. When you use the optional adapters
in `adapters/`, you obtain and abide by each upstream license:

| Segmenter | Upstream | License |
|---|---|---|
| FR-UNet | github.com/lseventeen/FR-UNet | MIT |
| SAM 2   | github.com/facebookresearch/sam2 | Apache-2.0 |
| DeepSA  | upstream repo | check upstream (adapter-call only; no weights shipped) |

Public datasets (DCA1, CHUAC, XCAD, …) are downloaded from their official sources by the
scripts in `data/` / `experiments/`; abide by each dataset's terms.
