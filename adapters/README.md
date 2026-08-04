# Segmenter adapters (bring your own weights)

VesselROVER fuses masks; it does not segment. These optional adapters wrap common
segmenters so their per-frame masks plug into `vesselrover`. **We ship no weights** — install
each upstream and point the adapter at your own checkpoint.

The interface is trivial: any callable `frame (H,W) -> mask (H,W) bool` works. Planned
adapters: FR-UNet, DeepSA, SAM2, and a self-contained classical Frangi baseline (see
`THIRD_PARTY.md`).
