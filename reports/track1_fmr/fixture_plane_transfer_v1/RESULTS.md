# Predicting a hidden fixture point with uncertain camera timing

Eight deterministic windows per source video were selected from unique valid camera timestamps with manually annotated sink or hob masks. Window starts were spaced by at least two seconds. A two-second buffer excluded every previous v4 native episode. These are fresh times in previously studied videos. Of 1,121 held-out first-pair targets, 1,022 had third-view forward/backward LK scoring correspondences. Source frames use exact PTS. Pose reconstruction was offline.

For each candidate pose timing (previous, recorded, next), fit a plane in first-camera inverse depth to peer points. For ray x and inverse depth aᵀx the projected ray in another camera is proportional to Rx + t(aᵀx). Cross-fit two interleaved spatial folds of peers, assigning up to ten pixels of loss per peer including invalid projections. Fit the final plane on all peers. Mix positive-depth projections using weights proportional to exp(−mean validation error in pixels), with twice the prior weight on nominal. These weights are heuristic. Targets never enter fitting or weighting. The third camera pose is supplied to transfer; third-image pixels enter only LK scoring and the image-updated affine comparator. Candidate poses are neighboring samples and the positive shift uses a future offline pose.

| Comparator | All available | Paired points | Comparator mean px | Adaptive mixture mean px |
|---|---:|---:|---:|---:|
| nominal_plane | 1006 | 1006 | 1.949 | 1.563 |
| fixed | 1007 | 1007 | 1.757 | 1.562 |
| selected | 1007 | 1007 | 1.449 | 1.562 |
| triangulated | 170 | 167 | 1.188 | 2.285 |
| velocity | 1022 | 1007 | 7.286 | 1.562 |
| affine | 1016 | 1007 | 0.536 | 1.562 |

The fixed mixture uses identical candidate planes and prior weights without validation weighting. The selected model uses the single lowest validation loss. Individual triangulation uses the original two-degree parallax and one-pixel reprojection gates. Affine uses observed third-view neighboring pixels. Coverage differences make the paired columns essential. The error is a 640 × 360 image-space proxy. Metric depth, independent surface identity, runtime qualification and SOTA ranking remain open.

Prior work jointly estimated two-camera geometry and temporal offset. This experiment specializes timing uncertainty to a monocular video and an externally reconstructed camera trajectory. [Albl et al.](https://arxiv.org/abs/1704.06843)

Run scripts/exp_track1_fmr/11_fixture_plane_transfer.py in the existing Track 1 environment. windows.json records every window, denominator, mask ID, fitted timing losses and per-target errors. The implementation is src/track1_fmr/fixture_plane.py. The synthetic regression checks unseen-point prediction, scale invariance and pure-rotation degeneracy.
