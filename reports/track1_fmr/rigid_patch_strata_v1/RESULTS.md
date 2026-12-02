# Native fixture and foreground comparison

All 20 triplets were replayed. The script checked the timestamps and every original field of all 345 paired scores against rigid_patch_probe_v1/native.json. Pixel errors use the 640 × 360 undistorted tracking grid. The third-view reference is FB-checked LK.

A point was assigned to the interior of an independently drawn first-frame manual VISOR mask after mapping its undistorted coordinate back to the annotation image. Two working-grid pixels around boundaries and ambiguous overlaps were excluded from the semantic groups. Sink and hob were designated fixed installations. Remaining manual masks identify foreground material but cannot establish motion. The exploratory motion screen required three other interior features in the same mask with median first-to-second-view epipolar error above 3 px. This pose-dependent screen is independent of the third-view score but cannot certify physical movement. Zero scored points met it.

| First-view assignment | Paired points | Contributing episodes | Static geometry mean px | Affine mean px |
|---|---:|---:|---:|---:|
| Fixed installation (all hob) | 52 | 3 | 2.91 | 1.17 |
| Annotated foreground | 6 | 4 | 9.10 | 2.77 |
| Boundary or overlap | 15 | 4 | 2.97 | 1.60 |
| Unlabeled | 272 | 7 | 6.86 | 1.51 |

| Hob episode by source | Points | Static geometry mean px | Affine mean px |
|---|---:|---:|---:|
| P03_112 | 14 | 0.50 | 0.79 |
| P11_16 | 14 | 8.86 | 1.18 |
| P22_117 | 24 | 0.85 | 1.39 |

Geometry won on two fixtures but lost substantially on the third. The pooled fixture deficit therefore does not require moving-object contamination. The experiment does not isolate pose timing, pose error, depth conditioning or tracking errors. Only triangulation survivors enter the paired scores, which selects against independently moving features. The cohort cannot establish comparative accuracy on verified moving material. The next diagnostic is a matched per-view pose-alignment and depth-conditioning check on P11_16 with P03_112 and P22_117 as controls.

Reproduce from the project root using the Python environment in the preceding probe report and running scripts/exp_track1_fmr/09_stratify_native_geometry.py. points.json stores case assignments, mask IDs, epipolar peer support and original scores. summary.json contains the grouped means.

The median of the per-target peer epipolar medians in the first two views was 0.19 px for P03_112, 2.05 px for P11_16 and 0.56 px for P22_117. P11_16 already shows weaker geometric agreement before third-view scoring. This localizes a discrepancy without identifying its cause. The repository test suite passed 308 tests with 18 warnings.
