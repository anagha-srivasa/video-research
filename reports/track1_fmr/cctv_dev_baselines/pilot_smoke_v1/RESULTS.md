# MEVA Development Baseline Run (Milestone 1)

## Frozen Environment and Data Contract

- **Catalog generation:** `9a22552fd6dc843b8412a779aba777822ec766f0c21b9b333b0f0f284a06889d`
- **Git revision:** `1e0d25db6d884acdb5f0f5b6c83edd2b0961edde`
- **Host:** `macOS-26.5.2-arm64-arm-64bit-Mach-O` (`16` CPUs)
- **Pinned threads:** `OPENBLAS=1`, `OMP=1`, `cv2=16`, `OpenCL=False`, `torch=1`
- **Coordinate contract:** `native_pixel_xyxy` (`{'box': 'px', 'mean': 'px_and_px_per_s', 'covariance': 'px2_and_px2_per_s2'}`)
- **Earlier pilot exposure (3 clips):** `2018-03-05.13-20-01.13-25-01.bus.G331`, `2018-03-07.16-50-07.16-55-07.hospital.G301`, `2018-03-11.14-20-00.14-25-00.school.G420`

## Sparse-Positive Coverage (One-to-One Matching, Cold-Start Preserved)

| Candidate | Mode | Frames | Prop/Frame | Known Boxes | IoU≥0.30 | IoU≥0.50 | Cam-Macro ≥0.30 | Cam-Macro ≥0.50 | Untouched Clips ≥0.50 | Untouched Cams Macro ≥0.50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FrameDiff (320) | `observations` | 27,009 | 0.95 | 1,904 | 1.42% | 0.63% | 2.07% | 0.75% | — | — |
| FrameDiff (640) | `observations` | 27,009 | 1.01 | 1,904 | 5.51% | 2.00% | 11.41% | 4.92% | — | — |
| MOG2 (320) | `observations` | 27,009 | 1.68 | 1,904 | 19.96% | 8.61% | 36.57% | 19.66% | — | — |
| MOG2 (640) | `observations` | 27,009 | 1.89 | 1,904 | 28.57% | 13.60% | 38.48% | 21.38% | — | — |
| DorsalFlux (160, proposals) | `observations` | 27,009 | 0.45 | 1,904 | 0.74% | 0.16% | 3.95% | 0.58% | — | — |
| DorsalPipeline (160, all tracks) | `tracks_all` | 27,009 | 11.89 | 1,904 | 1.79% | 0.32% | 10.65% | 0.64% | — | — |
| DorsalPipeline (160, observed) | `tracks_observed` | 27,009 | 8.51 | 1,904 | 0.95% | 0.16% | 4.55% | 0.58% | — | — |
| DorsalPipeline (160, predicted) | `tracks_predicted` | 27,009 | 3.39 | 1,904 | 1.37% | 0.26% | 7.34% | 0.09% | — | — |
| MOG2(640) + CV-IoU (all tracks) | `tracks_all` | 27,009 | 2.53 | 1,904 | 29.25% | 8.51% | 38.19% | 20.68% | — | — |
| MOG2(640) + CV-IoU (observed) | `tracks_observed` | 27,009 | 1.89 | 1,904 | 28.05% | 8.51% | 37.77% | 20.68% | — | — |
| MOG2(640) + CV-IoU (predicted) | `tracks_predicted` | 27,009 | 0.64 | 1,904 | 1.73% | 0.00% | 1.13% | 0.00% | — | — |
| MOG2(640) + Stationary (all tracks) | `tracks_all` | 27,009 | 2.55 | 1,904 | 24.79% | 4.83% | 28.20% | 10.96% | — | — |
| MOG2(640) + Stationary (observed) | `tracks_observed` | 27,009 | 1.89 | 1,904 | 23.69% | 4.83% | 27.82% | 10.96% | — | — |
| MOG2(640) + Stationary (predicted) | `tracks_predicted` | 27,009 | 0.66 | 1,904 | 1.47% | 0.00% | 0.51% | 0.00% | — | — |

## Target Size and Motion Strata (Pooled IoU≥0.50 / IoU≥0.30)

Denominators in `train` (total 294,333 boxes across 57,491 positive frames):

- **Size (`sqrt(area)` px):** `small`=6, `medium`=3, `large`=1,895
- **Motion (`px/s`):** `stationary`=807, `slow`=546, `fast`=508, `unknown`=43
- **Identity validity:** `valid_id`=1,863, `ambiguous_id`=41

| Candidate | Small ≥0.50 | Medium ≥0.50 | Large ≥0.50 | Stationary ≥0.50 | Slow ≥0.50 | Fast ≥0.50 | Unknown Motion ≥0.50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FrameDiff (320) | 0.00% | 0.00% | 0.63% | 0.00% | 0.00% | 1.97% | 4.65% |
| FrameDiff (640) | 0.00% | 0.00% | 2.01% | 0.00% | 0.18% | 6.50% | 9.30% |
| MOG2 (320) | 0.00% | 33.33% | 8.60% | 3.47% | 6.41% | 15.94% | 46.51% |
| MOG2 (640) | 0.00% | 33.33% | 13.61% | 5.58% | 10.07% | 28.15% | 37.21% |
| DorsalFlux (160, proposals) | 0.00% | 0.00% | 0.16% | 0.00% | 0.00% | 0.39% | 2.33% |
| DorsalPipeline (160, all tracks) | 0.00% | 0.00% | 0.32% | 0.00% | 0.00% | 0.98% | 2.33% |
| DorsalPipeline (160, observed) | 0.00% | 0.00% | 0.16% | 0.00% | 0.00% | 0.39% | 2.33% |
| DorsalPipeline (160, predicted) | 0.00% | 0.00% | 0.26% | 0.00% | 0.00% | 0.98% | 0.00% |
| MOG2(640) + CV-IoU (all tracks) | 0.00% | 33.33% | 8.50% | 1.61% | 7.14% | 18.90% | 32.56% |
| MOG2(640) + CV-IoU (observed) | 0.00% | 33.33% | 8.50% | 1.61% | 7.14% | 18.90% | 32.56% |
| MOG2(640) + CV-IoU (predicted) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| MOG2(640) + Stationary (all tracks) | 0.00% | 33.33% | 4.80% | 2.11% | 2.56% | 10.43% | 18.60% |
| MOG2(640) + Stationary (observed) | 0.00% | 33.33% | 4.80% | 2.11% | 2.56% | 10.43% | 18.60% |
| MOG2(640) + Stationary (predicted) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

## Per-Camera Breakdown (Primary Candidates)

| Camera | Clips | Frames | Known Boxes | MOG2(320) ≥0.50 | MOG2(640) ≥0.50 | FrameDiff(640) ≥0.50 | Dorsal(160, obs) ≥0.50 | MOG2(640)+CV ≥0.50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G301 | 1 | 9,000 | 5 | 20.00% | 20.00% | 0.00% | 0.00% | 20.00% |
| G331 | 1 | 9,008 | 1,838 | 7.83% | 13.00% | 1.63% | 0.11% | 7.62% |
| G420 | 1 | 9,001 | 61 | 31.15% | 31.15% | 13.11% | 1.64% | 34.43% |

## Pinned Single-Stream Latency Table (Batch Size 1, CPU 1-Thread)

| Candidate | Warm Model p50 / p95 / p99 (ms) | Warm Decode-Inc p50 / p95 / p99 (ms) | Cold-30 Inc Mean (ms) | Throughput (fps) | Misses @33.3ms | Max Backlog (ms) | Peak RSS (MiB) |
|---|---|---|---:|---:|---:|---:|---:|
| `frame_diff_320` | 6.35 / 11.78 / 11.89 | 9.90 / 13.31 / 13.91 | 45.77 | 128.4 | 0/540 (0.0%) | 0.0 | 2316.8 |
| `frame_diff_640` | 3.48 / 5.62 / 5.68 | 6.47 / 7.34 / 7.90 | 43.08 | 201.7 | 0/540 (0.0%) | 0.0 | 2316.8 |
| `mog2_320` | 6.70 / 11.71 / 11.84 | 10.11 / 13.43 / 14.10 | 46.04 | 124.7 | 0/540 (0.0%) | 0.0 | 2316.7 |
| `mog2_640` | 5.49 / 7.44 / 7.51 | 8.01 / 9.12 / 10.07 | 44.75 | 143.9 | 0/540 (0.0%) | 0.0 | 2315.4 |
| `dorsal_160` | 6.71 / 9.16 / 12.13 | 8.05 / 11.07 / 13.77 | 48.80 | 118.9 | 0/540 (0.0%) | 0.0 | 2318.0 |
| `mog2_640_cv_iou` | 6.34 / 7.11 / 7.24 | 7.80 / 8.64 / 11.17 | 44.78 | 139.2 | 0/540 (0.0%) | 0.0 | 2318.1 |
| `mog2_640_stationary` | 6.37 / 7.54 / 7.66 | 8.10 / 9.16 / 11.35 | 44.95 | 135.7 | 0/540 (0.0%) | 0.0 | 2318.3 |
