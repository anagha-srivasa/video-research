# Track 1 Phase B (Experiment 1): Strictly Truncated Forecast vs Upstream-Masked Reconstruction

Strictly executed on MEVA development `fit_clips` (`4` camera-disjoint folds) and `dense_frames` pixel windows (`burst_eval_clips`). Validation, locked test, and external datasets remained untouched.

## Falsification & Decision Verdict (`truncated_forecast` at `t`)

- **Decision:** `FALSIFIED_OR_INCONCLUSIVE_KEEP_CV_KALMAN`
- **Full-system vs Common-init denominators:** `10781` matched targets (`79316` missed/un-initialized out of `90097` total GT anchors; **`11.97%`** coverage; `9714` with `>=1` causal peer, `9304` with `>=2` causal peers).
- **Stream 1A 5-frame truncated forecast (`common_init`):** `shared_motion_state` = `4.967 px` vs `cv_kalman` = `5.136 px`, `local_affine_peer` = `7.877 px`, `shuffled_peer_control` = `5.073 px`.
- **Camera-macro paired bootstrap (`shared_motion - cv_kalman`):** `+0.060 px` (95% CI `[-0.670, +0.828] px`).
- **Camera-macro paired bootstrap (`shared_motion - shuffled_peer`):** `-0.117 px` (95% CI `[-0.273, +0.065] px`).

## Protocol 1: Pure Causal Forecast Truncated at `t` (Bit-Invariant to `> t`)

| Predictor | 1f Disp (px) | 5f Disp (px) | Median 5f | Cam-Macro 5f (px / % diag) | 5f Abs Center (px) | `fast` 5f | `slow` 5f | `stationary` 5f |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stationary` | 1.422 | 6.672 | 3.000 | 16.715 (0.759%) | 17.582 | 11.661 | 2.118 | 1.496 |
| `cv_kalman` | 1.179 | 5.136 | 1.998 | 11.562 (0.525%) | 16.258 | 7.773 | 2.534 | 2.832 |
| `local_affine_peer` | 1.675 | 7.877 | 4.545 | 17.743 (0.806%) | 18.032 | 11.463 | 4.296 | 4.840 |
| `shared_motion_state` | 1.147 | 4.967 | 2.204 | 11.622 (0.528%) | 16.151 | 7.495 | 2.425 | 2.857 |
| `shuffled_peer_control` | 1.163 | 5.073 | 2.268 | 11.739 (0.533%) | 16.216 | 7.659 | 2.515 | 2.825 |
| `cv_kalman_undamped` | 1.212 | 5.338 | 2.128 | 10.166 (0.462%) | 15.925 | 7.431 | 3.233 | 3.595 |

### Genuinely Moving Targets Stratum (`GT speed >= 15 px/s`, Truncated Forecast)

| Predictor | 1f Disp (px) | 5f Disp (px) | Median 5f | Cam-Macro 5f (px / % diag) | 5f Abs Center (px) | `fast` 5f | `slow` 5f | `stationary` 5f |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stationary` | 1.985 | 8.968 | 4.743 | 17.879 (0.812%) | 20.473 | 11.661 | 2.480 | n/a |
| `cv_kalman` | 1.469 | 6.142 | 2.499 | 11.997 (0.545%) | 18.386 | 7.773 | 2.213 | n/a |
| `local_affine_peer` | 2.052 | 9.352 | 5.677 | 18.536 (0.842%) | 20.731 | 11.463 | 4.267 | n/a |
| `shared_motion_state` | 1.427 | 5.915 | 2.601 | 12.021 (0.546%) | 18.269 | 7.495 | 2.109 | n/a |
| `shuffled_peer_control` | 1.453 | 6.071 | 2.718 | 12.159 (0.552%) | 18.337 | 7.659 | 2.243 | n/a |
| `cv_kalman_undamped` | 1.439 | 6.057 | 2.350 | 10.588 (0.481%) | 17.780 | 7.431 | 2.748 | n/a |

## Protocol 2: Upstream-Masked Reconstruction Over `(t, t+5]` (Target Envelope Stripped Pre-Association)

| Predictor | 1f Disp (px) | 5f Disp (px) | Median 5f | Cam-Macro 5f (px / % diag) | 5f Abs Center (px) | `fast` 5f | `slow` 5f | `stationary` 5f |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stationary` | 1.422 | 6.672 | 3.000 | 16.715 (0.759%) | 17.582 | 11.661 | 2.118 | 1.496 |
| `cv_kalman` | 1.179 | 5.136 | 1.998 | 11.562 (0.525%) | 16.258 | 7.773 | 2.534 | 2.832 |
| `local_affine_peer` | 2.804 | 9.082 | 5.626 | 18.451 (0.838%) | 18.910 | 12.204 | 5.881 | 6.615 |
| `shared_motion_state` | 1.338 | 5.087 | 2.235 | 11.565 (0.525%) | 16.206 | 7.592 | 2.568 | 2.999 |
| `shuffled_peer_control` | 1.347 | 5.144 | 2.295 | 11.638 (0.529%) | 16.239 | 7.684 | 2.611 | 2.985 |
| `cv_kalman_undamped` | 1.212 | 5.338 | 2.128 | 10.166 (0.462%) | 15.925 | 7.431 | 3.233 | 3.595 |

- **Upstream-masked `shared - cv_kalman` cam-macro diff:** `+0.002 px` (95% CI `[-0.422, +0.431] px`).

### Multi-Peer Stratum (`>= 2` Co-Occurring Causal Peers, Truncated Forecast)

- **`shared - cv_kalman` (`>=2` peers, n=9304):** cam-macro `+0.054 px` (95% CI `[-0.665, +0.795] px`).
- **`shared - shuffled_peer` (`>=2` peers):** cam-macro `-0.210 px` (95% CI `[-0.361, -0.074] px`).

| Predictor (`>= 2` peers) | 1f Disp (px) | 5f Disp (px) | Cam-Macro 5f Disp |
|---|---:|---:|---:|
| `stationary` | 1.207 | 5.577 | 17.698 |
| `cv_kalman` | 1.148 | 4.997 | 13.103 |
| `local_affine_peer` | 1.525 | 7.113 | 18.758 |
| `shared_motion_state` | 1.109 | 4.792 | 13.157 |
| `shuffled_peer_control` | 1.126 | 4.902 | 13.367 |

### Abstention vs Coverage Curve (`common_init` Ranked by Causal Peer & Speed Stability)

| Coverage | Evaluated Targets | `cv_kalman` 5f Disp (px) | `shared_motion_state` 5f Disp (px) |
|---|---:|---:|---:|
| 25pct | 2695 | 6.090 | 5.674 |
| 50pct | 5390 | 5.015 | 4.754 |
| 75pct | 8086 | 4.584 | 4.353 |
| 100pct | 10781 | 5.136 | 4.967 |

## Stream 1B: Pixel-Level Masked Patch Transfer (`dense_frames`, Disjoint `burst_eval_clips`)

- Tested `14` causal moving-region targets across `32` dense 11-frame `[t-5..t+5]` windows (`0` excluded due to ambiguous FB-KLT visibility).

| Predictor | 1f Masked KLT Err (px) | 5f Masked KLT Err (px) | 5f Secondary Photometric L1 |
|---|---:|---:|---:|
| `stationary` | 1.039 | 5.365 | 29.98 |
| `cv_kalman` | 0.336 | 2.192 | 29.07 |
| `local_affine_peer` | 0.959 | 4.921 | 29.77 |
| `shared_motion_state` | 0.734 | 3.940 | 29.78 |
| `shuffled_peer_control` | 0.740 | 3.974 | 29.80 |
