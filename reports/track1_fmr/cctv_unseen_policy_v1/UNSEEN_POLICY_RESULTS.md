# Track 1 Phase C (Experiment 2): Information-Guided Measurement Policy Results (`PyrMOG2(640) + 4D CV-MOSSE`)

Held-out camera-disjoint fold comparison (`fit_clips`) + uncontended E2E latency (`next_exp_v1` consumer contract). Validation (`22` clips), locked test (`23` clips), and external datasets remain untouched.

## Verdict & Per-Fold Calibrated Likelihoods

- **Phase C Verdict:** `MIXED_OR_INCONCLUSIVE` (EVI log_loss=0.6203 vs recency=0.6428, uncertainty=0.6570, periodic=0.6432; E2E p95=15.84ms)
- **Per-fold class-conditional MOSSE likelihoods (`P(Y in {miss, weak, strong} | H)` fit strictly on held-in train cameras):**
  - `cam_fold_0`: `L_present=[0.045, 0.034, 0.921]`, `L_departed=[0.156, 0.036, 0.808]`, `hazard=0.55/s`, `kappa=0.04`, `p_exit=0.25` (n_pos=6821, n_neg=154574)
  - `cam_fold_1`: `L_present=[0.263, 0.128, 0.609]`, `L_departed=[0.291, 0.073, 0.636]`, `hazard=0.55/s`, `kappa=0.04`, `p_exit=0.25` (n_pos=1885, n_neg=127417)
  - `cam_fold_2`: `L_present=[0.091, 0.049, 0.86]`, `L_departed=[0.22, 0.057, 0.723]`, `hazard=0.35/s`, `kappa=0.04`, `p_exit=0.25` (n_pos=6875, n_neg=199234)
  - `cam_fold_3`: `L_present=[0.079, 0.031, 0.889]`, `L_departed=[0.214, 0.058, 0.728]`, `hazard=0.55/s`, `kappa=0.04`, `p_exit=0.25` (n_pos=6829, n_neg=144698)

## Equal Budget `K=1` (`max_active_patches=1`, `max_search_pixels=576`)

| Policy | Episode LogLoss | Bal LogLoss | Brier | ECE | Mean Post-Exit Alive (s) | Cam-Macro IoU50 | Missed 1–5s Rec50 | Patch Checks/100f | Abstained/100f |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `evi_foveal` | 0.6203 | 1.1864 | 0.1961 | 0.1454 | 1.626s | 31.60% | 1.55% | 0.00 | 366.49 |
| `uncertainty_only` | 0.6570 | 1.1959 | 0.2063 | 0.1524 | 1.244s | 31.40% | 1.67% | 52.38 | 0.00 |
| `recency` | 0.6428 | 1.1981 | 0.2020 | 0.1449 | 1.343s | 31.46% | 1.85% | 53.48 | 0.00 |
| `periodic` | 0.6432 | 1.1974 | 0.2014 | 0.1435 | 1.253s | 31.45% | 2.09% | 53.36 | 0.00 |
| `random` | 0.6461 | 1.2000 | 0.2024 | 0.1476 | 1.258s | 31.27% | 2.06% | 52.99 | 0.00 |

### Paired Camera-Block Bootstrap (`K=1`, `evi_foveal` minus Comparator)

| Comparator | LogLoss Diff (negative = EVI better) | Brier Diff | Cam-Macro IoU50 Diff |
|---|---:|---:|---:|
| `periodic` | -0.0748 `[-0.1505, -0.0074]` | -0.0221 `[-0.0445, -0.0013]` | +0.15 pp `[-0.10, +0.51]` |
| `random` | -0.1037 `[-0.1882, -0.0293]` | -0.0323 `[-0.0595, -0.0084]` | +0.33 pp `[+0.03, +0.78]` |
| `recency` | -0.0645 `[-0.1340, +0.0004]` | -0.0188 `[-0.0396, +0.0014]` | +0.15 pp `[-0.11, +0.49]` |
| `uncertainty_only` | -0.0892 `[-0.1638, -0.0247]` | -0.0277 `[-0.0508, -0.0078]` | +0.20 pp `[+0.05, +0.36]` |

## Equal Budget `K=2` (`max_active_patches=2`, `max_search_pixels=1152`)

| Policy | Episode LogLoss | Bal LogLoss | Brier | ECE | Mean Post-Exit Alive (s) | Cam-Macro IoU50 | Missed 1–5s Rec50 | Patch Checks/100f | Abstained/100f |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `evi_foveal` | 0.6203 | 1.1864 | 0.1961 | 0.1454 | 1.626s | 31.60% | 1.55% | 0.00 | 366.49 |
| `uncertainty_only` | 0.6920 | 1.2277 | 0.2178 | 0.1658 | 1.124s | 31.32% | 1.57% | 92.66 | 0.00 |
| `recency` | 0.6572 | 1.1939 | 0.2063 | 0.1518 | 1.254s | 31.44% | 1.85% | 94.96 | 0.00 |
| `periodic` | 0.6558 | 1.1872 | 0.2059 | 0.1504 | 1.170s | 31.34% | 1.92% | 94.44 | 0.00 |
| `random` | 0.6560 | 1.2049 | 0.2054 | 0.1523 | 1.150s | 31.40% | 1.82% | 94.48 | 0.00 |

### Paired Camera-Block Bootstrap (`K=2`, `evi_foveal` minus Comparator)

| Comparator | LogLoss Diff (negative = EVI better) | Brier Diff | Cam-Macro IoU50 Diff |
|---|---:|---:|---:|
| `periodic` | -0.0775 `[-0.1394, -0.0241]` | -0.0232 `[-0.0415, -0.0071]` | +0.26 pp `[-0.07, +0.78]` |
| `random` | -0.0875 `[-0.1568, -0.0256]` | -0.0257 `[-0.0463, -0.0069]` | +0.20 pp `[-0.06, +0.59]` |
| `recency` | -0.0767 `[-0.1464, -0.0162]` | -0.0224 `[-0.0432, -0.0045]` | +0.16 pp `[-0.06, +0.49]` |
| `uncertainty_only` | -0.1308 `[-0.2095, -0.0560]` | -0.0399 `[-0.0644, -0.0170]` | +0.28 pp `[+0.01, +0.66]` |

## Disjoint `burst_eval_clips` VLM Exit & Precision Proxy (`48` Qwen Bursts, `proxy_only=True`)

| Policy (`K=1`) | All Prec | All Rec | All F1 | IDF1 | False-Alive Exit Frames | Patches/100f |
|---|---:|---:|---:|---:|---:|---:|
| `evi_foveal` | 12.77% | 12.07% | 12.41% | 9.61% | 28 | 0.00 |
| `uncertainty_only` | 13.05% | 12.33% | 12.68% | 9.88% | 28 | 46.63 |
| `recency` | 13.20% | 12.64% | 12.91% | 10.00% | 21 | 47.55 |
| `periodic` | 13.72% | 13.08% | 13.39% | 10.24% | 30 | 47.61 |
| `random` | 13.68% | 12.99% | 13.32% | 10.26% | 25 | 47.27 |

## Uncontended `batch_size=1` Single-Stream E2E Latency (`1` Pinned Thread, `PyrMOG2(640)` Frontend)

| Candidate | Model p50 / p95 (ms) | E2E p50 / p95 / p99 (ms) | Warm FPS | 30fps Miss Rate (Max Q) | Portrait `1072x1920` E2E p95 / Miss |
|---|---:|---:|---:|---:|---:|
| `evi_foveal_k1` | 2.69 / 4.49 | 11.76 / 15.84 / 17.08 | 98.7 | 0.0% (0) | 12.58 / 0.0% |
| `uncertainty_only_k1` | 2.73 / 4.20 | 11.91 / 15.45 / 17.07 | 97.8 | 0.0% (0) | 12.82 / 0.0% |
| `recency_k1` | 2.72 / 4.25 | 12.22 / 16.48 / 17.97 | 94.5 | 0.0% (0) | 12.84 / 0.0% |
| `periodic_k1` | 2.74 / 4.15 | 12.04 / 15.72 / 17.39 | 96.9 | 0.0% (0) | 12.65 / 0.0% |
| `random_k1` | 2.74 / 4.17 | 12.28 / 16.02 / 17.32 | 95.0 | 0.0% (0) | 13.10 / 0.0% |
