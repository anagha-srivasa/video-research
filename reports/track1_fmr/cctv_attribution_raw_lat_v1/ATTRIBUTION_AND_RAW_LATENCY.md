# Track 1 Single-Factor Attribution (`28.63% -> 31.60%`) & Raw Per-Run Consumer Latency

Clean one-change-at-a-time isolation across MEVA `fit_clips` (`19` annotated) and `all_train_ann` (`31` annotated), plus un-averaged per-run raw E2E consumer latency.

## One-Change-at-a-Time Attribution (`IoU >= 0.50` 12-Camera Macro)

| Step | Description | `fit_clips` (`19`) Macro | `fit_clips` Pooled | `all_train` (`31`) Macro | `all_train` Pooled |
|---|---|---:|---:|---:|---:|
| `A0_mog2_640_cv_old` | `A0_mog2_640_cv_old` | 33.90% | 14.84% | 28.63% | 8.25% |
| `A1_pyr640_cv_old` | `A1_pyr640_cv_old` | 32.32% | 14.41% | 27.55% | 7.63% |
| `A2_pyr640_cv_tuned_q1200_r12` | `A2_pyr640_cv_tuned_q1200_r12` | 31.40% | 14.43% | 26.98% | 7.74% |
| `A3_pyr640_cv_tuned_plus_hazard` | `A3_pyr640_cv_tuned_plus_hazard` | 31.57% | 14.43% | 27.03% | 7.60% |

### Paired Camera-Block Deltas (`fit_clips` `19` / `all_train` `31`)

- **`A1_vs_A0_detector_pyr`:** `fit_clips` `-1.58 pp` (`[-3.62, +0.11]`) | `all_train` `-1.07 pp` (`[-2.51, +0.02]`)
- **`A2_vs_A1_kalman_noise`:** `fit_clips` `-0.92 pp` (`[-2.33, -0.00]`) | `all_train` `-0.58 pp` (`[-1.75, +0.14]`)
- **`A3_vs_A2_hazard_pruning`:** `fit_clips` `+0.17 pp` (`[-0.04, +0.48]`) | `all_train` `+0.05 pp` (`[-0.09, +0.23]`)
- **`A3_vs_A0_total`:** `fit_clips` `-2.33 pp` (`[-4.42, -0.54]`) | `all_train` `-1.60 pp` (`[-3.09, -0.40]`)

## Raw Per-Run Un-Averaged Consumer E2E Latency & Paced 30fps Gate (`<=20ms` p95, `<=33.3ms` p99, `<=1%` miss)

| Candidate | Un-Avg Pooled p50 / p95 / p99 (ms) | Worst Single Run p95 / p99 | Worst Paced 30fps Miss | Passes Gate? |
|---|---:|---:|---:|---|
| `pyr_mog2_640_no_tracker` | 11.74 / 15.02 / 17.79 | 16.57 / 19.69 | 0.00% | `True` |
  - `1072x1920`: raw p95=15.73ms (worst 15.85), p99=18.89ms (worst 19.69), paced miss=0.00%, startup max=1043.5ms, flush max=676.85ms
  - `1920x1072`: raw p95=14.78ms (worst 15.31), p99=16.32ms (worst 16.46), paced miss=0.00%, startup max=1068.8ms, flush max=703.19ms
  - `1920x1080`: raw p95=15.62ms (worst 16.57), p99=18.46ms (worst 18.98), paced miss=0.00%, startup max=962.2ms, flush max=622.08ms
  - `352x240`: raw p95=1.87ms (worst 1.93), p99=1.95ms (worst 1.98), paced miss=0.00%, startup max=1055.0ms, flush max=702.86ms
| `pyr_mog2_640_evi_foveal_k1` | 12.02 / 16.87 / 18.35 | 18.19 / 20.37 | 0.00% | `True` |
  - `1072x1920`: raw p95=13.29ms (worst 13.73), p99=17.78ms (worst 18.17), paced miss=0.00%, startup max=956.6ms, flush max=622.76ms
  - `1920x1072`: raw p95=15.16ms (worst 15.62), p99=16.57ms (worst 16.76), paced miss=0.00%, startup max=1000.7ms, flush max=665.73ms
  - `1920x1080`: raw p95=17.88ms (worst 18.19), p99=19.61ms (worst 20.37), paced miss=0.00%, startup max=995.7ms, flush max=678.69ms
  - `352x240`: raw p95=2.01ms (worst 2.04), p99=2.18ms (worst 2.23), paced miss=0.00%, startup max=998.5ms, flush max=620.61ms
| `pyr_mog2_640_recency_k1` | 12.08 / 16.50 / 18.87 | 20.33 / 25.03 | 0.00% | `True` |
  - `1072x1920`: raw p95=18.01ms (worst 20.33), p99=22.71ms (worst 25.03), paced miss=0.00%, startup max=1137.2ms, flush max=764.68ms
  - `1920x1072`: raw p95=13.41ms (worst 13.79), p99=15.61ms (worst 15.67), paced miss=0.00%, startup max=1117.7ms, flush max=743.14ms
  - `1920x1080`: raw p95=16.46ms (worst 17.04), p99=18.74ms (worst 18.88), paced miss=0.00%, startup max=1082.4ms, flush max=717.31ms
  - `352x240`: raw p95=2.55ms (worst 2.69), p99=2.76ms (worst 2.92), paced miss=0.00%, startup max=1033.8ms, flush max=700.08ms
