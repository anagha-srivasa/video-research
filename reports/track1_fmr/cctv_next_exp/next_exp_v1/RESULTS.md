# Track 1 CCTV NEXT_EXPERIMENT Results (`next_exp_v1`)

Executed Steps 0–6 of [NEXT_EXPERIMENT.md](../../cctv_curation/NEXT_EXPERIMENT.md) on the MEVA `train` development split only (`85` clips, `755,999` decoded frames, `294,333` published positive boxes). Validation, locked test, and external datasets (`CDnet`, `PersonPath22`, `WILDTRACK`, `CityFlowV2`) remained untouched.

## Executive Decision (Step 6)

1. **Persistence over fixed `MOG2` births (`CV-IoU` retained over static verifiers, zero-velocity lag identified):**
   - `MOG2(640) + CV-IoU` improves camera-macro IoU-0.50 over raw `MOG2(640)` from `27.49%` to `28.63%` (`+1.13 pp`, 95% CI `[+0.06 pp, +2.28 pp]`, `9W/3L`; excluding `G299`: `30.97%` vs `29.78%`, `+1.19 pp`), though it multiplies output density (`8.39` vs `2.47` prop/frame) and leaves unverified ghosts after exit (`35` false-alive burst frames).
   - Static-patch verifiers (`MOSSE`, `NCC`, `LastBoxHold`) succeed on their intended sub-problem — `MOG2(640)+MOSSE` lifts unobserved `1–5s` recall from `1.77%` (`CV-IoU`) to `6.32%` (`3.6x`), lifts slow/stationary strata (`16.28%`/`3.46%` vs `15.42%`/`2.91%`), and cuts VLM proxy false-alive-after-exit frames from `35` (`CV-IoU`) to `21` (`MOSSE`) / `17` (`NCC`). However, **all three regress 12-camera macro IoU-0.50** (`MOSSE` `24.59%`, `-4.04 pp`, CI `[-10.86, +0.31] pp`; `NCC` `24.09%`, `-4.54 pp`; `LastBoxHold` `24.29%`, `-4.34 pp`) because removing velocity (`v=0`) and using small `q_pos * dt` causes fast/continuous motion (`G301`: `60.25% -> 22.36%`, `fast` stratum: `28.42% -> 26.13%`) to lag behind detections. **Next persistence hypothesis before geometry:** verify appearance *over a constant-velocity / mode-switching Kalman prediction* rather than a zero-velocity prior.
2. **Discovery (`DualFG` vs `FastEMA` vs `PyrMOG2` vs `MOG2`):**
   - Porikli `DualFG(640)` beats its own `FastEMA(640, no dual stop)` ablation by `+1.35 pp` (95% CI `[+0.16 pp, +2.41 pp]`, `10W/2L`; no-G299 `+1.45 pp`), lifts cold-start recall to `9.42%` (vs `1.86%` for `MOG2(640)`), and achieves the highest VLM proxy burst precision (`35.14%` vs `21.54%` for `MOG2(640)`, cutting weighted natural FP/frame nearly `3x` from `2.358` to `0.824`). However, `DualFG(640)` does **not** beat `MOG2(640)` on 12-cam macro IoU-0.50 (`26.99%` vs `27.49%`, `-0.50 pp`, CI `[-2.54 pp, +1.53 pp]`, `5W/7L`), so `DualFG` does not replace `MOG2(640)` yet.
3. **Preprocessing & Real-Time Operating Cost (`PyrMOG2`):**
   - Raw width resizing makes `MOG2(640)` miss `23.2%` of 30fps deadlines pooled (`80.4%` miss rate on portrait `1072x1920` `G639`, `mod95 = 14.79 ms`, `e2e95 = 37.74 ms`) and slows `MOG2(320)` on `1920x1072` (`mod95 = 8.06 ms`). Replacing raw `width` scaling with aspect-preserving capped long-edge pyramids (`PyrMOG2(640)`) cuts `mod95` by `5.0x` (`14.59 ms -> 2.92 ms`), lowers E2E p95 from `36.69 ms` to `13.97 ms`, reaches `102.1 fps` (`0.0%` 30fps misses across all resolutions), and improves proxy burst precision (`26.70%` vs `21.54%`), at a small sparse recall cost (`26.64%` vs `27.49%`, `-0.85 pp`, CI `[-1.74 pp, -0.07 pp]`).
4. **Readiness for Track 2 Geometry:**
   - **Hold on `MOG2(640)` / `MOG2(640) + CV-IoU` as frozen control; do NOT advance to multiview/metric geometry yet.** Neither persistence nor discovery passed the registered primary criterion cleanly at bounded output/ghost budget, and un-adjudicated VLM double-review exposed major axis instability in Gemma-4. Next iteration should combine capped long-edge pyramid normalization + velocity-preserving MOSSE/CV hybrid gating and human adjudication on sampled disagreement bursts before touching validation/test/geometry.

## Step 0: Saved Diagnostics & DorsalFlux Stage Bottleneck

- **`MOG2(640)` target decomposition (`294,333` known boxes):** unmatched no-proposal `5,365`, proposals elsewhere zero-overlap `133,465`, IoU `(0, 0.10)` `37,515`, IoU `[0.10, 0.30)` `57,609`, IoU `[0.30, 0.50)` `36,372`, IoU `>=0.50` unmatched `2,223`, matched 1-to-1 `>=0.50` `21,784`.
- **Low-speed repetition & recency:** `206,814` boxes `<=1 px/s` (`205,245` exact repeats; `152,229` from `G299`). Among `202,094` low-speed misses, `132,845` had an earlier `MOG2(640)` match in the clip (`8,441` within `1s` -> `7,835` static overlap; `27,349` within `5s` -> `23,599` static overlap) vs `69,249` never previously matched.
- **`DorsalFlux` (`160px`, `31` annotated clips):** pixel support `>0` after flow thresholding occurs on only `7,665` / `294,333` boxes (`2.60%`). Stage IoU-0.50 matches: flow-thresh `492` -> morph `544` -> area/saliency/merge `624` -> top-K `623`. Target `max_speed_norm` p95 (`0.001725`) sits below `v_eff` p50 (`0.003502`), confirming >97% of `DorsalFlux` misses happen at flow+threshold gating rather than morphology/pruning/top-K.

## Step 1 & Step 2: Frozen Folds, Disjoint Burst Partition, and VLM Proxy Review

- **Whole-clip burst reservation:** `53` `fit_clips` vs `32` `burst_eval_clips` (`0` overlap). Sampled `32` natural bursts (2 per camera across all 16 cameras; frozen manifest stored uniform clip weights while new manifests compute exact stratified inclusion probabilities) + `16` challenge bursts (`stops`: 3, `initial_occupancy`: 3, `departures`: 3, `crowds`: 2, `lighting_changes`: 3, `quiet`: 2), totaling `288` hashed JPEG frames.
- **Consumed manifest receipt:** `burst_manifest_sha256=dc3fbfe36fe8f239ce262c1430851f601cb3fa81a44b3eeb595432da3ae1399a`, scored `48/48` Qwen bursts and `12` Gemma double-review bursts (`human_adjudicated=False`, `proxy_only=True`).
- **Blinded VLM draft & double review (`human_adjudicated=False`, `proxy_only=True`):**
  - Primary draft reviewer (`cctv-qwen` / `qwen/qwen3.8-27b`): `48/48` valid bursts (`0` failed; required `[x1, y1, x2, y2]` orientation verified `48/48` against sparse `MOG2` motion and vertical person boxes).
  - Independent double-reviewer (`cctv-gemma` / `google/gemma-4-31b-qat`): `12/12` valid double-review bursts (`0` failed).
  - **Disagreement finding (`disagreements.json`):** Raw inter-VLM agreement under `[x1, y1, x2, y2]` was `agreement_f1_iou30 = 9.18%` (`59` matches across `591` Qwen vs `694` Gemma boxes; `IoU@0.50` F1 `5.60%`, `36/36` occlusion agreement on matched pairs). Diagnostic inspection revealed Gemma-4 reverted to `[y1, x1, y2, x2]` on `5/10` non-empty bursts (`nat_G328_08`, `nat_G424_09`, `chl_crowds_G299_13`, `chl_departures_G331_09`, `chl_lighting_changes_G299_01`). Normalizing axis order per burst raises matched `IoU@0.30` pairs from `59` to `310` (`F1 = 48.25%`), confirming that un-adjudicated VLM labels must strictly remain proxy metrics.

## Steps 3–4: Sparse MEVA Development Comparison & Persistence Diagnostics

| Candidate | Mode | Prop/f | Pooled IoU30 | Pooled IoU50 | 12-Cam Macro IoU50 | No-G299 Macro IoU50 | Track-Bal IoU50 | Track-Bal No-G299 | Cold IoU50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MOG2 (320, obs) | `observations` | 1.97 | 10.95% | 6.07% | 26.79% | 29.14% | n/a | n/a | 0.23% |
| MOG2(320) + CV-IoU | `tracks_all` | 7.07 | 14.68% | 7.08% | 28.46% | 30.93% | 24.89% | 27.01% | 0.23% |
| MOG2(320) + LastBoxHold | `tracks_all` | 7.75 | 15.85% | 7.28% | 24.35% | 26.42% | 24.28% | 26.29% | 0.23% |
| MOG2(320) + NCC | `tracks_all` | 5.10 | 15.11% | 6.90% | 23.87% | 25.91% | 24.09% | 26.10% | 0.23% |
| MOG2(320) + MOSSE | `tracks_all` | 6.20 | 15.87% | 7.22% | 24.34% | 26.44% | 24.33% | 26.35% | 0.23% |
| MOG2 (640, obs) | `observations` | 2.47 | 14.83% | 7.40% | 27.49% | 29.78% | n/a | n/a | 1.86% |
| MOG2(640) + CV-IoU | `tracks_all` | 8.39 | 19.61% | 8.25% | 28.63% | 30.97% | 27.41% | 29.32% | 1.40% |
| MOG2(640) + LastBoxHold | `tracks_all` | 9.20 | 22.09% | 8.44% | 24.29% | 26.19% | 26.16% | 27.94% | 1.74% |
| MOG2(640) + NCC | `tracks_all` | 6.45 | 20.87% | 8.28% | 24.09% | 26.00% | 26.13% | 27.93% | 1.74% |
| MOG2(640) + MOSSE | `tracks_all` | 7.33 | 21.94% | 8.53% | 24.59% | 26.53% | 26.70% | 28.54% | 1.74% |
| PyrMOG2 (320) | `observations` | 1.62 | 10.18% | 5.45% | 25.60% | 27.86% | n/a | n/a | 0.12% |
| PyrMOG2 (640) | `observations` | 1.92 | 13.36% | 6.86% | 26.64% | 28.89% | n/a | n/a | 1.28% |
| FastEMA (640, no dual stop) | `observations` | 1.18 | 9.94% | 6.13% | 25.64% | 27.87% | n/a | n/a | 7.09% |
| DualFG (640, obs) | `observations` | 1.37 | 11.63% | 7.02% | 26.99% | 29.32% | n/a | n/a | 9.42% |
| DualFG(640) + MOSSE | `tracks_all` | 4.80 | 17.96% | 7.78% | 20.79% | 22.53% | 25.83% | 27.79% | 8.84% |

### Step 3 Persistence by Elapsed Time Since Last MOG2 Support (IoU >= 0.50)

| Tracker over MOG2(640) | Direct MOG2 (`0s`, n=21,214) | Missed `0–1s` (n=23,437) | Missed `1–5s` (n=29,128) | Missed `>5s` (n=124,562) | Never Matched (n=93,618) | Observed Matched | Predicted Matched |
|---|---:|---:|---:|---:|---:|---:|---:|
| CV-IoU | 92.23% | 12.26% | 1.77% | 0.36% | 0.31% | 21,128 | 3,162 |
| LastBoxHold | 87.33% | 14.54% | 6.50% | 0.11% | 0.28% | 20,438 | 4,403 |
| NCC | 87.16% | 14.17% | 4.88% | 0.23% | 0.27% | 23,078 | 1,298 |
| MOSSE | 86.90% | 15.36% | 6.32% | 0.26% | 0.29% | 24,388 | 705 |

### Paired-Camera Bootstrap Comparisons (`100,000` resamples, `seed=20261130`)

| Comparison (A vs B) | 12-Cam Diff (95% CI) | 12-Cam W/L | No-G299 Diff (95% CI) | No-G299 W/L |
|---|---:|---:|---:|---:|
| DualFG (640, obs) vs FastEMA (640, no dual stop) | +1.35 pp `[+0.16 pp, +2.41 pp]` | 10/2 | +1.45 pp `[+0.16 pp, +2.57 pp]` | 9/2 |
| DualFG (640, obs) vs MOG2 (640, obs) | -0.50 pp `[-2.54 pp, +1.53 pp]` | 5/7 | -0.46 pp `[-2.70 pp, +1.74 pp]` | 5/6 |
| DualFG (640, obs) vs PyrMOG2 (640) | +0.35 pp `[-2.16 pp, +2.98 pp]` | 6/6 | +0.42 pp `[-2.32 pp, +3.25 pp]` | 6/5 |
| DualFG(640) + MOSSE vs MOG2(640) + CV-IoU | -7.84 pp `[-16.78 pp, -0.50 pp]` | 4/8 | -8.44 pp `[-18.09 pp, -0.45 pp]` | 4/7 |
| MOG2(320) + CV-IoU vs MOG2 (320, obs) | +1.67 pp `[+0.56 pp, +2.92 pp]` | 9/3 | +1.80 pp `[+0.60 pp, +3.12 pp]` | 8/3 |
| MOG2(320) + LastBoxHold vs MOG2(320) + CV-IoU | -4.11 pp `[-10.94 pp, +0.00 pp]` | 6/6 | -4.52 pp `[-11.89 pp, -0.04 pp]` | 5/6 |
| MOG2(320) + MOSSE vs MOG2(320) + CV-IoU | -4.12 pp `[-10.88 pp, -0.06 pp]` | 6/6 | -4.50 pp `[-11.82 pp, -0.08 pp]` | 5/6 |
| MOG2(320) + MOSSE vs MOG2(320) + LastBoxHold | -0.00 pp `[-0.69 pp, +0.65 pp]` | 6/4 | +0.02 pp `[-0.73 pp, +0.72 pp]` | 6/3 |
| MOG2(320) + NCC vs MOG2(320) + CV-IoU | -4.59 pp `[-11.24 pp, -0.64 pp]` | 4/8 | -5.02 pp `[-12.19 pp, -0.75 pp]` | 3/8 |
| MOG2(640) + CV-IoU vs MOG2 (640, obs) | +1.13 pp `[+0.06 pp, +2.28 pp]` | 9/3 | +1.19 pp `[+0.02 pp, +2.42 pp]` | 8/3 |
| MOG2(640) + LastBoxHold vs MOG2(640) + CV-IoU | -4.34 pp `[-10.94 pp, -0.35 pp]` | 4/8 | -4.78 pp `[-11.90 pp, -0.45 pp]` | 3/8 |
| MOG2(640) + MOSSE vs MOG2(640) + CV-IoU | -4.04 pp `[-10.86 pp, +0.31 pp]` | 5/7 | -4.43 pp `[-11.83 pp, +0.31 pp]` | 4/7 |
| MOG2(640) + MOSSE vs MOG2(640) + LastBoxHold | +0.30 pp `[-0.23 pp, +0.90 pp]` | 5/5 | +0.34 pp `[-0.24 pp, +0.99 pp]` | 5/4 |
| MOG2(640) + NCC vs MOG2(640) + CV-IoU | -4.54 pp `[-11.08 pp, -0.62 pp]` | 4/8 | -4.97 pp `[-12.04 pp, -0.74 pp]` | 3/8 |
| PyrMOG2 (640) vs MOG2 (640, obs) | -0.85 pp `[-1.74 pp, -0.07 pp]` | 3/8 | -0.88 pp `[-1.85 pp, -0.03 pp]` | 3/7 |

### Frozen Fold Breakdowns (Camera-Disjoint, Leave-One-Date-Out, Joint Embargo)

| Fold | MOG2 (320, obs) | MOG2 (640, obs) | MOG2(640) + CV-IoU | MOG2(640) + MOSSE | PyrMOG2 (640) | FastEMA (640, no dual stop) | DualFG (640, obs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cam_fold_0` (G299,G419,G420; +G474) | 13.76% | 13.25% | 13.87% | 11.45% | 12.84% | 13.09% | 13.20% |
| `cam_fold_1` (G424,G436,G639; +G475) | 24.75% | 26.93% | 29.91% | 29.05% | 25.32% | 23.34% | 25.79% |
| `cam_fold_2` (G328,G423,G505; +G476) | 39.86% | 41.50% | 42.76% | 42.88% | 40.19% | 38.91% | 41.56% |
| `cam_fold_3` (G301,G331,G339; +G479) | 28.79% | 28.29% | 27.97% | 14.96% | 28.24% | 27.24% | 27.43% |
| `date_2018-03-05` (cam-macro held-out date) | 38.28% | 40.27% | 40.35% | 37.18% | 37.70% | 38.96% | 41.98% |
| `date_2018-03-07` (cam-macro held-out date) | 21.35% | 23.54% | 24.26% | 23.79% | 22.54% | 23.84% | 25.66% |
| `date_2018-03-11` (cam-macro held-out date) | 34.26% | 34.50% | 35.46% | 29.51% | 33.88% | 32.84% | 34.30% |
| Joint Cam×Date Embargo Mean (held-out cells) | 30.18% | 32.36% | 32.94% | 29.95% | 30.79% | 31.05% | 33.24% |

## Step 2 VLM Exhaustive Burst Proxy Scores (`48` Qwen Bursts; `human_adjudicated=False`, `proxy_only=True`)

| Candidate | All Precision | All Recall | All F1 | IDF1 approx | ID Switches | False-Alive Exit Frames | Ignored Preds | Natural Prec / Rec | Weighted Nat FP/f | Challenge Prec / Rec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MOG2 (320, obs) | 21.14% | 8.47% | 12.09% | 0.00% | 0 | 0 | 98 | 15.4% / 6.9% | 1.889 | 26.4% / 9.6% |
| MOG2(320) + CV-IoU | 8.96% | 10.44% | 9.64% | 7.82% | 42 | 27 | 372 | 5.8% / 8.3% | 6.530 | 12.5% / 12.0% |
| MOG2(320) + LastBoxHold | 9.37% | 11.41% | 10.29% | 8.75% | 36 | 25 | 408 | 5.7% / 8.7% | 6.898 | 13.6% / 13.4% |
| MOG2(320) + NCC | 11.12% | 10.57% | 10.84% | 9.04% | 35 | 13 | 313 | 7.1% / 7.9% | 4.949 | 15.1% / 12.6% |
| MOG2(320) + MOSSE | 10.57% | 11.45% | 10.99% | 9.31% | 33 | 22 | 346 | 6.6% / 8.7% | 5.908 | 14.8% / 13.5% |
| MOG2 (640, obs) | 21.54% | 10.66% | 14.26% | 0.00% | 0 | 0 | 177 | 14.3% / 8.0% | 2.358 | 28.3% / 12.6% |
| MOG2(640) + CV-IoU | 9.27% | 12.77% | 10.74% | 8.49% | 45 | 35 | 525 | 5.9% / 10.2% | 7.849 | 13.1% / 14.7% |
| MOG2(640) + LastBoxHold | 9.45% | 13.69% | 11.18% | 8.93% | 51 | 29 | 546 | 5.3% / 9.7% | 8.430 | 14.3% / 16.7% |
| MOG2(640) + NCC | 11.32% | 13.16% | 12.17% | 9.86% | 46 | 17 | 450 | 6.8% / 9.4% | 6.225 | 15.9% / 16.0% |
| MOG2(640) + MOSSE | 10.84% | 13.69% | 12.10% | 9.81% | 49 | 21 | 473 | 6.4% / 9.8% | 6.938 | 15.5% / 16.6% |
| PyrMOG2 (320) | 24.97% | 8.29% | 12.45% | 0.00% | 0 | 0 | 86 | 20.2% / 6.9% | 1.424 | 28.7% / 9.3% |
| PyrMOG2 (640) | 26.70% | 10.00% | 14.55% | 0.00% | 0 | 0 | 150 | 20.9% / 7.8% | 1.560 | 31.0% / 11.6% |
| FastEMA (640, no dual stop) | 38.90% | 9.00% | 14.61% | 0.00% | 0 | 0 | 81 | 34.4% / 6.6% | 0.653 | 41.3% / 10.8% |
| DualFG (640, obs) | 35.14% | 9.39% | 14.82% | 0.00% | 0 | 0 | 108 | 29.5% / 6.6% | 0.824 | 38.3% / 11.5% |
| DualFG(640) + MOSSE | 16.11% | 12.37% | 14.00% | 11.42% | 36 | 34 | 402 | 10.4% / 8.5% | 3.774 | 21.0% / 15.2% |

## Step 5 Uncontended E2E `batch_size=1` Single-Stream Latency (`1` pinned thread)

- Host: `arm64` (`16` CPUs), `cv2_threads=1`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, LM Studio stopped/unloaded during measurement.
- Consumer boundary & factory: `track1_fmr.cctv_models.build_step3_5_candidate`; per-frame emission=`in_memory_arrow_row_dict (ser_ms)`; end-of-clip write=`end_of_clip_zstd_parquet_write (flush_ms)`.
- 4 timestamps per frame (`300` frames/clip × `3` alternating repeats across 4 native resolutions `[352x240, 1920x1072, 1920x1080, 1072x1920]`, first 30 frames warm-up excluded from warm percentiles):

| Candidate | Decode p50 | Delivery p50 | Model p50 / p95 | Ser p50 | E2E p50 / p95 / p99 (ms) | Warm FPS | Startup / Flush (ms) | 30fps Miss Rate (Max Q) | Portrait `1072x1920` E2E p95 / Miss | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mog2_320` | 1.08 | 9.70 | 4.53 / 7.90 | 0.00 | 17.97 / 23.20 / 24.07 | 70.4 | 1004.8 / 333.7 | 0.0% (0) | 22.67 ms / 0.0% | 763.3 MiB |
| `pyr_mog2_320` | 1.06 | 8.30 | 1.10 / 1.27 | 0.00 | 10.54 / 12.13 / 15.06 | 116.7 | 1012.2 / 2.6 | 0.0% (0) | 11.71 ms / 0.0% | 752.6 MiB |
| `mog2_640` | 1.11 | 10.03 | 4.22 / 14.59 | 0.00 | 16.14 / 36.69 / 37.83 | 55.5 | 974.9 / 2.5 | 23.2% (17) | 37.74 ms / 80.4% | 758.4 MiB |
| `pyr_mog2_640` | 1.08 | 8.20 | 2.62 / 2.92 | 0.00 | 12.00 / 13.97 / 17.35 | 102.1 | 1017.3 / 2.6 | 0.0% (0) | 12.98 ms / 0.0% | 753.0 MiB |
| `dual_fg_640` | 1.12 | 9.28 | 3.55 / 4.39 | 0.00 | 14.07 / 17.17 / 18.51 | 85.6 | 993.9 / 2.6 | 0.0% (0) | 14.48 ms / 0.0% | 758.3 MiB |
| `mog2_640_cv_iou` | 1.13 | 11.29 | 5.24 / 13.65 | 0.00 | 17.87 / 33.70 / 34.43 | 53.2 | 985.2 / 8.2 | 11.4% (2) | 34.40 ms / 44.4% | 778.6 MiB |
| `mog2_640_ncc` | 1.11 | 10.92 | 5.06 / 14.07 | 0.00 | 17.16 / 34.55 / 35.47 | 53.7 | 964.6 / 6.4 | 20.9% (4) | 35.40 ms / 81.1% | 784.2 MiB |
| `mog2_640_mosse` | 1.11 | 11.23 | 5.59 / 14.53 | 0.00 | 18.01 / 35.29 / 36.59 | 51.2 | 1014.4 / 341.2 | 21.3% (8) | 36.43 ms / 79.3% | 790.5 MiB |

