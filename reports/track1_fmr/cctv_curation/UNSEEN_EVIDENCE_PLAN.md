# Track 1 Unseen-Evidence Milestone Plan

## Objective

Shift Track 1's primary CCTV evaluation endpoint from same-frame spatial box overlap (`IoU >= 0.50`) to **causal prediction of evidence withheld from the model** — directly testing (1) whether a shared-motion / relational state captures structure beyond individual constant-velocity motion, and (2) whether information-guided sensing via [expected_value](../../../src/track1_fmr/foveal_lens.py#L14) allocates bounded pixel inspections more effectively than recency or heuristic schedules. No validation, locked test, or external dataset (`CDnet`, `PersonPath22`, `WILDTRACK`, `CityFlowV2`) is touched during development fitting or design.

## Phase A: Freeze Inputs, Folds, and Reference Manifest

1. **Frozen detection & birth stream:** All experimental arms consume identical causal observations from the frozen `MOG2(640)` or `PyrMOG2(640)` detector (selected before fitting on `fit_clips` only) with equal per-frame patch-check and search-pixel caps (`max_active_patches`, `max_search_pixels`).
2. **Disjoint fitting and evaluation clips:** Use the existing whole-clip separation from [burst_manifest.json](../../../work/track1_fmr/cctv_bursts_v1/burst_manifest.json) (`53` `fit_clips`, `32` `burst_eval_clips`, `0` overlap) and the 4 camera-disjoint / 3 date / 12 joint embargo folds in [frozen_dev_folds.json](frozen_dev_folds.json). Fit calibration parameters (`likelihood`, `cost` weight) strictly on the training cameras/clips of each fold; score strictly on held-out cameras.
3. **Blinded point & departure reference (closing the 6-frame sampling gap):** Because `6` sampled instants (`2s` spacing) cannot resolve exact physical departure timestamps or provide sub-box material-point trajectories on CCTV, construct a small frozen reference set from `burst_eval_clips` containing:
   - Blinded sparse point-visibility & displacement tracks at exact `t`, `t + 1` frame, and `t + 5` frames (covering moving groups, stopped targets, occlusions, camera jitter, and quiet scenes) with ambiguous points marked rather than interpolated.
   - Frame-resolved physical departure/entry onset timestamps on verified exit/occlusion episodes (plus human adjudication on the `12` double-review disagreement bursts from `disagreements.json`).
4. **Full vs common-init denominators:** Report both the **full-system denominator** (including missed detector births and initial occupancy) and a **common-initialization subset** (identical confirmed births at forecast origin `t`) to separate discovery misses from representation/policy quality.

## Phase B: Experiment 1 — Masked Target-Patch Representation Test (Fixed Measurement Schedule)

Hold the measurement budget and schedule fixed across all arms:

1. **Masking protocol:** At causal origin frame `t` (requiring prior support history), designate one target patch and freeze its future measurements (`t + 1` through `t + 5`). Allow the model to continue observing scene background and non-target peer features up to `t + h`, freezing the state's prediction at `t` (and online peer-updated prediction at `t + h` tested cleanly without touching target pixels).
2. **Compared predictors (identical `CV-IoU` / birth history):**
   - `stationary`: last observed position (`v = 0`).
   - `cv_kalman`: individual constant-velocity Kalman extrapolation (fixing the zero-velocity lag identified in [RESULTS.md](../cctv_next_exp/next_exp_v1/RESULTS.md)).
   - `local_affine_peer`: motion extrapolated from spatial neighbors within radius `R` (the nearest-region control that achieved `2.08 px` @ 1f and `10.95 px` @ 5f in [relational_evidence_v1](../relational_evidence_v1/RESULTS.md)).
   - `shared_motion_state`: coherent-group / co-moving factor model predicting masked target displacement from peer group dynamics (the hypothesized structural representation; motivated by `1.78 px` @ 1f and `9.80 px` @ 5f in `relational_evidence_v1`).
   - `shuffled_peer_control` **(mandatory negative control):** identical shared-motion estimator fed deliberately wrong / spatially shuffled peer group assignments.
3. **Evaluation endpoints:** Paired endpoint error (`px`, native coordinates scaled comparably) at `+1` and `+5` frames, abstention vs coverage curve, and held-out photometric residual **kept secondary** to blinded point/visibility truth.
4. **Falsification rule:** If `shared_motion_state` loses to `cv_kalman` / `local_affine_peer` or retains its gain under `shuffled_peer_control`, reject the shared-motion grouping hypothesis.

## Phase C: Experiment 2 — Information-Guided Measurement Policy Test (Fixed Representation)

Hold the winning/frozen representation fixed and vary **only** how the bounded per-frame inspection budget (`1` to `K` patches within a fixed search-pixel cap and wall-time budget) is allocated when tracks lose detector support (`track_support_source != 'detector'`):

1. **Binary ambiguity & likelihood model:** Model competing states `H_present` (target still present behind low motion / brief occlusion) vs `H_departed` (target left or was a transient ghost). Using a causal appearance/foreground observation model fitted strictly on held-in training folds (`fit_clips` / train camera folds), predict the conditional observation probability under `H_present` vs `H_departed`.
2. **Compared selection policies (equal pixel cap & `build_step3_5_candidate` latency harness):**
   - `evi_foveal`: score each candidate patch using `foveal_lens.expected_value(prior, posteriors, outcome_probabilities, cost)` where `cost` scales with search area (`sw * sh`) calibrated in latency units; inspect only if `EVI > 0` (explicit abstention allowed when pixels cannot discriminate `H_present` vs `H_departed`).
   - `uncertainty_only`: highest binary entropy `entropy(prior)` without prediction discrimination or search cost.
   - `recency`: current heuristic sorting by `-last_detector_time` (line 473 of `cctv_models.py`).
   - `periodic`: round-robin fixed-cadence polling.
   - `random`: uniform seeded selection.
3. **Provenance & logging contract:** Emit separate `track_status` (`OBSERVED`, `PREDICTED`), `track_support_source` (`detector`, `ncc_verified`, `mosse_verified`, `coast`), posterior `p_present` + calibrated EVI score, and original-time snapshots alongside any retroactive smoothing.
4. **Evaluation endpoints:** Held-out negative log-likelihood (log loss) and Brier calibration of `H_present` on independently resolved exit/occlusion frames, exact seconds of false-alive persistence after verified physical departure, and measured E2E p95 / 30fps queue miss rate.

## Phase D: Frozen Prospective Acceptance Contract & Sequenced Progression to 4D

Before opening `validation` (`22` clips) or `locked_test` (`23` clips), every Track 1 gate below is frozen in [frozen_promotion_contract.json](frozen_promotion_contract.json) (hardware, resolutions, margins, censoring rules, and holdout lock):

- **Measurement validity:** Independent event truth (`visible`, `verified_occluded`, `verified_departed`, right-censored `unresolved`) and sparse material-point references on scored samples, double-reviewed on a prespecified subset, reproducible masking, and bit-identical prefix invariance for pure forecasts.
- **Representation:** `>= 10%` relative reduction in 5-frame camera-macro endpoint error over the strongest simple control (`95%` camera-block CI excludes zero), beats wrong/shuffled peer controls, preserves 1f within `2%` relative, discloses `common_init` vs full-denominator coverage, and reports native + image-diagonal-normalized error (`px / diag`).
- **Acquisition floor (integrated promotion):** `>= 25%` matched initialization on the frozen anchor protocol (up from `11.97%`) with `<= 2 pp` burst precision loss at matched proposal and wall-time budget.
- **Persistence & policy:** `>= 10%` relative reduction in camera-macro independently scored event log loss against **both** never-inspect and strongest matched-cost comparator (`95%` CI excludes zero), post-exit false persistence point estimate non-increasing (UCB excess `<= 1` annotated frame), equal-or-better `1–5s` recovery, and calibrated Brier/reliability breakdown.
- **Runtime (raw per-run, un-averaged across repeats):** On the named CPU (`batch_size=1`, `1` pinned thread) **at each supported resolution** (`352x240`, `1920x1072`, `1920x1080`, `1072x1920`), ingress-to-consumer **p95 `<= 20.0 ms`** and **p99 `<= 33.3 ms`**, **`<= 1%` deadline misses** under sustained paced 30 fps replay, and zero sustained queue growth (including consumer flush & worst run).
- **4D & General Video Gate (Step 5 of `OBJECTIVE_ALIGNMENT.md`):** Only after all 2D unseen-evidence gates clear on `fit_clips` and confirm once on untouched `MEVA validation` + `locked_test`: evaluate frozen parameters on `PersonPath22` and `WILDTRACK` hidden-camera ground-plane control (`reprojection error` and `ground-plane metric error` including misses). Moving-camera / nonplanar 3D claims remain strictly deferred until separate depth and moving-camera evaluation.
