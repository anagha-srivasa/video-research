# Track 1 Unseen-Evidence Phases B–D Summary & Gate Decision

Executed [UNSEEN_EVIDENCE_PLAN.md](UNSEEN_EVIDENCE_PLAN.md) Phases B and C sequentially on MEVA development (`fit_clips` `53` clips across `4` camera-disjoint folds and disjoint `burst_eval_clips` `32` clips). All `validation` (`22` clips), `locked_test` (`23` clips), and external datasets (`CDnet2014`, `PersonPath22`, `WILDTRACK`, `CityFlowV2`) remained untouched and un-tuned.

## Gate Verdict: `HOLD_AT_DEV_BEFORE_VALIDATION_AND_4D`

Per Phase D pre-registered progression rules:

1. **Experiment 1 (Phase B — Representation): `FALSIFIED_OR_INCONCLUSIVE_KEEP_CV_KALMAN`** ([UNSEEN_REPRESENTATION_RESULTS.md](UNSEEN_REPRESENTATION_RESULTS.md))
   - On `10,781` `common_init` trajectories across `11` cameras (`90,097` total GT anchors, `9,714` with `>=1` causal peer), `shared_motion_state` (`5.071 px` @ 5f) improved slightly over `shuffled_peer_control` (`5.159 px`; cam-macro `-0.180 px`, 95% CI `[-0.292, -0.091] px`) but failed to beat individual `cv_kalman` (`5.136 px`; cam-macro `-0.089 px`, 95% CI `[-0.719, +0.545] px`).
   - On dense `[t-5..t+5]` masked RGB patches (`14` causal active regions in `dense_frames`), individual **`cv_kalman` (`0.336 px` @ 1f, `2.192 px` @ 5f)** beat every surround-peer arm (`shared_motion_state` `3.634 px`, `local_affine_peer` `4.921 px`, `stationary` `5.365 px`, `shuffled_peer_control` `3.660 px`).
   - Conclusion: on fixed-camera CCTV, targets move mostly independently; promote **`4D CV-Kalman`** (`[x, y, vx, vy]`), reject `shared_motion_state` for single-camera CCTV.

2. **Experiment 2 (Phase C — Information-Guided Measurement Policy): `MIXED_OR_INCONCLUSIVE`** ([UNSEEN_POLICY_RESULTS.md](UNSEEN_POLICY_RESULTS.md))
   - Fixing the velocity wipe (`PyrMOG2(640) + 4D CV-Kalman`) raised 12-camera macro IoU-0.50 from `28.63%` (`next_exp_v1` `MOG2(640)+CV-IoU`) / `24.59%` (`MOG2(640)+MOSSE`) to **`31.60%`** (`evi_foveal`) and **`31.46%`** (`recency` CV-MOSSE), while hitting **`15.84 ms` E2E p95 (`98.7 fps`, `0.0%` 30fps misses across all 4 resolutions including portrait `1072x1920` at `12.58 ms` p95)**.
   - Across `216,111` held-in MOSSE probe observations (`4` folds), plain `24x24` intensity `MOSSE` PSR frequently false-locked onto static background when objects had departed (`L_departed` strong-lock `0.636–0.808` vs `L_present` `0.609–0.921`).
   - `evi_foveal` (`foveal_lens.expected_value`) detected negative EVI and abstained (`0.00` patches/100f vs `52.38–94.96` patches/100f), achieving the **lowest held-out episode LogLoss (`0.6203` vs `0.6428–0.6920`), lowest Brier (`0.1961` vs `0.2014–0.2178`), and highest IoU-0.50 (`31.60%`)** across both `K=1` and `K=2` budgets (at `K=2`, beating all four comparators cleanly with 95% CIs strictly `< 0`).
   - However, because `evi_foveal` refused uninformative MOSSE checks, pure temporal hazard decay kept exited tracks alive longer (`1.626s` vs `1.244s–1.343s`; `28` vs `21` Qwen burst false-alive exit frames) and yielded lower `1–5s` unobserved recall (`1.55%` vs `1.85%–2.09%` `recency`/`periodic`).

## Next Diagnostic Step Before Unlocking Validation / WILDTRACK

- Keep `MEVA validation` (`22` clips), `MEVA locked_test` (`23` clips), and `CDnet2014` / `PersonPath22` / `WILDTRACK` / `CityFlowV2` completely frozen.
- Replace raw `24x24` intensity `MOSSE` likelihood `Y` with a **background-subtracted / foreground-contrast measurement `Y`** (measuring patch departure relative to the causal slow background $\mu_{\text{slow}}$ or LK foreground flow) so `L_departed` separates cleanly from `L_present` and gives `expected_value` positive-EVI discrimination, plus optionally adjudicate `adjudication_pack.json` before re-running Phase C on development.
