# Track 1 CCTV implementation and training plan

## Objective and operating point

For each arriving RGB frame, produce class-agnostic image observations, persistent clip-local hypotheses and uncertainty. Emit metric ground position and velocity only where calibration and timing support them. The primary experiment is causal, single-camera and CPU-only. Multi-camera fusion is a subsequent experiment. The adjustable parameters are thresholds, motion and observation noise, association weights and a refinement budget. Keep VLMs offline. The deliverable is a reproducible fitted configuration and a streaming runner.

Choose the fastest candidate meeting the registered accuracy constraints. Until a deployment device and latency ceiling are specified, report the accuracy versus decode-inclusive p95 frontier on the measured host. A budget of 1000/source_fps milliseconds supports one stream at its source cadence on average. Also measure deadline misses and queue growth.

## 1. Freeze the data and executable contract

- Record the prepared catalog generation, split hashes, code revision and dirty-file hashes, dependency versions, host, thread counts and seeds. Preserve the existing 85/22/23 MEVA split. Reserve the four external datasets for transfer evaluation. Record earlier pilot exposure by sequence and show untouched-source results separately.
- Build a runner around MEVAFrames, native_batch and Pipeline.step. Advance one clip in display order, reset at new_clip, and use time_seconds for dynamics. Use isolated spawned decode workers if running with OpenCV on macOS. Keep the causal model API RGB-plus-time only. Join targets to immutable predictions in a separate scorer.
- Emit native-coordinate boxes, observation versus prediction status, track ID, covariance, coordinate frame, timestamps and component timings. Test coordinate round trips on portrait and landscape video, reset determinism, missing geometry and identical prefix outputs when future frames change. Gate on identical serial and interleaved per-clip predictions with equivalent configuration.

## 2. Establish the baseline and credible supervision

Replay frame difference, MOG2 at widths 320 and 640, and the existing dorsal extractor on the same chronological development clips. Include a constant-velocity IoU tracker and a stationary position predictor as controls. Preserve cold-start frames. The prior three-camera pilot improved IoU-0.50 positive coverage from 9.20% to 13.32% at 640, with warm decode-inclusive p95 increasing from 2.17 to 4.33 ms. One camera supplied 95.4% of labels, and duplicate targets were included in those percentages. Recompute baselines on the deduplicated training catalog. [Pilot](../cctv_motion_tradeoff/RESULTS.md)

Score sparse positives by one-to-one matching at IoU 0.30 and 0.50. Report matches per known box, proposals/frame, target size and motion strata, per-camera results and camera-macro means. Publish the labeled denominators for each stratum. MEVA provides 294,333 training boxes across 57,491 frames. Unknown frames still advance the model. They supply no background loss. Ambiguous IDs supply geometry only.

For false-alarm and identity selection, draw contiguous development bursts stratified by camera, crowding, lighting, motion and randomly sampled quiet time. Freeze the sampling list before comparing candidates. Obtain exhaustive boxes, persistent IDs and ignore regions under a written visibility/occlusion rule. Double-review a disjoint subset and record disagreement. A VLM can propose annotations offline with reviewer provenance. If only model-reviewed labels are available, report proxy metrics and keep physical-ID and exhaustive accuracy qualification open. Label volume should be increased until camera-level intervals can resolve the registered margin. Keep calibration and scoring bursts disjoint.

## 3. Fit a causal, budgeted observation model

Start with low-resolution robust background and temporal change. Estimate local background and residual scale using past frames, score the incoming residual against that scale, then update the background. Test fast and slow background updates for stopped objects and gradual illumination changes. Use connected components for coarse support. Refine a capped number of ambiguous regions at higher resolution using gradients, local motion and forward/backward LK agreement. Include a periodic full-field refresh so a coarse miss can be rediscovered. Charge refresh and refinement to runtime.

Fit on development only. Freeze camera/date-grouped inner folds, with disjoint cameras and days where the grouping allows, and publish fold membership. Use full clips for final comparisons. Short development windows can screen parameters if initialized by chronological replay of the preceding frames. Sample across cameras and target sizes to limit dominance by dense annotations. Compare coarse-only, high-resolution-only, adaptive refinement and adaptive plus refresh. Search a bounded grid of scales, thresholds, update rates, refresh intervals and maximum refined area. Log every configuration, including failures.

Proposed advancement rule: paired camera-block bootstrap lower 95% bound above zero for improvement in camera-macro matched-positive coverage at IoU 0.50 over the best baseline under the same p95 budget and proposal cap. Compare IoU 0.30 and exhaustive-burst precision as guardrails. Register allowable guardrail losses and the hardware budget before the sweep. If evidence is inconclusive, keep the baseline and identify the dominant misses.

## 4. Fit identity and uncertainty

Use a constant-velocity state with elapsed-time transition and process noise. Associate observations one-to-one using gated innovation distance, IoU and optional cheap appearance distance. Compare IoU alone, motion plus IoU, and the addition of appearance. Test short occlusion memory and explicit track termination. Expose coasting and reappearance as distinct events. Score predicted-only spans and observed spans separately.

Estimate motion noise and measurement noise on valid development identities via innovation likelihood with positive covariance floors. Fit scale-dependent noise only if grouped folds improve held-out likelihood and coverage. Run the fitted configuration through live association. The earlier v4 experiment achieved development innovation statistics near two but had full-sequence 2D NEES of 6996.495 against silver references. A plausible innovation scale alone cannot qualify identity or posterior uncertainty. [Identity audit](../observation_identity_v4/RESULTS.md)

On exhaustive bursts report IDF1, switches, fragmentation, misses, false tracks and reacquisition delay. For independently referenced 2D positions report mean squared Mahalanobis error (NEES), empirical 50/90/95% ellipse coverage, ellipse area and missing-state rate. Compare with matched simple controls, paired by camera. Require a positive lower confidence bound for identity improvement at the selected runtime, and register calibration tolerances before evaluation. Reject improvements obtained by emitting fewer states or inflating ellipses beyond the registered sharpness bound. Keep sparse-label association diagnostics separately denominated.

## 5. Lift eligible tracks into space and time

Use footpoint or ground-contact estimates with a plane homography on validated cameras. Carry image covariance through the mapping Jacobian and account for calibration uncertainty where estimable. Reject unstable projections near the horizon. Record coordinate system, units and validity for each point. For synchronized views, test time-gated association and weighted multiview ground-point fusion against the best single-view control. Require enough independent views and report coverage lost to gating.

Test native-image reprojection and withheld-camera transfer first, then ground displacement in metres where publisher ground references exist. WILDTRACK supports synchronized ground-position evaluation. CityFlow supports calibrated vehicle trajectories and cross-camera identity where labels exist. Keep site-local frames separate. Exclude the four unresolved G639 clips from metric scoring. Report horizontal ground trajectories as such. Height or full 3D trajectories require independent depth or multiview evidence. Prior fixture-plane gains used offline camera poses on static fixtures. [Geometry experiment](../fixture_plane_transfer_v1/RESULTS.md)

## 6. Freeze, validate and release

1. Select one configuration in development using grouped folds, then freeze its parameters, budgets, evaluator, references and minimum acceptable effects. Run the 22 validation clips end to end. Report camera-level uncertainty, denominators and worst groups. Record any redesign as a new experiment and disclose validation reuse.
2. Once validation passes, run the locked 23 clips once. Report development, validation and test separately. Run frozen external evaluation on CDnet for foreground F1/IoU within publisher ROIs, PersonPath22 for identity using its visibility and ambiguity rules, WILDTRACK for multiview localization, and CityFlowV2 for labeled vehicle tracking. Exclude blind CityFlow test streams from public accuracy claims. Record any reference gaps preventing standard metric computation.
3. Benchmark a single stream at batch size one with pinned CPU thread settings. Alternate candidate order, repeat full replays and separate startup, warm p50/p95/p99, decode, conversion, model and output overhead. Record resolution, RSS, actual throughput, deadline misses and backlog. Measure worker prefetch throughput separately from capture-to-result latency. Rerun the chosen point with serialization enabled.
4. Release frozen configuration, hashes, exact run commands, per-clip predictions, raw timings, split metrics and failure examples. Replay a fixed clip in a clean process and compare identities, boxes and covariance within declared numerical tolerances. Produce a qualification table for observation, identity, uncertainty, geometry and runtime. Promote each capability only with its own evidence.

First implementation milestone: one reproducible full-development baseline run with blind inputs, a sparse-positive scorer, per-camera breakdowns and a latency table. Its output sets the measured cost and coverage targets for fitting. [Prepared data contract](PREPARATION.md)
