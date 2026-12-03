# From blind acquisition to a forecastable state

## Frozen development experiment

We selected the lexicographically first clip per fold-2 scoring camera absent from the previous five discovery-backbone tags, before viewing its score. The four cameras had appeared in earlier development work. Each prefix contains 600 native frames. Parameters came from the same five fit-side clips as the earlier run. All five original arms forecast the same nominated rectangles. The implementation of the stronger controls, numerical dependencies used for scoring, camera roster, media fingerprints, and decision rule were bound to the tag before replay. [Selection and decision rule](../../../src/track1_fmr/discovery_bridge_plan.py) · [Frozen protocol](../../../work/track1_fmr/discovery_backbone/transport_bridge_fold2_v1/protocol.json)

The primary endpoint was the camera-averaged difference in bits per probe between coupled transport and assigning 95% probability to the last observed joint bin. Lower is better. Coupled lost by **0.238 bits/probe** on that endpoint. It won on G476 alone. The strongest tested pooled control assigned 95% probability to staying in the current joint bin and allocated the other 5% according to local brightness variation around the two current patch means. That control requires no displacement estimate. [Verified replay](../../../work/track1_fmr/discovery_backbone/transport_bridge_fold2_v1/replay/receipt.json) · [Control scores by camera and stratum](transport_bridge_fold2_scores.json)

| Camera | Nominated transitions / 599 | Probes | Changed joint bins | Coupled minus 95% persistence, bits/probe |
|---|---:|---:|---:|---:|
| G328 | 220 | 262 | 1 | +0.3671 |
| G423 | 262 | 404 | 2 | +0.2334 |
| G476 | 109 | 239 | 21 | −0.1099 |
| G505 | 552 | 1,924 | 11 | +0.4613 |

There were 1,143 supported transitions in 2,396, and 339,868 scored patch pixels. The pooled original coupled score was **0.5466**, uniform-change persistence **0.1749**, equal-stay coupled **0.1367**, and equal-stay local Gaussian **0.1337** bits/probe. Holding stay probability fixed isolates where a method allocates probability among the 15 alternative outcomes. On the 35 changed probes, the local model cost **4.8984** versus **5.1405** bits/probe for coupled. Zero probes changed both bins. Movement within a brightness bin remains invisible to this target. The previous prefixes show the same ordering in a retrospective analysis. [Retrospective control results](transport_persistence_fold2_retrospective.json)

## Reuse of the observed component

The original forecaster independently reconstructs foreground components and skips component extraction on frames without probes. The nominator extracts components every frame. Their track IDs can diverge. On the five fit prefixes, the arm recovered the nominator's native box on 156 of 349 nominations, used a different box once and fell back to an estimated direction 192 times. Only 125 source patches had known background. This diagnostic includes nominations on the final frame, giving 347 next-frame scorable forecasts. [Fit component audit](transport_fit_component_audit.json)

The shared consumer computes the scene once and looks up the exact parent by the nomination ID. It keeps the same probes and forecast equations. This changes the motion/background inputs and removes a duplicated scene update. On fit data the original and corrected losses were **0.70579 and 0.63034 bits/probe**. Changed outcomes accounted for 24.02 of the 26.18 bits saved. With 115 warm frames on each of five clips, original per-clip model-only p95 ranged from 6.96 to 17.12 ms and shared p95 from 4.13 to 9.18 ms. The timing combines nomination and the coupled arm on predecoded frames. Production acceptance requires decode, queueing, model, emission and paced deadlines measured on the actual consumer. [Shared consumer](../../../src/track1_fmr/discovery_shared_transport.py) · [Paired fit results](shared_transport_fold2_fit.json)

The exploratory rescore applied this exact fit-hashed implementation to the four already evaluated prefixes. It reproduced the IDs, rectangles, target bins and original score on all 2,829 probes. Shared transport saved **40.47 bits overall** (0.54665 to **0.53234 bits/probe**, a 2.62% relative reduction) and improved on three of four cameras. The 2,794 unchanged pairs contributed 40.53 bits of savings. On the 35 changed pairs the loss increased from 61.383 to 61.442 total bits. With stay probability fixed at 95%, the shared version scored 0.13650 versus 0.13369 for local brightness noise. The fit-side movement gain therefore did not carry through to the pooled changed pairs on these clips. Treat the shared implementation as an efficiency candidate. Use the local control as the benchmark for the next motion experiment. [Exploratory paired rescore](shared_transport_bridge_posthoc.json)

## Acquisition and blind review

Each detector had a maximum of 16 output boxes per frame and summed crop area at most one quarter of the native frame. The transport detector emitted the parent component of an accepted probe, and the pyramid MOG2 detector emitted a foreground component. Each used the same stationary IoU tracker and declared once per new observed track. This head-to-head comparison tests proposals under a common declaration rule. The five-arm pixel replay records the original forecast-based declaration separately. Both the 25% crop limit and 95% stay probability were experimental choices. Actual compute and budget utilization can differ across detectors. [Proposal protocol and receipts](../../../work/track1_fmr/discovery_backbone/transport_bridge_fold2_v1/proposal_compare/receipt.json)

| Camera | Transport boxes / declarations | MOG2 boxes / declarations |
|---|---:|---:|
| G328 | 245 / 121 | 1,022 / 35 |
| G423 | 406 / 220 | 0 / 0 |
| G476 | 236 / 170 | 0 / 0 |
| G505 | 1,924 / 1,224 | 268 / 3 |

The table includes all 600 frames per camera. The review interior uses display ordinals 30–584 inclusive, with earlier frames for initialization and the final 15 for delayed matching. Across those 74 seconds, transport declared **1,614** times and MOG2 **33**. A declaration measures tracker activity. Assessing a correct entrance requires independent references. No completed human-reviewed exposure was available. The packet includes the four original clip paths, native-coordinate frame viewer, ordinal manifest, review template and scoring commands. Give each reviewer only the blind packet. [Blind review packet](../../../work/track1_fmr/discovery_backbone/transport_bridge_fold2_v1/blind_review/README.md) · [Offline review scorer](../../../src/track1_fmr/proposal_review.py)

## Decisions for the next experiment

1. **Resolve acquisition first.** Have two independent reviewers exhaustively mark entrances on the four scheduled prefixes. The scorer assigns each declaration and entrance at most once and reports missed entrants, proposal coverage, detection delay, and false births per reviewed hour. Report unscorable windows and lost exposure. G505 accounts for most transport declarations, while the MOG2 configuration yielded zero boxes on two cameras. Include quiet windows and cameras with empty outputs in the denominator. Even one false declaration over the full 74 seconds moves the rate by 48.65/hour. Longer, preselected windows are needed to estimate operational rates precisely.
2. **Give Track 2 a movement target it can fail.** On fit-side footage, select review windows and independent material points before comparing algorithms. Include moving and quiet objects. Freeze a common causal acquisition and point-initialization policy. At each anchor, withhold the target patch from subsequent updates, predict its image location and visibility one and five frames ahead, then open independent reference points and visibility. Compare last observation, constant velocity, exact-parent transport, and a shuffled or wrong parent. Keep unmatched acquisitions in coverage and report conditional error on common initializations. This tests the state even when the source and destination stay in the same brightness bins.
3. **Decide before scaling.** For the point experiment use the existing five-frame 10% camera-macro improvement, confidence interval excluding zero, moving-stratum and wrong-group checks, and at most 2% one-frame regression. For acquisition use at least 25% matched initialization and at most two percentage points of burst-precision loss on the equivalent anchor protocol. Measure p95 ≤20 ms, p99 ≤33.33 ms, and paced 30 FPS misses ≤1% on each required resolution in uncontended runs. Existing validation, locked test and external datasets remain reserved. The older Track 2 egocentric studies support testing a small learned residual or change probability only after the causal baselines are competitive. Their targets, cameras and denominators differ from this CCTV experiment. [Promotion contract](frozen_promotion_contract.json) · [Track 2 assessment](../../track2_report_assessment/ASSESSMENT.md) · [Track 2 probabilistic findings](../../track2_probability/FINDINGS.md)

## Verification

The full suite passed **387 tests** with 18 PyTorch deprecation warnings. Both immutable replay ledgers reconciled, all frozen source hashes matched, and the review loader verified 2,400 contiguous proposal frames. The raw-frame viewer reader decoded frame zero on each camera. Manual GUI interaction, independent entrance adjudication and production-consumer latency remain open.

## Reproduction

From the repository root, these commands verify the saved protocol and calculate the comparison on its original clips.

```sh
export PYTHONPATH=src:work/deps:work/track1_deps:work/track1_fmr_deps
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=/opt/anaconda3/bin/python3.13
TAG=transport_bridge_fold2_v1
"$PY" -m track1_fmr.discovery_backbone verify --tag "$TAG"
"$PY" -m track1_fmr.discovery_persistence --tag "$TAG"
"$PY" scripts/exp_track1_fmr/30_transport_fit_audit.py --tag transport_fold2_heldout_v1
"$PY" scripts/exp_track1_fmr/31_shared_transport_fit.py
"$PY" scripts/exp_track1_fmr/32_shared_transport_bridge_rescore.py
```

To repeat the frozen selection in a new directory, use an unused tag in the following commands. Repeating this selection is a reproduction on the same development footage.

```sh
TAG=transport_bridge_fold2_reproduction_01
"$PY" -m track1_fmr.discovery_bridge_plan --tag "$TAG"
"$PY" -m track1_fmr.discovery_backbone replay --tag "$TAG"
"$PY" -m track1_fmr.discovery_backbone verify --tag "$TAG"
"$PY" -m track1_fmr.discovery_persistence --tag "$TAG"
"$PY" -m track1_fmr.proposal_compare --tag "$TAG"
"$PY" -m track1_fmr.proposal_review \
  --run-dir "work/track1_fmr/discovery_backbone/$TAG/proposal_compare" --template
```
