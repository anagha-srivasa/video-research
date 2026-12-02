# Implementing blind acquisition in Track 1

The next research question is whether a moving surface explains two simultaneous changes in a fixed camera. At its destination, its earlier appearance should predict what arrives. At its source, background observed before the surface arrived should predict what reappears. A useful Track 1 state would make that paired forecast before reading the next image and would let the system declare more genuine entrances at a fixed false-alarm and compute budget. The current project measured 10,781 matched initializations in 90,097 eligible anchors (11.97%). A paired pixel score and a reviewed entrance are different observations. This workflow records both so the hypothesis can fail at either step. [Existing performance review](DISCOVERY_PERFORMANCE_REVIEW.md)

## Start here

| File | Responsibility |
|---|---|
| [Transport factory](../../../src/track1_fmr/discovery_transport.py) | Fill in the two callables for nomination and prediction. The factory already constructs independent state for the five methods on every clip. An unfinished method raises when called. |
| [Replay contract](../../../src/track1_fmr/discovery_replay.py) | Defines the only image/time inputs, native patch coordinates, birth declarations, forecast distribution and common scoring rule. |
| [Development runner](../../../src/track1_fmr/discovery_backbone.py) | Freezes the protocol, reads blind MEVA frames, commits decisions before exposing the next frame to the methods, and verifies the published ledgers. |
| [Birth evaluator](../../../src/track1_fmr/discovery_births.py) | Matches previously declared births to exhaustively reviewed entrances and computes errors and exposure. Called after replay. |
| [Crossing evaluator](../../../src/track1_fmr/crossing_observability.py) | Defines an alternative experiment on physical observability with an ideal gate sensor. Predictors return bounds on hidden counts. |

The concurrent Qwen review belongs to the existing disocclusion experiment. That experiment starts from selected track histories and asks what occurred after an anchor. Its event IDs, predicted tracks, boxes and review outcomes would give a blind birth detector information it must discover itself. Keep its reader, writer and output directory independent. Review outputs may later inform event evaluation with their provenance and temporal resolution preserved. [Anchored experiment](../../../scripts/exp_track1_fmr/27_disocclusion_evidence.py)

## 1. Reproduce the input and scoring path

Run from the repository root in the configured environment. The December 2 wiring run used five display frames from each of two development cameras. The existing receipt can be verified directly. Choose a fresh tag for a second replay.

```sh
export PYTHONPATH=src:work/deps:work/track1_deps:work/track1_fmr_deps
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=/opt/anaconda3/bin/python3.13
"$PY" -m track1_fmr.discovery_backbone verify --tag wiring_dev_20261202_v2

TAG=wiring_local_01
"$PY" -m track1_fmr.discovery_backbone freeze --tag "$TAG" --factory wiring \
  --clip 2018-03-05.10-40-00.10-45-00.hospital.G479 \
  --clip 2018-03-05.09-51-04.09-55-00.school.G328 \
  --frames 5 --max-probes 1 --max-pixels 2
"$PY" -m track1_fmr.discovery_backbone replay --tag "$TAG"
"$PY" -m track1_fmr.discovery_backbone verify --tag "$TAG"
```

The wiring control predicts a uniform distribution over 16 outcomes. Every probe therefore costs exactly four predictive bits. Eight scored probes on 16 patch pixels must yield 32 bits per arm. This checks native decode, clip reset, forecast ordering, score arithmetic and publication. Scientific performance requires running the research factory.

Run the contract tests after changing either plugin callable or the replay library. The factory tests import a temporary research module and replay two clips through all five roles. Run the full repository suite before freezing an implementation for comparison. Some existing integration tests encode fixture paths relative to the checkout, so give the full suite a fresh directory under `work/`.

```sh
"$PY" -m pytest -q tests/test_track1_discovery_replay.py tests/test_track1_discovery_factory.py \
  tests/test_track1_discovery_births.py tests/test_track1_crossing_observability.py
TEST_TMP=$(mktemp -d "$PWD/work/track1_pytest_XXXXXX")
"$PY" -m pytest -q --basetemp="$TEST_TMP"
```

A tag lives under `work/track1_fmr/discovery_backbone/`. Freeze publishes `protocol.json`, including source, catalog, media, timeline and promotion-contract fingerprints. Replay checks inputs and versions, stages both ledgers, verifies their join and score arithmetic, then publishes the complete `replay/` directory. A failed replay with no published result can be retried after restoring its frozen inputs. A changed implementation or changed input selection needs a fresh freeze and tag. Standalone verification checks the saved protocol and ledger contents without re-decoding video.

| Artifact | Interpretation |
|---|---|
| `decisions.jsonl` | One row per clip and forecast ordinal, including empty nominations. Contains source/destination boxes, every arm's distribution, incremental charge and optional current-frame birth. |
| `outcomes.jsonl` | One row at the following display ordinal, with the two observed bins for each committed probe ID. |
| `receipt.json` | Counts transitions, probes and scored native pixels and sums conditional bits per arm. `pixel_evidence=no_probes` means the pixel experiment had no observations. Zero declarations during reviewed time still contribute to birth evaluation. |

## 2. Fill in one scientific feature at a time

**Nomination.** Implement `TransportNominator.__call__(frame)`. The only fields are `index`, `time_seconds` and native, read-only, HWC uint8 `rgb`. Keep previous images, a bounded pre-arrival background state and active hypothesis IDs inside the instance. A minimal first proposal is a compact region of causal image change with a nearby candidate displacement. Select source and destination patches by a deterministic rule before looking at the next frame. Preserve an explicit unknown-background state until clean earlier observations exist. A future patch outcome, a detector box from a saved run or a retrospectively reconstructed template would invalidate this test.

Each `Probe(id, source_xyxy, destination_xyxy)` requests two positive-area, integer, half-open native rectangles. All scored rectangles on a target frame must be disjoint, including across probes. If candidates overlap, use a predetermined priority and tie rule. Return an empty tuple when none qualify. Track how many transitions were eligible and how often each camera produced support. A one-pixel smoke probe is just a transport test fixture. Choose scientific patch sizes, maximum displacement, cold-start policy, per-frame cap and background history on the fit side of the fold.

**Prediction.** Implement `TransportArm.__call__(frame, probes)`. Return exactly one `Forecast(probabilities, cost_bits, birth_xyxy)` per nominated ID. The forecast concerns the same two rectangles at the next frame. Each role receives the same frame and proposals. Keep its internal history and declarations local. Fields available to an arm allow full-frame computation, so meeting the pixel cap for scoring does not bound its total image processing. Record all full-frame passes and profile the selected production algorithm separately.

| Role | Physical question and construction |
|---|---|
| `path_only` | How much does geometry, motion and a calibrated scene prior predict? Use that prior to produce a joint distribution on the two required targets. |
| `destination_only` | What does incoming appearance explain at the destination? Forecast destination appearance and use a frozen nuisance prior for the source outcome. |
| `independent` | Do two useful marginal forecasts suffice? Multiply calibrated source-reveal and destination-arrival marginals. |
| `coupled` | Does a shared moving-surface hypothesis add information? Mix a shared transport explanation with a nuisance/background explanation and normalize the joint table. |
| `wrong_source` | Does the specific material association matter? Use the coupled implementation with a predetermined incorrect donor from the causal history. Keep scored rectangles fixed, match nuisance conditions and define the missing-donor fallback before replay. |

**Target and charge.** For each rectangle compute average integer-weighted luma with RGB weights `(77,150,29)/256`, then divide by 64 and take the floor. This gives source and destination bins in 0–3. Outcome `4 * source_bin + destination_bin` indexes the same ordered 16-cell distribution for every arm. Assign strictly positive probabilities summing to one. The score is `-log2(p[outcome]) + cost_bits`. If a method selects among candidate explanations, predeclare its code or normalized mixture and charge any additional selection cost once, at the selection decision. Put the same proposal costs on the same footing across arms. The runner validates supplied charges and normalization. It cannot derive a justified search penalty from arbitrary plugin logic. Freeze any change of target, codec or charge scheme as a new protocol version. Correlated camera observations and selected patches support a paired conditional log-score comparison. They do not directly measure whole-video compression or yield a sequential significance guarantee.

**Declaration.** An arm may declare one native box per hypothesis ID and clip at decision time `t`. Its optional box describes the current image. A decision triggered by the outcome at `t+1` must appear on the later decision row. Keep IDs stable over a hypothesis's lifetime. End the experiment at the last forecast ordinal so that a clip's last decoded frame is used as an outcome. Freeze a common threshold-selection procedure on fit cameras and retain identical opportunity and wall-time accounting for all arms.

## 3. Freeze and evaluate a research run

1. Write a two-patch synthetic scene with distinguishable source, background and destination. Demand the correct bins for a hand-computed translation. Mutate the unseen suffix and require identical decisions up to the cut. Add a motionless scene, a lighting transition, unknown background, a wrong donor, competing births and an empty clip prefix. Submit the five arms to the runner and check that an intentional wrong association can lose under the controlled generative case.
2. Use one of the four published development camera folds. Supply each scored clip with `--clip`, the fold with `--fold cam_fold_N` and every clip used for fitting with `--fit-clip`. The runner verifies declared membership and rejects overlap with held-out cameras. Recreate the factory for every clip. Keep small fitted parameters and seeds inline with `--params`. Include additional local implementation modules with `--source src/...`. The v1 runner freezes explicitly listed dependencies. A method requiring an external learned asset needs a content digest and loader check before using that asset for a claim. Plugins are trusted local Python. Audit file and network access as part of reviewing a new method.
3. Use `--factory track1_fmr.discovery_transport:make_experiment` once both callables work. Start with a short replay, verify it, then freeze the planned development clips and full durations. For each fold fit separately, score once, and keep the frozen tagged outputs. Derive every table from verified ledgers. Predeclare the primary comparison, camera aggregation, nuisance strata, effect margin and decision rule before looking at the comparisons. [Frozen camera folds](frozen_dev_folds.json)
4. Compare paired bit differences per probe on identical support. Report per-camera means, the macro mean across cameras, uncertainty clustered by camera, total eligible transitions, nominations, unknown-background rate and measured compute. Show the comparison with each simpler arm and with the wrong donor. Stratify predeclared diagnostics such as low contrast, coherent illumination changes and initially occupied scenes. If the wrong-donor control retains the gain, the data do not identify material transport. If almost no support is nominated, report the uncovered footage even if the conditional score improves.
5. Compare the resulting acquisition system on common reviewed windows against an existing cheap detector such as MOG2 at matched budgets. This is an end-to-end comparison with a detector allowed its own proposals. Keep it separate from the five-arm comparison on identical proposals. Fit thresholds, nominate, declare, freeze, then score reviewed births. A standalone improvement in forecasting the two luminance bins is insufficient to advance the detector.

For the first research integration check, G328 belongs to the scoring side of `cam_fold_2`. After implementing the two callables, the following example exercises a parameter-free version for 30 frames. For a fitted version, add every fit clip and the frozen parameter values at freeze time.

```sh
TAG=transport_fold2_prefix_01
"$PY" -m track1_fmr.discovery_backbone freeze --tag "$TAG" \
  --factory track1_fmr.discovery_transport:make_experiment --fold cam_fold_2 \
  --clip 2018-03-05.09-51-04.09-55-00.school.G328 --frames 30 \
  --max-probes 16 --max-pixels 8192
"$PY" -m track1_fmr.discovery_backbone replay --tag "$TAG"
"$PY" -m track1_fmr.discovery_backbone verify --tag "$TAG"
```

## 4. Score genuine births and runtime

Select complete windows across development cameras before seeing method outputs. Specify what counts as an entrance, continuous visibility, re-entry and initial occupancy. Include quiet windows and cameras with sparse publisher labels. Define a left-side warm-up and right-side delay buffer so births close to a window boundary are scorable. Exclude ambiguous or censored windows under the same predeclared rule for all methods and report excluded time and entrants. Supply each entrant's native box at consecutive scorable ordinals starting at entry. Intermittent visibility requires a prespecified restriction to a contiguous scorable span or a separately versioned evaluator.

The evaluator consumes the committed decisions, an independent reference and a fixed delay/IoU rule. This example assumes a caller has loaded a fully reviewed window and already verified the run.

```python
from track1_fmr.discovery_backbone import ROLES
from track1_fmr.discovery_births import ReviewedBirth, score_birth_window

births = [
    ReviewedBirth(entry_index=r["entry_index"],
                  visible_boxes=tuple(tuple(box) for box in r["visible_boxes"]))
    for r in window["entrances"]
]
scores = score_birth_window(
    decisions, clip_id=window["clip_id"], start=window["start"], stop=window["stop"],
    native_wh=window["native_wh"], fps=window["fps"], births=births, roles=ROLES,
    max_delay_frames=frozen_delay, min_iou=frozen_iou, exhaustive=window["exhaustive"],
)
```

Read `decisions` by parsing one JSON object per line of `decisions.jsonl`. Window bounds are half-open **decision-frame** ordinals and FPS is the numeric nominal release cadence. The evaluator maximizes one-to-one eligible matches, then total IoU. It reports delays for matched entrants, unmatched entrants, unmatched declarations, precision, recall and false births per camera-hour. Pool raw errors and reviewed exposure to calculate the pooled hourly rate, and report camera-level rates separately. Use sampling weights for population estimates if the sampled windows have unequal inclusion probabilities. Qwen-only reviews remain model-proxy evidence. Sparse publisher positives or a few reviewed instants cannot certify every entrance or false birth within an interval.

The frozen integrated acquisition gate is at least **25% matched initialization** on the equivalent anchor protocol with at most a **2 percentage-point loss in burst precision**. Birth recall, false births/hour and delay supplement that gate and use different denominators. For inference timing, reuse the established single-stream consumer boundary and report raw per-run p95 and p99 plus paced misses for each required resolution. The frozen limits are 20 ms p95, 33.33 ms p99 and 1% misses at 30 FPS. The offline runner times neither the production estimator nor the consumer. Schedule uncontended timing independently of background VLM reviews. Keep validation, locked test and external data reserved for the existing promotion procedure. [Promotion contract](frozen_promotion_contract.json) · [Timing protocol](ATTRIBUTION_AND_RAW_LATENCY.md)

## 5. Alternative if physical entrances remain ambiguous

First ask what perfect crossing observations could identify. Partition one development camera into cells, freeze directed gates and half-open query windows, and reserve a whole gate as the oracle in each window. Give every method the same topology, explicitly observed gates and timestamped crossings. A monitored gate with zero events supplies information. An unmonitored gate supplies no count. The evaluator rejects observed events from either direction of the queried gate. [Crossing contract and tests](../../../tests/test_track1_crossing_observability.py)

Implement a predictor of `GateWindow -> CountBounds(lower, upper)`. Begin with the unbounded nonnegative baseline and toy worlds with enumerable trajectories. For a conservation-based candidate, let nonnegative integer flows update cell occupancies through the gate incidence matrix. Minimize and maximize the **directed** hidden count across feasible trajectories, preserving both directions as separate variables. State what bounds initial occupancy, entrances, capacity and within-window recirculation. Conservation alone can leave arbitrary return trips feasible. Return `upper=None` for a genuinely unbounded query. Additional measurements or physical constraints require independently justified inputs and equal access across methods. Report infeasible input separately before interpreting a solver result.

Call `commit_crossing_predictions(windows, predictors)` before exposing independently reviewed hidden counts to `score_crossing_predictions(run, truth)`. Compare coverage, correct singleton counts, unbounded frequency and finite widths together. The delivered API commits this pilot in memory. For a footage study, freeze topology, visibility assumptions, windows and reference provenance and persist predictions before unblinding. Proceed to visual gate extraction only if ideal observations already provide sufficiently narrow, covered bounds on relevant windows. This branch tests identifiability of movement on a graph. Metric 3D position and persistent identity need their own measurements.
