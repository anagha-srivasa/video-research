# Track 1 research — Which object did the hand interact with?

**Recommendation. Build a causal, object-centric representation that maintains alternative interpretations of overlapping regions and tests them against subsequent visual evidence.** If a detector proposes a hand, a forearm, a glove, and a utensil, Track 1 should retain the candidates and decide independently which pixels belong to a part and which candidate is a distinct interaction partner. If two plausible interpretations make different predictions about the next visible boundary or local surface motion, that disagreement identifies where to spend the next image measurement.

This study uses the existing experimental v4 cohort. It adds evaluation programs and includes fresh prompt-free detector inference on native RGB. All clips had informed earlier work. Results describe development evidence, with scientific qualification and fresh-participant generalization still open.

## The interaction experiment

Across the 20 previously studied native episodes, 92 timestamps in seven videos had 163 manual VISOR hand-relation records. Of these, 148 identified a specific target object, three identified no contact, nine were inconclusive and three specified an unsegmented target. The primary experiment asks which object was annotated on the 148 resolved links, spanning 87 timestamps. Three negative records provide insufficient evidence for reliable contact-state precision or onset timing. Episode overlaps were deduplicated by annotation identity.

I reran the v4 CPU prompt-free detector on the exact source RGB at each of the 87 timestamps. The annotations never enter detection. At scoring time, the supplied hand box selects the highest-overlap genuine segmentation proposal with box IoU at least 0.5. Every other genuine mask competes to be the target. A hit requires the selected proposal's box to overlap the annotated object at IoU ≥0.5. A missing hand or target counts as a miss. This measures target selection given a hand query. Calling the detector on each annotated timestamp is a standalone probe outside v4's stride-ten runtime.

| Candidate selection rule | Correct / 148 |
| --- | ---: |
| Highest detector confidence | 6 |
| Nearest by box proximity | 7 |
| Minimum distance between predicted boundaries | 9 |
| Extent of shared predicted boundary | 6 |
| Boundary distance, demote candidates sharing over half the smaller mask with the hand | 23 |
| Boundary distance, demote candidates sharing over half the smaller box with the hand | **27** |

The last rule changes only the ranking for the distinct-object question. All candidates retain their masks and eligibility for other roles. It improved over raw boundary distance on six of seven videos and tied on one. Only 119/148 had a usable hand proposal and 70/148 also had a distinct candidate meeting the target overlap criterion. The 78 cases without a usable pair require better observation or proposal generation. The best rule selected 27/70 when a pair existed. No threshold was fitted. This is a new control on the consumed cohort.

**Where the signal is lost.** In a second intervention, a one-to-one matching associated predictions with distinct manually segmented instances. It maximized the number of boxes with IoU ≥0.5 before maximizing overlap. On the 69 links where the target survived that stricter matching, nearest predicted boundary selected the assigned target **8/69** times among all raw candidates and **42/69** times after restricting to the annotation-matched candidate list. Using the corresponding manual outlines on the identical list reached **50/69**. Excluding the two single-candidate cases gave **8/67**, **40/67** and **48/67**. Annotation-based candidate selection is privileged. The large gain supports testing instance and role selection before investing in finer outlines.

With all manually segmented candidates supplied, box proximity identified 72/148 target identities, boundary distance 94/148 and shared-boundary extent 86/148. Every hand had multiple alternatives. Manual segmentations favor annotated active objects and omit other scene regions. These larger numbers cannot be read as raw-image accuracy. In the existing causal carrier-box stream, proximity reached 5/148 and a five-observation co-motion rerank reached 9/148. Shared motion and close boundaries each carry partial evidence.

## Does an object hypothesis explain subsequent motion?

At the first visible benchmark query, v4 binds a region. At an origin frame, its last verified anchor displacements give a median translation estimate. I extrapolated that displacement one or five frames and scored it against the independent TAP-Vid point's actual displacement. All predictors use the same prefix. The nearest other region and median of all other supported regions are controls. Availability requires at least three image-verified anchor pairs in the bound region and at least one alternative region. Scoring requires visible endpoints. Future target coordinates enter only the calculation of error.

| Horizon | Paired / eligible point-times | Zero motion | Other regions, median | Nearest other region | Initially bound region |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 frame | 19,996 / 27,703 | 2.37 px | 2.41 px | 2.08 px | **1.78 px** |
| 5 frames | 17,886 / 24,230 | 10.60 px | 12.34 px | 10.95 px | **9.80 px** |

Errors are pooled mean endpoint distances in 256-pixel metric coordinates. At one frame the bound region improved over its spatial neighbor in 24/30 videos. The descriptive video-cluster bootstrap interval for their mean difference was −0.47 to −0.14 px. On the 8,517 paired cases moving over 2 px in one frame, the corresponding errors were 2.66 versus 3.17 px. The same initial group has predictive value on supported points. The test establishes neither physical identity nor camera-motion recovery. The five-frame extrapolation uses constant motion and has substantial absolute error.

## Point visibility and reference quality

On all 30 consumed DAVIS videos, I preserved the v4 initialization, every unmatched query, 28,174 visible post-query point-times, and 10,057 hidden post-query point-times. Raw fallback uses the verified direct point when available and the strict mesh estimate otherwise. The appearance experiment stores an 11×11 RGB template at initialization and the latest directly verified template, searches ±8 pixels around a mesh fallback, and accepts a distinct correlation peak. Accepted fallback estimates never update the template bank. Thresholds and search radius were fixed for this probe.

| Readout | Within 8 px | Reported visible on visible | Reported visible on hidden | Returns / 471 | Mean official AJ |
| --- | ---: | ---: | ---: | ---: | ---: |
| v4 strict mesh | 10,861 | 20,964 | 5,514 | 71 | 0.20238 |
| v4 directly tracked point | 10,279 | 12,760 | 1,921 | 23 | 0.27409 |
| Direct point with raw mesh fallback | 12,293 | 20,964 | 5,514 | 76 | 0.25478 |
| Appearance check only | 11,481 | 15,203 | 2,692 | 62 | 0.28564 |
| Appearance check and move to matched pixel | **11,702** | **15,203** | **2,692** | **65** | **0.29376** |

The last rule improves Average Jaccard over either constituent and the raw fallback. Its 41.53% within 8 px and 53.96% visible coverage still miss the internal 42% and 62% gates. The raw fallback reaches 43.63% within 8 px but calls 54.83% of hidden point-times visible. Keep point location, visibility evidence and object membership separate in Track 1's state. These results use supplied initial point queries. The original detector and carrier proposals remain query-independent.

For the native silver P08/P18 episodes, I also replayed continuity at the published bind times. On 296 post-bind labels, the fixed v4 ID overlapped the silver box at IoU ≥0.5 on 8 frames. Selecting an initial box from the reference once and linking by largest positive overlap on subsequent frames reached 81. The same rule reached 159 with corrected v2 candidates. A per-frame v4 oracle reached 254. On four exact timestamps with a manual mask of the named hand, the silver centroid differed from the canonical manual area centroid by 53.3–123.6 native pixels. A perfect manual-area-centroid estimate would miss a 50-pixel silver test at all four. Other large errors remain unexplained. Fit identity and localization diagnostics separately.

## The proposed Track 1 experiment

1. **Identity across overlapping proposals.** For any two regions, keep competing interpretations such as same surface, part of a larger region, distinct neighboring object, or unknown. Detect category-independently. Keep a past verified appearance and a short history of independently moving surface points. The overlap control above is the first baseline. A thin utensil can be mostly enclosed by a hand box, so automatic deletion would discard a plausible target.
2. **Spend a measurement where the interpretations disagree.** For an ambiguous pair, predict where a held-out surface point or separating boundary should appear under each interpretation. At the next actual frame measure that small region, compare the residuals, and update the relation. Compare with equal-cost periodic crops, nearest-object linking and ordinary confidence-based refresh. Camera pans, two objects resting together, self-occlusion, and a tool disappearing behind a hand are necessary controls. Preserve original-time outputs when later evidence changes the interpretation.
3. **Ask a question the representation must answer.** Freeze acquisition and association on development participants, then test on unseen participants and new object categories. Score target availability, correct first-ranked partner across *all* resolved links, false links on independently annotated no-contact frames, identity recovery after occlusion, accuracy on part-versus-object confusions, and next-visible-point error. Use video/participant-level uncertainty and report missing cases. Keep event onset/release separate until temporally reviewed labels exist. Confirm the 13.5 ms/frame mean using isolated end-to-end native ingestion with query-free discovery, a synchronized device clock, tail latency and peak memory. The latest native v4 measure is 26.71 ms/frame.

Promote a replacement only if it beats the strongest simple baseline on the same fresh clips, preserves point and discovery gates, improves partner selection with negatives, and meets the native budget. A relation-aware system should also lose its advantage when its partner identities are shuffled among similarly nearby objects. That negative control tests whether identity provided information beyond spatial proximity.

Object-level memory, grouping by predictive motion, independent correspondence-quality scoring and image-boundary cues already have published precedents. The research hypothesis here is that a low-budget causal tracker can choose **which ambiguous relationship to measure next** and earn more correct downstream answers per unit of computation. Novelty and generalization require matched literature baselines and reproducible held-out results. [Cutie](https://openaccess.thecvf.com/content/CVPR2024/html/Cheng_Putting_the_Object_Back_into_Video_Object_Segmentation_CVPR_2024_paper.html) · [Learning Segmentation from Point Trajectories](https://proceedings.neurips.cc/paper_files/paper/2024/hash/cc57fac10eacadb3b72a907ac48f9a98-Abstract-Conference.html) · [MFTIQ](https://arxiv.org/abs/2411.09551) · [Egocentric hand–object boundaries](https://arxiv.org/abs/2208.03826) · [VISOR](https://arxiv.org/abs/2209.13064) · [TAP-Vid](https://tapvid.github.io/)

## Reproduction

Run from the video_research root with the existing local checkpoints, decoded-frame ledger, native MP4s, annotations and v4 archives. Each command prints its measurements. The predicted-contour probe runs fresh off-cadence inference, using the absolute source PTS and checking the detector checkpoint. The point and motion probes check the source dataset and consumed predictions against their recorded SHA-256 hashes. No training or new holdout is involved.

```sh
export PYTHONPATH=src:work/deps:work/track1_deps:work/track1_fmr_deps
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 YOLO_OFFLINE=true YOLO_AUTOINSTALL=false
probe_dir=reports/track1_fmr/relational_evidence_v1
python_bin=/opt/anaconda3/bin/python3.13
"$python_bin" -B "$probe_dir/point_readout.py"
"$python_bin" -B "$probe_dir/carrier_motion.py"
"$python_bin" -B "$probe_dir/track1_support_replay.py" --root .
"$python_bin" -B "$probe_dir/hand_object.py"
"$python_bin" -B "$probe_dir/predicted_contours.py"
```
