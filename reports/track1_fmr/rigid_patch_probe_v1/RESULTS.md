# Track 1 sparse 4D geometry feasibility experiment

**Decision.** The calibrated geometry works on the controlled rigid problem. The native static-world hypothesis fails the matched-pixel comparison. Keep v4 as the baseline. These runs do not qualify Stage 2 or validate a live 4D tracker.

## Evidence

| Experiment | Scored set | Geometry | Matched affine control |
|---|---|---:|---:|
| Synthetic rigid, known patch-to-camera poses at initialization | 100 held-out third-view pixels | 0.298 px mean | 8.241 px mean |
| DAVIS, one excluded FB-verified anchor per eligible carrier/frame | 17,180 paired scores across 30 videos | 1.303 px mean (2D projective warp) | 0.473 px mean |
| Native, offline EPIC Fields poses, static-world assumption | 345 held-out third-view LK measurements across 9 contributing episodes | 6.131 px mean, 1.746 px median | 1.489 px mean, 0.684 px median |

Synthetic scenes use two noisy initialization views and one hidden target observation in the third. The 3D model receives calibrated initialization poses and fits the third relative pose from neighbors using PnP. This isolates the conditional value of known shape and pose. No metric accuracy advantage for monocular inference follows. All 2,500 pure-rotation initializations abstained. A nonlinear deformation applied after initialization yielded zero accepted rigid predictions in 100 trials. The scale-gauge regression verifies identical pixels under joint rescaling of scene and translation.

DAVIS uses normalized archived correspondences expressed at 256 px. Both warps use the same neighbors. The homography is an image-space perspective diagnostic. These FB-selected measurements are tracking proxies and the subset is distinct from the locked TAP point denominator.

Native evaluation uses one deterministic triplet per v4 episode, each view at least 150 ms after the preceding view. All 20 episodes across seven videos were evaluated. Source frames are exact PTS; 20 of the 60 reconstruction poses use an official sparse bridge and 40 use the repository's inferred inter-anchor timestamp alignment. Reviewed resize transforms and distortion correction are applied at 640 by 360. The poses come from an offline reconstruction and their scale is arbitrary. The 2-degree parallax and 1-pixel reprojection thresholds are experimental choices conditional on supplied poses. No pose covariance is estimated.

Of 3,200 initial features, 2,654 survived first-pair FB tracking, 385 passed triangulation and 2,439 survived FB into view three. There were 345 paired comparisons after intersection and eligibility checks. Geometry won 110 of those, and had lower mean error in two of nine contributing episodes. Eleven episodes supplied no paired scores. Third-view affine predictions use up to eight observed neighbors, excluding the target. Static-world predictions use the third camera pose. Scoring uses the hidden third-view LK correspondence. Static-world violations, pose alignment error, and LK error remain confounded. No new physical-identity, post-occlusion, uncertainty-calibration or latency result is claimed.

## Reproduction

From the repository root with the existing Python environment:

```sh
export PYTHONPATH=src:work/deps:work/track1_deps:work/track1_fmr_deps
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/opt/anaconda3/bin/python3.13 scripts/exp_track1_fmr/07_probe_rigid_patch.py
/opt/anaconda3/bin/python3.13 scripts/exp_track1_fmr/08_probe_native_geometry.py
/opt/anaconda3/bin/python3.13 -m pytest -q tests --basetemp work/pytest_rigid_patch_probe
```

The suite passed 308 tests with 18 warnings. The experiment stops at the native geometry comparison. Per-episode predictions, reconstruction coordinates, timestamps and scores are in native.json. Synthetic and DAVIS outputs are in result.json.
