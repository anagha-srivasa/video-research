# Pose alignment and triangulation sensitivity on native hob points

The original third-view projection mean and gate count reproduced for each clip. All 52 original points remained projectable in every pose trial. Each substitution uses an adjacent reconstructed camera pose while holding image timestamps, correspondences and third-view scoring targets fixed. The table reports mean error in pixels on the 640 × 360 undistorted image.

| Source | Points | Earlier pose in all views | Recorded poses | Later pose in all views | Local affine |
|---|---:|---:|---:|---:|---:|
| P03_112 | 14 | 2.01 | 0.50 | 2.47 | 0.79 |
| P11_16 | 14 | 0.94 | 8.86 | 18.71 | 1.18 |
| P22_117 | 24 | 0.90 | 0.85 | 0.92 | 1.39 |

The offset magnitude was 16.683 ms on P11_16 and 20 ms on each control. On P11_16 all 14 points still passed the original triangulation gates at the earlier offset. Moving only the middle pose earlier reduced the mean to 2.21 px. Moving only the last pose earlier gave 9.27 px. All three recorded joins had zero native timestamp rounding error in each video. Views two and three rely on inferred inter-anchor alignment, so that recorded zero cannot establish exposure-to-pose synchronization.

As a second check, first-pair epipolar residuals were evaluated on other annotated hob features, excluding every scored target. On P11_16, the 13 peers favored the earlier common offset (median 0.88 px versus 2.68 nominal and 5.02 later). Two P03_112 peers favored nominal. Six P22_117 peers favored later even though nominal had slightly better held-out error. This is an exploratory check on the same triplets and offline poses. Generalization to new timestamps remains open.

To assess conditioning, 256 trials per point independently perturbed both initialization pixels by Gaussian noise with standard deviation 0.5 px per axis while fixing the recorded poses. The 95th-percentile displacement of the predicted third pixel was 3.22 px on P03_112, 2.25 px on P11_16 and 1.87 px on P22_117. Corresponding relative third-camera depth changes were 7.49%, 2.78% and 3.83%. All perturbed points remained projectable. This probes local sensitivity under an assumed noise scale and excludes systematic tracking and pose errors.

The common earlier pose is a credible explanation for this P11_16 triplet. A physical clock offset, local reconstruction bias and correlated tracking error remain possible. Validate the offset-selection rule on independent fixture windows before changing alignment or promoting Stage 2.

Reproduce with the existing Track 1 Python environment by running scripts/exp_track1_fmr/10_probe_fixture_pose.py. Full trial offsets, qualification counts and perturbation results are in result.json. The repository test suite passed 308 tests with 18 warnings.
