# MEVA motion proposal development pilot

Single-camera, class-agnostic OpenCV MOG2 followed by morphological closing and connected components was replayed on every decoded display frame of three five-minute fixed-camera videos. The two runs compare 320- and 640-pixel input widths, preserving native aspect ratio. Model state starts fresh for each clip and advances only on the current image. Native publisher frame numbers join to zero-based presentation ordinals. Raw AVI timestamps are retained as metadata. Activity geometry and types are only read for scoring.

## Positive-box overlap

Each known keyframe box gets one credit if any component box overlaps it at the named IoU threshold. Multiple targets may match the same proposal. Published non-keyframe (interpolated) geometry is excluded. Counts include the first 30 frames. Reference class mix is 1,934 person, 5 bag and 6 other per width. The labels cover activity participants; unknown areas cannot furnish false positives, exhaustive recall, tracker identity metrics or 3D accuracy.

| Pilot width | Frames | Proposals | Proposals/frame | ≥.30 IoU | ≥.50 IoU | Camera mean ≥.30 / ≥.50 |
|---:|---:|---:|---:|---:|---:|---:|
| 320 | 27,009 | 41,799 | 1.55 | 441/1945 (22.67%) | 179/1945 (9.20%) | 39.02% / 15.72% |
| 640 | 27,009 | 48,259 | 1.79 | 600/1945 (30.85%) | 259/1945 (13.32%) | 41.88% / 24.56% |

| Source camera | Keyframe boxes | 320, ≥.30 / ≥.50 | 640, ≥.30 / ≥.50 |
|---|---:|---:|---:|
| G420 | 84 | 47 / 33 | 47 / 35 |
| G331 | 1,856 | 392 / 146 | 551 / 223 |
| G301 | 5 | 2 / 0 | 2 / 1 |

The source label audit found 573 duplicate-position records among 17,683 geometry rows across all frames. Within the 1,945 scored keyframe rows, 41 are extra boxes at exactly the same coordinates and frame as another target record. Keeping one box per clip, ordinal and coordinates leaves 1,904 positions: 412/161 at width 320 (≥.30/≥.50) and 572/243 at width 640 (≥.30/≥.50). G331 contributes 95.4% of all keyframe boxes; G301 supplies only five. The width gain should be validated on other camera/date groups.

## Timing on the local CPU

Decode ran one stream at a time using one decoder thread. OpenCV was limited to one thread with OpenCL disabled. Warm processing excludes the first 30 frames of each clip; 26,919 frames per width remain. Core includes grayscale downscaling, MOG2, morphology, components and conversion to native box coordinates. Decode-inclusive also times obtaining the next presented frame from PyAV. Label I/O, hash checks, scoring and file writing are excluded. Cold startup spans creating the subtractor and opening the container through the first completed proposal result; the OS page cache was not cleared.

| Width | Warm core mean / p50 / p95 ms | Warm decode-inclusive mean / p50 / p95 ms | First 30/clip decode-inclusive mean ms | Startup per clip ms (G420, G331, G301) |
|---:|---:|---:|---:|---:|
| 320 | 0.74 / 0.72 / 0.94 | 1.74 / 1.58 / 2.17 | 2.00 | 24.10, 17.07, 21.98 |
| 640 | 2.54 / 2.44 / 3.13 | 3.54 / 3.37 / 4.33 | 3.77 | 18.92, 20.08, 23.75 |

The reported timing is from a second complete serial run. The repository suite may have been completing at startup. Both runs produced identical per-clip proposal counts and every keyframe box's best IoU, source ordinal and raw PTS. An independent comparison with the curation label sidecar reproduced all 1,945 track IDs, frame ordinals, raw PTS and reference boxes for each width. Width order was fixed, and external host load was uncontrolled. The measured fast kernel is a resource baseline; positive coverage remains low at both widths.

Reproduce from the repository root:

```sh
env PYTHONPATH=src:work/deps:work/track1_deps:work/track1_fmr_deps OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /opt/anaconda3/bin/python3.13 scripts/exp_track1_fmr/15_meva_motion_tradeoff.py
```

The pinned development manifest identifies the [MEVA](https://mevadata.org/) videos and annotations. Geometry uses the publisher's [KPF schema](https://github.com/Kitware/DIVA/blob/master/doc/manuals/kpf.rst). Source and benchmark hashes, per-target overlaps, versions and timing distributions are in result.json. initial_summary.json contains the first timing measurements.
