# Track 1 CCTV training inputs

The training split uses MEVA development cameras and dates. Validation and locked test have their own manifests. The four external datasets retain their publisher splits in a separate evaluation catalog. The first acquisition wave contains 128 MEVA recordings. Two previously downloaded development pilots extend the primary set to 130 distinct recordings. [Frozen roster](split_roster.json)

## Verified coverage on 29 November 2026

The native reader decoded all **1,161,096 MEVA frames**, checking each frame's display index, container timestamp, RGB dimensions and targets. The splits have disjoint camera IDs, recording dates and source-video hashes. The 2,570 development windows cover every training frame exactly once. [Frame-by-frame audit](../../../work/track1_cctv/readiness/verified_loader_epoch.json) · [Training windows](../../../work/track1_cctv/prepared/catalog/train_windows.json)

| MEVA split | Clips | Native frames | Frames with usable positives | Usable boxes |
|---|---:|---:|---:|---:|
| Training | 85 | 755,999 | 57,491 | 294,333 |
| Validation | 22 | 198,046 | 10,370 | 58,867 |
| Locked test | 23 | 207,051 | 9,993 | 12,097 |

| External dataset | Verified coverage |
|---|---|
| CDnet 2014 | 53 sequences in 11 categories. All 159,278 native frames have matching mask files. The spatial and temporal rules yield 91,435 scorable frames. |
| PersonPath22 core | 107 official training UIDs and 74 test UIDs. All 130,377 frames decoded. The native reference joins preserve 510,845 visible boxes, 636,773 amodal boxes and 64 ambiguous frame/identity keys. |
| WILDTRACK | All 2,800 images decoded across 400 synchronized seven-view instants. There are 9,518 person-time records, 313 people and 42,721 available view boxes. |
| CityFlowV2 | All 65 streams across 46 cameras, with 128,538 decoded frames. All 253,374 public vehicle boxes match their source rows and native presentation frames. |

The external reader opened a real sample from every CDnet sequence, PersonPath22 clip and CityFlowV2 stream, plus one synchronized WILDTRACK image from every camera. It checked pixel crop bounds across the complete box references. Of the WILDTRACK boxes, 7,628 cross an image boundary. PersonPath22 has 1,208 such visible boxes and 55,504 amodal boxes. Use `native_crop_bounds(box, native_wh, box_format=...)` for image sampling and retain the publisher box for evaluation. [External input audit](../../../work/track1_cctv/readiness/verified_external_inputs.json) · [Split and dataset totals](../../../work/track1_cctv/prepared/catalog/coverage.json)

## Load the training data

Run from the checkout using the Track 1 Python environment. The catalog is published after the full native-reader pass, external source checks and a two-worker model-input check succeed. Live acquisition and verification counts are available during preparation.

```sh
work/track1_cctv/dataset_tools/run.sh finish_corpus --status
export PYTHONPATH=src:work/deps:work/track1_deps:work/track1_fmr_deps
```

```python
from torch.utils.data import DataLoader
from track1_fmr.cctv_data import MEVAFrames, native_batch

if __name__ == "__main__":
    frames = MEVAFrames("train")
    loader = DataLoader(frames, batch_size=2, num_workers=2, collate_fn=native_batch,
                        multiprocessing_context="spawn", prefetch_factor=1)
    sample = next(iter(loader))[0]
    rgb = sample["rgb"]
    targets = sample["targets"]
    identity_boxes = targets["boxes_xyxy"][targets["identity_valid"]]
```

The loader returns native-resolution HWC RGB arrays with dtype `uint8`. Each frame carries its clip ID, zero-based display index, raw container PTS and a monotone clock calculated from the release frame rate. Some MEVA videos have backwards raw PTS. Use `time_seconds` for within-clip updates. Physical exposure timing and cross-camera synchronization need a separate calibration check. With multiple workers, batches from different clips can interleave. Keep tracker state per clip and initialize it at `new_clip`. Use `with_targets=False` to stream blind model inputs. [Reader](../../../src/track1_fmr/cctv_data.py)

On macOS, run the example as a Python script and import the OpenCV model inside the main guard. Spawned workers then own PyAV and the model process owns OpenCV. A real two-worker run checks that separation and passes native RGB frames into Track 1. [Model-input check](../../../work/track1_cctv/dataset_tools/check_model_workers.py)

### Supervision

- A returned box is a finite, in-bounds publisher keyframe in native pixel `xyxy` coordinates. Identical boxes at the same frame produce one geometry target. Competing source IDs give that target `track_id=-1` and `identity_valid=False`. Valid track IDs are local to the clip. The reference sidecar preserves the original rows, IDs and interpolation flags.
- `supervision="unknown"` means the source supplies no usable positive on that frame. `positive_only` means the listed geometry is supervised. In both cases, occupancy elsewhere in the image is unknown. Background and no-object losses need an independent exhaustive reference.
- Five training clips contain the publisher's actorless `empty_37` marker. The original activity and nominal interval are preserved. Three intervals extend past the final decoded frame. They produce zero object targets, and all five native videos remain available.
- `train_windows.json` covers the entire development timeline with half-open frame intervals. Each recording includes a seeded uniform selection and named motion or luminance selections. Annotated clips with usable positives also identify the window with the most such boxes, with earliest frame breaking ties. Use the full streams to preserve natural prevalence.

### Camera geometry

MEVA supplies camera models for 74 clips and timing offsets with stated frame precision for 107. Of the 74, 61 carry the publisher's site-wide east/north/up assignment and use the publisher's image-coordinate assignment directly. Nine use the indoor G299/G330 coordinate systems. The remaining four belong to G639. The publisher rotated G639, and its archived calibration image is 1,920 × 1,072 while the decoded video is 1,072 × 1,920. The archived G639 image landmarks lack corresponding 3D points. These four clips retain their image-plane targets and carry `native_pixel_mapping="rotated_release_unverified"`. Count them separately in metric reconstruction. [Publisher calibration specification](https://gitlab.kitware.com/meva/meva-data-repo/-/blob/421841a75577b697c314e952e585aecbb1b99e17/metadata/camera-models/krtd/README.md) · [Publisher rotation note](https://mevadata.org/resources/README-meva-kf1-data.html) · [G639 registration check](../../../work/track1_cctv/readiness/g639_geometry_check.json)

For WILDTRACK, all 42,721 ground-point projections have positive depth in the cameras with supplied boxes. Across seven cameras, the median image distance from projected ground point to box bottom center ranges from 2.4 to 16.2 pixels. Box bottom centers are a proxy for foot position. [Per-camera measurements](../../../work/track1_cctv/readiness/verified_external_inputs.json)

### External evaluation

| Dataset | What the prepared data supports |
|---|---|
| CDnet 2014 | Native inputs, dense five-code masks and inclusive temporal and spatial ROIs across all 53 sequences. Within both ROIs, score 255 as foreground and 0 or 50 as background. Ignore 85 and 170. The source bitmap for `cameraJitter/traffic` has full support on a 352 × 240 grid. Its catalog ROI applies that uniform support to the actual 320 × 240 frames. Both bitmap files retain their checksums. |
| PersonPath22 | The 181 core UIDs have official train/test membership, sparse visible and amodal `xywh` boxes, clip-local IDs, tags, native frame indices and timestamps. Multiple rows on either side of a frame/ID key remain explicit for the evaluator. The 55 separately sourced UIDs sit outside this core evaluation. |
| WILDTRACK | Keep the seven camera views of each annotated instant together. Use the undistorted-image intrinsics, extrinsics and publisher box availability. The ground positions are in metres. Native calibration translations retain their published centimetre units. |
| CityFlowV2 | Native frame timelines, scenario offsets, ROI images, homographies and available vehicle identities stay with each stream. The six official test cameras each contain 2,001 decoded frames against 2,000 declared and have no public identity targets. Use the declared horizon when reproducing the official evaluation. |

Catalog paths resolve from the project root. Keep the `meva`, `raw`, `prepared` and `readiness` directories together under `work/track1_cctv` when moving the data. The native videos and original annotations remain accessible beside their derived indexes. [Adapters](../../../work/track1_cctv/dataset_tools/README.md)
