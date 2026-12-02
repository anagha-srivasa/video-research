# Class-agnostic CCTV foreground pilot

The first contiguous labeled burst in the real BMC 2012 Video_001 release gives a small cold-start check. At native 320 × 240 resolution, grayscale absolute frame difference recovered 636 of 1,135 foreground pixel-times. It also produced 986 false positives. MOG2 suppressed nearly all motion during this short initialization period. [Publisher and citation request](https://backgroundmodelschallenge.eu/) · [Real Video_001 archive](https://backgroundmodelschallenge.eu/data/real/Video_001.zip)

| Method | TP | FP | FN | TN | Precision | Recall | F1 | IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Absolute change >20 grayscale levels | 636 | 986 | 499 | 305,079 | 0.3921 | 0.5604 | 0.4614 | 0.2999 |
| OpenCV MOG2, shadow-suppressed | 0 | 4 | 1,135 | 306,061 | 0 | 0 | 0 | 0 |

Frame 1003 initialized each method. The four score masks came from publisher-paired Img and Mask BMP files for frames 1004 through 1007. All five pairs were recovered from the official ZIP and checked against member CRCs. The archive download was incomplete. Results cover this burst from one camera. A trained background, later scene conditions, identity, localization in 3D and cross-site accuracy remain unmeasured. The results JSON identifies exact input and score bytes by SHA-256. Masks are binary at native size. Black is background, white is foreground, and all pixels enter scoring. Full sequence IDs are preserved.

Single-pass one-thread ARM CPU wall time per scored frame had medians of 0.040 ms for absolute change and 0.689 ms for MOG2. Only four frames contributed. These measurements cover the in-memory BGR-to-mask operation. Disk reads, decode, initialization, evaluation and downstream tracking are excluded. Longer multi-camera runs are needed for deployment latency estimates.

The CDnet reader accepts the extracted sequence layout, feeds frames chronologically, resets on sequence start and scores available labels inside both the supplied spatial and inclusive temporal ROI. It treats hard shadows (50) as background and ignores outside-ROI (85) and unknown (170) pixels. The first frame initializing a model receives no score. The CDnet publisher and university-host download connections timed out locally. A label-accounting unit test passed; no CDnet performance result was measured. [CDnet release](https://changedetection.net/dataset2014/) · [Dataset paper](https://www.cv-foundation.org/openaccess/content_cvpr_workshops_2014/W12/html/Wang_CDnet_2014_An_2014_CVPR_paper.html)

From the repository root in the existing Track 1 Python environment, run

```sh
/opt/anaconda3/bin/python3.13 scripts/exp_track1_fmr/13_cctv_change_probe.py \
  work/track1_cctv/raw/bmc2012/Video_001_first_burst --dataset bmc \
  --out reports/track1_fmr/cctv_change_pilot/bmc001.json
```

To reconstruct this pilot from the complete release, copy the five Img_01003–01007.bmp images and their matching Mask BMPs from the archive's img directory into the input folder. BMC annotations are sparse and gaps reset the model. Each new CDnet sequence uses its own input directory, dataset argument and result file.
