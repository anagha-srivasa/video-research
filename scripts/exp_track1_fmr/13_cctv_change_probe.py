"""Evaluate two causal motion masks on native CDnet or BMC image sequences."""
import argparse
from pathlib import Path
import platform
import re
from time import perf_counter_ns

import cv2
import numpy as np

from pipeline.common import atomic_json, digest
from track1_fmr.cdnet import read_spatial_roi


def confusion(predicted, label, roi, dataset):
    if predicted.shape != label.shape or roi.shape != label.shape:
        raise ValueError("Prediction, label and ROI dimensions differ")
    allowed = [0, 255] if dataset == "bmc" else [0, 50, 85, 170, 255]
    if not np.isin(label, allowed).all():
        raise ValueError("Unexpected mask label")
    valid = roi & ((label == 0) | (label == 255) | (label == 50))
    codes = 2 * (label[valid] == 255).astype(np.uint8) + predicted[valid]
    return np.bincount(codes, minlength=4)  # TN, FP, FN, TP


def image(path, flag):
    frame = cv2.imread(str(path), flag)
    if frame is None:
        raise ValueError(f"Cannot decode {path}")
    return frame


def run(directory, dataset):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if dataset == "cdnet":
        start, stop = map(int, (directory / "temporalROI.txt").read_text().split())
        if start < 1 or stop < start:
            raise ValueError("Invalid temporal ROI")
        roi = None
        paths = sorted((directory / "input").glob("in*.jpg"))
    else:
        start, stop = 0, None
        roi = None
        paths = sorted(directory.glob("Img_*.bmp"))
    if not paths:
        raise ValueError("No source images")
    if dataset == "cdnet":
        input_ids = [int(path.stem.removeprefix("in")) for path in paths]
        if input_ids[:stop] != list(range(1, stop + 1)):
            raise ValueError("CDnet scoring requires every input from frame one through the end of the temporal ROI")
    folders = {"bmc": directory, "cdnet": directory / "groundtruth"}
    previous = previous_id = None
    result_rows = []
    times = {"difference": [], "mog2": []}
    file_hashes = {}
    init_frames = []
    missing = []
    for path in paths:
        number = int(re.search(r"(\d+)$", path.stem).group(1))
        if stop is not None and number > stop:
            break
        frame = image(path, cv2.IMREAD_COLOR)
        if dataset == "cdnet" and roi is None:
            roi, _ = read_spatial_roi(directory / "ROI.bmp", frame.shape[1], frame.shape[0])
        file_hashes[path.relative_to(directory).as_posix()] = digest(path)
        if previous_id is None or number != previous_id + 1:
            if previous_id is not None and dataset == "cdnet":
                raise ValueError(f"Missing CDnet input at {previous_id + 1}")
            mog = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=16, detectShadows=True)
            mog.apply(frame)
            previous = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            previous_id = number
            init_frames.append(number)
            continue
        tick = perf_counter_ns()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        difference = cv2.absdiff(gray, previous) > 20
        times["difference"].append((perf_counter_ns()-tick)/1e6)
        tick = perf_counter_ns()
        foreground = mog.apply(frame) == 255
        times["mog2"].append((perf_counter_ns()-tick)/1e6)
        previous, previous_id = gray, number
        if number < start:
            continue
        if dataset == "bmc":
            gt = folders[dataset] / path.name.replace("Img_", "Mask_")
        else:
            gt = folders[dataset] / f"gt{number:06d}.png"
            if not gt.exists():
                gt = gt.with_suffix(".bmp")
        if not gt.exists():
            missing.append(number)
            continue
        label = image(gt, cv2.IMREAD_GRAYSCALE)
        file_hashes[gt.relative_to(directory).as_posix()] = digest(gt)
        valid_roi = np.ones_like(label, bool) if roi is None else roi
        predictions = {"difference": difference, "mog2": foreground}
        counts = {k: confusion(v, label, valid_roi, dataset).tolist() for k, v in predictions.items()}
        result_rows.append({"id": number, "confusion_tn_fp_fn_tp": counts})
    if not result_rows:
        raise ValueError("No paired evaluable frames")
    if dataset == "cdnet":
        for name in ["ROI.bmp", "temporalROI.txt"]:
            file_hashes[name] = digest(directory/name)
    summary = {}
    for method, timing in times.items():
        tn, fp, fn, tp = np.sum([r["confusion_tn_fp_fn_tp"][method] for r in result_rows], axis=0).tolist()
        summary[method] = dict(tp=tp, fp=fp, fn=fn, tn=tn,
                               precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn) if tp+fn else None,
                               f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                               iou=tp/(tp+fp+fn) if tp+fp+fn else None,
                               cpu_wall_ms_p50_p95=np.percentile(timing,[50,95]).tolist(), timed_frames=len(timing))
    return dict(dataset=dataset, initialized=init_frames, missing_reference_ids=missing,
                initialization_policy="unscored first frame of each contiguous image run",
                masks=result_rows, results=summary, sources_sha256=file_hashes,
                timing_scope="one pass, native BGR in memory; foreground extraction only, excludes initialization, decode, I/O, scoring",
                frame_shape=list(frame.shape), opencv=cv2.__version__, platform=platform.machine(),
                cv_threads=cv2.getNumThreads())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dataset", required=True, choices=["cdnet", "bmc"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    atomic_json(args.out, run(args.directory, args.dataset))
