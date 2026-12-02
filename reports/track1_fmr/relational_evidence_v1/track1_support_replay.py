"""Replay native box identity controls on the two previously consumed silver episodes.

Run with the Track 1 Python environment. Requires numpy and pyarrow.
python track1_support_replay.py --root /path/to/video_research
Prints an aggregate JSON result. Reads existing artifacts and writes no files.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


VERSIONS = {
    "v2 corrected": ("observation_identity_v2_keyframe_evalfix", "stage2_silver_v4_keyframe"),
    "v4": ("observation_identity_v4", "stage2_silver_v6"),
}


def ious(boxes, target):
    target = np.asarray(target)
    lo = np.maximum(boxes[:, :2], target[:2])
    hi = np.minimum(boxes[:, 2:], target[2:])
    intersection = np.maximum(hi - lo, 0).prod(axis=1)
    union = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    union += (target[2:] - target[:2]).prod() - intersection
    return intersection / np.maximum(union, 1e-12)


def centered_boxes(boxes):
    half_size = (boxes[:, 2:] - boxes[:, :2]) * 0.5
    return np.c_[-half_size, half_size]


def load_labels(base):
    labels = {}
    for path in sorted((base / "stage2_vlm_review_v2_support/responses").glob("*.json")):
        response = json.loads(path.read_text())
        label = response["label"]
        if not label or not label["visible"] or label["confidence"] < 0.8:
            continue
        task = response["task"]
        episode = labels.setdefault(task["episode_id"], {
            "video": task["video_id"], "role": task["target_description"], "by_time": {},
        })
        time = task["timestamp_us"]
        if time in episode["by_time"]:
            raise ValueError("Duplicate silver timestamp")
        episode["by_time"][time] = label
    return labels


def load_manual(root, episode):
    rows = pq.read_table(
        root / f"canonical/v1/masks.{episode['video']}.parquet",
        columns=["timestamp_us", "annotation_width", "annotation_height", "centroid_x", "centroid_y",
                 "bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax"],
        filters=[("source_kind", "=", "manual_sparse"), ("entity_name_open", "=", episode["role"])],
    ).to_pylist()
    hits = {}
    for row in rows:
        t = row["timestamp_us"]
        if t not in episode["by_time"]:
            continue
        if t in hits:
            raise ValueError("Ambiguous manual hand annotation")
        w, h = row["annotation_width"], row["annotation_height"]
        box = np.array([row["bbox_xmin"]/w, row["bbox_ymin"]/h,
                        row["bbox_xmax"]/w, row["bbox_ymax"]/h])
        center = np.array([row["centroid_x"]/w, row["centroid_y"]/h])
        label = episode["by_time"][t]
        offset = center - [label["x"], label["y"]]
        hits[t] = {
            "box": box.tolist(),
            "silver_box_iou": float(ious(box[None], label["bbox"])[0]),
            "silver_centroid_error_native_px": float(np.linalg.norm(offset * [1920, 1080])),
        }
    return hits


def replay(path, episode, t0, bound_id, manual):
    with np.load(path, allow_pickle=False) as archive:
        values, boxes = archive["values"], archive["support_boxes"]
    times = np.rint(values[:, 0] * 1e6).astype(np.int64)
    ids = values[:, 1].astype(np.int64)
    if np.any(times[1:] < times[:-1]):
        raise ValueError("Expected chronologically ordered observations")
    first_ends = np.r_[0, np.flatnonzero(np.diff(times)) + 1, len(times)]
    labels = episode["by_time"]
    denominator = sum(t > t0 for t in labels)
    hits = Counter()
    sums = Counter()
    tally_keys = ["fixed", "seed_best_fixed", "greedy_iou", "greedy_seed_size", "frame_oracle"]
    manual_scores = {}
    prev = {}
    for begin, end in zip(first_ends[:-1], first_ends[1:]):
        now = int(times[begin])
        if now < t0:
            continue
        b = boxes[begin:end]
        tids = ids[begin:end]
        if now == t0:
            seed_box = b[np.argmax(ious(b, labels[t0]["bbox"]))]
            fixed_best = tids[np.argmax(ious(b, labels[t0]["bbox"]))]
            seed_size = centered_boxes(seed_box[None])[0]
            prev = {"greedy_iou": seed_box, "greedy_seed_size": seed_box}
            continue
        if not prev:
            raise ValueError("No observed seed box at the published binding time")
        choices = {}
        for method in prev:
            score = ious(b, prev[method])
            if method == "greedy_seed_size":
                score *= ious(centered_boxes(b), seed_size)
            idx = int(np.argmax(score))
            choices[method] = idx if score[idx] > 0 else None
            if choices[method] is not None:
                prev[method] = b[idx]
        if now not in labels:
            continue
        for method, tid in [("fixed", bound_id), ("seed_best_fixed", fixed_best)]:
            match = np.flatnonzero(tids == tid)
            if len(match) > 1:
                raise ValueError("Duplicate carrier ID in a frame")
            choices[method] = int(match[0]) if len(match) else None
        for category, reference in [("silver", labels[now]["bbox"]),
                                    ("manual", manual.get(now, {}).get("box"))]:
            if reference is None:
                continue
            overlap = ious(b, reference)
            choices["frame_oracle"] = int(np.argmax(overlap))
            scores = {k: float(overlap[i]) if i is not None else 0.0 for k, i in choices.items()}
            if category == "manual":
                manual_scores[now] = scores
            else:
                for method, val in scores.items():
                    hits[method] += int(val >= 0.5)
                    sums[method] += val
    return {
        "post_bind_denominator": denominator,
        "hits_iou_ge_half": {k: hits[k] for k in tally_keys},
        "mean_box_iou_zero_if_absent": {k: sums[k] / denominator for k in tally_keys},
        "manual_by_time": manual_scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    base = root / "reports/track1_fmr"
    labels = load_labels(base)
    result = {}
    for epi, episode in labels.items():
        manual = load_manual(root, episode)
        report = {"manual_silver_check": manual}
        for version, (archive, calibration) in VERSIONS.items():
            fit = json.loads((base / calibration / "result.json").read_text())
            report[version] = replay(base / archive / f"{epi}.observations.npz",
                                     episode, fit["binding_times"][epi], fit["bound_ids"][epi], manual)
        result[episode["video"]] = report
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
