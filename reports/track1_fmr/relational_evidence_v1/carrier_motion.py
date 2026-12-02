"""Can the motion of an initially bound region predict a held-out point's displacement?

Run from the video_research checkout. All predictions at t use only saved states through t.
The continuing point track and its visibility are read solely for scoring.
"""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from track1_neural_observation.benchmark import ArrayUnpickler

ARCHIVE = Path("reports/track1_fmr/observation_identity_v4")
DATASET = Path("work/track1_observation_revision/tapvid_davis/tapvid_davis.pkl")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def supported_motion(entities):
    shifts = {}
    centers = {}
    for entity in entities:
        if entity["source"] not in {"fb_lk", "detector"} or len(entity["old_anchors"]) < 3:
            continue
        delta = np.asarray(entity["new_anchors"]) - np.asarray(entity["old_anchors"])
        assert delta.ndim == 2 and delta.shape[1] == 2
        tid = entity["id"]
        shifts[tid] = np.median(delta, axis=0) * 256
        centers[tid] = np.asarray(entity["box"]).reshape(2, 2).mean(axis=0)
    return shifts, centers


def clip_scores(name, case, horizon):
    summary = json.loads((ARCHIVE / f"{name}.json").read_text())
    traces = ARCHIVE / f"{name}.trace.json"
    points = ARCHIVE / f"{name}.points.npz"
    assert digest(traces) == summary["trace_sha256"]
    assert digest(points) == summary["points_sha256"]
    entities = defaultdict(list)
    for record in json.loads(traces.read_text())["entities"]:
        entities[record["frame"]].append(record)
    hidden = np.asarray(case["occluded"], bool)
    keep = (~hidden).any(axis=1)
    hidden = hidden[keep]
    groundtruth = np.asarray(case["points"], float)[keep] * 256
    starts = np.argmax(~hidden, axis=1)
    with np.load(points, allow_pickle=False) as archive:
        ids = archive["keyframe_strict_fixed_ids"]
        assert len(ids) == len(starts)
    pair_errors = []
    eligible_count = 0
    for t in range(hidden.shape[1]-horizon):
        eligible = (starts <= t) & ~hidden[:, t] & ~hidden[:, t+horizon]
        eligible_count += int(eligible.sum())
        shifts, centers = supported_motion(entities[t])
        if len(shifts) < 2:
            continue
        for k in np.flatnonzero(eligible):
            tid = ids[k]
            if tid not in shifts:
                continue
            other = [j for j in shifts if j != tid]
            near = min(other, key=lambda j: (np.linalg.norm(centers[j]-centers[tid]), j))
            scene = np.median([shifts[j] for j in other], axis=0)
            preds = [np.zeros(2), scene, shifts[near], shifts[tid]]
            truth = groundtruth[k, t+horizon] - groundtruth[k, t]
            pair_errors.append(np.linalg.norm(horizon*np.array(preds)-truth, axis=1))
    return eligible_count, np.array(pair_errors).reshape(-1, 4)


def report(rows, horizon):
    eligible = sum(n for n, _ in rows)
    all_errors = np.concatenate([e for _, e in rows])
    print(f"horizon {horizon}: {len(all_errors)}/{eligible} paired eligible origins")
    # The moving subset is determined only after model outputs, for evaluation.
    for label, threshold in [("all", -1), ("motion > 2 px/frame", 2)]:
        clips = [e[e[:, 0] > horizon*threshold] for _, e in rows]
        errors = np.concatenate(clips)
        rng = np.random.default_rng(1423)
        deltas = np.array([(e[:, 3]-e[:, 2]).sum() for e in clips])
        counts = np.array([len(e) for e in clips])
        idx = rng.integers(0, len(clips), (10000, len(clips)))
        boot_delta = deltas[idx].sum(axis=1) / counts[idx].sum(axis=1)
        print(label, len(errors), "mean EPE, zero / scene / nearest other / bound region",
              np.round(errors.mean(axis=0), 4).tolist(),
              "wins over nearest by clip", int((deltas[counts>0] < 0).sum()), "/", int((counts>0).sum()),
              "cluster bootstrap 95% CI bound minus nearest",
              np.round(np.quantile(boot_delta, [.025, .975]), 4).tolist())


def main():
    protocol = json.loads((ARCHIVE / "protocol.json").read_text())
    assert digest(DATASET) == protocol["dataset_sha256"]
    with DATASET.open("rb") as stream:
        cases = ArrayUnpickler(stream).load()
    for horizon in [1, 5]:
        report([clip_scores(name, cases[name], horizon) for name in protocol["case_names"]], horizon)


if __name__ == "__main__":
    main()
