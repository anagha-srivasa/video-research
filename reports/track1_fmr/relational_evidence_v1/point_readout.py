"""Read-only v4 DAVIS point-readout ablation. Run from the video_research checkout."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from track1_neural_observation.benchmark import ArrayUnpickler, official_metrics

ARCHIVE = Path("reports/track1_fmr/observation_identity_v4")
DATASET = Path("work/track1_observation_revision/tapvid_davis/tapvid_davis.pkl")
SIDE = 256
PATCH = 11
RADIUS = 8


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def patch_at(frame, xy):
    xy = np.asarray(xy) * SIDE
    half = PATCH // 2
    if np.any(xy < half) or np.any(xy > SIDE - 1 - half):
        return None
    patch = cv2.getRectSubPix(frame, (PATCH, PATCH), tuple(map(float, xy)))
    # Per-channel spatial contrast prevents constant-colour templates scoring 1.
    if patch.std(axis=(0, 1)).max() < 5:
        return None
    return patch


def find_match(frame, guess, templates):
    # Candidate positions use current and past observations only.
    center = np.rint(guess * SIDE).astype(int)
    half = PATCH // 2
    low = np.maximum(center - RADIUS, half)
    high = np.minimum(center + RADIUS, SIDE - 1 - half)
    if np.any(high < low):
        return None
    roi = frame[low[1]-half:high[1]+half+1, low[0]-half:high[0]+half+1]
    scores = [cv2.matchTemplate(roi, p, cv2.TM_CCOEFF_NORMED)
              for p in templates if p is not None]
    if not scores:
        return None
    score = np.maximum.reduce(scores)
    y, x = np.unravel_index(score.argmax(), score.shape)
    top = float(score[y, x])
    # Check that no competing location outside a 3-pixel radius ties the peak.
    yy, xx = np.ogrid[:score.shape[0], :score.shape[1]]
    others = score[(yy-y)**2 + (xx-x)**2 > 9]
    if top < 0.65 or not others.size or top - others.max() < 0.06:
        return None
    return (low + [x, y]) / SIDE


def readout(video, starts, seeds, bound, saved):
    direct = saved["hybrid_strict_observed"]
    local_xy = saved["hybrid_strict_position"]
    mesh = saved["keyframe_strict_observed"]
    mesh_xy = saved["keyframe_strict_position"]
    assert np.array_equal(bound, saved["hybrid_strict_fixed_ids"] >= 0)
    assert not (direct & ~mesh).any()
    any_visible = direct | mesh
    combined_xy = np.where(direct[..., None], local_xy, mesh_xy)
    verified = direct.copy()
    refined_xy = local_xy.copy()
    initial = [None] * len(starts)
    recent = [None] * len(starts)
    for t, rgb in enumerate(video):
        frame = cv2.resize(rgb, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        for i in np.flatnonzero((starts == t) & bound):
            initial[i] = patch_at(frame, seeds[i])
        for i in np.flatnonzero(direct[:, t]):
            p = patch_at(frame, local_xy[i, t])
            if p is not None:
                recent[i] = p
        for i in np.flatnonzero(mesh[:, t] & ~direct[:, t]):
            point = find_match(frame, mesh_xy[i, t], (initial[i], recent[i]))
            if point is not None:
                verified[i, t] = True
                refined_xy[i, t] = point
    return {
        "mesh": (mesh_xy, mesh),
        "direct": (local_xy, direct),
        "direct_else_mesh": (combined_xy, any_visible),
        "appearance_gate_only": (combined_xy, verified),
        "appearance_gate_and_relocate": (refined_xy, verified),
    }


def score(pos, seen, target, hidden, starts, queries, metric):
    post = np.arange(hidden.shape[1]) > starts[:, None]
    visible = post & ~hidden
    correct = visible & seen & (np.linalg.norm((pos-target)*SIDE, axis=2) <= 8)
    starts_of_returns = np.argwhere(visible[:, 1:] & hidden[:, :-1])
    recovered = sum(correct[i, j+1:j+6].any() for i, j in starts_of_returns)
    official = metric(queries[None], hidden[None], (target*SIDE)[None],
                      (~seen)[None], (pos*SIDE)[None], query_mode="first")
    return np.array([
        visible.sum(), (seen & visible).sum(), correct.sum(), (post & hidden).sum(),
        (seen & post & hidden).sum(), len(starts_of_returns), recovered,
        official["average_jaccard"][0],
    ], dtype=float)


def main():
    cv2.setNumThreads(1)
    protocol = json.loads((ARCHIVE / "protocol.json").read_text())
    assert sha256(DATASET) == protocol["dataset_sha256"]
    with DATASET.open("rb") as stream:
        cases = ArrayUnpickler(stream).load()
    metric = official_metrics()
    scores = defaultdict(list)
    for name in protocol["case_names"]:
        case = cases[name]
        raw_hidden = np.asarray(case["occluded"], dtype=bool)
        keep = (~raw_hidden).any(axis=1)
        hidden = raw_hidden[keep]
        target = np.asarray(case["points"], dtype=float)[keep]
        starts = np.argmax(~hidden, axis=1)
        seeds = target[np.arange(len(starts)), starts]
        queries = np.column_stack((starts, seeds[:, ::-1] * SIDE)).astype(np.float32)
        source = ARCHIVE / (name + ".points.npz")
        recorded = json.loads((ARCHIVE / (name + ".json")).read_text())
        assert sha256(source) == recorded["points_sha256"]
        with np.load(source, allow_pickle=False) as saved:
            bound = saved["keyframe_strict_fixed_ids"] >= 0
            results = readout(case["video"], starts, seeds, bound, saved)
        for method, (pos, seen) in results.items():
            row = score(pos, seen, target, hidden, starts, queries, metric)
            if method in ("mesh", "direct"):
                baseline = "keyframe_strict" if method == "mesh" else "hybrid_strict"
                expected = next(r for r in recorded["rows"] if r["method"] == baseline)
                assert int(row[2]) == expected["observed_correct_8px_times"]
                assert int(row[6]) == expected["recovered_returns_5frame"]
                assert np.isclose(row[7], expected["official_tapvid_observed_only"]["average_jaccard"])
            scores[method].append(row)
    print("method | visible | reported visible on visible | within 8 px | hidden | false visible | returns | recovered | macro AJ")
    for method, rows in scores.items():
        total = np.sum(rows, axis=0)
        print(method, *map(int, total[:7]), round(total[7]/len(rows), 5), sep=" | ")


if __name__ == "__main__":
    main()
