"""Offline paired entrance scoring for the causal proposal comparison.

Generate two copies of the blind template. Each human independently views raw
native frames for every listed clip and signs their own file. For disagreements
a human may submit a third completed template with review_sha256 containing
both original file digests. Keep the two original records.
"""

import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from pipeline.common import ROOT, digest
from track1_fmr.cctv_scorer import compute_iou_matrix
from track1_fmr.discovery_replay import checked_box_area

ARMS = ("transport", "mog2")
WARMUP = 30
DELAY = 15
MIN_IOU = 0.30

GUIDE = (
    "View raw native frames independently, blinded to both algorithms and the other review. "
    "Set source to human, enter your reviewer ID and attest with blinded=true. "
    "Review every frame from zero through stop-1, including both buffers. "
    "Count a person's first visible frame after entering the field of view. "
    "Exclude occupants already present on frame zero and reappearance from occlusion. "
    "A verified exit followed by a new entrance counts again. Mark the whole window "
    "unresolved if any entrance, exit versus occlusion, or required box is ambiguous. "
    "For each entrance provide entry_index and visible_boxes, one native integer half-open "
    "[x0,y0,x1,y1] box per visible frame starting at entry, through entry+15 or stop-1. "
    "A shorter run requires visible_end equal to exited or occluded. A completely reviewed "
    "window has status exhaustive; an empty entrances list then attests zero entrances. "
    "For pending/unresolved windows record status and reason. Exclude no listed clips."
)


def review_template(receipt):
    windows = {}
    for clip in receipt["clips"]:
        cid, stop = clip["clip_id"], clip["stop"]
        if (
            cid in windows
            or clip["start"] != 0
            or type(stop) is not int
            or stop <= WARMUP + DELAY
        ):
            raise ValueError(
                "Each unique prefix must supply warmup, exposure and a delay buffer"
            )
        windows[cid] = dict(
            camera=clip["camera"],
            native_wh=clip["native_wh"],
            stop=stop,
            score_start=WARMUP,
            score_stop=stop - DELAY,
            status="pending",
            reason="",
            entrances=[],
        )
    if not windows:
        raise ValueError("Empty review inventory")
    return dict(
        version=1,
        protocol_sha256=receipt["protocol_sha256"],
        tag=receipt["tag"],
        min_iou=MIN_IOU,
        max_delay_frames=DELAY,
        guide=GUIDE,
        source=None,
        reviewer=None,
        blinded=False,
        windows=windows,
    )


def _validated_review(review, template):
    for key in ("version", "protocol_sha256", "tag", "min_iou", "max_delay_frames"):
        if review[key] != template[key]:
            raise ValueError(f"Review protocol mismatch in {key}")
    if (
        review["source"] != "human"
        or not isinstance(review["reviewer"], str)
        or not review["reviewer"].strip()
    ):
        raise ValueError("A named human reviewer is required")
    if review["blinded"] is not True:
        raise ValueError("Review must be blind to algorithm outputs")
    if set(review["windows"]) != set(template["windows"]):
        raise ValueError("Every scheduled window must be represented")
    for cid, window in review["windows"].items():
        for key in ("camera", "native_wh", "stop", "score_start", "score_stop"):
            if window[key] != template["windows"][cid][key]:
                raise ValueError(f"Window mismatch for {cid} {key}")
        state = window["status"]
        if state not in ("exhaustive", "pending", "unresolved"):
            raise ValueError("Unknown review status")
        if state != "exhaustive" and not str(window.get("reason", "")).strip():
            raise ValueError("Pending or unresolved review needs a reason")
        if not isinstance(window["entrances"], list):
            raise ValueError("Expected an entrance list")
        for event in window["entrances"]:
            t, boxes = event["entry_index"], event["visible_boxes"]
            if type(t) is not int or not 0 < t < window["stop"]:
                raise ValueError("Entrance must follow clip initialization")
            horizon = min(DELAY + 1, window["stop"] - t)
            if not isinstance(boxes, list) or not 0 < len(boxes) <= horizon:
                raise ValueError("Missing or excess entrance box coverage")
            if len(boxes) < horizon and event.get("visible_end") not in (
                "exited",
                "occluded",
            ):
                raise ValueError(
                    "Short reference needs an observed visibility endpoint"
                )
            for box in boxes:
                checked_box_area(tuple(box), *window["native_wh"])


def _matches(calls, references):
    """Maximum cardinality, earliest total delay, then maximum summed IoU."""
    n, m = len(calls), len(references)
    if not n or not m:
        return {}
    k = min(n, m)
    weights = np.zeros((n, m))
    frames = np.array([t for t, _ in calls])
    boxes = np.asarray([b for _, b in calls], dtype=float)
    for j, event in enumerate(references):
        entry = event["entry_index"]
        for delay, box in enumerate(event["visible_boxes"]):
            indices = np.flatnonzero(frames == entry + delay)
            ious = compute_iou_matrix(boxes[indices], np.array([box])).ravel()
            valid = ious >= MIN_IOU
            # Any extra match outweighs all delay/IoU terms in the assignment.
            weights[indices[valid], j] = (
                (k + 1) * (DELAY + 2) - delay + ious[valid] / (k + 1)
            )
    rows, cols = linear_sum_assignment(weights, maximize=True)
    return {j: i for i, j in zip(rows.tolist(), cols.tolist()) if weights[i, j] > 0}


def _window_counts(rows, events, start, stop, fps, arm):
    proposals, births = [], []
    for row in rows:
        t, decision = row["frame_index"], row["arms"][arm]
        proposals.extend((t, box) for box in decision["boxes_xyxy"])
        births.extend((t, item["box_xyxy"]) for item in decision["births"])
    # Guard-window references and calls participate in assignment. Attribute
    # recall/delay by entrance time, and false alarms/exposure by call time.
    matched_births = _matches(births, events)
    matched_proposals = _matches(proposals, events)
    interior = [
        j for j, event in enumerate(events) if start <= event["entry_index"] < stop
    ]
    paired_calls = set(matched_births.values())
    interior_calls = [i for i, (t, _) in enumerate(births) if start <= t < stop]
    details = []
    for j in interior:
        t = events[j]["entry_index"]
        pd = proposals[matched_proposals[j]][0] - t if j in matched_proposals else None
        bd = births[matched_births[j]][0] - t if j in matched_births else None
        details.append(
            dict(
                entry_index=t,
                reference_index=j,
                proposal_delay_frames=pd,
                birth_delay_frames=bd,
            )
        )
    return dict(
        entrances=len(interior),
        proposed=sum(j in matched_proposals for j in interior),
        hits=sum(j in matched_births for j in interior),
        declarations=len(interior_calls),
        false_births=sum(i not in paired_calls for i in interior_calls),
        delay_seconds=[
            e["birth_delay_frames"] / fps
            for e in details
            if e["birth_delay_frames"] is not None
        ],
        camera_hours=(stop - start) / (fps * 3600),
        opportunities=details,
    )


def _aggregate(parts):
    out = {
        k: sum(p[k] for p in parts)
        for k in (
            "entrances",
            "proposed",
            "hits",
            "declarations",
            "false_births",
            "camera_hours",
        )
    }
    m, hours = out["entrances"], out["camera_hours"]
    delays = [v for p in parts for v in p["delay_seconds"]]
    return out | dict(
        missed=m - out["hits"],
        recall=out["hits"] / m if m else None,
        proposal_coverage=out["proposed"] / m if m else None,
        false_births_per_hour=out["false_births"] / hours if hours else None,
        median_delay_seconds=float(np.median(delays)) if delays else None,
    )


def _read_receipt(run_dir):
    receipt = json.loads((run_dir / "receipt.json").read_text())
    protocol_file = run_dir.parent / "protocol.json"
    if digest(protocol_file) != receipt["protocol_sha256"]:
        raise ValueError("Review protocol fingerprint mismatch")
    plan = json.loads(protocol_file.read_text())
    expected = [(c["id"], c["camera"], c["stop"]) for c in plan["clips"]]
    actual = [(c["clip_id"], c["camera"], c["stop"]) for c in receipt["clips"]]
    if plan["tag"] != receipt["tag"] or expected != actual:
        raise ValueError("Review receipt must cover all frozen clips and prefixes")
    for name in ("proposal_review.py", "cctv_scorer.py", "discovery_replay.py"):
        path = Path(__file__).parent / name
        if plan["sources"].get(str(path.relative_to(ROOT))) != digest(path):
            raise ValueError(f"Review scoring dependency differs from freeze: {name}")
    return receipt


def _load_frames(run_dir, receipt):
    path = run_dir / "frames.jsonl"
    if receipt["frames_sha256"] != digest(path):
        raise ValueError("Decision ledger fingerprint mismatch")
    clips = {c["clip_id"]: c for c in receipt["clips"]}
    rows = defaultdict(list)
    seen_ids = defaultdict(set)
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            cid = row["clip_id"]
            clip = clips[cid]
            if (
                type(row["frame_index"]) is not int
                or row["frame_index"] != len(rows[cid])
                or any(
                    row[key] != clip[key]
                    for key in ("camera", "native_wh", "nominal_fps")
                )
            ):
                raise ValueError("Missing frame or mismatched native metadata")
            if set(row["arms"]) != set(ARMS):
                raise ValueError("Both methods must cover every decision frame")
            for arm, dec in row["arms"].items():
                for box in dec["boxes_xyxy"]:
                    checked_box_area(tuple(box), *clip["native_wh"])
                ids = seen_ids[cid, arm]
                for birth in dec["births"]:
                    bid = birth["id"]
                    if (
                        not isinstance(bid, str)
                        or not bid
                        or birth["box_xyxy"] not in dec["boxes_xyxy"]
                        or bid in ids
                    ):
                        raise ValueError("Unproposed birth or repeated declaration")
                    ids.add(bid)
            rows[cid].append(row)
    if any(len(rows[cid]) != clip["stop"] for cid, clip in clips.items()):
        raise ValueError("Decision ledger omits scheduled frames")
    return rows


def score_reviews(run_dir, reviews, adjudication=None):
    receipt = _read_receipt(run_dir)
    template = review_template(receipt)
    if len(reviews) != 2:
        raise ValueError("Supply two independent reviews")
    data = [json.loads(p.read_text()) for p in reviews]
    for review in data:
        _validated_review(review, template)
    if data[0]["reviewer"].strip().casefold() == data[1]["reviewer"].strip().casefold():
        raise ValueError("Independent reviewers must be distinct")
    hashes = [digest(p) for p in reviews]
    final = None
    if adjudication:
        final = json.loads(adjudication.read_text())
        _validated_review(final, template)
        if sorted(final["review_sha256"]) != sorted(hashes):
            raise ValueError("Adjudication must reference both original review digests")
    rows = _load_frames(run_dir, receipt)
    windows, exclusions = {}, {}
    camera_parts = defaultdict(lambda: {arm: [] for arm in ARMS})
    scheduled_hours = 0.0
    for clip in receipt["clips"]:
        cid = clip["clip_id"]
        per_cam = camera_parts[clip["camera"]]
        a, b = [review["windows"][cid] for review in data]
        fps = float(Fraction(*clip["nominal_fps"]))
        if fps <= 0:
            raise ValueError("Invalid nominal frame rate")
        hours = (a["score_stop"] - a["score_start"]) / (fps * 3600)
        scheduled_hours += hours
        incomplete = [
            w["status"] + ": " + w["reason"]
            for w in (a, b)
            if w["status"] != "exhaustive"
        ]
        w = final["windows"][cid] if final else a
        if final and w["status"] != "exhaustive":
            incomplete.append("adjudication: " + w["status"])
        elif not final and sorted(map(_event_key, a["entrances"])) != sorted(
            map(_event_key, b["entrances"])
        ):
            incomplete.append("independent records differ; adjudication required")
        if incomplete:
            exclusions[cid] = dict(
                reason=incomplete,
                camera_hours=hours,
                reported_entrances=[len(a["entrances"]), len(b["entrances"])],
            )
            continue
        windows[cid] = {}
        for arm in ARMS:
            counts = _window_counts(
                rows[cid], w["entrances"], w["score_start"], w["score_stop"], fps, arm
            )
            windows[cid][arm] = counts
            per_cam[arm].append(counts)
    pooled = {arm: _aggregate([w[arm] for w in windows.values()]) for arm in ARMS}
    return dict(
        status="complete" if not exclusions else ("partial" if windows else "unscored"),
        tag=receipt["tag"],
        protocol_sha256=receipt["protocol_sha256"],
        frames_sha256=receipt["frames_sha256"],
        review_sha256=hashes,
        adjudication_sha256=digest(adjudication) if adjudication else None,
        scheduled_camera_hours=scheduled_hours,
        excluded_windows=exclusions,
        windows=windows,
        by_camera={
            cam: {arm: _aggregate(items) for arm, items in methods.items()}
            for cam, methods in camera_parts.items()
        },
        pooled=pooled,
    )


def _event_key(event):
    return json.dumps(event, sort_keys=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--template", action="store_true", help="Print a blank blind review JSON record"
    )
    group.add_argument(
        "--review",
        action="append",
        type=Path,
        help="Supply twice, one file per reviewer",
    )
    parser.add_argument(
        "--adjudication", type=Path, help="Reconciled human review with review_sha256"
    )
    args = parser.parse_args()
    if args.template:
        result = review_template(_read_receipt(args.run_dir))
    else:
        result = score_reviews(args.run_dir, args.review, args.adjudication)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
