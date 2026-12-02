"""Offline, paired scoring of declarations within one exhaustively reviewed window.

Each reference is an entrance and supplies the person's native box on each
scorable frame starting at entrance. The caller fixes the onset tolerance,
window, ignore rules and reference protocol before comparing methods.
"""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.optimize import linear_sum_assignment

from track1_fmr.discovery_replay import Box, checked_box_area


@dataclass(frozen=True)
class ReviewedBirth:
    entry_index: int
    visible_boxes: tuple[Box, ...]


def score_birth_window(
    decisions,
    *,
    clip_id,
    start,
    stop,
    native_wh,
    fps,
    births,
    roles,
    max_delay_frames,
    min_iou,
    exhaustive,
):
    """Use only logged causal declarations. Match each reference and declaration at most once."""
    if exhaustive is not True:
        raise ValueError("False births require an exhaustively reviewed window")
    if (
        not 0 <= start < stop
        or not isfinite(fps)
        or fps <= 0
        or max_delay_frames < 0
        or not 0 < min_iou <= 1
        or not roles
        or len(set(roles)) != len(roles)
    ):
        raise ValueError("Invalid birth scoring protocol")
    roles = tuple(roles)
    births = tuple(births)
    for birth in births:
        if (
            not start <= birth.entry_index < stop
            or not birth.visible_boxes
            or birth.entry_index + len(birth.visible_boxes) > stop
        ):
            raise ValueError("Birth reference outside reviewed window")
        for box in birth.visible_boxes:
            checked_box_area(box, *native_wh)
    declarations = {role: [] for role in roles}
    seen_declarations = {role: set() for role in roles}
    expected = start
    for row in decisions:
        t = row["forecast_index"]
        if row["clip_id"] != clip_id or not start <= t < stop:
            continue
        if t != expected:
            raise ValueError("Missing, duplicate or out-of-order decision frame")
        expected += 1
        for probe in row["probes"]:
            if set(probe["arms"]) != set(roles):
                raise ValueError("Role mismatch while scoring births")
            for role in roles:
                arm = probe["arms"][role]
                if "birth_xyxy" not in arm:
                    raise ValueError("Missing causal birth field")
                box = arm["birth_xyxy"]
                if box is not None:
                    checked_box_area(tuple(box), *native_wh)
                    if probe["probe_id"] in seen_declarations[role]:
                        raise ValueError("Repeated birth for the same hypothesis ID")
                    seen_declarations[role].add(probe["probe_id"])
                    declarations[role].append((t, box))
    if expected != stop:
        raise ValueError("Reviewed window exceeds logged decision coverage")
    out = {}
    for role, calls in declarations.items():
        n, m = len(calls), len(births)
        # Cardinality first, IoU second. Delay is measured after assignment.
        weight = np.zeros((n, m))
        for i, (t, box) in enumerate(calls):
            for j, birth in enumerate(births):
                delay = t - birth.entry_index
                if not 0 <= delay < min(len(birth.visible_boxes), max_delay_frames + 1):
                    continue
                ref = birth.visible_boxes[delay]
                ix = max(0, min(box[2], ref[2]) - max(box[0], ref[0]))
                iy = max(0, min(box[3], ref[3]) - max(box[1], ref[1]))
                area = (box[2] - box[0]) * (box[3] - box[1]) + (ref[2] - ref[0]) * (
                    ref[3] - ref[1]
                )
                iou = ix * iy / (area - ix * iy)
                if iou >= min_iou:
                    weight[i, j] = min(n, m) + 1 + iou
        rows, cols = linear_sum_assignment(weight, maximize=True)
        delays = [
            (calls[i][0] - births[j].entry_index) / fps
            for i, j in zip(rows, cols)
            if weight[i, j]
        ]
        hits = len(delays)
        hours = (stop - start) / (fps * 3600)
        out[role] = dict(
            entrances=m,
            declarations=n,
            hits=hits,
            missed=m - hits,
            false_births=n - hits,
            delay_seconds=delays,
            camera_hours=hours,
            false_births_per_hour=(n - hits) / hours,
            recall=hits / m if m else None,
            precision=hits / n if n else None,
        )
    return out
