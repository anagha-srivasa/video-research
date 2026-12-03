"""Secondary, online two-observation policy replay on committed proposal boxes.

Consume one verified proposal_compare clip per invocation. Publish or score only
after the generator has finished and the originating ledger hash is verified.
Each role uses the frozen stationary association rule. Confirmation is stamped
on the second observation within two display frames of the first. The emitted
box is the tracker estimate at confirmation and may differ from the raw proposal.
A track missing its initial deadline stays ineligible for the rest of its life.
"""

from track1_fmr.cctv_data import native_crop_bounds
from track1_fmr.cctv_runner import BoxTrackerState
from track1_fmr.discovery_replay import checked_box_area
from track1_fmr.proposal_compare import ROLES


class _Confirmation:
    def __init__(self):
        self.tracker = BoxTrackerState("stationary", iou_threshold=0.10, max_misses=5)
        self.last_new_id = -1
        self.pending = {}

    def step(self, decision, index, seconds, size):
        boxes = decision["boxes_xyxy"]
        for box in boxes:
            checked_box_area(tuple(box), *size)
        state = self.tracker.step_observations(boxes, seconds, size)
        self.pending = {tid: t for tid, t in self.pending.items() if index - t <= 2}
        first_observations = []
        confirmations = []
        for tid, status, box in zip(
            state.track_ids, state.track_status, state.track_boxes_xyxy, strict=True
        ):
            if status != "OBSERVED":
                continue
            if tid > self.last_new_id:
                # BoxTrackerState emits clip-local monotone IDs in sorted order.
                self.last_new_id = tid
                self.pending[tid] = index
                first_observations.append(
                    (str(tid), native_crop_bounds(box, size, box_format="xyxy"))
                )
            elif tid in self.pending:
                confirmations.append(
                    dict(
                        id=str(tid),
                        first_observed_index=self.pending.pop(tid),
                        box_xyxy=native_crop_bounds(box, size, box_format="xyxy"),
                    )
                )
        original = [(b["id"], tuple(b["box_xyxy"])) for b in decision["births"]]
        if first_observations != original:
            raise ValueError(
                "Stationary association diverged from the primary declarations"
            )
        return confirmations


def replay_confirmation_clip(
    rows, *, clip_id, camera, native_wh, nominal_fps, frame_count
):
    """Yield one secondary record per committed frame, including empty confirmations."""
    size = tuple(native_wh)
    rate = tuple(nominal_fps)
    if (
        len(size) != 2
        or len(rate) != 2
        or not clip_id
        or not camera
        or any(type(x) is not int or x <= 0 for x in (*size, *rate, frame_count))
    ):
        raise ValueError("Invalid clip, dimensions, frame rate or frame count")
    policies = {role: _Confirmation() for role in ROLES}
    count = 0
    for index, row in enumerate(rows):
        seconds = index * rate[1] / rate[0]
        if (
            index >= frame_count
            or type(row["frame_index"]) is not int
            or row["frame_index"] != index
            or row["clip_id"] != clip_id
            or row["camera"] != camera
            or tuple(row["native_wh"]) != size
            or tuple(row["nominal_fps"]) != rate
            or row["time_seconds"] != seconds
            or set(row["arms"]) != set(ROLES)
        ):
            raise ValueError(
                "Secondary replay requires contiguous native frames and matching clip metadata"
            )
        confirmations = {
            role: policies[role].step(row["arms"][role], index, seconds, size)
            for role in ROLES
        }
        count += 1
        yield dict(
            kind="two_observation_confirmation_v1",
            clip_id=clip_id,
            camera=camera,
            frame_index=index,
            time_seconds=seconds,
            native_wh=size,
            nominal_fps=rate,
            confirmations=confirmations,
        )
    if count != frame_count:
        raise ValueError("Incomplete proposal prefix")
