"""Audit early track confirmation using identical blind proposal streams on five fit prefixes."""

from collections import Counter, defaultdict
import json
from pathlib import Path


from pipeline.common import ROOT, digest
from track1_fmr import discovery_backbone as backbone
from track1_fmr.cctv_runner import BoxTrackerState
from track1_fmr.discovery_bridge_plan import FIT_CLIPS
from track1_fmr.proposal_compare import REQUIRED_SOURCES, ROLES, compare_clip


STOP = 120
START = 30
MAX_WAIT = 2
MODES = ("stationary", "cv_iou")


def summarize(histories):
    # Attribute by first observation; both additional opportunities must exist.
    cohort = [
        times for times in histories.values() if START <= times[0] < STOP - MAX_WAIT
    ]
    delays = Counter(times[1] - times[0] for times in cohort if len(times) > 1)
    confirmed = sum(delays[d] for d in range(1, MAX_WAIT + 1))
    return dict(
        first_observed_ids=len(cohort),
        confirmed_by_second_observation=confirmed,
        second_observation_at_plus_one=delays[1],
        second_observation_at_plus_two=delays[2],
        no_confirmation_by_deadline=len(cohort) - confirmed,
    )


def run_clip(clip, params, catalog):
    trackers = {
        (arm, mode): BoxTrackerState(mode, iou_threshold=0.10, max_misses=5)
        for arm in ROLES
        for mode in MODES
    }
    history = {key: defaultdict(list) for key in trackers}
    box_counts = Counter()
    stream = backbone._samples(clip, STOP, catalog)
    try:
        for row, _ in compare_clip(
            stream, clip, STOP, max_boxes=16, max_patch_pixels=8192, params=params
        ):
            t = row["frame_index"]
            for arm, decision in row["arms"].items():
                boxes = decision["boxes_xyxy"]
                box_counts[arm] += len(boxes)
                for mode in MODES:
                    key = (arm, mode)
                    state = trackers[key].step_observations(
                        boxes, row["time_seconds"], row["native_wh"]
                    )
                    first = []
                    for tid, status in zip(
                        state.track_ids, state.track_status, strict=True
                    ):
                        if status == "OBSERVED":
                            if tid not in history[key]:
                                first.append(str(tid))
                            history[key][tid].append(t)
                    if mode == "stationary" and first != [
                        b["id"] for b in decision["births"]
                    ]:
                        raise ValueError(
                            "Stationary replay did not reproduce declaration IDs"
                        )
    finally:
        stream.close()
    return {
        arm: dict(
            proposals_all_frames=box_counts[arm],
            **{mode: summarize(history[arm, mode]) for mode in MODES},
        )
        for arm in ROLES
    }


def main():
    # The spawned PyAV decoder must not load the OpenCV FFmpeg libraries.
    import cv2

    cv2.setNumThreads(1)
    path = backbone.RUNS / "transport_bridge_fold2_v1/protocol.json"
    plan = json.loads(path.read_text())
    catalog, index = backbone._training_catalog()
    if (
        set(FIT_CLIPS) != set(plan["development_fold"]["fit_clips"])
        or digest(catalog) != plan["train_sha256"]
        or backbone._versions() != plan["versions"]
    ):
        raise ValueError("Training catalog, runtime or fit membership changed")
    for name in REQUIRED_SOURCES:
        if digest(ROOT / name) != plan["sources"][name]:
            raise ValueError(f"Changed comparison dependency: {name}")
    clips = {}
    for cid in FIT_CLIPS:
        clip = index[cid]
        for k in ("media", "timeline"):
            if digest(ROOT / clip[k]) != clip[k + "_sha256"]:
                raise ValueError(f"Changed {k} for {cid}")
        clips[cid] = run_clip(clip, plan["params"], catalog)
    pooled = {
        arm: {
            mode: dict(sum((Counter(c[arm][mode]) for c in clips.values()), Counter()))
            for mode in MODES
        }
        for arm in ROLES
    }
    print(
        json.dumps(
            dict(
                kind="unlabelled_fit_side_association_diagnostic",
                script_sha256=digest(Path(__file__)),
                opencv=cv2.__version__,
                protocol_sha256=digest(path),
                decoded_frames_per_clip=STOP,
                first_observation_interval=[START, STOP - MAX_WAIT],
                subsequent_observation_deadline_frames=MAX_WAIT,
                clips=clips,
                pooled=pooled,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
