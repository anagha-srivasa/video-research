"""Compare causal object-sized proposals on a frozen development replay prefix.

Each arm sees the same native frames. Transport nominates a moving surface via
its patch pair, then emits the parent component's native object box. MOG2 emits
native component boxes ranked by foreground support. The same downstream box
and area limits, association and first-observation birth rule apply to both.
"""

import argparse
import json
from time import perf_counter_ns

import numpy as np

from pipeline.common import ROOT, digest
from track1_fmr import discovery_backbone as backbone
from track1_fmr.cctv_data import native_crop_bounds
from track1_fmr.cctv_models import PyramidMOG2Detector
from track1_fmr.cctv_runner import BoxTrackerState
from track1_fmr.discovery_replay import _frame, checked_box_area
from track1_fmr.discovery_transport import TransportNominator

ROLES = ("transport", "mog2")
AREA_DIVISOR = 4
REQUIRED_SOURCES = (
    "src/track1_fmr/proposal_compare.py",
    "src/track1_fmr/cctv_runner.py",
    "src/track1_fmr/cctv_models.py",
    "src/track1_fmr/discovery_transport.py",
    "src/track1_fmr/discovery_backbone.py",
    "src/track1_fmr/discovery_replay.py",
    "src/track1_fmr/cctv_data.py",
    "src/pipeline/common.py",
)


def _budget(ranked, native_wh, max_boxes):
    """Round outward, then skip boxes exceeding the common remaining crop budget."""
    width, height = native_wh
    allowance = width * height // AREA_DIVISOR
    used = 0
    boxes = []
    for raw_box in ranked:
        box = native_crop_bounds(raw_box, native_wh, box_format="xyxy")
        if box is None:
            raise ValueError("Detector returned a box outside the image")
        area = checked_box_area(box, width, height)
        if used + area > allowance:
            continue
        boxes.append(box)
        used += area
        if len(boxes) == max_boxes:
            break
    return boxes, used


def compare_clip(samples, clip, stop, *, max_boxes, max_patch_pixels, params):
    """Yield one decision and both diagnostic durations for every display ordinal."""
    if min(max_boxes, max_patch_pixels, stop) < 1:
        raise ValueError("Clip length and budgets must be positive")
    nominate = TransportNominator(dict(params, max_probes=max_boxes, max_pixels=max_patch_pixels))
    mog2 = PyramidMOG2Detector(nominate.scene.cfg["grid_max_dim"])
    trackers = {arm: BoxTrackerState("stationary", iou_threshold=0.10, max_misses=5) for arm in ROLES}
    last_declared_id = dict.fromkeys(ROLES, -1)
    previous = None
    size = tuple(clip["native_wh"])
    n = 0
    for index, sample in enumerate(samples):
        if index >= stop:
            raise ValueError("Decoder exceeded frozen prefix")
        frame = _frame(sample, index, clip["id"], previous)
        if frame.rgb.shape[:2] != size[::-1]:
            raise ValueError("Native dimensions disagree with training catalog")
        previous = frame
        decisions, durations = {}, {}
        # Alternate execution order to distribute cache/order effects.
        for arm in ROLES if index % 2 == 0 else reversed(ROLES):
            start_ns = perf_counter_ns()
            if arm == "transport":
                probes = nominate(frame.view())
                boxes_by_id = {b["probe_id"]: b["box_nat"] for b in nominate.scene.last_components}
                ranked = [boxes_by_id[p.probe_id] for p in probes]
            else:
                obs = mog2.step(frame.rgb, frame.time_seconds)
                ranked = [box for _, box in sorted(
                    zip(obs.obs_scores, obs.obs_boxes_xyxy, strict=True),
                    key=lambda pair: (-pair[0], tuple(pair[1])),
                )]
            boxes, area = _budget(ranked, size, max_boxes)
            tracks = trackers[arm].step_observations(boxes, frame.time_seconds, size)
            births = []
            for tid, box, status in zip(
                tracks.track_ids, tracks.track_boxes_xyxy, tracks.track_status, strict=True,
            ):
                # BoxTrackerState issues monotonically increasing clip-local IDs.
                if tid > last_declared_id[arm] and status == "OBSERVED":
                    birth_box = native_crop_bounds(box, size, box_format="xyxy")
                    if birth_box is None:
                        raise ValueError("New track lacks a visible box")
                    births.append({"id": str(tid), "box_xyxy": birth_box})
            if tracks.track_ids:
                last_declared_id[arm] = max(last_declared_id[arm], max(tracks.track_ids))
            decisions[arm] = dict(boxes_xyxy=boxes, box_pixels=area,
                                  candidates_before_common_cap=len(ranked), births=births)
            durations[arm] = (perf_counter_ns() - start_ns) / 1e6
        n += 1
        yield dict(clip_id=clip["id"], camera=clip["camera"], frame_index=index,
                   time_seconds=frame.time_seconds, native_wh=size,
                   nominal_fps=clip["nominal_fps"], arms=decisions), durations
    if n != stop:
        raise ValueError("Truncated proposal comparison prefix")


def run(tag):
    import cv2

    home = backbone.RUNS / backbone._tag(tag)
    protocol = home / "protocol.json"
    plan = backbone._read(protocol)
    if (plan["tag"] != tag or plan["version"] != backbone.VERSION
            or plan["factory"] != "track1_fmr.discovery_transport:make_experiment"):
        raise ValueError("Expected the frozen transport factory protocol")
    path, clips = backbone._training_catalog()
    if (digest(path) != plan["train_sha256"] or path.parent.name != plan["catalog_generation"]
            or backbone._versions() != plan["versions"]
            or digest(backbone.CONTRACT) != plan["promotion_contract_sha256"]):
        raise ValueError("Frozen catalog, contract or runtime changed")
    fold = plan["development_fold"]
    actual_fold = backbone._camera_split(plan["factory"], fold["name"],
                                          [s["id"] for s in plan["clips"]],
                                          fold["fit_clips"], clips)
    if fold != actual_fold:
        raise ValueError("Development fold changed")
    if not set(REQUIRED_SOURCES) <= plan["sources"].keys():
        raise ValueError("Freeze comparison code and both detector dependencies with --source")
    for name, sha in plan["sources"].items():
        if digest(ROOT / name) != sha:
            raise ValueError(f"Frozen source changed: {name}")

    cv2.setNumThreads(1)
    with backbone._publication(home / "proposal_compare") as stage:
        summary = []
        frames_path = stage / "frames.jsonl"
        with frames_path.open("w") as output:
            for selection in plan["clips"]:
                clip = clips[selection["id"]]
                for key in ("media", "timeline"):
                    if digest(ROOT / clip[key]) != selection[key + "_sha256"]:
                        raise ValueError(f'Frozen {key} changed for {clip["id"]}')
                stream = backbone._samples(clip, selection["stop"], path)
                stats = {arm: dict(proposals=0, births=0, box_pixels=0, frames_with_proposals=0)
                         for arm in ROLES}
                timings = {arm: [] for arm in ROLES}
                try:
                    for row, durations in compare_clip(
                        stream, clip, selection["stop"], max_boxes=plan["max_probes"],
                        max_patch_pixels=plan["max_pixels"], params=plan["params"],
                    ):
                        output.write(backbone._json(row) + "\n")
                        for arm, decision in row["arms"].items():
                            stats[arm]["proposals"] += len(decision["boxes_xyxy"])
                            stats[arm]["frames_with_proposals"] += bool(decision["boxes_xyxy"])
                            stats[arm]["births"] += len(decision["births"])
                            stats[arm]["box_pixels"] += decision["box_pixels"]
                            timings[arm].append(durations[arm])
                finally:
                    stream.close()
                for arm, durations in timings.items():
                    stats[arm]["latency_ms"] = dict(zip(
                        ("p50", "p95", "p99"), np.percentile(durations, (50, 95, 99)).tolist(),
                    ))
                    stats[arm]["frames_over_33_33_ms"] = sum(d > 33.33 for d in durations)
                num, den = clip["nominal_fps"]
                summary.append(dict(clip_id=clip["id"], camera=clip["camera"],
                                    native_wh=clip["native_wh"], nominal_fps=[num, den],
                                    start=0, stop=selection["stop"], arms=stats,
                                    observed_camera_hours=selection["stop"] * den / (3600 * num)))
        receipt = dict(
            tag=tag, protocol_sha256=digest(protocol), frames_sha256=digest(frames_path),
            roles=ROLES, clips=summary, kind="development_proposal_comparison",
            max_boxes_per_arm_per_frame=plan["max_probes"],
            max_summed_box_area_fraction=1 / AREA_DIVISOR,
            transport_scored_patch_cap_pixels=plan["max_pixels"],
            declaration_policy="stationary IoU >=0.10, max five missed frames, first observed new ID",
            ranking={"transport": "nominator rank on accepted probe pairs, parent object rectangle",
                     "mog2": "pyramid MOG2 foreground component area descending, then xyxy"},
            runtime={"opencv": cv2.__version__, "opencv_threads": cv2.getNumThreads(),
                     "latency_scope": "unpaced per-arm detector, budget selection and declaration; all frames including cold start; excludes decode, immutable frame copy and ledger I/O"},
        )
        backbone._write(stage / "receipt.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    print(json.dumps(run(parser.parse_args().tag), indent=2))
