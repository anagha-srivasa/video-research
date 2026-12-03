"""Measure where the transport forecaster recovers its nominator's component on fit clips."""

import argparse
from collections import Counter
import json
from statistics import median

from pipeline.common import ROOT, digest
from track1_fmr.discovery_backbone import RUNS, _tag, _training_catalog
from track1_fmr.cctv_data import iter_clip
from track1_fmr.discovery_replay import _frame
from track1_fmr.discovery_transport import TransportArm, TransportNominator, _native_mean_luma


def audit(clip, params, stop):
    nominate = TransportNominator(params)
    arm = TransportArm("coupled", params)
    totals = Counter()
    bin_boundary_distances = []
    previous = None
    for t, sample in enumerate(iter_clip(clip, stop=stop, with_targets=False)):
        frame = _frame(sample, t, clip["id"], previous)
        previous = frame
        probes = nominate(frame)
        arm(frame, probes)
        totals["frames"] += 1
        totals["frames_with_probes"] += bool(probes)
        blobs = {b["probe_id"]: b for b in nominate.scene.last_components}
        for p in probes:
            parent = blobs[p.probe_id]
            matched = arm._causal_blob_for_probe(p, arm.scene.last_components)
            totals["probes"] += 1
            if matched is None:
                totals["fallback_no_component"] += 1
            elif matched["box_nat"] != parent["box_nat"]:
                totals["different_parent_box"] += 1
            else:
                totals["same_parent_box"] += 1
            totals["source_background_known"] += arm.scene.patch_bg_stats(p.source_xyxy)[0]
            for box in (p.source_xyxy, p.destination_xyxy):
                luma = _native_mean_luma(frame.rgb, box)
                bin_boundary_distances.append(min(abs(luma - b) for b in (64, 128, 192)))
    return {
        "clip_id": clip["id"],
        **{k: totals[k] for k in (
            "frames", "frames_with_probes", "probes", "same_parent_box",
            "different_parent_box", "fallback_no_component", "source_background_known",
        )},
        "median_distance_to_nearest_internal_luma_boundary": (
            median(bin_boundary_distances) if bin_boundary_distances else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--frames", type=int, default=120)
    args = parser.parse_args()
    protocol = RUNS / _tag(args.tag) / "protocol.json"
    plan = json.loads(protocol.read_text())
    if plan["factory"] != "track1_fmr.discovery_transport:make_experiment":
        raise ValueError("Expected a frozen transport experiment")
    path, index = _training_catalog()
    if digest(path) != plan["train_sha256"]:
        raise ValueError("Frozen training catalog changed")
    for name in ("discovery_transport", "discovery_replay", "cctv_data"):
        source = f"src/track1_fmr/{name}.py"
        if digest(ROOT / source) != plan["sources"][source]:
            raise ValueError(f"Frozen source changed: {name}")
    fit = plan["development_fold"]["fit_clips"]
    if not fit or not 1 <= args.frames <= min(index[c]["frames"] for c in fit):
        raise ValueError("Expected fit clips and a positive prefix available for every clip")
    result = []
    for cid in fit:
        clip = index[cid]
        for key in ("media", "timeline"):
            if digest(ROOT / clip[key]) != clip[key + "_sha256"]:
                raise ValueError(f"Changed {key} for {cid}")
        result.append(audit(clip, plan["params"], args.frames))
    print(json.dumps(dict(tag=args.tag, protocol_sha256=digest(protocol), clips=result), indent=2))


if __name__ == "__main__":
    main()
