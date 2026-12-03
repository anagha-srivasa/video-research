"""Fit-side only comparison of independent scene updates and exact shared nomination parents."""

import json
from math import log2
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from pipeline.common import ROOT, digest
from track1_fmr.cctv_data import iter_clip
from track1_fmr.discovery_backbone import FOLDS, RUNS, _training_catalog, _versions
from track1_fmr.discovery_replay import _bin, _frame
from track1_fmr.discovery_shared_transport import SharedTransport
from track1_fmr.discovery_transport import TransportArm, TransportNominator


FRAMES = 120
WARMUP = 5
FIT_PROTOCOL = RUNS / "transport_fold2_heldout_v1/protocol.json"


def compare(clip, params):
    original_arm = TransportArm("coupled", params)
    original_nominator = TransportNominator(params)
    shared = SharedTransport(params)

    def original(frame):
        probes = original_nominator(frame)
        return probes, original_arm(frame, probes)

    consumers = {"original": original, "shared": shared}
    order = tuple(consumers)
    pending = {}
    previous = None
    totals = dict.fromkeys(order, 0.0)
    births = dict.fromkeys(order, 0)
    timings = {name: [] for name in order}
    probes_scored = changes = 0
    changed_totals = dict.fromkeys(order, 0.0)
    for i, sample in enumerate(iter_clip(clip, stop=FRAMES, with_targets=False)):
        frame = _frame(sample, i, clip["id"], previous)
        if pending:
            for p in pending["original"][0]:
                source = _bin(frame.rgb, p.source_xyxy)
                destination = _bin(frame.rgb, p.destination_xyxy)
                target = 4 * source + destination
                changed = (source, destination) != (
                    _bin(previous.rgb, p.source_xyxy),
                    _bin(previous.rgb, p.destination_xyxy),
                )
                changes += changed
                probes_scored += 1
                for name, (_, predictions) in pending.items():
                    pred = predictions[p.probe_id]
                    score = -log2(pred.probabilities[target]) + pred.cost_bits
                    totals[name] += score
                    if changed:
                        changed_totals[name] += score
                    births[name] += pred.birth_xyxy is not None
        for name in order if i % 2 == 0 else reversed(order):
            start = perf_counter_ns()
            pending[name] = consumers[name](frame)
            elapsed = (perf_counter_ns() - start) / 1e6
            if i >= WARMUP:
                timings[name].append(elapsed)
        if pending["original"][0] != pending["shared"][0]:
            raise ValueError(f"Probe support differs at frame {i}")
        previous = frame

    latency = {
        name: dict(
            p50=float(np.median(times)),
            p95=float(np.percentile(times, 95)),
            p99=float(np.percentile(times, 99)),
            max=max(times),
        )
        for name, times in timings.items()
    }
    deltas = np.asarray(timings["shared"]) - timings["original"]
    return dict(
        id=clip["id"],
        native_wh=clip["native_wh"],
        frames=FRAMES,
        transitions=FRAMES - 1,
        probes=probes_scored,
        changed=changes,
        totals=totals,
        changed_bits=changed_totals,
        bits_per_probe={
            name: total / probes_scored if probes_scored else None
            for name, total in totals.items()
        },
        births=births,
        timed_frames=FRAMES - WARMUP,
        latency_ms=latency,
        paired_median_shared_minus_original_ms=float(np.median(deltas)),
        media_sha256=clip["media_sha256"],
        timeline_sha256=clip["timeline_sha256"],
    )


def main():
    catalog, index = _training_catalog()
    plan = json.loads(FIT_PROTOCOL.read_text())
    fold = plan["development_fold"]
    train_ids = json.loads(FOLDS.read_text())["folds"]["camera_folds"][fold["name"]][
        "train_clips"
    ]
    fit_ids = fold["fit_clips"]
    if (
        not set(fit_ids) <= set(train_ids)
        or len(set(fit_ids)) != len(fit_ids)
        or not fit_ids
    ):
        raise ValueError("Invalid fit side")
    if (
        digest(catalog) != plan["train_sha256"]
        or digest(FOLDS) != fold["roster_sha256"]
        or _versions() != plan["versions"]
    ):
        raise ValueError("Frozen catalog, camera roster or runtime changed")
    for name, expected in plan["sources"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Changed original implementation: {name}")
    results = []
    for cid in fit_ids:
        clip = index[cid]
        if any(
            digest(ROOT / clip[k]) != clip[k + "_sha256"] for k in ("media", "timeline")
        ):
            raise ValueError(f"Changed fit media or timeline for {cid}")
        results.append(compare(clip, plan["params"]))
    print(
        json.dumps(
            dict(
                kind="fit_side_development_diagnostic",
                protocol_sha256=digest(FIT_PROTOCOL),
                candidate_sha256=digest(
                    ROOT / "src/track1_fmr/discovery_shared_transport.py"
                ),
                benchmark_sha256=digest(Path(__file__)),
                params=plan["params"],
                timing="One interleaved model-only pass; reversed order on odd frames; first five excluded",
                clips=results,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
