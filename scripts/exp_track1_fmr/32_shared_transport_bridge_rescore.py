"""Post-hoc paired rescore of the fit-hashed shared-parent consumer on the exposed bridge prefixes."""

from collections import Counter
from itertools import islice
import json
from math import isclose
from pathlib import Path
from statistics import mean

from pipeline.common import ROOT, digest
from track1_fmr.cctv_data import iter_clip
from track1_fmr.discovery_backbone import RUNS, _training_catalog, _versions, verify
from track1_fmr.discovery_bridge_plan import CLIPS
from track1_fmr.discovery_persistence import (
    STRATA,
    _local_gaussian,
    _score_clip,
    equal_stay_forecast,
    persistence,
)
from track1_fmr.discovery_replay import Forecast, Probe, replay_clip
from track1_fmr.discovery_shared_transport import SharedTransport
from track1_fmr.discovery_transport import DEFAULT_PARAMS

TAG = "transport_bridge_fold2_v1"
ROLES = (
    "coupled",
    "shared",
    "persistence",
    "equal_stay_local_gaussian",
    "equal_stay_shared",
)


def compare(samples, decisions, plan, clip):
    consume = SharedTransport(plan["params"])
    params = DEFAULT_PARAMS | plan["params"]
    frozen = {}
    shared = {}

    def nominate(frame):
        nonlocal shared, frozen
        row = next(decisions)
        if (row["clip_id"], row["forecast_index"], row["forecast_seconds"]) != (
            clip["id"],
            frame.index,
            frame.time_seconds,
        ):
            raise ValueError("Frozen forecast frame differs")
        probes, shared = consume(frame)
        expected = tuple(
            Probe(p["probe_id"], tuple(p["source_xyxy"]), tuple(p["destination_xyxy"]))
            for p in row["probes"]
        )
        if probes != expected:
            raise ValueError("Shared support differs from frozen support")
        frozen = {}
        for p in row["probes"]:
            f = p["arms"]["coupled"]
            frozen[p["probe_id"]] = Forecast(
                tuple(f["probabilities"]),
                f["cost_bits"],
                tuple(f["birth_xyxy"]) if f["birth_xyxy"] else None,
            )
        return probes

    def local_control(frame, probes):
        base = persistence(frame, probes)
        return {
            p.probe_id: equal_stay_forecast(
                base[p.probe_id],
                _local_gaussian(frame, p, params["sigma_stay"], params["eps_floor"]),
            )
            for p in probes
        }

    def shared_control(frame, probes):
        base = persistence(frame, probes)
        return {pid: equal_stay_forecast(f, shared[pid]) for pid, f in base.items()}

    arms = dict(
        coupled=lambda f, p: frozen,
        shared=lambda f, p: shared,
        persistence=persistence,
        equal_stay_local_gaussian=local_control,
        equal_stay_shared=shared_control,
    )
    return replay_clip(
        samples,
        nominate,
        arms,
        clip_id=clip["id"],
        expected_frames=clip["stop"],
        max_probes=plan["max_probes"],
        max_pixels=plan["max_pixels"],
    )


def summary(stats):
    return {
        s: dict(
            probes=g["probes"],
            summed_bits={r: g[r] for r in ROLES},
            bits_per_probe={
                r: g[r] / g["probes"] if g["probes"] else None for r in ROLES
            },
        )
        for s, g in stats.items()
    }


def main():
    folder = RUNS / TAG
    plan = json.loads((folder / "protocol.json").read_text())
    receipt = verify(TAG)
    fit_path = ROOT / "reports/track1_fmr/cctv_curation/shared_transport_fold2_fit.json"
    fit = json.loads(fit_path.read_text())
    candidate = ROOT / "src/track1_fmr/discovery_shared_transport.py"
    if digest(candidate) != fit["candidate_sha256"] or fit["params"] != plan["params"]:
        raise ValueError("Fit-hashed candidate or parameters changed")
    if (
        tuple(c["id"] for c in plan["clips"]) != CLIPS
        or len(CLIPS) != 4
        or any(c["stop"] != 600 for c in plan["clips"])
    ):
        raise ValueError("Expected only the four frozen 600-frame bridge prefixes")
    catalog, index = _training_catalog()
    if (
        digest(catalog) != plan["train_sha256"]
        or catalog.parent.name != plan["catalog_generation"]
        or _versions() != plan["versions"]
    ):
        raise ValueError("Changed catalog or runtime")
    for name in (
        "src/pipeline/common.py",
        *(
            f"src/track1_fmr/{s}.py"
            for s in (
                "cctv_data",
                "discovery_transport",
                "discovery_persistence",
                "discovery_replay",
                "discovery_backbone",
                "discovery_bridge_plan",
            )
        ),
    ):
        if digest(ROOT / name) != plan["sources"][name]:
            raise ValueError(f"Changed source {name}")
    pool = {s: Counter() for s in STRATA}
    by_camera = {}
    with (
        (folder / "replay/decisions.jsonl").open() as lhs,
        (folder / "replay/outcomes.jsonl").open() as rhs,
    ):
        decisions, outcomes = map(json.loads, lhs), map(json.loads, rhs)
        for sel in plan["clips"]:
            clip = index[sel["id"]]
            if any(
                digest(ROOT / clip[k]) != sel[k + "_sha256"]
                for k in ("media", "timeline")
            ):
                raise ValueError("Changed media or timeline")
            rows = compare(
                iter_clip(clip, stop=sel["stop"], with_targets=False),
                decisions,
                plan,
                sel,
            )
            stats = {s: Counter() for s in STRATA}
            _score_clip(rows, islice(outcomes, sel["stop"] - 1), pool, stats)
            by_camera[sel["camera"]] = summary(stats)
    if pool["all"]["probes"] != receipt["probes"] or not isclose(
        pool["all"]["coupled"],
        receipt["summed_conditional_bits"]["coupled"],
        abs_tol=1e-9,
    ):
        raise ValueError("Original scores or common support did not reconcile")
    macro = {}
    for s in STRATA:
        supported = [c[s] for c in by_camera.values() if c[s]["probes"]]
        macro[s] = dict(
            cameras=len(supported),
            bits_per_probe={
                r: mean(c["bits_per_probe"][r] for c in supported)
                if supported
                else None
                for r in ROLES
            },
        )
    print(
        json.dumps(
            dict(
                kind="post_hoc_rescore_of_previously_exposed_development_prefixes",
                tag=TAG,
                candidate_sha256=digest(candidate),
                fit_result_sha256=digest(fit_path),
                bridge_receipt_sha256=digest(folder / "replay/receipt.json"),
                protocol_sha256=receipt["protocol_sha256"],
                scoring_script_sha256=digest(Path(__file__)),
                transitions=receipt["transitions"],
                pooled=summary(pool),
                by_camera=by_camera,
                camera_macro=macro,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
