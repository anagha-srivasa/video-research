"""Score frozen frame-t persistence on the exact support of a development transport replay."""

import argparse
from collections import Counter
from itertools import islice
import json
from math import fsum, isclose
from pathlib import Path
from statistics import mean

import numpy as np

from pipeline.common import ROOT, digest
from track1_fmr.cctv_data import iter_clip
from track1_fmr.discovery_backbone import RUNS, _training_catalog, _versions, verify
from track1_fmr.discovery_replay import Forecast, Probe, _bin, replay_clip

from track1_fmr.discovery_transport import (
    DEFAULT_PARAMS,
    _gaussian_4bins,
    _native_mean_luma,
    _normalize_joint,
)

STAY = 0.95
CHANGE_STRATUM = {
    (False, False): "unchanged",
    (True, False): "source_only_changed",
    (False, True): "destination_only_changed",
    (True, True): "both_changed",
}
STRATA = ("all", "any_changed", *CHANGE_STRATUM.values())


def persistence(frame, probes):
    """Hold the observed joint mean-luma bin with fixed probability on each nominated pair."""
    predictions = {}
    for probe in probes:
        src = _bin(frame.rgb, probe.source_xyxy)
        dst = _bin(frame.rgb, probe.destination_xyxy)
        probabilities = [(1 - STAY) / 15] * 16
        probabilities[4 * src + dst] = STAY
        predictions[probe.probe_id] = Forecast(tuple(probabilities), 0.0)
    return predictions


def equal_stay_forecast(persistence_forecast, transport_forecast):
    """Fix the stay mass and use transport relative odds only among changed outcomes."""
    stay_index = persistence_forecast.probabilities.index(STAY)
    weights = list(transport_forecast.probabilities)
    weights[stay_index] = 0.0
    changed_mass = fsum(weights)
    probabilities = [v / changed_mass * (1 - STAY) for v in weights]
    probabilities[stay_index] = STAY
    return Forecast(tuple(probabilities), transport_forecast.cost_bits)


TRANSPORT_ROLES = ("coupled", "wrong_source", "independent")
ARMS = (
    "persistence",
    "local_gaussian",
    "equal_stay_local_gaussian",
    *TRANSPORT_ROLES,
    *("equal_stay_" + role for role in TRANSPORT_ROLES),
)
PAIRED = (
    ("coupled", "persistence"),
    ("coupled", "local_gaussian"),
    ("equal_stay_coupled", "equal_stay_local_gaussian"),
    ("equal_stay_coupled", "persistence"),
    ("equal_stay_coupled", "equal_stay_wrong_source"),
    ("equal_stay_coupled", "equal_stay_independent"),
)


def _summary(totals):
    n = totals["probes"]
    return dict(
        probes=n,
        summed_bits={arm: totals[arm] for arm in ARMS},
        bits_per_probe={arm: totals[arm] / n if n else None for arm in ARMS},
        paired_delta_bits_per_probe={
            f"{a}_minus_{b}": (totals[a] - totals[b]) / n if n else None
            for a, b in PAIRED
        },
    )


def _local_gaussian(frame, probe, sigma, eps):
    """Predict independent fluctuations about each currently observed patch mean."""
    bins = [
        _gaussian_4bins(_native_mean_luma(frame.rgb, box), sigma, eps)
        for box in (probe.source_xyxy, probe.destination_xyxy)
    ]
    return Forecast(_normalize_joint(np.outer(*bins), eps), 0.0)


def _replay(samples, decisions, *, clip, max_probes, max_pixels, sigma, eps):
    committed = None
    control = {}
    gaussian = {}

    def nominate(frame):
        nonlocal committed, control, gaussian
        committed = next(decisions)
        if (
            committed["clip_id"],
            committed["forecast_index"],
            committed["forecast_seconds"],
        ) != (clip["id"], frame.index, frame.time_seconds):
            raise ValueError("Decoded input differs from the frozen decision")
        probes = tuple(
            Probe(p["probe_id"], tuple(p["source_xyxy"]), tuple(p["destination_xyxy"]))
            for p in committed["probes"]
        )
        control = persistence(frame, probes)
        gaussian = {p.probe_id: _local_gaussian(frame, p, sigma, eps) for p in probes}
        return probes

    def recorded(role, equal_stay):
        def forecast(frame, probes):
            predictions = {}
            for p in committed["probes"]:
                pred = p["arms"][role]
                box = pred["birth_xyxy"]
                pid = p["probe_id"]
                distribution = Forecast(
                    tuple(pred["probabilities"]),
                    pred["cost_bits"],
                    tuple(box) if box is not None else None,
                )
                predictions[pid] = (
                    equal_stay_forecast(control[pid], distribution)
                    if equal_stay
                    else distribution
                )
            return predictions

        return forecast

    arms = {
        "persistence": lambda frame, probes: control,
        "local_gaussian": lambda frame, probes: gaussian,
        "equal_stay_local_gaussian": lambda frame, probes: {
            pid: equal_stay_forecast(control[pid], forecast)
            for pid, forecast in gaussian.items()
        },
    }
    for role in TRANSPORT_ROLES:
        arms[role] = recorded(role, False)
        arms["equal_stay_" + role] = recorded(role, True)
    yield from replay_clip(
        samples,
        nominate,
        arms,
        clip_id=clip["id"],
        expected_frames=clip["stop"],
        max_probes=max_probes,
        max_pixels=max_pixels,
    )


def _score_clip(rows, outcomes, pooled, by_camera):
    for row, outcome in zip(rows, outcomes, strict=True):
        if (row["clip_id"], row["target_index"], row["target_seconds"]) != (
            outcome["clip_id"],
            outcome["target_index"],
            outcome["target_seconds"],
        ):
            raise ValueError("Decoded target differs from frozen target")
        for p, recorded in zip(row["probes"], outcome["outcomes"], strict=True):
            src, dst = p["source_bin"], p["destination_bin"]
            if recorded != [p["probe_id"], src, dst]:
                raise ValueError("Decoded patch outcome differs from frozen ledger")
            control = p["arms"]["persistence"]
            src_t, dst_t = divmod(control["probabilities"].index(STAY), 4)
            stratum = CHANGE_STRATUM[src != src_t, dst != dst_t]
            strata = (
                ("all", stratum)
                if stratum == "unchanged"
                else ("all", "any_changed", stratum)
            )
            for group in (pooled, by_camera):
                for name in strata:
                    group[name]["probes"] += 1
                    group[name].update(
                        {arm: pred["total_bits"] for arm, pred in p["arms"].items()}
                    )


def evaluate(tag):
    receipt = verify(tag)
    folder = RUNS / tag
    plan = json.loads((folder / "protocol.json").read_text())
    if plan["kind"] != "development_pixel_replay" or plan["tag"] != tag:
        raise ValueError("Expected a development transport replay")
    catalog, index = _training_catalog()
    if (
        digest(catalog) != plan["train_sha256"]
        or catalog.parent.name != plan["catalog_generation"]
        or _versions() != plan["versions"]
    ):
        raise ValueError("Frozen catalog or runtime changed")
    local_source = str(Path(__file__).resolve().relative_to(ROOT))
    source_sha = digest(ROOT / local_source)
    bound = local_source in plan["sources"]
    for name in (
        "src/track1_fmr/discovery_replay.py",
        "src/track1_fmr/discovery_transport.py",
        "src/track1_fmr/discovery_backbone.py",
        "src/track1_fmr/cctv_data.py",
        "src/pipeline/common.py",
    ):
        if digest(ROOT / name) != plan["sources"][name]:
            raise ValueError(f"Frozen scoring source changed: {name}")
    if bound and plan["sources"][local_source] != source_sha:
        raise ValueError("Frozen comparator changed")

    params = DEFAULT_PARAMS | plan["params"]
    sigma, eps = params["sigma_stay"], params["eps_floor"]
    pooled = {s: Counter() for s in STRATA}
    cameras = {c["camera"]: {s: Counter() for s in STRATA} for c in plan["clips"]}
    with (
        (folder / "replay/decisions.jsonl").open() as lhs,
        (folder / "replay/outcomes.jsonl").open() as rhs,
    ):
        decisions, outcomes = map(json.loads, lhs), map(json.loads, rhs)
        for selection in plan["clips"]:
            clip = index[selection["id"]]
            if any(
                digest(ROOT / clip[k]) != selection[k + "_sha256"]
                for k in ("timeline", "media")
            ):
                raise ValueError(f"Frozen media or timeline changed for {clip['id']}")
            samples = iter_clip(clip, stop=selection["stop"], with_targets=False)
            rows = _replay(
                samples,
                decisions,
                clip=selection,
                max_probes=plan["max_probes"],
                max_pixels=plan["max_pixels"],
                sigma=sigma,
                eps=eps,
            )
            _score_clip(
                rows,
                islice(outcomes, selection["stop"] - 1),
                pooled,
                cameras[selection["camera"]],
            )
    if pooled["all"]["probes"] != receipt["probes"] or any(
        not isclose(
            pooled["all"][role], receipt["summed_conditional_bits"][role], abs_tol=1e-9
        )
        for role in TRANSPORT_ROLES
    ):
        raise ValueError("Scores did not reconcile with frozen receipt")

    by_camera = {
        c: {s: _summary(score) for s, score in groups.items()}
        for c, groups in cameras.items()
    }
    macro = {}
    for stratum in STRATA:
        supported = [
            groups[stratum]
            for groups in by_camera.values()
            if groups[stratum]["probes"]
        ]
        macro[stratum] = dict(
            supported_cameras=len(supported),
            paired_delta_bits_per_probe={
                f"{a}_minus_{b}": mean(
                    row["paired_delta_bits_per_probe"][f"{a}_minus_{b}"]
                    for row in supported
                )
                if supported
                else None
                for a, b in PAIRED
            },
        )
    return dict(
        tag=tag,
        persistence_probability=STAY,
        local_gaussian=dict(sigma=sigma, eps_floor=eps, cost_bits_per_probe=0),
        persistence_cost_bits_per_probe=0,
        equal_stay_cost="inherits original arm cost_bits",
        comparison_status="comparator_source_frozen" if bound else "retrospective",
        comparator_sha256=source_sha,
        receipt_sha256=digest(folder / "replay/receipt.json"),
        protocol_sha256=receipt["protocol_sha256"],
        transitions=receipt["transitions"],
        pooled={s: _summary(score) for s, score in pooled.items()},
        by_camera=by_camera,
        camera_macro=macro,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.tag), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
