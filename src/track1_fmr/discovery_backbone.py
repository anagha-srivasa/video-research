"""Freeze, replay and verify development-only blind acquisition experiments."""

import argparse
from contextlib import contextmanager
from importlib import import_module, metadata
from itertools import islice
import json
import platform
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from pipeline.common import ROOT, digest
from track1_fmr.cctv_data import CATALOG, MEVAFrames, native_batch
from track1_fmr.discovery_replay import Forecast, Probe, replay_clip

RUNS = ROOT / "work/track1_fmr/discovery_backbone"
CONTRACT = ROOT / "reports/track1_fmr/cctv_curation/frozen_promotion_contract.json"
FOLDS = CONTRACT.with_name("frozen_dev_folds.json")
ROLES = ("path_only", "destination_only", "independent", "coupled", "wrong_source")
SMOKE = "wiring"
VERSION = 1


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _read(path):
    return json.loads(path.read_text())


def _write(path, value):
    path.write_text(_json(value) + "\n")


def _tag(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}", name):
        raise ValueError(
            "Use a run tag containing only letters, numbers, dot, dash or underscore"
        )
    return name


@contextmanager
def _publication(destination):
    """Only a completed nonempty directory is visible at the final path."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Already published: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".stage-", dir=destination.parent) as tmp:
        stage = Path(tmp) / "publish"
        stage.mkdir()
        yield stage
        stage.rename(destination)


def _factory_source(name):
    if not re.fullmatch(r"track1_fmr\.[a-zA-Z_]\w*:[a-zA-Z_]\w*", name):
        raise ValueError("Factory must be track1_fmr.module:function")
    return ROOT / "src/track1_fmr" / (name.split(":")[0].split(".")[1] + ".py")


def _versions():
    return dict(
        python=platform.python_version(),
        **{
            p: metadata.version(p) for p in ("numpy", "av", "pyarrow", "torch", "scipy")
        },
    )


def _training_catalog():
    path = (ROOT / CATALOG / "train.json").resolve(strict=True)
    catalog = _read(path)
    if catalog.get("split") != "train" or catalog.get("version") != 1:
        raise ValueError("Invalid training manifest")
    index = {}
    for clip in catalog["streams"]:
        if (
            clip["split"] != "development"
            or clip["dataset"] != "meva"
            or clip["id"] in index
        ):
            raise ValueError(
                "Training manifest contains a duplicate or unexpected stream"
            )
        index[clip["id"]] = clip
    return path, index


def _camera_split(factory, fold, clip_ids, fit_clips, index):
    if factory == SMOKE:
        if fold is not None or fit_clips:
            raise ValueError("The wiring control uses no fit or scoring fold")
        return None
    roster = _read(FOLDS)["folds"]["camera_folds"]
    if fold not in roster:
        raise ValueError("Research runs require a published development camera fold")
    spec = roster[fold]
    if not set(clip_ids) <= set(spec["held_out_clips"]):
        raise ValueError("All replay clips must be on the scoring side of the fold")
    if len(fit_clips) != len(set(fit_clips)) or not set(fit_clips) <= set(
        spec["train_clips"]
    ):
        raise ValueError(
            "Fit clips must be unique and on the training side of the fold"
        )
    if any(cid not in index for cid in fit_clips) or (
        {index[cid]["camera"] for cid in fit_clips} & set(spec["held_out_cameras"])
    ):
        raise ValueError("Fit camera membership conflicts with the development fold")
    return dict(name=fold, fit_clips=sorted(fit_clips), roster_sha256=digest(FOLDS))


def freeze(
    tag,
    factory,
    clip_ids,
    frames,
    max_probes,
    max_pixels,
    params,
    sources,
    *,
    fold=None,
    fit_clips=(),
):
    if (frames is not None and frames < 2) or min(max_probes, max_pixels) < 1:
        raise ValueError("Expected at least two frames and positive budgets")
    if (
        not clip_ids
        or len(set(clip_ids)) != len(clip_ids)
        or not isinstance(params, dict)
    ):
        raise ValueError(
            "Supply unique development clip IDs and a JSON object of parameters"
        )
    path, index = _training_catalog()
    if factory == SMOKE and params:
        raise ValueError("The wiring control accepts no model parameters")
    camera_split = _camera_split(factory, fold, clip_ids, fit_clips, index)
    clips = []
    for cid in clip_ids:
        if cid not in index:
            raise ValueError(f"Unknown development clip: {cid}")
        c = index[cid]
        stop = c["frames"] if frames is None else frames
        if not 2 <= stop <= c["frames"]:
            raise ValueError(f"Frame limit outside clip: {cid}")
        clips.append(
            dict(
                id=cid,
                stop=stop,
                camera=c["camera"],
                date=c["date"],
                media_sha256=c["media_sha256"],
                timeline_sha256=c["timeline_sha256"],
            )
        )
    files = {
        Path(__file__),
        ROOT / "src/track1_fmr/discovery_replay.py",
        ROOT / "src/track1_fmr/cctv_data.py",
        ROOT / "src/pipeline/common.py",
    }
    if factory != SMOKE:
        files.add(_factory_source(factory))
    for source in sources:
        source = (ROOT / source).resolve(strict=True)
        if not source.is_relative_to(ROOT / "src"):
            raise ValueError("Extra implementation sources must reside under src/")
        files.add(source)
    plan = dict(
        version=VERSION,
        tag=_tag(tag),
        factory=factory,
        params=params,
        kind="wiring_only" if factory == SMOKE else "development_pixel_replay",
        clips=clips,
        max_probes=max_probes,
        max_pixels=max_pixels,
        versions=_versions(),
        catalog_generation=path.parent.name,
        train_sha256=digest(path),
        development_fold=camera_split,
        promotion_contract_sha256=digest(CONTRACT),
        sources={str(f.resolve().relative_to(ROOT)): digest(f) for f in sorted(files)},
    )
    with _publication(RUNS / tag) as stage:
        _write(stage / "protocol.json", plan)
    return plan


def _build(factory, params):
    if factory != SMOKE:
        module, name = factory.split(":")
        loaded = import_module(module)
        if Path(loaded.__file__).resolve() != _factory_source(factory).resolve():
            raise ValueError("Imported factory did not resolve to the frozen checkout")
        nominate, arms = getattr(loaded, name)(params)
        if set(arms) != set(ROLES):
            raise ValueError(f"Research factory requires all comparison arms: {ROLES}")
        return nominate, {name: arms[name] for name in ROLES}

    def nominate(frame):
        h, w = frame.rgb.shape[:2]
        return (Probe("wiring-pair", (0, 0, 1, 1), (w - 1, h - 1, w, h)),)

    def uniform(frame, probes):
        return {p.probe_id: Forecast((1 / 16,) * 16, 0.0) for p in probes}

    return nominate, {"uniform_a": uniform, "uniform_b": uniform}


def _samples(clip, stop, catalog_path):
    # PyAV stays in the spawned reader. The factory sees only committed RGB/time inputs.
    from torch.utils.data import DataLoader

    dataset = MEVAFrames("train", catalog=catalog_path.parent, with_targets=False)
    dataset.clips = [clip]
    loader = DataLoader(
        dataset,
        batch_size=1,
        num_workers=1,
        prefetch_factor=1,
        multiprocessing_context="spawn",
        collate_fn=native_batch,
    )
    batches = loader if stop == clip["frames"] else islice(loader, stop)
    for batch in batches:
        yield batch[0]


def run(tag):
    home = RUNS / _tag(tag)
    protocol = home / "protocol.json"
    plan = _read(protocol)
    if plan["tag"] != tag or plan["version"] != VERSION:
        raise ValueError("Unexpected protocol identity")
    path, index = _training_catalog()
    if (
        digest(path) != plan["train_sha256"]
        or path.parent.name != plan["catalog_generation"]
        or digest(CONTRACT) != plan["promotion_contract_sha256"]
        or _versions() != plan["versions"]
    ):
        raise ValueError("Frozen catalog, contract or runtime has changed")
    fold = plan["development_fold"]
    if fold is not None and digest(FOLDS) != fold["roster_sha256"]:
        raise ValueError("Frozen camera fold has changed")
    for name, expected in plan["sources"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    with _publication(home / "replay") as stage:
        roles = ("uniform_a", "uniform_b") if plan["factory"] == SMOKE else ROLES
        totals = dict.fromkeys(roles, 0.0)
        probes = pixels = transitions = 0
        with (
            (stage / "decisions.jsonl").open("w") as decisions,
            (stage / "outcomes.jsonl").open("w") as outcomes,
        ):

            def commit(row):
                decisions.write(_json(row) + "\n")

            for selection in plan["clips"]:
                cid = selection["id"]
                c = index[cid]
                for key in ("media", "timeline"):
                    if digest(ROOT / c[key]) != selection[key + "_sha256"]:
                        raise ValueError(f"Frozen {key} changed for {cid}")
                nominate, arms = _build(
                    plan["factory"], json.loads(_json(plan["params"]))
                )
                stream = _samples(c, selection["stop"], path)
                try:
                    for row in replay_clip(
                        stream,
                        nominate,
                        arms,
                        clip_id=cid,
                        expected_frames=selection["stop"],
                        max_probes=plan["max_probes"],
                        max_pixels=plan["max_pixels"],
                        on_commit=commit,
                    ):
                        observed = []
                        for p in row["probes"]:
                            observed.append(
                                [p["probe_id"], p["source_bin"], p["destination_bin"]]
                            )
                            for name, score in p["arms"].items():
                                totals[name] = (
                                    totals.get(name, 0.0) + score["total_bits"]
                                )
                        probes += len(observed)
                        pixels += row["pixels"]
                        transitions += 1
                        outcomes.write(
                            _json(
                                dict(
                                    clip_id=cid,
                                    target_index=row["target_index"],
                                    target_seconds=row["target_seconds"],
                                    outcomes=observed,
                                )
                            )
                            + "\n"
                        )
                finally:
                    stream.close()
        receipt = dict(
            version=VERSION,
            tag=tag,
            kind=plan["kind"],
            transitions=transitions,
            pixel_evidence="scored" if probes else "no_probes",
            probes=probes,
            scored_patch_pixels=pixels,
            summed_conditional_bits=totals,
            protocol_sha256=digest(protocol),
            files={
                name: digest(stage / name)
                for name in ("decisions.jsonl", "outcomes.jsonl")
            },
        )
        _write(stage / "receipt.json", receipt)
        verify(tag, replay_dir=stage)
    return receipt


def verify(tag, *, replay_dir=None):
    """Recompute paired scores from committed distributions and recorded outcomes."""
    from math import isclose, log2

    home = RUNS / _tag(tag)
    folder = replay_dir or home / "replay"
    protocol = home / "protocol.json"
    plan, receipt = _read(protocol), _read(folder / "receipt.json")
    if (
        receipt["protocol_sha256"] != digest(protocol)
        or receipt["tag"] != tag
        or receipt["kind"] != plan["kind"]
        or receipt["version"] != VERSION
        or plan["version"] != VERSION
    ):
        raise ValueError("Receipt does not match frozen protocol")
    names = ("decisions.jsonl", "outcomes.jsonl")
    if receipt["files"] != {name: digest(folder / name) for name in names}:
        raise ValueError("Ledger digest mismatch")
    counts = pixels = probes = 0
    expected = ((c["id"], i) for c in plan["clips"] for i in range(1, c["stop"]))
    roles = set(ROLES if plan["factory"] != SMOKE else ("uniform_a", "uniform_b"))
    totals = dict.fromkeys(roles, 0.0)
    with (folder / names[0]).open() as a, (folder / names[1]).open() as b:
        for lhs, rhs, (cid, i) in zip(a, b, expected, strict=True):
            d, o = json.loads(lhs), json.loads(rhs)
            if (
                d["clip_id"] != cid
                or o["clip_id"] != cid
                or d["forecast_index"] != i - 1
                or d["target_index"] != i
                or o["target_index"] != i
                or not d["forecast_seconds"] < o["target_seconds"]
            ):
                raise ValueError("Unaligned decision and outcome")
            counts += 1
            pixels += d["pixels"]
            for p, (pid, src, dst) in zip(d["probes"], o["outcomes"], strict=True):
                if (
                    p["probe_id"] != pid
                    or set(p["arms"]) != roles
                    or not all(type(x) is int and 0 <= x < 4 for x in (src, dst))
                ):
                    raise ValueError("Invalid committed support, method or outcome")
                probes += 1
                for name, pred in p["arms"].items():
                    totals[name] = (
                        totals.get(name, 0.0)
                        - log2(pred["probabilities"][4 * src + dst])
                        + pred["cost_bits"]
                    )
    if (
        receipt["pixel_evidence"] != ("scored" if probes else "no_probes")
        or (counts, probes, pixels)
        != (receipt["transitions"], receipt["probes"], receipt["scored_patch_pixels"])
        or totals.keys() != receipt["summed_conditional_bits"].keys()
        or any(
            not isclose(v, receipt["summed_conditional_bits"][k], abs_tol=1e-9)
            for k, v in totals.items()
        )
    ):
        raise ValueError("Replay totals do not reconcile")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    setup = actions.add_parser(
        "freeze", help="Create an immutable development replay protocol"
    )
    setup.add_argument(
        "--factory", required=True, help="wiring or track1_fmr.module:function"
    )
    setup.add_argument("--clip", required=True, action="append")
    setup.add_argument(
        "--frames", type=int, help="Prefix length per clip; default is the full clip"
    )
    setup.add_argument("--max-probes", type=int, default=16)
    setup.add_argument("--max-pixels", type=int, default=8192)
    setup.add_argument("--params", default="{}", type=json.loads)
    setup.add_argument(
        "--source",
        action="append",
        default=[],
        help="Additional local algorithm dependency to freeze",
    )
    setup.add_argument(
        "--fold", help="Published cam_fold_N used to score a research factory"
    )
    setup.add_argument(
        "--fit-clip",
        action="append",
        default=[],
        help="Development clip used to fit frozen parameters; repeat for every clip",
    )
    replay = actions.add_parser("replay")
    check = actions.add_parser("verify")
    for p in (setup, replay, check):
        p.add_argument("--tag", required=True)
    args = parser.parse_args()
    if args.action == "freeze":
        result = freeze(
            args.tag,
            args.factory,
            args.clip,
            args.frames,
            args.max_probes,
            args.max_pixels,
            args.params,
            args.source,
            fold=args.fold,
            fit_clips=args.fit_clip,
        )
    elif args.action == "replay":
        result = run(args.tag)
    else:
        result = verify(args.tag)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
