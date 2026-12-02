"""Research factory contract exercised through freeze, import, replay and verification."""

import inspect
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

import track1_fmr
from pipeline.common import digest
from track1_fmr import discovery_backbone as runner


FACTORY = "track1_fmr._fixture_research_factory:build"
ROLES = ("path_only", "destination_only", "independent", "coupled", "wrong_source")


def build(params):
    """Copied into the temporary checkout as a genuine importable factory."""
    from track1_fmr.discovery_replay import Forecast, Probe

    expected_index = 0

    def nominate(frame):
        nonlocal expected_index
        assert frame.index == expected_index, "nominator state crossed a clip boundary"
        expected_index += 1
        if params.get("empty"):
            return ()
        return (Probe("pair", (0, 0, 1, 1), (1, 0, 2, 1)),)

    def arm(cost):
        next_index = 0

        def predict(frame, probes):
            nonlocal next_index
            assert frame.index == next_index, "arm state crossed a clip boundary"
            next_index += 1
            return {p.probe_id: Forecast((1 / 16,) * 16, cost) for p in probes}

        return predict

    return nominate, {name: arm(i) for i, name in enumerate(params["roles"])}


@pytest.fixture
def research_run(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    package = root / "src/track1_fmr"
    package.mkdir(parents=True)
    (root / "src/pipeline").mkdir()
    for name in (
        "src/track1_fmr/discovery_backbone.py",
        "src/track1_fmr/discovery_replay.py",
        "src/track1_fmr/cctv_data.py",
        "src/pipeline/common.py",
    ):
        shutil.copyfile(runner.ROOT / name, root / name)
    module, _ = FACTORY.split(":")
    basename = module.rsplit(".", 1)[1]
    (package / f"{basename}.py").write_text(inspect.getsource(build))
    monkeypatch.setattr(track1_fmr, "__path__", [*track1_fmr.__path__, str(package)])
    monkeypatch.setattr(runner, "__file__", str(package / "discovery_backbone.py"))
    monkeypatch.setattr(runner, "ROOT", root)
    monkeypatch.setattr(runner, "RUNS", root / "runs")
    monkeypatch.setattr(runner, "FOLDS", root / "folds.json")
    monkeypatch.setattr(runner, "CONTRACT", root / "contract.json")
    runner.CONTRACT.write_text("{}")
    fold = dict(
        held_out_clips=["A", "B"], train_clips=["C"], held_out_cameras=["score"]
    )
    runner.FOLDS.write_text(json.dumps({"folds": {"camera_folds": {"fold0": fold}}}))

    catalog = root / runner.CATALOG / "train.json"
    catalog.parent.mkdir(parents=True)
    streams = []
    for cid, camera in (("A", "score"), ("B", "score"), ("C", "fit")):
        clip = dict(
            id=cid,
            camera=camera,
            date="day",
            dataset="meva",
            split="development",
            frames=3,
        )
        for key in ("media", "timeline"):
            artifact = root / f"{cid}.{key}"
            artifact.write_text(f"{cid} {key}")
            clip[key] = artifact.name
            clip[f"{key}_sha256"] = digest(artifact)
        streams.append(clip)
    catalog.write_text(json.dumps(dict(split="train", version=1, streams=streams)))

    def samples(clip, stop, catalog_path):
        assert catalog_path == catalog
        for i in range(stop):
            yield dict(
                clip_id=clip["id"],
                new_clip=i == 0,
                display_index=i,
                time_seconds=i / 30,
                rgb=np.full((1, 2, 3), 64 * i, dtype=np.uint8),
            )

    monkeypatch.setattr(runner, "_samples", samples)

    def freeze(*, roles=ROLES, empty=False, clips=("A", "B"), fold="fold0", fit=("C",)):
        return runner.freeze(
            "trial",
            FACTORY,
            clips,
            3,
            1,
            2,
            dict(roles=list(roles), empty=empty),
            [],
            fold=fold,
            fit_clips=fit,
        )

    try:
        yield freeze
    finally:
        sys.modules.pop(module, None)
        if hasattr(track1_fmr, basename):
            delattr(track1_fmr, basename)


@pytest.mark.parametrize("empty", [False, True])
def test_research_factory_two_clip_replay(research_run, empty):
    plan = research_run(empty=empty)
    factory_source = Path("src/track1_fmr/_fixture_research_factory.py")
    assert plan["sources"][str(factory_source)] == digest(runner.ROOT / factory_source)
    assert plan["development_fold"] == dict(
        name="fold0", fit_clips=["C"], roster_sha256=digest(runner.FOLDS)
    )
    receipt = runner.run("trial")
    assert receipt == runner.verify("trial")
    assert receipt["kind"] == "development_pixel_replay"
    assert receipt["transitions"] == 4
    assert receipt["probes"] == (0 if empty else 4)
    assert receipt["scored_patch_pixels"] == (0 if empty else 8)
    assert receipt["pixel_evidence"] == ("no_probes" if empty else "scored")
    assert receipt["summed_conditional_bits"] == {
        role: 0 if empty else 4 * (4 + i) for i, role in enumerate(ROLES)
    }


@pytest.mark.parametrize(
    "roles", [ROLES[:-1], (*ROLES, "extra"), (*ROLES[:-1], "renamed")]
)
def test_research_factory_requires_exact_roles(research_run, roles):
    research_run(roles=roles)
    with pytest.raises(ValueError, match="comparison arms"):
        runner.run("trial")
    assert not (runner.RUNS / "trial/replay").exists()


@pytest.mark.parametrize(
    "options,error",
    [
        ({"fold": None}, "camera fold"),
        ({"clips": ("C",)}, "scoring side"),
        ({"fit": ("A",)}, "training side"),
    ],
)
def test_invalid_research_fold_prevents_freeze(research_run, options, error):
    with pytest.raises(ValueError, match=error):
        research_run(**options)
    assert not (runner.RUNS / "trial").exists()


def test_fold_roster_change_prevents_replay(research_run):
    research_run()
    runner.FOLDS.write_text(runner.FOLDS.read_text() + "\n")
    with pytest.raises(ValueError, match="Frozen camera fold has changed"):
        runner.run("trial")
    assert not (runner.RUNS / "trial/replay").exists()
