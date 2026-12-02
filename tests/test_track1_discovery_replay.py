import numpy as np
import pytest

from track1_fmr import discovery_backbone as runner
from track1_fmr.discovery_replay import Forecast, Probe, replay_clip


def sample(i, value=0):
    return dict(
        clip_id="A",
        display_index=i,
        time_seconds=i / 30,
        raw_pts=-i,
        new_clip=(i == 0),
        rgb=np.full((2, 3, 3), value, np.uint8),
    )


P = Probe("a", (0, 0, 1, 2), (1, 0, 3, 1))


def nominate(frame):
    assert not frame.rgb.flags.writeable
    with pytest.raises(ValueError):
        frame.rgb.setflags(write=True)
    return (P,)


def forecast(frame, probes):
    assert not hasattr(frame, "targets") and not hasattr(frame, "clip_id")
    return {
        p.probe_id: Forecast(
            (1 / 16,) * 16,
            1.0 if frame.index == 0 else 0.0,
            (0, 0, 2, 2) if frame.index == 0 else None,
        )
        for p in probes
    }


def evaluate(samples, **overrides):
    kw = dict(
        nominator=nominate,
        arms={"a": forecast, "b": forecast},
        clip_id="A",
        expected_frames=2,
    )
    return list(replay_clip(samples, **(kw | overrides)))


def test_precommit_before_next_read_and_exact_score():
    seen = []

    def inputs():
        yield sample(0)
        assert len(seen) == 1
        assert "target_seconds" not in seen[0]
        yield sample(1, 255)

    (row,) = evaluate(inputs(), on_commit=seen.append)
    p = row["probes"][0]
    assert (p["source_bin"], p["destination_bin"], row["pixels"]) == (3, 3, 4)
    assert p["arms"]["a"]["loss_bits"] == 4
    assert p["arms"]["a"]["total_bits"] == 5
    assert seen[0]["probes"][0]["arms"]["a"]["birth_xyxy"] == (0, 0, 2, 2)
    assert "loss_bits" not in seen[0]["probes"][0]["arms"]["a"]
    other = []
    evaluate([sample(0), sample(1, 50)], on_commit=other.append)
    assert other == seen


@pytest.mark.parametrize(
    "samples",
    [
        [sample(0)],
        [sample(0), sample(2)],
        [sample(0), sample(1), sample(2)],
        [sample(0), sample(1) | {"targets": {}}],
        [sample(0), sample(1) | {"clip_id": "B"}],
        [sample(0), sample(1) | {"time_seconds": 0.0}],
    ],
)
def test_bad_stream(samples):
    with pytest.raises(ValueError):
        evaluate(samples)


@pytest.mark.parametrize(
    "change",
    [
        dict(nominator=lambda f: (P, P)),
        dict(max_pixels=3),
        dict(nominator=lambda f: (Probe("a", (0, 0, 4, 1), (0, 0, 1, 1)),)),
        dict(arms={"a": forecast, "b": lambda f, ps: {}}),
        dict(arms={"a": forecast, "b": lambda f, ps: {"a": Forecast((0.01,) * 16, 0)}}),
        dict(
            arms={"a": forecast, "b": lambda f, ps: {"a": Forecast((1 / 16,) * 16, -1)}}
        ),
    ],
)
def test_bad_predictions(change):
    with pytest.raises(ValueError):
        evaluate([sample(0), sample(1)], **change)


def test_empty_support_keeps_denominator():
    (row,) = evaluate([sample(0), sample(1)], nominator=lambda frame: ())
    assert row["probes"] == [] and row["pixels"] == 0


def test_arms_cannot_change_the_next_consumers_array_shape():
    def reshape(frame, probes):
        frame.rgb.shape = (frame.rgb.size,)
        return forecast(frame, probes)

    def check(frame, probes):
        assert frame.rgb.shape == (2, 3, 3)
        return forecast(frame, probes)

    (row,) = evaluate([sample(0), sample(1)], arms={"reshape": reshape, "check": check})
    assert len(row["probes"]) == 1


def test_disallows_reused_evidence_and_duplicate_births():
    with pytest.raises(ValueError, match="disjoint"):
        evaluate(
            [sample(0), sample(1)],
            nominator=lambda f: (P, Probe("b", P.destination_xyxy, P.source_xyxy)),
        )
    with pytest.raises(ValueError, match="disjoint"):
        evaluate(
            [sample(0), sample(1)],
            nominator=lambda f: (Probe("b", P.source_xyxy, P.source_xyxy),),
        )

    def always(frame, probes):
        return {
            p.probe_id: Forecast((1 / 16,) * 16, 0, p.destination_xyxy) for p in probes
        }

    with pytest.raises(ValueError, match="Repeated birth"):
        evaluate(
            [sample(i) for i in range(3)],
            arms={"a": always, "b": forecast},
            expected_frames=3,
        )


def test_disjoint_fold_contract(monkeypatch):
    monkeypatch.setattr(
        runner,
        "_read",
        lambda f: {
            "folds": {
                "camera_folds": {
                    "fold": dict(
                        held_out_clips=["A"],
                        train_clips=["B"],
                        held_out_cameras=["camA"],
                    )
                }
            }
        },
    )
    index = {"A": {"camera": "camA"}, "B": {"camera": "camB"}}

    def check(clips, fit):
        return runner._camera_split("candidate", "fold", clips, fit, index)

    assert check(["A"], ["B"])["fit_clips"] == ["B"]
    with pytest.raises(ValueError, match="scoring"):
        check(["B"], [])
    with pytest.raises(ValueError, match="training"):
        check(["A"], ["A"])
    index["B"]["camera"] = "camA"
    with pytest.raises(ValueError, match="conflicts"):
        check(["A"], ["B"])


def test_publication_failure_retry_verify_and_no_overwrite(tmp_path, monkeypatch):
    from pipeline.common import digest

    media, timeline = tmp_path / "video", tmp_path / "timeline"
    media.write_bytes(b"rgb")
    timeline.write_bytes(b"pts")
    catalog = tmp_path / "train.json"
    clip = dict(
        id="A",
        dataset="meva",
        split="development",
        camera="cam",
        date="day",
        frames=3,
        media=str(media),
        timeline=str(timeline),
        media_sha256=digest(media),
        timeline_sha256=digest(timeline),
    )
    catalog.write_text("{}")
    monkeypatch.setattr(runner, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(runner, "_training_catalog", lambda: (catalog, {"A": clip}))

    def freeze(tag):
        return runner.freeze(tag, "wiring", ["A"], 3, 4, 128, {}, [])

    with pytest.raises(ValueError):
        freeze("../outside")
    freeze("r1")
    with pytest.raises(FileExistsError):
        freeze("r1")
    monkeypatch.setattr(runner, "_samples", lambda *args: (sample(i) for i in range(2)))
    with pytest.raises(ValueError, match="Truncated"):
        runner.run("r1")
    run_dir = runner.RUNS / "r1" / "replay"
    assert not run_dir.exists()
    monkeypatch.setattr(runner, "_samples", lambda *args: (sample(i) for i in range(3)))
    got = runner.run("r1")
    assert got == runner.verify("r1")
    assert got["kind"] == "wiring_only" and got["transitions"] == 2
    assert got["summed_conditional_bits"] == {"uniform_a": 8.0, "uniform_b": 8.0}
    with pytest.raises(FileExistsError):
        runner.run("r1")
    data = run_dir / "decisions.jsonl"
    data.write_text(data.read_text() + "\n")
    with pytest.raises(ValueError, match="digest mismatch"):
        runner.verify("r1")
