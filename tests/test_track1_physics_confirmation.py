from copy import deepcopy

import pytest

from track1_fmr.physics_confirmation import replay_confirmation_clip


BOX = [2, 2, 11, 11]


def rows(frames, *, first=(0,), clip="c"):
    data = []
    for i, boxes in enumerate(frames):
        arms = {
            "transport": {"boxes_xyxy": boxes, "births": []},
            "mog2": {"boxes_xyxy": [], "births": []},
        }
        if i in first:
            arms["transport"]["births"] = [
                {"id": str(first.index(i)), "box_xyxy": boxes[0]}
            ]
        data.append(
            dict(
                clip_id=clip,
                camera="g",
                native_wh=[48, 48],
                nominal_fps=[30, 1],
                frame_index=i,
                time_seconds=i / 30,
                arms=arms,
            )
        )
    return data


def replay(data, *, clip="c", count=None):
    return list(
        replay_confirmation_clip(
            data,
            clip_id=clip,
            camera="g",
            native_wh=(48, 48),
            nominal_fps=(30, 1),
            frame_count=len(data) if count is None else count,
        )
    )


def test_confirmation_at_second_measurement_only_and_clip_reset():
    raw = rows([[BOX], [], [[3, 2, 12, 11]], [BOX]])
    before = deepcopy(raw)
    result = replay(raw)
    assert raw == before
    assert [len(r["confirmations"]["transport"]) for r in result] == [0, 0, 1, 0]
    assert all(r["confirmations"]["mog2"] == [] for r in result)
    assert result[2]["time_seconds"] == 2 / 30
    confirmation = result[2]["confirmations"]["transport"][0]
    assert confirmation["id"] == "0" and confirmation["first_observed_index"] == 0
    assert confirmation["box_xyxy"] == (2, 2, 12, 11)
    assert replay(raw[:3]) == result[:3]
    assert (
        replay(rows([[BOX], [BOX]], clip="other"), clip="other")[1]["confirmations"][
            "transport"
        ][0]["id"]
        == "0"
    )


def test_missed_deadline_and_new_track_after_expiry():
    raw = rows([[BOX], [], [], [BOX], [BOX]] + [[]] * 6 + [[BOX], [BOX]], first=(0, 11))
    declarations = [
        (r["frame_index"], d)
        for r in replay(raw)
        for d in r["confirmations"]["transport"]
    ]
    assert declarations == [
        (12, dict(id="1", first_observed_index=11, box_xyxy=tuple(BOX)))
    ]


def test_reject_wrong_timing_geometry_source_and_partial_coverage():
    data = rows([[BOX], [BOX]])
    with pytest.raises(ValueError, match="Incomplete"):
        replay(data[:1], count=2)
    for field, invalid in (
        ("frame_index", 2),
        ("camera", "new"),
        ("clip_id", "bad"),
        ("native_wh", [128, 48]),
        ("time_seconds", 0.5),
    ):
        broken = deepcopy(data)
        broken[1][field] = invalid
        with pytest.raises(ValueError, match="contiguous"):
            replay(broken)
    data[0]["arms"]["transport"]["births"][0]["id"] = "1"
    with pytest.raises(ValueError, match="diverged"):
        replay(data)
