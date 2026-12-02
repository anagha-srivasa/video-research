import pytest
from track1_fmr.discovery_births import ReviewedBirth, score_birth_window


def score(births, calls, **opts):
    rows = [
        dict(
            clip_id="A",
            forecast_index=i,
            probes=[
                dict(
                    probe_id=str(j),
                    arms={"new": {"birth_xyxy": b}, "quiet": {"birth_xyxy": None}},
                )
                for j, b in enumerate(c)
            ],
        )
        for i, c in enumerate(calls)
    ]
    params = dict(
        clip_id="A",
        start=0,
        stop=len(rows),
        native_wh=(4, 3),
        fps=10,
        roles=("new", "quiet"),
        max_delay_frames=2,
        min_iou=0.5,
        exhaustive=True,
    )
    return score_birth_window(rows, births=births, **(params | opts))


def test_paired_reference_scoring_and_quiet_time():
    box = (0, 0, 2, 2)
    ref = ReviewedBirth(0, (box, box))
    s = score([ref], [[], [box, box]])
    assert s["new"]["hits"] == 1 and s["new"]["false_births"] == 1
    assert s["new"]["delay_seconds"] == [0.1] and s["new"]["precision"] == 0.5
    assert s["quiet"]["missed"] == 1 and s["quiet"]["precision"] is None
    assert score([], [[box]])["new"]["false_births_per_hour"] == 36000
    with pytest.raises(ValueError, match="exhaustively"):
        score([], [[]], exhaustive=False)
    with pytest.raises(ValueError, match="coverage"):
        score([], [[]], stop=2)
