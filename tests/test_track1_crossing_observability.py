import pytest

from track1_fmr.crossing_observability import (
    CountBounds,
    Crossing,
    CrossingQuery,
    Gate,
    GateWindow,
    commit_crossing_predictions,
    score_crossing_predictions,
)

GATES = (Gate("entry", "outside", "hall"), Gate("back", "hall", "rear"))
QUERY = CrossingQuery("dev", 5, 10, "back", 1)


def test_ambiguous_worlds_share_observations():
    # One entered. The same visible event permits either staying or leaving.
    win = GateWindow(QUERY, GATES, ("entry",), (Crossing(6, "entry", 1),))
    result = commit_crossing_predictions(
        [win],
        {
            "stay": lambda w: CountBounds(0, 0),
            "ambiguous": lambda w: CountBounds(0, 1),
            "unknown": lambda w: CountBounds(0, None),
        },
    )
    for hidden in (0, 1):
        scores = score_crossing_predictions(result, {QUERY: hidden})
        assert (
            scores["ambiguous"].coverage == 1
            and scores["ambiguous"].mean_finite_width == 1
        )
        assert (
            scores["unknown"].unbounded == 1
            and scores["unknown"].mean_finite_width is None
        )
        assert scores["stay"].correct_singletons == (hidden == 0)
    with pytest.raises(ValueError, match="Oracle"):
        score_crossing_predictions(result, {})


@pytest.mark.parametrize(
    "gates, events",
    [
        (("entry", "back"), ()),
        (("entry",), (Crossing(7, "back", -1),)),
        (("entry",), (Crossing(10, "entry", 1),)),
    ],
)
def test_reject_oracle_leak_and_future(gates, events):
    with pytest.raises(ValueError):
        GateWindow(QUERY, GATES, gates, events)
