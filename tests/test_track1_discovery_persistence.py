from collections import Counter
from math import log2

import numpy as np
import pytest

from track1_fmr.discovery_persistence import (
    STAY,
    STRATA,
    TRANSPORT_ROLES,
    _local_gaussian,
    _replay,
    _score_clip,
    _summary,
    equal_stay_forecast,
    persistence,
)
from track1_fmr.discovery_replay import Frame, Forecast, Probe


def test_equal_stay_preserves_change_odds_and_charge():
    rgb = np.array([[[63, 63, 63], [64, 64, 64]]], dtype=np.uint8)
    probe = Probe("edge", (0, 0, 1, 1), (1, 0, 2, 1))
    base = persistence(Frame(0, 0, rgb), (probe,))["edge"]
    assert base.probabilities[1] == STAY
    assert sum(base.probabilities) == pytest.approx(1)
    original = Forecast(tuple(i / 136 for i in range(1, 17)), 2.5)
    adjusted = equal_stay_forecast(base, original)
    assert adjusted.cost_bits == 2.5
    assert sum(adjusted.probabilities) == pytest.approx(1)
    assert adjusted.probabilities[1] == STAY
    assert adjusted.probabilities[15] / adjusted.probabilities[0] == pytest.approx(16)


def _rows_and_outcomes():
    samples = []
    decisions = []
    outcomes = []
    for i, values in enumerate([(0, 1), (0, 1), (1, 1), (1, 2), (2, 3)]):
        rgb = np.repeat(
            (np.array(values, dtype=np.uint8) * 64)[None, :, None], 3, axis=2
        )
        samples.append(
            dict(
                clip_id="test",
                display_index=i,
                new_clip=i == 0,
                rgb=rgb,
                time_seconds=i,
            )
        )
        if i > 0:
            pred = dict(probabilities=[1 / 16] * 16, cost_bits=0.25, birth_xyxy=None)
            probe = dict(
                probe_id="p",
                source_xyxy=[0, 0, 1, 1],
                destination_xyxy=[1, 0, 2, 1],
                arms=dict.fromkeys(TRANSPORT_ROLES, pred),
            )
            decisions.append(
                dict(
                    clip_id="test",
                    forecast_index=i - 1,
                    forecast_seconds=i - 1,
                    probes=[probe],
                )
            )
            outcomes.append(
                dict(
                    clip_id="test",
                    target_index=i,
                    target_seconds=i,
                    outcomes=[["p", *values]],
                )
            )
    rows = _replay(
        samples,
        iter(decisions),
        clip={"id": "test", "stop": 5},
        max_pixels=2,
        sigma=10,
        eps=0.001,
        max_probes=1,
    )
    return rows, outcomes


def test_decoded_control_reconciles_all_strata_without_looking_ahead():
    rows, outcomes = _rows_and_outcomes()
    pooled = {s: Counter() for s in STRATA}
    camera = {s: Counter() for s in STRATA}
    _score_clip(rows, outcomes, pooled, camera)
    assert pooled == camera
    assert pooled["any_changed"]["probes"] == 3
    stay_bits = -log2(STAY)
    change_bits = -log2((1 - STAY) / 15)
    for stratum in (
        "unchanged",
        "source_only_changed",
        "destination_only_changed",
        "both_changed",
    ):
        row = _summary(pooled[stratum])
        assert row["probes"] == 1
        expected_bits = stay_bits if stratum == "unchanged" else change_bits
        assert row["bits_per_probe"]["persistence"] == pytest.approx(expected_bits)
        assert row["bits_per_probe"]["equal_stay_independent"] == pytest.approx(
            expected_bits + 0.25
        )
    assert _summary(pooled["all"])["bits_per_probe"]["persistence"] == pytest.approx(
        (stay_bits + 3 * change_bits) / 4
    )
    assert _summary(Counter())["bits_per_probe"]["persistence"] is None


def test_disagreement_with_saved_bin_fails_closed():
    rows, outcomes = _rows_and_outcomes()
    outcomes[0]["outcomes"][0][1] = 3
    with pytest.raises(ValueError, match="Decoded patch outcome"):
        _score_clip(
            rows,
            outcomes,
            {s: Counter() for s in STRATA},
            {s: Counter() for s in STRATA},
        )


def test_local_gaussian_favors_nudging_patch_across_nearest_bin_boundary():
    # The source is near the upper edge of bin zero and the destination is near bin one's center.
    frame = Frame(0, 0, np.array([[[63] * 3, [96] * 3]], dtype=np.uint8))
    probe = Probe("edge", (0, 0, 1, 1), (1, 0, 2, 1))
    base = persistence(frame, [probe])["edge"]
    raw = _local_gaussian(frame, probe, 10, 0.001)
    control = equal_stay_forecast(base, raw)
    assert control.probabilities[1] == STAY
    assert sum(control.probabilities) == pytest.approx(1)
    assert control.probabilities[5] > control.probabilities[2]
