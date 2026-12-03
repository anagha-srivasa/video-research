import numpy as np
import pytest

from track1_fmr.proposal_compare import _budget, compare_clip


def test_common_native_area_and_count_budget():
    ranked = [(0, 0, 20, 20), (1.2, 2.8, 8.3, 9.4), (10, 10, 18, 18),
              (18, 18, 20, 20)]
    assert _budget(ranked, (20, 20), 2) == ([(1, 2, 9, 10), (18, 18, 20, 20)], 68)
    assert _budget(ranked, (20, 20), 1) == ([(1, 2, 9, 10)], 64)


def _sequence(clip_id, stop):
    samples = []
    for index in range(stop):
        rgb = np.full((96, 128, 3), 20, dtype=np.uint8)
        if index >= 5:
            x = 10 + (index - 5) * 3
            rgb[30:54, x:x+24] = 180
        samples.append(dict(clip_id=clip_id, display_index=index, new_clip=index == 0,
                            rgb=rgb, time_seconds=index / 30))
    return samples


def _compare(samples, stop):
    clip = dict(id="a", camera="G", native_wh=[128, 96], nominal_fps=[30, 1])
    return list(compare_clip(samples, clip, stop, max_boxes=2, max_patch_pixels=8192, params={}))


def test_decisions_prefix_invariant_births_once_per_id_and_clip_reset():
    samples = _sequence("a", 32)
    rows = [row for row, _ in _compare(samples, 32)]
    assert [row for row, _ in _compare(samples[:12], 12)] == rows[:12]
    for arm in ("transport", "mog2"):
        births = [b["id"] for row in rows for b in row["arms"][arm]["births"]]
        assert births and len(births) == len(set(births))
        assert len(births) < sum(len(r["arms"][arm]["boxes_xyxy"]) for r in rows)
        assert all(r["arms"][arm]["box_pixels"] <= 128 * 96 // 4 for r in rows)
    with pytest.raises(ValueError, match="Truncated"):
        _compare(samples, 33)
    with pytest.raises(ValueError, match="blind"):
        _compare([dict(samples[0], targets={})], 1)
