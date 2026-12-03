import numpy as np
import pytest

from track1_fmr.discovery_replay import Frame
from track1_fmr.discovery_shared_transport import SharedTransport
from track1_fmr.discovery_transport import TransportArm, TransportNominator


def _frames():
    for i in range(18):
        rgb = np.full((80, 160, 3), 224, dtype=np.uint8)
        if i >= 5:
            x = 20 + 4 * (i - 5)
            rgb[32:48, x : x + 16] = 24
        yield Frame(i, i / 30, rgb)


def test_shared_consumer_equals_separate_full_extraction_with_exact_parent_binding():
    # Baseline runs two full independent scene updates, including on abstention frames.
    reference = TransportArm("coupled", {})
    reference._causal_blob_for_probe = lambda p, cs: next(
        c for c in cs if c["probe_id"] == p.probe_id
    )
    nominate = TransportNominator({})
    shared = SharedTransport({})
    seen = []
    for frame in _frames():
        probes = nominate(frame)
        reference.scene.update(frame)
        expected = probes, reference(frame, probes)
        actual = shared(frame)
        assert actual == expected
        assert shared.arm.scene is shared.nominator.scene
        seen.append(actual)
    assert seen[0] == ((), {})
    assert sum(len(p) for p, _ in seen) > 6
    assert [shared(frame) for frame in _frames()] == seen
    with pytest.raises(ValueError, match="contiguous"):
        shared(Frame(20, 20 / 30, frame.rgb))
