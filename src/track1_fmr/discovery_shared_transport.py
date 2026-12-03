"""Single-clip coupled transport using the component that nominated each patch pair."""

from copy import deepcopy

from track1_fmr.discovery_replay import Frame
from track1_fmr.discovery_transport import TransportArm, TransportNominator


class _ExactParentArm(TransportArm):
    def _causal_blob_for_probe(self, probe, components):
        # Every probe comes directly from this frame's native-coordinate nominator.
        return self.parents[probe.probe_id]


class SharedTransport:
    """Consume contiguous frames; display index zero starts a fresh clip."""

    def __init__(self, params):
        self.params = deepcopy(params)
        self.nominator = TransportNominator(self.params)
        self.arm = _ExactParentArm("coupled", self.params)
        self.arm.scene = self.nominator.scene

    def __call__(self, frame: Frame):
        if frame.index == 0 and self.nominator.scene.last_index >= 0:
            self.__init__(self.params)
        if frame.index != self.nominator.scene.last_index + 1:
            raise ValueError(
                "Shared transport requires contiguous display indices from zero"
            )
        probes = self.nominator(frame)
        self.arm.parents = (
            {b["probe_id"]: b for b in self.nominator.scene.last_components}
            if probes
            else {}
        )
        # TransportArm.update reuses last_components when last_index == frame.index.
        return probes, self.arm(frame, probes)
