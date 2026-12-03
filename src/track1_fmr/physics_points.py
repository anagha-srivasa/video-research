"""Causal material-point forecast interface and offline descriptive scores.

All coordinates are native pixels (integer pixel centres) and boxes are half-open.
A query ID identifies one withheld feature within its clip. History contains only
observed peer features. The upstream extractor must exclude the target's support
before fitting, including any receptive-field halo and across its whole history.
Only the target's known point at the forecast origin is given to the forecaster.

Independent reference construction, review, source-hash binding and scientific
promotion remain separate steps. These in-memory records support synthetic wiring
tests and downstream joins to a frozen reference inventory.
"""

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from math import dist, hypot, isfinite

from track1_fmr.discovery_replay import Box, checked_box_area


HORIZONS = (1, 5)  # display frames
XY = tuple[float, float]
PointKey = tuple[str, int, str, int]  # clip, origin ordinal, query ID, horizon


def _name(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty identifier")


def _index(value):
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative display ordinal")


def _finite(value):
    return type(value) in (float, int) and isfinite(value)


def _point(xy):
    if type(xy) is not tuple or len(xy) != 2 or not all(_finite(v) for v in xy):
        raise ValueError("Expected two finite native coordinates")


def _inside(xy, box):
    return box[0] <= xy[0] < box[2] and box[1] <= xy[1] < box[3]


@dataclass(frozen=True, slots=True)
class PeerObservation:
    feature_id: str
    xy: XY
    support_xyxy: Box


@dataclass(frozen=True, slots=True)
class PeerFrame:
    index: int
    excluded_xyxy: Box  # Causal target exclusion envelope at this historical frame.
    peers: tuple[PeerObservation, ...]


@dataclass(frozen=True, slots=True)
class PointQuery:
    clip_id: str
    camera: str
    origin_index: int
    query_id: str
    native_wh: tuple[int, int]
    nominal_fps: float
    origin_xy: XY | None  # None explicitly retains a missed initialization.
    history: tuple[PeerFrame, ...] = ()

    def __post_init__(self):
        for name in (self.clip_id, self.camera, self.query_id):
            _name(name)
        _index(self.origin_index)
        if (
            type(self.native_wh) is not tuple
            or len(self.native_wh) != 2
            or any(type(v) is not int or v <= 0 for v in self.native_wh)
            or not _finite(self.nominal_fps)
            or self.nominal_fps <= 0
        ):
            raise ValueError("Invalid native dimensions or nominal cadence")
        if type(self.history) is not tuple:
            raise ValueError("Use immutable history")
        if self.origin_xy is None and self.history:
            raise ValueError(
                "A missed initialization cannot have a fitted target history"
            )
        w, h = self.native_wh
        if self.origin_xy is not None:
            _point(self.origin_xy)
            if not _inside(self.origin_xy, (0, 0, w, h)):
                raise ValueError("Origin point outside native image")
        previous = -1
        for frame in self.history:
            if type(frame) is not PeerFrame or type(frame.peers) is not tuple:
                raise ValueError("Expected an immutable peer frame")
            _index(frame.index)
            if not previous < frame.index <= self.origin_index:
                raise ValueError("Peer history must be ordered through the origin")
            previous = frame.index
            mask = frame.excluded_xyxy
            checked_box_area(mask, w, h)
            if frame.index == self.origin_index and not _inside(self.origin_xy, mask):
                raise ValueError("Origin exclusion envelope must contain the query")
            seen = set()
            for peer in frame.peers:
                if type(peer) is not PeerObservation:
                    raise ValueError("Expected an observed peer feature")
                _name(peer.feature_id)
                if peer.feature_id == self.query_id or peer.feature_id in seen:
                    raise ValueError(
                        "Target feature or duplicate peer supplied for fitting"
                    )
                seen.add(peer.feature_id)
                _point(peer.xy)
                box = peer.support_xyxy
                checked_box_area(box, w, h)
                if not _inside(peer.xy, box):
                    raise ValueError("Peer point outside its measurement support")
                if (
                    box[0] < mask[2]
                    and mask[0] < box[2]
                    and box[1] < mask[3]
                    and mask[1] < box[3]
                ):
                    raise ValueError("Peer support overlaps withheld target envelope")


@dataclass(frozen=True, slots=True)
class PointEstimate:
    visibility: str  # visible, occluded, out_of_frame or abstained
    xy: XY | None = None


@dataclass(frozen=True, slots=True)
class PointReference:
    visibility: str  # visible, occluded, out_of_frame, unresolved or outside_clip
    xy: XY | None = None
    moving: bool | None = None  # Independent reference stratum; unknown is retained.


def _validate_state(state, wh):
    prediction = type(state) is PointEstimate
    allowed = {"visible", "occluded", "out_of_frame"}
    allowed.update(("abstained",) if prediction else ("unresolved", "outside_clip"))
    if state.visibility not in allowed:
        raise ValueError("Invalid point visibility state")
    if state.xy is None:
        if state.visibility == "visible":
            raise ValueError("Visible state requires native coordinates")
    else:
        _point(state.xy)
        if state.visibility not in ("visible", "occluded", "out_of_frame"):
            raise ValueError("Unscorable state cannot carry a position")
        if not prediction and state.visibility != "visible":
            raise ValueError("Only visible references have observed coordinates")
        inside = _inside(state.xy, (0, 0, *wh))
        if inside == (state.visibility == "out_of_frame"):
            raise ValueError("Native coordinates disagree with visibility")
    if not prediction and state.moving is not None and type(state.moving) is not bool:
        raise ValueError("Motion stratum must be independently known or unknown")


PointMethod = Callable[[PointQuery], Mapping[int, PointEstimate]]


@dataclass(frozen=True, slots=True)
class PointDecision:
    key: PointKey
    camera: str
    native_wh: tuple[int, int]
    initialized: bool
    estimates: tuple[tuple[str, PointEstimate], ...]


def commit_point_forecasts(
    queries: Iterable[PointQuery], methods: Mapping[str, PointMethod]
) -> tuple[PointDecision, ...]:
    """Call each pure prefix-only method once per initialized origin for both horizons."""
    if not methods:
        raise ValueError("Supply at least one point method")
    for name in methods:
        _name(name)
    decisions = []
    seen = set()
    clips = {}
    for q in queries:
        if type(q) is not PointQuery:
            raise ValueError("Expected a point query")
        origin = (q.clip_id, q.origin_index, q.query_id)
        if origin in seen:
            raise ValueError("Duplicate origin")
        seen.add(origin)
        meta = (q.camera, q.native_wh, q.nominal_fps)
        if clips.setdefault(q.clip_id, meta) != meta:
            raise ValueError("Clip metadata changed")
        estimates = {h: [] for h in HORIZONS}
        for name, method in methods.items():
            pred = (
                method(q)
                if q.origin_xy is not None
                else dict.fromkeys(HORIZONS, PointEstimate("abstained"))
            )
            if set(pred) != set(HORIZONS) or any(type(h) is not int for h in pred):
                raise ValueError("Each method must return both fixed horizons")
            for h in HORIZONS:
                value = pred[h]
                if type(value) is not PointEstimate:
                    raise ValueError("Expected an immutable point estimate")
                _validate_state(value, q.native_wh)
                estimates[h].append((name, value))
        for h in HORIZONS:
            decisions.append(
                PointDecision(
                    (*origin, h),
                    q.camera,
                    q.native_wh,
                    q.origin_xy is not None,
                    tuple(estimates[h]),
                )
            )
    if not decisions:
        raise ValueError("Empty point query roster")
    return tuple(decisions)


def score_point_forecasts(
    decisions, references: Mapping[PointKey, PointReference], *, reference_source: str
):
    """Paired endpoint error on visible references plus explicit coverage and visibility counts.

    reference_source identifies the externally audited reference artifact or synthetic
    fixture. Omitted keys are errors; unresolved judgments and clip-end censoring have
    explicit records. This function supplies descriptive results, without promotion.
    """
    _name(reference_source)
    rows = tuple(decisions)
    keys = {row.key for row in rows}
    if not rows or len(keys) != len(rows) or keys != set(references):
        raise ValueError("Reference and decision rosters must match one-to-one")
    groups = defaultdict(list)
    for row in rows:
        ref = references[row.key]
        if type(ref) is not PointReference:
            raise ValueError("Expected an independently sourced point reference")
        _validate_state(ref, row.native_wh)
        stratum = {True: "moving", False: "stationary", None: "unknown_motion"}[
            ref.moving
        ]
        for camera in (None, row.camera):
            for group in ("all", stratum):
                groups[camera, row.key[-1], group].append((row, ref))
    result = []
    for (camera, horizon, stratum), items in groups.items():
        scored = {}
        for method, _ in items[0][0].estimates:
            supported = visibility_calls = visibility_correct = 0
            error = normalized = 0.0
            common = 0
            for row, ref in items:
                predictions = dict(row.estimates)
                pred = predictions[method]
                observable = ref.visibility in ("visible", "occluded", "out_of_frame")
                if row.initialized and observable and pred.visibility != "abstained":
                    visibility_calls += 1
                    visibility_correct += pred.visibility == ref.visibility
                if ref.visibility == "visible" and pred.xy is not None:
                    supported += 1
                    if all(p.xy is not None for p in predictions.values()):
                        e = dist(pred.xy, ref.xy)
                        common += 1
                        error += e
                        normalized += e / hypot(*row.native_wh)
            scored[method] = dict(
                issued_visibility=visibility_calls,
                correct_visibility=visibility_correct,
                projected_on_visible=supported,
                common_projected_on_visible=common,
                mean_common_epe_px=error / common if common else None,
                mean_common_epe_diagonal=normalized / common if common else None,
            )
        refs = [r.visibility for _, r in items]
        result.append(
            dict(
                camera=camera,
                horizon=horizon,
                stratum=stratum,
                eligible=len(items),
                missed_initializations=sum(not row.initialized for row, _ in items),
                references={
                    v: refs.count(v)
                    for v in (
                        "visible",
                        "occluded",
                        "out_of_frame",
                        "unresolved",
                        "outside_clip",
                    )
                },
                methods=scored,
            )
        )
    return dict(reference_source=reference_source, groups=result)
