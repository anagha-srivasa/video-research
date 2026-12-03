"""Native geometry and clip-local observation contracts for the causal physics experiment.

Positions use native pixel-edge coordinates, x right and y down. Pixel [j, i] in
an RGB array has center (i + 0.5, j + 0.5). Rectangles are integer half-open
XYXY. Time indices are zero-based display ordinals inside the current clip.
"""

from dataclasses import dataclass
from math import hypot, isclose, isfinite
from numbers import Real
from typing import Literal

from track1_fmr.discovery_replay import Box, Probe, checked_box_area


Vector = tuple[float, float]
Sampling = Literal["point_stride", "block_mean"]
Observability = Literal["unsupported", "normal_only", "full_2d", "ambiguous"]
Owner = Literal["parent", "background", "mixed", "other", "unknown"]
Visibility = Literal["visible", "occluded", "unknown"]


def _ordinal(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative integer display ordinal or count")


def _real(value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError("Expected a finite real number")


def _fraction(value: float) -> None:
    _real(value)
    if not 0 <= value <= 1:
        raise ValueError("Expected a fraction in [0, 1]")


def _pair(value: Vector) -> None:
    if type(value) is not tuple or len(value) != 2:
        raise ValueError("Expected an immutable pair of components")
    for item in value:
        _real(item)


def _dimensions(native_wh: tuple[int, int]) -> None:
    if (
        type(native_wh) is not tuple
        or len(native_wh) != 2
        or any(type(n) is not int or n < 1 for n in native_wh)
    ):
        raise ValueError("Expected positive integer native width and height")


@dataclass(frozen=True, slots=True)
class NativeLattice:
    """Origin-aligned grid; the last right/bottom cells can be smaller than stride."""

    native_wh: tuple[int, int]
    stride: int
    sampling: Sampling

    def __post_init__(self):
        _dimensions(self.native_wh)
        if type(self.stride) is not int or self.stride < 1:
            raise ValueError("Stride must be a positive integer")
        if self.sampling not in ("point_stride", "block_mean"):
            raise ValueError("Unknown grid sampling convention")

    @property
    def grid_wh(self) -> tuple[int, int]:
        w, h = self.native_wh
        return (w - 1) // self.stride + 1, (h - 1) // self.stride + 1

    def cell_bounds(self, gx: int, gy: int) -> Box:
        """Native ownership tile of a grid index, including the partial last tile."""
        gw, gh = self.grid_wh
        if (
            type(gx) is not int
            or type(gy) is not int
            or not (0 <= gx < gw and 0 <= gy < gh)
        ):
            raise ValueError("Grid index outside lattice")
        x, y = gx * self.stride, gy * self.stride
        w, h = self.native_wh
        return x, y, min(x + self.stride, w), min(y + self.stride, h)

    def sample_center(self, gx: int, gy: int) -> Vector:
        """Actual point location or centroid of the block of averaged pixels."""
        x0, y0, x1, y1 = self.cell_bounds(gx, gy)
        if self.sampling == "point_stride":
            return x0 + 0.5, y0 + 0.5
        return (x0 + x1) / 2, (y0 + y1) / 2

    def cell_at(self, x: float, y: float) -> tuple[int, int]:
        """Grid cell containing a native pixel-edge position; right/bottom are exclusive."""
        _pair((x, y))
        w, h = self.native_wh
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError("Native position outside lattice")
        return int(x // self.stride), int(y // self.stride)


@dataclass(frozen=True, slots=True)
class MotionDiagnostics:
    """Optional measured statistics for the actual estimating patch and interval.

    Tensor eigenvalues are descending, from a weighted mean of outer products
    of native luma gradients (luma levels squared per native pixel squared).
    The competing displacement lies outside the winning basin, defined by the
    experiment. Both residual MSEs use identical pixels, weights and native
    luma units squared. Equal MSEs preserve tied alternatives.
    """

    tensor_eigenvalues: Vector | None = None
    best_mse: float | None = None
    competitor_mse: float | None = None
    competitor_displacement_xy_px: Vector | None = None

    def __post_init__(self):
        if self.tensor_eigenvalues is not None:
            _pair(self.tensor_eigenvalues)
            hi, lo = self.tensor_eigenvalues
            if not hi >= lo >= 0:
                raise ValueError("Expected descending nonnegative tensor eigenvalues")
        if self.best_mse is not None:
            _real(self.best_mse)
            if self.best_mse < 0:
                raise ValueError("Negative best-match MSE")
        if (self.competitor_mse is None) != (
            self.competitor_displacement_xy_px is None
        ):
            raise ValueError("A competing match needs both a displacement and an MSE")
        if self.competitor_mse is not None:
            _real(self.competitor_mse)
            _pair(self.competitor_displacement_xy_px)
            if self.best_mse is None or self.competitor_mse < self.best_mse:
                raise ValueError(
                    "Competing MSE requires a winning MSE no greater than it"
                )


@dataclass(frozen=True, slots=True)
class MotionEvidence:
    """Measured displacement in native pixels over source_index to observed_index.

    A normal measurement supplies only the scalar projection onto its unit
    normal. Its tangent is unobserved. Ambiguity records competing solutions.
    A first-frame unsupported measurement can omit the earlier display index.
    """

    kind: Observability
    source_index: int | None
    observed_index: int
    normal_xy: Vector | None = None
    normal_displacement_px: float | None = None
    displacement_xy_px: Vector | None = None
    diagnostics: MotionDiagnostics | None = None

    def __post_init__(self):
        _ordinal(self.observed_index)
        if self.source_index is None:
            if self.kind != "unsupported":
                raise ValueError("A motion comparison requires an earlier source frame")
        else:
            _ordinal(self.source_index)
            if self.source_index >= self.observed_index:
                raise ValueError("Motion source must precede the observation")
        if self.diagnostics is not None and not isinstance(
            self.diagnostics, MotionDiagnostics
        ):
            raise ValueError("Expected immutable motion diagnostics")
        normal = self.kind == "normal_only"
        if self.kind not in ("normal_only", "full_2d", "ambiguous", "unsupported"):
            raise ValueError("Unknown motion observability")
        if (
            (self.normal_xy is not None) != normal
            or (self.normal_displacement_px is not None) != normal
            or (self.displacement_xy_px is not None) != (self.kind == "full_2d")
        ):
            raise ValueError("Motion components disagree with observability")
        if normal:
            _pair(self.normal_xy)
            _real(self.normal_displacement_px)
            if not isclose(hypot(*self.normal_xy), 1.0, abs_tol=1e-6):
                raise ValueError("Expected a unit image-plane normal")
        if self.displacement_xy_px is not None:
            _pair(self.displacement_xy_px)


@dataclass(frozen=True, slots=True)
class BackgroundSupport:
    """History attached to this source support; fraction is trusted area now.

    clean_observations counts distinct display ordinals with a trusted update
    during the lifetime of this bank record. Zero current supported area can
    coexist with earlier history. Reset the record when the bank is reset.
    """

    clean_observations: int
    last_clean_index: int | None
    known_fraction: float

    def __post_init__(self):
        _ordinal(self.clean_observations)
        _fraction(self.known_fraction)
        if self.last_clean_index is None:
            if self.clean_observations or self.known_fraction:
                raise ValueError(
                    "Empty clean history has zero observations and supported area"
                )
        else:
            _ordinal(self.last_clean_index)
            if not 1 <= self.clean_observations <= self.last_clean_index + 1:
                raise ValueError(
                    "Clean count exceeds distinct available ordinals or is zero"
                )

    def record_clean(self, index: int, known_fraction: float) -> "BackgroundSupport":
        """Advance exactly once for a trusted update; the estimator supplies area coverage."""
        _ordinal(index)
        if self.last_clean_index is not None and index <= self.last_clean_index:
            raise ValueError("Clean updates require strictly increasing ordinals")
        return BackgroundSupport(self.clean_observations + 1, index, known_fraction)


@dataclass(frozen=True, slots=True)
class SurfaceEvidence:
    """Visible ownership at t plus optional forecast fractions for t+1.

    The parent is the exact nominated component. Source and destination are
    the fixed scored rectangles. The source can trail the parent while the
    destination lies beyond its current box. Source reveal is the fraction of
    that source patch forecast to change from parent to visible background;
    destination coverage is the forecast visible parent fraction over the
    destination patch. None indicates unavailable. Donor visibility refers
    to the foreground donor for that destination prediction at time t.
    """

    parent_id: str
    observed_index: int
    probe: Probe
    parent_xyxy: Box
    source_owner: Owner
    destination_owner: Owner
    background: BackgroundSupport
    donor_visibility: Visibility = "unknown"
    predicted_source_reveal: float | None = None
    predicted_destination_coverage: float | None = None

    def __post_init__(self):
        _ordinal(self.observed_index)
        if not isinstance(self.parent_id, str) or not self.parent_id.strip():
            raise ValueError("Expected the nominated parent identity")
        if (
            not isinstance(self.probe, Probe)
            or not isinstance(self.probe.probe_id, str)
            or not self.probe.probe_id.strip()
        ):
            raise ValueError("Expected an identified native probe")
        for box in (
            self.parent_xyxy,
            self.probe.source_xyxy,
            self.probe.destination_xyxy,
        ):
            if type(box) is not tuple or len(box) != 4:
                raise ValueError("Expected immutable native XYXY bounds")
            checked_box_area(box, box[2], box[3])
        a, b = self.probe.source_xyxy, self.probe.destination_xyxy
        if max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3]):
            raise ValueError("Probe rectangles must be disjoint")
        for owner in (self.source_owner, self.destination_owner):
            if owner not in ("parent", "background", "mixed", "other", "unknown"):
                raise ValueError("Unknown surface ownership")
        if self.donor_visibility not in ("visible", "occluded", "unknown"):
            raise ValueError("Unknown donor visibility")
        if not isinstance(self.background, BackgroundSupport):
            raise ValueError("Expected an immutable background-support record")
        if (
            self.background.last_clean_index is not None
            and self.background.last_clean_index > self.observed_index
        ):
            raise ValueError("Background update is later than the observation")
        for fraction in (
            self.predicted_source_reveal,
            self.predicted_destination_coverage,
        ):
            if fraction is not None:
                _fraction(fraction)

    def validate_for(
        self, frame_index: int, native_wh: tuple[int, int], probe: Probe
    ) -> None:
        """Bind the record to the publishing frame and exact common scored support."""
        _ordinal(frame_index)
        _dimensions(native_wh)
        if self.observed_index != frame_index or self.probe != probe:
            raise ValueError(
                "Surface observation and committed probe differ in time or support"
            )
        for box in (self.parent_xyxy, probe.source_xyxy, probe.destination_xyxy):
            checked_box_area(box, *native_wh)
