"""Evaluate hidden directed crossing counts on the same evidence for every method.

The camera partition and each gate's observation status must be fixed before
reviewing its withheld count. An observed gate with no events reports zero.
An unobserved gate supplies no count. Each predictor is a stateless function
of one window. Hidden counts are supplied separately, after predictions commit.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Protocol


def _name(value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty identifier")


def _integer(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative integer")


def _direction(value: int) -> None:
    if type(value) is not int or value not in (-1, 1):
        raise ValueError("Gate direction must be +1 or -1")


@dataclass(frozen=True, slots=True)
class Gate:
    gate_id: str
    from_cell: str
    to_cell: str

    def __post_init__(self):
        for value in (self.gate_id, self.from_cell, self.to_cell):
            _name(value)
        if self.from_cell == self.to_cell:
            raise ValueError("A gate must connect distinct cells")


@dataclass(frozen=True, slots=True)
class Crossing:
    frame: int
    gate_id: str
    direction: int

    def __post_init__(self):
        _integer(self.frame)
        _name(self.gate_id)
        _direction(self.direction)


@dataclass(frozen=True, slots=True)
class CrossingQuery:
    """Count crossings in one direction in [start_frame, stop_frame)."""

    clip_id: str
    start_frame: int
    stop_frame: int
    gate_id: str
    direction: int

    def __post_init__(self):
        _name(self.clip_id)
        _name(self.gate_id)
        _integer(self.start_frame)
        _integer(self.stop_frame)
        if self.start_frame >= self.stop_frame:
            raise ValueError("Expected a nonempty half-open frame interval")
        _direction(self.direction)


@dataclass(frozen=True, slots=True)
class GateWindow:
    query: CrossingQuery
    gates: tuple[Gate, ...]
    observed_gates: tuple[str, ...]
    crossings: tuple[Crossing, ...]

    def __post_init__(self):
        # Make the outer collections immutable as annotated, including inputs
        # supplied as lists by a file adapter.
        for field in ("gates", "observed_gates", "crossings"):
            value = getattr(self, field)
            if isinstance(value, str):
                raise ValueError(f"Expected a collection for {field}")
            object.__setattr__(self, field, tuple(value))
        gate_ids = {g.gate_id for g in self.gates}
        observed = set(self.observed_gates)
        if len(gate_ids) != len(self.gates) or self.query.gate_id not in gate_ids:
            raise ValueError("Expected unique gates including the query gate")
        if len(observed) != len(self.observed_gates) or not observed <= gate_ids:
            raise ValueError("Observed gates must be unique and known")
        if self.query.gate_id in observed:
            raise ValueError("The entire queried gate must be withheld")
        previous = self.query.start_frame
        for crossing in self.crossings:
            if crossing.gate_id not in observed:
                raise ValueError("Crossing supplied for an unobserved gate")
            if not previous <= crossing.frame < self.query.stop_frame:
                raise ValueError(
                    "Crossings must be chronological and within the window"
                )
            previous = crossing.frame


@dataclass(frozen=True, slots=True)
class CountBounds:
    """Inclusive directed-count bounds. None means no finite upper bound."""

    lower: int
    upper: int | None

    def __post_init__(self):
        _integer(self.lower)
        if self.upper is not None:
            _integer(self.upper)
            if self.upper < self.lower:
                raise ValueError("Upper count bound is below lower bound")


class CrossingPredictor(Protocol):
    def __call__(self, window: GateWindow, /) -> CountBounds: ...


@dataclass(frozen=True, slots=True)
class CrossingRun:
    queries: tuple[CrossingQuery, ...]
    by_method: tuple[tuple[str, tuple[CountBounds, ...]], ...]


def commit_crossing_predictions(
    windows: Iterable[GateWindow], predictors: Mapping[str, CrossingPredictor]
) -> CrossingRun:
    """Run all methods on identical windows, without accessing oracle counts."""
    cases = tuple(windows)
    queries = tuple(case.query for case in cases)
    if not cases or len(set(queries)) != len(queries) or not predictors:
        raise ValueError("Expected unique nonempty queries and at least one method")
    by_method = []
    for method, predict in predictors.items():
        _name(method)
        bounds = tuple(predict(case) for case in cases)
        if any(not isinstance(item, CountBounds) for item in bounds):
            raise TypeError("Predictor must return CountBounds for every query")
        by_method.append((method, bounds))
    return CrossingRun(queries, tuple(by_method))


@dataclass(frozen=True, slots=True)
class CrossingScore:
    queries: int
    coverage: float
    unbounded: int
    mean_finite_width: float | None
    correct_singletons: int


def score_crossing_predictions(
    run: CrossingRun, truth: Mapping[CrossingQuery, int]
) -> dict[str, CrossingScore]:
    """Score precommitted bounds, including failures and unbounded answers."""
    if set(truth) != set(run.queries):
        raise ValueError("Oracle query keys must exactly match the committed run")
    counts = tuple(truth[q] for q in run.queries)
    for value in counts:
        _integer(value)
    scores = {}
    for method, bounds in run.by_method:
        covered = singletons = 0
        widths = []
        for b, count in zip(bounds, counts, strict=True):
            covered += b.lower <= count and (b.upper is None or count <= b.upper)
            singletons += b.lower == b.upper == count
            if b.upper is not None:
                widths.append(b.upper - b.lower)
        scores[method] = CrossingScore(
            queries=len(counts),
            coverage=covered / len(counts),
            unbounded=len(counts) - len(widths),
            mean_finite_width=sum(widths) / len(widths) if widths else None,
            correct_singletons=singletons,
        )
    return scores
