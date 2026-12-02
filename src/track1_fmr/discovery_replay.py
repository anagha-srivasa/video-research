"""Blind, single-clip, one-step predictive replay on fixed source/destination patches.

A joint outcome is 4 * source_bin + destination_bin. Each bin is the mean
native RGB patch luma quantized into four levels. A score is conditional on
the nominated support and is not a whole-frame codelength.
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from math import isclose, isfinite, log2
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Frame:
    index: int
    time_seconds: float
    rgb: np.ndarray

    def view(self):
        """Keep NumPy shape/dtype metadata private to each consumer, sharing immutable pixels."""
        return Frame(self.index, self.time_seconds, self.rgb.view())


Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Probe:
    probe_id: str
    source_xyxy: Box
    destination_xyxy: Box


@dataclass(frozen=True)
class Forecast:
    probabilities: tuple[float, ...]
    cost_bits: float
    birth_xyxy: Box | None = None


class Nominator(Protocol):
    def __call__(self, frame: Frame) -> tuple[Probe, ...]: ...


class Arm(Protocol):
    def __call__(
        self, frame: Frame, probes: tuple[Probe, ...]
    ) -> Mapping[str, Forecast]: ...


def _frame(sample, index, clip_id, previous):
    if (
        "targets" in sample
        or sample["clip_id"] != clip_id
        or sample["display_index"] != index
        or sample["new_clip"] != (index == 0)
    ):
        raise ValueError(
            "Expected one blind, contiguous clip starting at display index zero"
        )
    rgb = sample["rgb"]
    t = float(sample["time_seconds"])
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or min(rgb.shape[:2]) < 1
        or not isfinite(t)
        or t < 0
    ):
        raise ValueError("Invalid RGB frame or clock")
    if previous and (t <= previous.time_seconds or rgb.shape != previous.rgb.shape):
        raise ValueError("Clock or native shape changed unexpectedly")
    # Immutable backing prevents one arm from changing pixels seen by another.
    pixels = np.frombuffer(rgb.tobytes(), dtype=np.uint8).reshape(rgb.shape)
    return Frame(index, t, pixels)


def checked_box_area(box: Box, width: int, height: int) -> int:
    if type(box) is not tuple or len(box) != 4 or any(type(x) is not int for x in box):
        raise ValueError("Boxes require four integer native-pixel bounds")
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("Box outside native frame")
    return (x1 - x0) * (y1 - y0)


def _bin(rgb, box):
    x0, y0, x1, y1 = box
    patch = rgb[y0:y1, x0:x1]
    # BT.601 integer approximation; 256 * 64 is one quantum of mean luma.
    sums = patch.sum(axis=(0, 1), dtype=np.int64)
    return int(sums @ [77, 150, 29]) // (16384 * patch.shape[0] * patch.shape[1])


def replay_clip(
    samples: Iterable[dict],
    nominator: Nominator,
    arms: Mapping[str, Arm],
    *,
    clip_id: str,
    expected_frames: int,
    max_probes: int = 16,
    max_pixels: int = 8192,
    on_commit: Callable[[dict], None] | None = None,
):
    """Commit all arms, then advance the input iterator. Exhaust the result to validate EOF."""
    if expected_frames < 2 or len(arms) < 2 or min(max_probes, max_pixels) < 1:
        raise ValueError("Invalid paired replay configuration")
    stream = iter(samples)

    def take(i, prev):
        try:
            return _frame(next(stream), i, clip_id, prev)
        except StopIteration:
            raise ValueError(f"Truncated clip at frame {i}") from None

    frame = take(0, None)
    declared = {name: set() for name in arms}
    for index in range(1, expected_frames):
        probes = tuple(nominator(frame.view()))
        if len(probes) > max_probes or any(type(p) is not Probe for p in probes):
            raise ValueError("Invalid probe batch")
        keys = [p.probe_id for p in probes]
        if any(type(k) is not str or not k for k in keys) or len(set(keys)) != len(
            keys
        ):
            raise ValueError("Probe IDs must be unique and nonempty per frame")
        height, width = frame.rgb.shape[:2]
        boxes = [box for p in probes for box in (p.source_xyxy, p.destination_xyxy)]
        pixels = sum(checked_box_area(box, width, height) for box in boxes)
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            if any(
                x0 < bx1 and bx0 < x1 and y0 < by1 and by0 < y1
                for bx0, by0, bx1, by1 in boxes[:i]
            ):
                raise ValueError(
                    "Scored patches must be disjoint within a target frame"
                )
        if pixels > max_pixels:
            raise ValueError("Probe pixel budget exceeded")
        rows = [
            dict(
                probe_id=p.probe_id,
                source_xyxy=p.source_xyxy,
                destination_xyxy=p.destination_xyxy,
                arms={},
            )
            for p in probes
        ]
        for name, arm in arms.items():
            guesses = arm(frame.view(), probes)
            if set(guesses) != set(keys):
                raise ValueError(f"{name} did not predict on the common support")
            for row in rows:
                pred = guesses[row["probe_id"]]
                probabilities = tuple(float(v) for v in pred.probabilities)
                cost = float(pred.cost_bits)
                if (
                    len(probabilities) != 16
                    or any(not isfinite(v) or not 0 < v <= 1 for v in probabilities)
                    or not isclose(sum(probabilities), 1.0, rel_tol=0.0, abs_tol=1e-9)
                    or not isfinite(cost)
                    or cost < 0
                ):
                    raise ValueError(
                        f"Invalid normalized joint forecast or bit charge from {name}"
                    )
                if pred.birth_xyxy is not None:
                    checked_box_area(pred.birth_xyxy, width, height)
                    if row["probe_id"] in declared[name]:
                        raise ValueError(
                            f"Repeated birth for the same hypothesis ID from {name}"
                        )
                    declared[name].add(row["probe_id"])
                row["arms"][name] = dict(
                    probabilities=probabilities,
                    cost_bits=cost,
                    birth_xyxy=pred.birth_xyxy,
                )
        record = dict(
            clip_id=clip_id,
            forecast_index=frame.index,
            target_index=index,
            forecast_seconds=frame.time_seconds,
            pixels=pixels,
            probes=rows,
        )
        if on_commit:
            from copy import deepcopy

            on_commit(deepcopy(record))
        frame = take(index, frame)
        record["target_seconds"] = frame.time_seconds
        for row in rows:
            src = row["source_bin"] = _bin(frame.rgb, row["source_xyxy"])
            dst = row["destination_bin"] = _bin(frame.rgb, row["destination_xyxy"])
            for pred in row["arms"].values():
                pred["loss_bits"] = -log2(pred["probabilities"][4 * src + dst])
                pred["total_bits"] = pred["loss_bits"] + pred["cost_bits"]
        yield record
    end = object()
    if next(stream, end) is not end:
        raise ValueError("Unexpected trailing frames")
