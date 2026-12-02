"""Causal single-camera CCTV runner, coordinate contract, and baseline models."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment

from pipeline.common import ROOT, atomic_json, digest
from track1_fmr.cctv_data import CATALOG, MEVAFrames, native_batch

COORDINATE_FRAME = 'native_pixel_xyxy'
COORDINATE_UNITS = {'box': 'px', 'mean': 'px_and_px_per_s', 'covariance': 'px2_and_px2_per_s2'}

PREDICTION_SCHEMA = pa.schema([
    ('clip_id', pa.string()),
    ('display_index', pa.int32()),
    ('raw_pts', pa.int64()),
    ('time_seconds', pa.float64()),
    ('native_w', pa.int32()),
    ('native_h', pa.int32()),
    ('coordinate_frame', pa.string()),
    ('obs_boxes_xyxy', pa.list_(pa.list_(pa.float32(), 4))),
    ('obs_scores', pa.list_(pa.float32())),
    ('track_ids', pa.list_(pa.int64())),
    ('track_status', pa.list_(pa.string())),
    ('track_support_source', pa.list_(pa.string())),
    ('track_boxes_xyxy', pa.list_(pa.list_(pa.float32(), 4))),
    ('track_means_px', pa.list_(pa.list_(pa.float64(), 4))),
    ('track_covs_px', pa.list_(pa.list_(pa.float64(), 16))),
    ('preprocess_ms', pa.float32()),
    ('model_ms', pa.float32()),
    ('emit_ms', pa.float32()),
    ('total_ms', pa.float32()),
])


def _valid_wh(native_wh: tuple[int, int]) -> tuple[int, int]:
    w, h = int(native_wh[0]), int(native_wh[1])
    if w <= 0 or h <= 0:
        raise ValueError(f'Positive native dimensions required, got {native_wh}')
    return w, h


def norm_xyxy_to_native(box_norm: Any, native_wh: tuple[int, int], *, clip: bool = True) -> np.ndarray:
    """Convert normalized [x1, y1, x2, y2] coordinates to native pixel coordinates."""
    w, h = _valid_wh(native_wh)
    box = np.asarray(box_norm, dtype=np.float64)
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError(f'Expected finite 4-vector box, got {box_norm}')
    out = np.array([box[0] * w, box[1] * h, box[2] * w, box[3] * h], dtype=np.float64)
    if clip:
        out[[0, 2]] = np.clip(out[[0, 2]], 0.0, float(w))
        out[[1, 3]] = np.clip(out[[1, 3]], 0.0, float(h))
    return out


def native_xyxy_to_norm(box_xyxy: Any, native_wh: tuple[int, int]) -> np.ndarray:
    """Convert native pixel [x1, y1, x2, y2] coordinates to normalized [0, 1] coordinates."""
    w, h = _valid_wh(native_wh)
    box = np.asarray(box_xyxy, dtype=np.float64)
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError(f'Expected finite 4-vector native box, got {box_xyxy}')
    return np.array([box[0] / w, box[1] / h, box[2] / w, box[3] / h], dtype=np.float64)


def norm_mean_to_native(mean_norm: Any, native_wh: tuple[int, int]) -> np.ndarray:
    """Convert normalized [cx, cy, vx, vy] state mean to native pixel units."""
    w, h = _valid_wh(native_wh)
    mean = np.asarray(mean_norm, dtype=np.float64)
    if mean.shape != (4,) or not np.isfinite(mean).all():
        raise ValueError('Expected finite 4-element state mean')
    return mean * np.array([w, h, w, h], dtype=np.float64)


def norm_cov_to_native(cov_norm: Any, native_wh: tuple[int, int]) -> np.ndarray:
    """Propagate 4x4 normalized state covariance into native pixel units."""
    w, h = _valid_wh(native_wh)
    cov = np.asarray(cov_norm, dtype=np.float64)
    if cov.shape != (4, 4) or not np.isfinite(cov).all():
        raise ValueError('Expected finite 4x4 covariance matrix')
    scale = np.array([w, h, w, h], dtype=np.float64)
    scaled = scale[:, None] * cov * scale[None, :]
    return 0.5 * (scaled + scaled.T)


def _check_rgb_time(rgb: np.ndarray, time_seconds: float, last_time: float | None) -> tuple[int, int]:
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('Native uint8 HWC RGB array required')
    t = float(time_seconds)
    if not np.isfinite(t) or (last_time is not None and t <= last_time):
        raise ValueError(f'Strictly increasing finite time_seconds required ({t} after {last_time})')
    h, w = rgb.shape[:2]
    return _valid_wh((w, h))


def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def _clip_box_xyxy(box: np.ndarray, native_wh: tuple[int, int]) -> np.ndarray | None:
    w, h = native_wh
    x1 = float(np.clip(box[0], 0.0, w))
    y1 = float(np.clip(box[1], 0.0, h))
    x2 = float(np.clip(box[2], 0.0, w))
    y2 = float(np.clip(box[3], 0.0, h))
    if x2 <= x1 or y2 <= y1:
        return None
    return np.array([x1, y1, x2, y2], dtype=np.float64)


@dataclass
class FrameOutput:
    native_wh: tuple[int, int]
    time_seconds: float
    obs_boxes_xyxy: list[list[float]]
    obs_scores: list[float]
    track_ids: list[int]
    track_status: list[str]
    track_boxes_xyxy: list[list[float]]
    track_means_px: list[list[float]]
    track_covs_px: list[list[float]]
    preprocess_ms: float
    model_ms: float
    emit_ms: float
    total_ms: float
    coordinate_frame: str = COORDINATE_FRAME
    track_support_source: list[str] = field(default_factory=list)


def _empty_tracks() -> tuple[list[int], list[str], list[list[float]], list[list[float]], list[list[float]]]:
    return [], [], [], [], []


class MotionDetectorModel:
    """Causal frame-difference or MOG2 foreground proposal detector."""

    def __init__(
        self,
        kind: str = 'mog2',
        width: int = 320,
        *,
        diff_threshold: int = 20,
        history: int = 500,
        var_threshold: float = 16.0,
        detect_shadows: bool = False,
        min_area_base: int = 12,
        max_area_frac: float = 0.5,
    ) -> None:
        if kind not in ('frame_diff', 'mog2'):
            raise ValueError(f'Unsupported detector kind: {kind}')
        if width < 32:
            raise ValueError('Target width must be >= 32')
        self.kind = kind
        self.width = int(width)
        self.diff_threshold = int(diff_threshold)
        self.history = int(history)
        self.var_threshold = float(var_threshold)
        self.detect_shadows = bool(detect_shadows)
        self.min_area_base = int(min_area_base)
        self.max_area_frac = float(max_area_frac)
        self.name = f'{kind}_{self.width}'
        self.reset()

    def reset(self) -> None:
        import cv2
        self._last_time: float | None = None
        self._prev_gray: np.ndarray | None = None
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3) if self.width <= 320 else (5, 5))
        self._mog2 = (
            cv2.createBackgroundSubtractorMOG2(
                history=self.history,
                varThreshold=self.var_threshold,
                detectShadows=self.detect_shadows,
            )
            if self.kind == 'mog2'
            else None
        )

    def step_with_gray(self, rgb: np.ndarray, time_seconds: float) -> tuple[FrameOutput, np.ndarray]:
        import cv2
        t_start = time.perf_counter_ns()
        native_w, native_h = _check_rgb_time(rgb, time_seconds, self._last_time)
        self._last_time = float(time_seconds)

        target_w = self.width
        target_h = max(1, round(native_h * target_w / native_w))
        interp = cv2.INTER_AREA if target_w < native_w else cv2.INTER_LINEAR

        t_pre0 = time.perf_counter_ns()
        gray_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        gray = gray_full if (native_w, native_h) == (target_w, target_h) else cv2.resize(gray_full, (target_w, target_h), interpolation=interp)
        t_pre1 = time.perf_counter_ns()

        boxes_xyxy: list[list[float]] = []
        scores: list[float] = []
        if self.kind == 'frame_diff':
            if self._prev_gray is None or self._prev_gray.shape != gray.shape:
                self._prev_gray = gray
                fg = None
            else:
                fg = (cv2.absdiff(gray, self._prev_gray) > self.diff_threshold).astype(np.uint8) * 255
                self._prev_gray = gray
        else:
            fg = self._mog2.apply(gray)
            if self.detect_shadows:
                fg = (fg == 255).astype(np.uint8) * 255

        if fg is not None:
            mask = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._kernel)
            _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
            stats = stats[1:]
            if len(stats):
                min_area = round(self.min_area_base * (target_w / 320.0) ** 2)
                max_area = self.max_area_frac * target_w * target_h
                areas = stats[:, cv2.CC_STAT_AREA]
                keep = (areas >= min_area) & (areas < max_area)
                if np.any(keep):
                    kept = stats[keep]
                    sx = native_w / float(target_w)
                    sy = native_h / float(target_h)
                    boxes = kept[:, :4].astype(np.float64)
                    boxes[:, 2] += boxes[:, 0]
                    boxes[:, 3] += boxes[:, 1]
                    boxes[:, [0, 2]] *= sx
                    boxes[:, [1, 3]] *= sy
                    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, native_w)
                    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, native_h)
                    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
                    boxes_xyxy = boxes[valid].tolist()
                    scores = (kept[valid, 4] / float(target_w * target_h)).astype(float).tolist()
        t_mod1 = time.perf_counter_ns()

        t_ids, t_status, t_boxes, t_means, t_covs = _empty_tracks()
        t_end = time.perf_counter_ns()
        out = FrameOutput(
            native_wh=(native_w, native_h),
            time_seconds=float(time_seconds),
            obs_boxes_xyxy=boxes_xyxy,
            obs_scores=scores,
            track_ids=t_ids,
            track_status=t_status,
            track_boxes_xyxy=t_boxes,
            track_means_px=t_means,
            track_covs_px=t_covs,
            preprocess_ms=(t_pre1 - t_pre0) / 1e6,
            model_ms=(t_mod1 - t_pre1) / 1e6,
            emit_ms=(t_end - t_mod1) / 1e6,
            total_ms=(t_end - t_start) / 1e6,
        )
        return out, gray

    def step(self, rgb: np.ndarray, time_seconds: float) -> FrameOutput:
        return self.step_with_gray(rgb, time_seconds)[0]


@dataclass
class _SimpleTrack:
    track_id: int
    time_seconds: float
    mean: np.ndarray        # [cx, cy, vx, vy] in native px, px/s
    covariance: np.ndarray  # 4x4 in native px^2, px^2/s^2
    wh: tuple[float, float]
    misses: int
    status: str


class BoxTrackerState:
    """Causal one-to-one IoU tracker control: constant-velocity or stationary predictor."""

    def __init__(
        self,
        mode: str = 'cv_iou',
        *,
        iou_threshold: float = 0.1,
        max_misses: int = 5,
        q_acc: float = 4000.0,
        q_pos: float = 100.0,
        r_frac: float = 0.10,
        r_floor: float = 9.0,
        v_init_std: float = 100.0,
    ) -> None:
        if mode not in ('cv_iou', 'stationary'):
            raise ValueError(f'Unsupported tracker mode: {mode}')
        self.mode = mode
        self.iou_threshold = float(iou_threshold)
        self.max_misses = int(max_misses)
        self.q_acc = float(q_acc)
        self.q_pos = float(q_pos)
        self.r_frac = float(r_frac)
        self.r_floor = float(r_floor)
        self.v_init_std = float(v_init_std)
        self.reset()

    def reset(self) -> None:
        self._tracks: dict[int, _SimpleTrack] = {}
        self._next_id = 0
        self._last_time: float | None = None

    def step_observations(
        self,
        obs_boxes_xyxy: list[list[float]],
        time_seconds: float,
        native_wh: tuple[int, int],
    ) -> FrameOutput:
        t_start = time.perf_counter_ns()
        w, h = _valid_wh(native_wh)
        t = float(time_seconds)
        if not np.isfinite(t) or (self._last_time is not None and t <= self._last_time):
            raise ValueError(f'Strictly increasing finite time_seconds required ({t} after {self._last_time})')
        self._last_time = t

        obs_arr = np.asarray(obs_boxes_xyxy, dtype=np.float64).reshape(-1, 4) if obs_boxes_xyxy else np.zeros((0, 4), dtype=np.float64)
        track_ids_cur = list(self._tracks)
        predicted_means: dict[int, np.ndarray] = {}
        predicted_covs: dict[int, np.ndarray] = {}
        pred_boxes = np.zeros((len(track_ids_cur), 4), dtype=np.float64)

        for idx, tid in enumerate(track_ids_cur):
            trk = self._tracks[tid]
            dt = t - trk.time_seconds
            if self.mode == 'cv_iou':
                f = np.array([
                    [1.0, 0.0, dt, 0.0],
                    [0.0, 1.0, 0.0, dt],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ], dtype=np.float64)
                eye = np.eye(2, dtype=np.float64)
                q = self.q_acc * np.block([[dt**3 / 3.0 * eye, dt**2 / 2.0 * eye], [dt**2 / 2.0 * eye, dt * eye]])
                mean_p = f @ trk.mean
                cov_p = f @ trk.covariance @ f.T + q
            else:
                mean_p = np.array([trk.mean[0], trk.mean[1], 0.0, 0.0], dtype=np.float64)
                cov_p = trk.covariance.copy()
                cov_p[:2, :2] += self.q_pos * dt * np.eye(2, dtype=np.float64)
            cov_p = 0.5 * (cov_p + cov_p.T)
            predicted_means[tid] = mean_p
            predicted_covs[tid] = cov_p
            tw, th = trk.wh
            pred_boxes[idx] = [mean_p[0] - 0.5 * tw, mean_p[1] - 0.5 * th, mean_p[0] + 0.5 * tw, mean_p[1] + 0.5 * th]

        assigned: dict[int, int] = {}
        used_obs: set[int] = set()
        if len(track_ids_cur) and len(obs_arr):
            ious = _box_iou_matrix(pred_boxes, obs_arr)
            cost = np.where(ious >= self.iou_threshold, 1.0 - ious, 1e6)
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] < 1e6 and ious[r, c] >= self.iou_threshold:
                    assigned[r] = c
                    used_obs.add(c)

        h_mat = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        new_tracks: dict[int, _SimpleTrack] = {}
        for idx, tid in enumerate(track_ids_cur):
            trk = self._tracks[tid]
            mean_p = predicted_means[tid]
            cov_p = predicted_covs[tid]
            if idx in assigned:
                box = obs_arr[assigned[idx]]
                ow, oh = float(box[2] - box[0]), float(box[3] - box[1])
                z = np.array([0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])], dtype=np.float64)
                r_mat = np.diag([(self.r_frac * ow) ** 2 + self.r_floor, (self.r_frac * oh) ** 2 + self.r_floor])
                if self.mode == 'cv_iou':
                    s_mat = h_mat @ cov_p @ h_mat.T + r_mat
                    gain = np.linalg.solve(s_mat, h_mat @ cov_p).T
                    mean_u = mean_p + gain @ (z - h_mat @ mean_p)
                    a_mat = np.eye(4, dtype=np.float64) - gain @ h_mat
                    cov_u = a_mat @ cov_p @ a_mat.T + gain @ r_mat @ gain.T
                else:
                    s_pos = cov_p[:2, :2] + r_mat
                    gain_pos = np.linalg.solve(s_pos, cov_p[:2, :2]).T
                    mean_u = np.array([*(mean_p[:2] + gain_pos @ (z - mean_p[:2])), 0.0, 0.0], dtype=np.float64)
                    a_pos = np.eye(2, dtype=np.float64) - gain_pos
                    cov_u = cov_p.copy()
                    cov_u[:2, :2] = a_pos @ cov_p[:2, :2] @ a_pos.T + gain_pos @ r_mat @ gain_pos.T
                cov_u = 0.5 * (cov_u + cov_u.T)
                new_tracks[tid] = _SimpleTrack(tid, t, mean_u, cov_u, (ow, oh), 0, 'OBSERVED')
            else:
                misses = trk.misses + 1
                if misses <= self.max_misses:
                    new_tracks[tid] = _SimpleTrack(tid, t, mean_p, cov_p, trk.wh, misses, 'PREDICTED')

        for j, box in enumerate(obs_arr):
            if j in used_obs:
                continue
            ow, oh = float(box[2] - box[0]), float(box[3] - box[1])
            cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
            mean_0 = np.array([cx, cy, 0.0, 0.0], dtype=np.float64)
            v_var = self.v_init_std ** 2 if self.mode == 'cv_iou' else 1e-6
            cov_0 = np.diag([max((0.5 * ow) ** 2, self.r_floor), max((0.5 * oh) ** 2, self.r_floor), v_var, v_var])
            tid = self._next_id
            self._next_id += 1
            new_tracks[tid] = _SimpleTrack(tid, t, mean_0, cov_0, (ow, oh), 0, 'OBSERVED')

        self._tracks = new_tracks
        t_ids, t_status, t_boxes, t_means, t_covs = _empty_tracks()
        for tid in sorted(self._tracks):
            trk = self._tracks[tid]
            tw, th = trk.wh
            raw_box = np.array([
                trk.mean[0] - 0.5 * tw, trk.mean[1] - 0.5 * th,
                trk.mean[0] + 0.5 * tw, trk.mean[1] + 0.5 * th,
            ], dtype=np.float64)
            clipped = _clip_box_xyxy(raw_box, (w, h))
            if clipped is None:
                continue
            t_ids.append(int(tid))
            t_status.append(trk.status)
            t_boxes.append(clipped.tolist())
            t_means.append(trk.mean.tolist())
            t_covs.append(trk.covariance.reshape(16).tolist())
        t_end = time.perf_counter_ns()
        elapsed = (t_end - t_start) / 1e6
        return FrameOutput(
            native_wh=(w, h),
            time_seconds=t,
            obs_boxes_xyxy=[list(map(float, b)) for b in obs_boxes_xyxy],
            obs_scores=[1.0] * len(obs_boxes_xyxy),
            track_ids=t_ids,
            track_status=t_status,
            track_boxes_xyxy=t_boxes,
            track_means_px=t_means,
            track_covs_px=t_covs,
            preprocess_ms=0.0,
            model_ms=elapsed,
            emit_ms=0.0,
            total_ms=elapsed,
            track_support_source=['detector' if st == 'OBSERVED' else 'coast' for st in t_status],
        )


class BoxTrackerControl:
    """RGB-plus-time causal wrapper pairing a MotionDetectorModel with BoxTrackerState."""

    def __init__(self, detector: MotionDetectorModel, mode: str = 'cv_iou', **tracker_kwargs: Any) -> None:
        self.detector = detector
        self.tracker = BoxTrackerState(mode=mode, **tracker_kwargs)
        self.name = f'{detector.name}_{mode}'

    def reset(self) -> None:
        self.detector.reset()
        self.tracker.reset()

    def step(self, rgb: np.ndarray, time_seconds: float) -> FrameOutput:
        det = self.detector.step(rgb, time_seconds)
        trk = self.tracker.step_observations(det.obs_boxes_xyxy, time_seconds, det.native_wh)
        return FrameOutput(
            native_wh=det.native_wh,
            time_seconds=det.time_seconds,
            obs_boxes_xyxy=det.obs_boxes_xyxy,
            obs_scores=det.obs_scores,
            track_ids=trk.track_ids,
            track_status=trk.track_status,
            track_boxes_xyxy=trk.track_boxes_xyxy,
            track_means_px=trk.track_means_px,
            track_covs_px=trk.track_covs_px,
            preprocess_ms=det.preprocess_ms,
            model_ms=det.model_ms + trk.model_ms,
            emit_ms=det.emit_ms + trk.emit_ms,
            total_ms=det.total_ms + trk.total_ms,
            track_support_source=list(trk.track_support_source),
        )


class DorsalPipelineModel:
    """Causal wrapper around Pipeline.step emitting native boxes, track IDs, status, and covariances."""

    def __init__(self, dorsal_grid: int | None = 160, **pipeline_kwargs: Any) -> None:
        self.dorsal_grid = dorsal_grid
        self.pipeline_kwargs = dict(pipeline_kwargs)
        self.name = f'dorsal_{"native" if dorsal_grid is None else dorsal_grid}'
        self.reset()

    def reset(self) -> None:
        from track1_fmr.pipeline import Pipeline
        kwargs = dict(self.pipeline_kwargs)
        kwargs.setdefault('heartbeat', lambda rgb: [])
        self.pipeline = Pipeline(dorsal_grid=self.dorsal_grid, **kwargs)
        self._track_wh_norm: dict[int, tuple[float, float]] = {}

    def step(self, rgb: np.ndarray, time_seconds: float) -> FrameOutput:
        t_start = time.perf_counter_ns()
        native_w, native_h = _check_rgb_time(rgb, time_seconds, self.pipeline.last_time)
        info = self.pipeline.step(rgb, float(time_seconds))
        t_emit0 = time.perf_counter_ns()

        selected = getattr(self.pipeline, 'last_selected', [])
        cloud_to_box = {id(p['measure']): np.asarray(p['box'], dtype=np.float64) for p in selected}
        obs_boxes = [norm_xyxy_to_native(p['box'], (native_w, native_h)).tolist() for p in selected]
        obs_scores = [float(p.get('saliency', 0.0)) for p in selected]

        t_ids, t_status, t_boxes, t_means, t_covs = _empty_tracks()
        active_ids = set(self.pipeline.tracker.tracks)
        for stale_id in set(self._track_wh_norm) - active_ids:
            self._track_wh_norm.pop(stale_id, None)

        for tid in sorted(active_ids):
            state = self.pipeline.tracker.tracks[tid]
            cloud = self.pipeline.last_observations.get(tid)
            if cloud is not None and id(cloud) in cloud_to_box:
                box_norm = cloud_to_box[id(cloud)]
                self._track_wh_norm[tid] = (float(box_norm[2] - box_norm[0]), float(box_norm[3] - box_norm[1]))
            else:
                if tid in self._track_wh_norm:
                    bw_norm, bh_norm = self._track_wh_norm[tid]
                else:
                    bw_norm = float(4.0 * np.sqrt(max(state.shape_scatter[0, 0], 1e-8)))
                    bh_norm = float(4.0 * np.sqrt(max(state.shape_scatter[1, 1], 1e-8)))
                    self._track_wh_norm[tid] = (bw_norm, bh_norm)
                cx, cy = float(state.mean[0]), float(state.mean[1])
                box_norm = np.array([cx - 0.5 * bw_norm, cy - 0.5 * bh_norm, cx + 0.5 * bw_norm, cy + 0.5 * bh_norm])

            native_box = _clip_box_xyxy(norm_xyxy_to_native(box_norm, (native_w, native_h)), (native_w, native_h))
            if native_box is None:
                continue
            t_ids.append(int(tid))
            t_status.append(state.status)
            t_boxes.append(native_box.tolist())
            t_means.append(norm_mean_to_native(state.mean, (native_w, native_h)).tolist())
            t_covs.append(norm_cov_to_native(state.covariance, (native_w, native_h)).reshape(16).tolist())

        t_end = time.perf_counter_ns()
        pre_ms = float(info.get('preprocessing_ms', 0.0))
        emit_ms = (t_end - t_emit0) / 1e6
        total_ms = (t_end - t_start) / 1e6
        model_ms = max(0.0, total_ms - pre_ms - emit_ms)
        return FrameOutput(
            native_wh=(native_w, native_h),
            time_seconds=float(time_seconds),
            obs_boxes_xyxy=obs_boxes,
            obs_scores=obs_scores,
            track_ids=t_ids,
            track_status=t_status,
            track_boxes_xyxy=t_boxes,
            track_means_px=t_means,
            track_covs_px=t_covs,
            preprocess_ms=pre_ms,
            model_ms=model_ms,
            emit_ms=emit_ms,
            total_ms=total_ms,
        )


def output_to_row(sample: dict[str, Any], out: FrameOutput) -> dict[str, Any]:
    """Serialize one FrameOutput plus blind stream metadata into a Parquet-ready row."""
    return {
        'clip_id': sample['clip_id'],
        'display_index': int(sample['display_index']),
        'raw_pts': int(sample['raw_pts']),
        'time_seconds': float(sample['time_seconds']),
        'native_w': int(out.native_wh[0]),
        'native_h': int(out.native_wh[1]),
        'coordinate_frame': out.coordinate_frame,
        'obs_boxes_xyxy': out.obs_boxes_xyxy,
        'obs_scores': out.obs_scores,
        'track_ids': out.track_ids,
        'track_status': out.track_status,
        'track_support_source': (
            list(out.track_support_source)
            if len(out.track_support_source) == len(out.track_ids)
            else ['detector' if st == 'OBSERVED' else 'coast' for st in out.track_status]
        ),
        'track_boxes_xyxy': out.track_boxes_xyxy,
        'track_means_px': out.track_means_px,
        'track_covs_px': out.track_covs_px,
        'preprocess_ms': float(out.preprocess_ms),
        'model_ms': float(out.model_ms),
        'emit_ms': float(out.emit_ms),
        'total_ms': float(out.total_ms),
    }


def collect_provenance(
    *,
    root: Path = ROOT,
    catalog: Path = CATALOG,
    seed: int = 0,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Freeze catalog generation, split hashes, code revision, dirty files, threads, host, and pilot exposure."""
    import importlib.metadata
    import cv2
    import torch

    root = Path(root)
    cat_dir = root / catalog
    generation = os.path.basename(os.path.realpath(cat_dir))
    catalog_hashes = {
        p.name: digest(p)
        for p in sorted(cat_dir.glob('*.json'))
    }
    roster_path = root / 'reports/track1_fmr/cctv_curation/split_roster.json'
    pilot_path = root / 'work/track1_cctv/meva/pilot.json'
    plan_path = root / 'reports/track1_fmr/cctv_curation/TRAINING_PLAN.md'

    pilot_clips = []
    if pilot_path.is_file():
        pilot_clips = sorted(c['clip_id'] for c in json.loads(pilot_path.read_text())['clips'])

    git_rev = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    git_status = subprocess.check_output(['git', 'status', '--porcelain'], cwd=root, text=True).splitlines()
    dirty_hashes: dict[str, str | None] = {}
    for line in git_status:
        rel = line[3:].split(' -> ')[-1].strip()
        p = root / rel
        if p.is_file() and (rel.startswith(('src/', 'scripts/', 'tests/', 'reports/track1_fmr/cctv_curation/'))):
            dirty_hashes[rel] = digest(p)

    pkgs = ['numpy', 'scipy', 'pyarrow', 'opencv-python-headless', 'av', 'torch', 'psutil', 'PyYAML']
    deps = {'python': sys.version}
    for pkg in pkgs:
        try:
            deps[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            deps[pkg] = None

    return {
        'catalog_path': str(catalog),
        'catalog_generation': generation,
        'catalog_hashes': catalog_hashes,
        'split_roster_sha256': digest(roster_path) if roster_path.is_file() else None,
        'pilot_manifest_sha256': digest(pilot_path) if pilot_path.is_file() else None,
        'training_plan_sha256': digest(plan_path) if plan_path.is_file() else None,
        'pilot_exposed_clips': pilot_clips,
        'git_head': git_rev,
        'dirty_file_hashes': dirty_hashes,
        'dependencies': deps,
        'host': {
            'node': platform.node(),
            'machine': platform.machine(),
            'platform': platform.platform(),
            'cpu_count': os.cpu_count(),
        },
        'threads': {
            'OPENBLAS_NUM_THREADS': os.environ.get('OPENBLAS_NUM_THREADS'),
            'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS'),
            'cv2_threads': cv2.getNumThreads(),
            'cv2_opencl': bool(cv2.ocl.useOpenCL()),
            'torch_threads': torch.get_num_threads(),
        },
        'seed': int(seed),
        'coordinate_frame': COORDINATE_FRAME,
        'coordinate_units': COORDINATE_UNITS,
        'extra': extra or {},
    }


def _check_decode_worker(worker_id: int) -> None:
    import av
    if not av.__version__ or 'cv2' in sys.modules:
        raise RuntimeError(f'Codec isolation failed in decoder worker {worker_id}')


def run_blind_stream(
    model_factories: dict[str, Any],
    *,
    split: str = 'train',
    root: Path = ROOT,
    catalog: Path = CATALOG,
    num_workers: int = 0,
    batch_size: int = 1,
    prefetch_factor: int | None = None,
    shared_tracker_controls: dict[str, tuple[str, str]] | None = None,
    max_clips: int | None = None,
    clip_ids: set[str] | None = None,
    out_dir: Path | None = None,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Run causal models on blind MEVAFrames in display order, resetting at new_clip.

    When `out_dir` is provided, each completed clip is flushed atomically to
    `out_dir/<model_name>/<clip_id>.parquet` and empty dict is returned for flushed clips
    to keep memory bounded on full 85-clip runs.
    """
    from torch.utils.data import DataLoader

    dataset = MEVAFrames(split=split, root=root, catalog=catalog, with_targets=False)
    if clip_ids is not None:
        dataset.clips = [c for c in dataset.clips if c['id'] in clip_ids]
    if max_clips is not None:
        dataset.clips = dataset.clips[:max_clips]
    if not dataset.clips:
        raise ValueError('No clips selected for streaming run')

    expected_frames = {c['id']: c['frames'] for c in dataset.clips}
    loader_kwargs: dict[str, Any] = dict(batch_size=batch_size, collate_fn=native_batch, num_workers=num_workers)
    if num_workers > 0:
        loader_kwargs['multiprocessing_context'] = 'spawn'
        loader_kwargs['worker_init_fn'] = _check_decode_worker
        if prefetch_factor is not None:
            loader_kwargs['prefetch_factor'] = prefetch_factor
    loader = DataLoader(dataset, **loader_kwargs)

    active_models: dict[str, dict[str, Any]] = {}
    active_trackers: dict[str, dict[str, BoxTrackerState]] = {}
    buffers: dict[str, dict[str, list[dict[str, Any]]]] = {name: {} for name in model_factories}
    for ctrl_name in (shared_tracker_controls or {}):
        buffers[ctrl_name] = {}
    seen_indices: dict[str, int] = {}

    if out_dir is not None:
        out_dir = Path(out_dir)
        for name in buffers:
            (out_dir / name).mkdir(parents=True, exist_ok=True)

    def _flush_clip(cid: str) -> None:
        if out_dir is None:
            return
        for name, by_clip in buffers.items():
            rows = sorted(by_clip.pop(cid), key=lambda r: r['display_index'])
            dest = out_dir / name / f'{cid}.parquet'
            tmp = dest.with_suffix('.parquet.tmp')
            pq.write_table(pa.Table.from_pylist(rows, schema=PREDICTION_SCHEMA), tmp, compression='zstd', version='2.6')
            tmp.replace(dest)

    for batch in loader:
        for sample in batch:
            cid = sample['clip_id']
            idx = int(sample['display_index'])
            if 'targets' in sample:
                raise AssertionError('Model runner received target data in blind stream')
            if sample['new_clip']:
                if cid in active_models:
                    raise ValueError(f'Repeated new_clip for {cid}')
                active_models[cid] = {name: factory() for name, factory in model_factories.items()}
                for m in active_models[cid].values():
                    m.reset()
                if shared_tracker_controls:
                    active_trackers[cid] = {
                        ctrl: BoxTrackerState(mode=mode)
                        for ctrl, (_, mode) in shared_tracker_controls.items()
                    }
                seen_indices[cid] = 0
            if seen_indices.get(cid) != idx:
                raise ValueError(f'Out-of-order frame for {cid}: expected {seen_indices.get(cid)}, got {idx}')
            seen_indices[cid] = idx + 1

            rgb = sample['rgb']
            ts = float(sample['time_seconds'])
            outputs_by_name: dict[str, FrameOutput] = {}
            for name, model in active_models[cid].items():
                out = model.step(rgb, ts)
                outputs_by_name[name] = out
                buffers[name].setdefault(cid, []).append(output_to_row(sample, out))
            if shared_tracker_controls:
                for ctrl_name, (base_name, _) in shared_tracker_controls.items():
                    base_out = outputs_by_name[base_name]
                    trk_out = active_trackers[cid][ctrl_name].step_observations(
                        base_out.obs_boxes_xyxy, ts, base_out.native_wh
                    )
                    buffers[ctrl_name].setdefault(cid, []).append(output_to_row(sample, trk_out))

            if seen_indices[cid] == expected_frames[cid]:
                active_models.pop(cid, None)
                active_trackers.pop(cid, None)
                if out_dir is not None:
                    _flush_clip(cid)

    for cid in list(seen_indices):
        if seen_indices[cid] != expected_frames[cid]:
            raise ValueError(f'Incomplete clip {cid}: {seen_indices[cid]} vs {expected_frames[cid]}')
        for name, by_clip in buffers.items():
            if cid in by_clip:
                by_clip[cid].sort(key=lambda r: r['display_index'])
    return buffers
