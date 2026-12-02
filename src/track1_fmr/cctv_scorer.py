"""Separate sparse-positive scorer joining immutable predictions to MEVA targets."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment

from pipeline.common import ROOT
from track1_fmr.cctv_data import CATALOG, PARTITIONS


SIZE_STRATA = ('small', 'medium', 'large')
MOTION_STRATA = ('stationary', 'slow', 'fast', 'unknown')


def _size_stratum(box_xyxy: list[float] | np.ndarray) -> str:
    w = float(box_xyxy[2] - box_xyxy[0])
    h = float(box_xyxy[3] - box_xyxy[1])
    side = np.sqrt(max(w * h, 0.0))
    if side < 32.0:
        return 'small'
    if side < 96.0:
        return 'medium'
    return 'large'


def _motion_stratum(speed_px_s: float | None) -> str:
    if speed_px_s is None or not np.isfinite(speed_px_s):
        return 'unknown'
    if speed_px_s <= 1.0:
        return 'stationary'
    if speed_px_s < 20.0:
        return 'slow'
    return 'fast'


def compute_iou_matrix(pred_boxes: np.ndarray, target_boxes: np.ndarray) -> np.ndarray:
    """Pairwise IoU matrix (N_pred, N_target) in native pixel xyxy coordinates."""
    if len(pred_boxes) == 0 or len(target_boxes) == 0:
        return np.zeros((len(pred_boxes), len(target_boxes)), dtype=np.float64)
    x1 = np.maximum(pred_boxes[:, None, 0], target_boxes[None, :, 0])
    y1 = np.maximum(pred_boxes[:, None, 1], target_boxes[None, :, 1])
    x2 = np.minimum(pred_boxes[:, None, 2], target_boxes[None, :, 2])
    y2 = np.minimum(pred_boxes[:, None, 3], target_boxes[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_p = np.maximum(0.0, pred_boxes[:, 2] - pred_boxes[:, 0]) * np.maximum(0.0, pred_boxes[:, 3] - pred_boxes[:, 1])
    area_t = np.maximum(0.0, target_boxes[:, 2] - target_boxes[:, 0]) * np.maximum(0.0, target_boxes[:, 3] - target_boxes[:, 1])
    union = area_p[:, None] + area_t[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def match_one_to_one(ious: np.ndarray, threshold: float) -> np.ndarray:
    """Return boolean mask (N_target,) indicating one-to-one matched targets at IoU >= threshold."""
    n_pred, n_tgt = ious.shape
    matched = np.zeros(n_tgt, dtype=bool)
    if n_pred == 0 or n_tgt == 0:
        return matched
    valid = ious >= threshold
    if not np.any(valid):
        return matched
    cost = np.where(valid, 1.0 - ious, 1e6)
    rows, cols = linear_sum_assignment(cost)
    for r, c in zip(rows, cols):
        if valid[r, c]:
            matched[c] = True
    return matched


def load_clip_targets(clip: dict[str, Any], root: Path = ROOT) -> tuple[dict[int, dict[str, Any]], int]:
    """Load deduplicated frame targets with precomputed size and motion strata."""
    root = Path(root)
    if not clip.get('positives'):
        return {}, 0
    rows = pq.read_table(root / clip['positives']).to_pylist()
    if not rows:
        return {}, 0
    fps = clip['nominal_fps'][0] / float(clip['nominal_fps'][1])

    by_track: dict[int, list[tuple[int, float, float, float]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        if row['identity_valid'] and row['track_id'] >= 0:
            x1, y1, x2, y2 = row['xyxy']
            by_track[int(row['track_id'])].append((idx, row['display_index'] / fps, 0.5 * (x1 + x2), 0.5 * (y1 + y2)))

    speeds: list[float | None] = [None] * len(rows)
    for pts in by_track.values():
        pts.sort(key=lambda item: (item[1], item[0]))
        if len(pts) < 2:
            continue
        for k, (row_idx, t, cx, cy) in enumerate(pts):
            if k == 0:
                dt = pts[1][1] - t
                sp = np.hypot(pts[1][2] - cx, pts[1][3] - cy) / dt if dt > 0 else None
            elif k == len(pts) - 1:
                dt = t - pts[k - 1][1]
                sp = np.hypot(cx - pts[k - 1][2], cy - pts[k - 1][3]) / dt if dt > 0 else None
            else:
                dt = pts[k + 1][1] - pts[k - 1][1]
                sp = np.hypot(pts[k + 1][2] - pts[k - 1][2], pts[k + 1][3] - pts[k - 1][3]) / dt if dt > 0 else None
            speeds[row_idx] = float(sp) if sp is not None else None

    by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row_idx, row in enumerate(rows):
        xyxy = [float(v) for v in row['xyxy']]
        by_frame[int(row['display_index'])].append({
            'xyxy': xyxy,
            'track_id': int(row['track_id']),
            'identity_valid': bool(row['identity_valid']),
            'size_stratum': _size_stratum(xyxy),
            'motion_stratum': _motion_stratum(speeds[row_idx]),
        })

    packed: dict[int, dict[str, Any]] = {}
    for frame_idx, items in by_frame.items():
        packed[frame_idx] = {
            'boxes': np.array([it['xyxy'] for it in items], dtype=np.float64),
            'size_strata': [it['size_stratum'] for it in items],
            'motion_strata': [it['motion_stratum'] for it in items],
            'identity_valid': [it['identity_valid'] for it in items],
        }
    return packed, len(rows)


def _select_pred_boxes(row: dict[str, Any], target_mode: str) -> np.ndarray:
    if target_mode == 'observations':
        boxes = row['obs_boxes_xyxy']
    elif target_mode == 'tracks_all':
        boxes = row['track_boxes_xyxy']
    elif target_mode == 'tracks_observed':
        boxes = [b for b, st in zip(row['track_boxes_xyxy'], row['track_status']) if st == 'OBSERVED']
    elif target_mode == 'tracks_detector_only':
        srcs = row.get('track_support_source') or ['detector' if st == 'OBSERVED' else 'coast' for st in row['track_status']]
        boxes = [b for b, src in zip(row['track_boxes_xyxy'], srcs) if src in ('detector', 'mog2')]
    elif target_mode == 'tracks_verified_only':
        srcs = row.get('track_support_source') or []
        boxes = [b for b, src in zip(row['track_boxes_xyxy'], srcs) if src in ('ncc_verified', 'mosse_verified')]
    elif target_mode == 'tracks_predicted':
        boxes = [b for b, st in zip(row['track_boxes_xyxy'], row['track_status']) if st == 'PREDICTED']
    else:
        raise ValueError(f'Unknown prediction selection mode: {target_mode}')
    if not boxes:
        return np.zeros((0, 4), dtype=np.float64)
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 4)


def _new_bucket() -> dict[str, Any]:
    return {
        'clips': 0,
        'frames': 0,
        'positive_frames': 0,
        'proposals_total': 0,
        'known_boxes': 0,
        'matched_iou30': 0,
        'matched_iou50': 0,
        'many_to_one_iou30': 0,
        'many_to_one_iou50': 0,
        'cold_frames': 0,
        'cold_proposals': 0,
        'cold_known': 0,
        'cold_matched_iou30': 0,
        'cold_matched_iou50': 0,
        'warm_frames': 0,
        'warm_proposals': 0,
        'warm_known': 0,
        'warm_matched_iou30': 0,
        'warm_matched_iou50': 0,
        'size_strata': {k: {'known': 0, 'iou30': 0, 'iou50': 0} for k in SIZE_STRATA},
        'motion_strata': {k: {'known': 0, 'iou30': 0, 'iou50': 0} for k in MOTION_STRATA},
        'identity_valid_strata': {
            'valid_id': {'known': 0, 'iou30': 0, 'iou50': 0},
            'ambiguous_id': {'known': 0, 'iou30': 0, 'iou50': 0},
        },
    }


def _finalize_bucket(b: dict[str, Any]) -> dict[str, Any]:
    known = b['known_boxes']
    frames = b['frames']
    out = dict(b)
    out['proposals_per_frame'] = (b['proposals_total'] / frames) if frames else None
    out['recall_iou30'] = (b['matched_iou30'] / known) if known else None
    out['recall_iou50'] = (b['matched_iou50'] / known) if known else None
    out['many_to_one_recall_iou30'] = (b['many_to_one_iou30'] / known) if known else None
    out['many_to_one_recall_iou50'] = (b['many_to_one_iou50'] / known) if known else None
    out['cold_recall_iou30'] = (b['cold_matched_iou30'] / b['cold_known']) if b['cold_known'] else None
    out['cold_recall_iou50'] = (b['cold_matched_iou50'] / b['cold_known']) if b['cold_known'] else None
    out['warm_recall_iou30'] = (b['warm_matched_iou30'] / b['warm_known']) if b['warm_known'] else None
    out['warm_recall_iou50'] = (b['warm_matched_iou50'] / b['warm_known']) if b['warm_known'] else None
    for group_name in ('size_strata', 'motion_strata', 'identity_valid_strata'):
        for stratum, vals in out[group_name].items():
            k = vals['known']
            vals['recall_iou30'] = (vals['iou30'] / k) if k else None
            vals['recall_iou50'] = (vals['iou50'] / k) if k else None
    return out


def _accumulate(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for key in (
        'clips', 'frames', 'positive_frames', 'proposals_total', 'known_boxes',
        'matched_iou30', 'matched_iou50', 'many_to_one_iou30', 'many_to_one_iou50',
        'cold_frames', 'cold_proposals', 'cold_known', 'cold_matched_iou30', 'cold_matched_iou50',
        'warm_frames', 'warm_proposals', 'warm_known', 'warm_matched_iou30', 'warm_matched_iou50',
    ):
        dst[key] += src[key]
    for group_name in ('size_strata', 'motion_strata', 'identity_valid_strata'):
        for stratum, vals in src[group_name].items():
            for field in ('known', 'iou30', 'iou50'):
                dst[group_name][stratum][field] += vals[field]


def score_predictions(
    predictions: Path | dict[str, list[dict[str, Any]]],
    *,
    split: str = 'train',
    root: Path = ROOT,
    catalog: Path = CATALOG,
    target_mode: str = 'observations',
    pilot_exposed_clips: set[str] | None = None,
    clip_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Score immutable predictions against deduplicated MEVA catalog targets."""
    root = Path(root)
    if split not in PARTITIONS:
        raise ValueError(f'Unknown MEVA partition {split}')
    manifest = json.loads((root / catalog / f'{split}.json').read_text())
    clips = [c for c in manifest['streams'] if clip_ids is None or c['id'] in clip_ids]
    if not clips:
        raise ValueError('No clips selected for scoring')

    if pilot_exposed_clips is None:
        pilot_file = root / 'work/track1_cctv/meva/pilot.json'
        if pilot_file.is_file():
            pilot_exposed_clips = {c['clip_id'] for c in json.loads(pilot_file.read_text())['clips']}
        else:
            pilot_exposed_clips = set()
    pilot_cameras = {c['camera'] for c in clips if c['id'] in pilot_exposed_clips}

    per_clip: dict[str, dict[str, Any]] = {}
    per_camera: dict[str, dict[str, Any]] = defaultdict(_new_bucket)
    all_bucket = _new_bucket()
    pilot_bucket = _new_bucket()
    untouched_clips_bucket = _new_bucket()
    untouched_cams_bucket = _new_bucket()

    for clip in clips:
        cid = clip['id']
        cam = clip['camera']
        if isinstance(predictions, (str, Path)):
            pred_path = Path(predictions) / f'{cid}.parquet'
            if not pred_path.is_file():
                raise FileNotFoundError(f'Missing immutable prediction file: {pred_path}')
            rows = pq.read_table(pred_path).to_pylist()
        else:
            if cid not in predictions:
                raise KeyError(f'Missing in-memory predictions for {cid}')
            rows = predictions[cid]

        rows = sorted(rows, key=lambda r: r['display_index'])
        if len(rows) != clip['frames'] or [int(r['display_index']) for r in rows] != list(range(clip['frames'])):
            raise ValueError(f'Prediction frame indices mismatch manifest for {cid}')
        expected_wh = tuple(clip['native_wh'])

        targets_by_frame, expected_boxes = load_clip_targets(clip, root=root)
        if expected_boxes != clip['positive_boxes']:
            raise ValueError(f'Positive box count mismatch for {cid}: {expected_boxes} vs {clip["positive_boxes"]}')

        cb = _new_bucket()
        cb['clips'] = 1
        seen_positive_frames = 0
        for row in rows:
            idx = int(row['display_index'])
            if (int(row['native_w']), int(row['native_h'])) != expected_wh:
                raise ValueError(f'Native dimension mismatch in predictions for {cid} frame {idx}')
            if row['coordinate_frame'] != 'native_pixel_xyxy':
                raise ValueError(f'Unexpected coordinate frame {row["coordinate_frame"]}')
            pred_boxes = _select_pred_boxes(row, target_mode)
            n_pred = len(pred_boxes)
            cb['frames'] += 1
            cb['proposals_total'] += n_pred
            is_cold = idx < 30
            if is_cold:
                cb['cold_frames'] += 1
                cb['cold_proposals'] += n_pred
            else:
                cb['warm_frames'] += 1
                cb['warm_proposals'] += n_pred

            tgt = targets_by_frame.get(idx)
            if tgt is None:
                continue
            seen_positive_frames += 1
            cb['positive_frames'] += 1
            tgt_boxes = tgt['boxes']
            n_tgt = len(tgt_boxes)
            ious = compute_iou_matrix(pred_boxes, tgt_boxes)
            m30 = match_one_to_one(ious, 0.30)
            m50 = match_one_to_one(ious, 0.50)
            best_iou = ious.max(axis=0) if n_pred else np.zeros(n_tgt, dtype=np.float64)

            cb['known_boxes'] += n_tgt
            cb['matched_iou30'] += int(m30.sum())
            cb['matched_iou50'] += int(m50.sum())
            cb['many_to_one_iou30'] += int((best_iou >= 0.30).sum())
            cb['many_to_one_iou50'] += int((best_iou >= 0.50).sum())
            if is_cold:
                cb['cold_known'] += n_tgt
                cb['cold_matched_iou30'] += int(m30.sum())
                cb['cold_matched_iou50'] += int(m50.sum())
            else:
                cb['warm_known'] += n_tgt
                cb['warm_matched_iou30'] += int(m30.sum())
                cb['warm_matched_iou50'] += int(m50.sum())

            for j in range(n_tgt):
                hit30 = int(m30[j])
                hit50 = int(m50[j])
                s_key = tgt['size_strata'][j]
                m_key = tgt['motion_strata'][j]
                id_key = 'valid_id' if tgt['identity_valid'][j] else 'ambiguous_id'
                cb['size_strata'][s_key]['known'] += 1
                cb['size_strata'][s_key]['iou30'] += hit30
                cb['size_strata'][s_key]['iou50'] += hit50
                cb['motion_strata'][m_key]['known'] += 1
                cb['motion_strata'][m_key]['iou30'] += hit30
                cb['motion_strata'][m_key]['iou50'] += hit50
                cb['identity_valid_strata'][id_key]['known'] += 1
                cb['identity_valid_strata'][id_key]['iou30'] += hit30
                cb['identity_valid_strata'][id_key]['iou50'] += hit50

        if seen_positive_frames != clip['positive_frames']:
            raise ValueError(f'Positive frame count mismatch for {cid}: {seen_positive_frames} vs {clip["positive_frames"]}')

        per_clip[cid] = dict(_finalize_bucket(cb), camera=cam, native_wh=list(expected_wh), pilot_exposed=(cid in pilot_exposed_clips))
        _accumulate(per_camera[cam], cb)
        _accumulate(all_bucket, cb)
        if cid in pilot_exposed_clips:
            _accumulate(pilot_bucket, cb)
        else:
            _accumulate(untouched_clips_bucket, cb)
        if cam not in pilot_cameras:
            _accumulate(untouched_cams_bucket, cb)

    cam_summary = {cam: _finalize_bucket(b) for cam, b in sorted(per_camera.items())}
    labeled_cams = [v for v in cam_summary.values() if v['known_boxes'] > 0]
    untouched_labeled_cams = [v for c, v in cam_summary.items() if c not in pilot_cameras and v['known_boxes'] > 0]

    def _macro(cams: list[dict[str, Any]]) -> dict[str, Any]:
        if not cams:
            return {'cameras': 0, 'recall_iou30': None, 'recall_iou50': None, 'proposals_per_frame': None}
        return {
            'cameras': len(cams),
            'recall_iou30': float(np.mean([c['recall_iou30'] for c in cams])),
            'recall_iou50': float(np.mean([c['recall_iou50'] for c in cams])),
            'proposals_per_frame': float(np.mean([c['proposals_per_frame'] for c in cams])),
        }

    return {
        'split': split,
        'target_mode': target_mode,
        'pooled': _finalize_bucket(all_bucket),
        'camera_macro_labeled': _macro(labeled_cams),
        'camera_macro_all_proposals_per_frame': float(np.mean([c['proposals_per_frame'] for c in cam_summary.values()])),
        'pilot_exposed_clips': _finalize_bucket(pilot_bucket),
        'untouched_clips': _finalize_bucket(untouched_clips_bucket),
        'untouched_cameras_pooled': _finalize_bucket(untouched_cams_bucket),
        'untouched_cameras_macro_labeled': _macro(untouched_labeled_cams),
        'pilot_exposed_camera_ids': sorted(pilot_cameras),
        'per_camera': cam_summary,
        'per_clip': per_clip,
    }
