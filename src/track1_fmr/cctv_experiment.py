"""Frozen folds, paired-camera bootstrap, and diagnostic tools for MEVA CCTV experiments."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.common import ROOT
from track1_fmr.cctv_data import CATALOG
from track1_fmr.cctv_scorer import compute_iou_matrix, load_clip_targets, match_one_to_one

BOOTSTRAP_SEED = 20261130
BOOTSTRAP_RESAMPLES = 100_000


def build_development_folds(*, root: Path = ROOT, catalog: Path = CATALOG) -> dict[str, Any]:
    """Build deterministic 4 camera-disjoint folds (3 labeled + 1 zero-positive camera each),
    3 leave-one-date-out folds, and joint camera/date embargo folds on MEVA development."""
    manifest = json.loads((Path(root) / catalog / 'train.json').read_text())
    clips = manifest['streams']
    cam_boxes: dict[str, int] = defaultdict(int)
    cam_clips: dict[str, list[str]] = defaultdict(list)
    dates: set[str] = set()
    for c in clips:
        cam_boxes[c['camera']] += int(c['positive_boxes'])
        cam_clips[c['camera']].append(c['id'])
        dates.add(c['date'])

    labeled_cams = sorted((cam for cam, n in cam_boxes.items() if n > 0), key=lambda c: (-cam_boxes[c], c))
    unlabeled_cams = sorted(cam for cam, n in cam_boxes.items() if n == 0)
    if len(labeled_cams) != 12 or len(unlabeled_cams) != 4:
        raise ValueError(f'Expected 12 labeled and 4 unlabeled cameras, got {len(labeled_cams)} and {len(unlabeled_cams)}')

    # Serpentine assignment of the 12 labeled cameras ordered by box count balances denominators across 4 folds.
    folds_cams: list[list[str]] = [[], [], [], []]
    for idx, cam in enumerate(labeled_cams):
        fold_idx = idx % 4 if (idx // 4) % 2 == 0 else 3 - (idx % 4)
        folds_cams[fold_idx].append(cam)
    for fold_idx, cam in enumerate(unlabeled_cams):
        folds_cams[fold_idx].append(cam)

    camera_folds = {}
    for fold_idx, cams in enumerate(folds_cams):
        held_cams = set(cams)
        val_clips = sorted(c['id'] for c in clips if c['camera'] in held_cams)
        train_clips = sorted(c['id'] for c in clips if c['camera'] not in held_cams)
        camera_folds[f'cam_fold_{fold_idx}'] = {
            'held_out_cameras': sorted(held_cams),
            'labeled_cameras': sorted(c for c in held_cams if cam_boxes[c] > 0),
            'unlabeled_cameras': sorted(c for c in held_cams if cam_boxes[c] == 0),
            'held_out_positive_boxes': sum(cam_boxes[c] for c in held_cams),
            'held_out_clips': val_clips,
            'train_clips': train_clips,
        }

    sorted_dates = sorted(dates)
    date_folds = {}
    for d in sorted_dates:
        date_folds[f'date_{d}'] = {
            'held_out_date': d,
            'held_out_clips': sorted(c['id'] for c in clips if c['date'] == d),
            'train_clips': sorted(c['id'] for c in clips if c['date'] != d),
            'held_out_positive_boxes': sum(int(c['positive_boxes']) for c in clips if c['date'] == d),
        }

    joint_folds = {}
    for fold_idx, cams in enumerate(folds_cams):
        held_cams = set(cams)
        for d in sorted_dates:
            val_clips = sorted(c['id'] for c in clips if c['camera'] in held_cams and c['date'] == d)
            # Embargo all clips sharing either the held-out camera group or the held-out date.
            train_clips = sorted(c['id'] for c in clips if c['camera'] not in held_cams and c['date'] != d)
            embargoed = sorted(c['id'] for c in clips if (c['camera'] in held_cams) != (c['date'] == d))
            joint_folds[f'cam{fold_idx}__{d}'] = {
                'held_out_cameras': sorted(held_cams),
                'held_out_date': d,
                'held_out_clips': val_clips,
                'train_clips': train_clips,
                'embargoed_clips': embargoed,
                'held_out_positive_boxes': sum(int(c['positive_boxes']) for c in clips if c['id'] in set(val_clips)),
            }

    return {
        'camera_folds': camera_folds,
        'date_folds': date_folds,
        'joint_embargo_folds': joint_folds,
        'camera_box_counts': dict(sorted(cam_boxes.items())),
        'dates': sorted_dates,
    }


def paired_camera_bootstrap(
    per_camera_a: dict[str, dict[str, Any]],
    per_camera_b: dict[str, dict[str, Any]],
    *,
    metric_key: str = 'recall_iou50',
    exclude_cameras: set[str] | None = None,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired percentile bootstrap of (A - B) camera-macro difference over labeled cameras."""
    exclude = exclude_cameras or set()
    cams = sorted(
        cam for cam in per_camera_a
        if cam not in exclude and cam in per_camera_b
        and per_camera_a[cam].get('known_boxes', 0) > 0
        and per_camera_b[cam].get('known_boxes', 0) > 0
    )
    if not cams:
        return {'cameras': 0, 'mean_diff': None, 'ci95_low': None, 'ci95_high': None}
    vals_a = np.array([float(per_camera_a[c][metric_key]) for c in cams], dtype=np.float64)
    vals_b = np.array([float(per_camera_b[c][metric_key]) for c in cams], dtype=np.float64)
    diffs = vals_a - vals_b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cams), size=(n_resamples, len(cams)))
    boot = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        'cameras': len(cams),
        'camera_ids': cams,
        'mean_a': float(vals_a.mean()),
        'mean_b': float(vals_b.mean()),
        'mean_diff': float(diffs.mean()),
        'ci95_low': float(lo),
        'ci95_high': float(hi),
        'wins_a': int((diffs > 0).sum()),
        'ties': int((diffs == 0).sum()),
        'losses_a': int((diffs < 0).sum()),
        'per_camera_diff': {c: float(d) for c, d in zip(cams, diffs)},
        'seed': seed,
        'n_resamples': n_resamples,
    }


def decompose_saved_predictions(
    preds_dir: Path,
    *,
    split: str = 'train',
    root: Path = ROOT,
    catalog: Path = CATALOG,
    target_mode: str = 'observations',
) -> dict[str, Any]:
    """Reproduce the exact target-level diagnostic decomposition on saved predictions."""
    import pyarrow.parquet as pq

    root = Path(root)
    preds_dir = Path(preds_dir)
    manifest = json.loads((root / catalog / f'{split}.json').read_text())
    clips = manifest['streams']

    bins = {
        'no_proposal_on_frame': 0,
        'proposals_elsewhere_zero_overlap': 0,
        'iou_gt0_lt010': 0,
        'iou_010_lt030': 0,
        'iou_030_lt050': 0,
        'iou_ge050_unmatched': 0,
        'matched_one_to_one_050': 0,
    }
    low_speed_total = 0
    low_speed_exact_repeat = 0
    g299_low_speed = 0
    low_speed_missed_050 = 0
    missed_with_earlier_match = 0
    missed_without_earlier_match = 0
    missed_match_1s = 0
    missed_overlap_1s = 0
    missed_match_5s = 0
    missed_overlap_5s = 0

    for clip in clips:
        if not clip.get('positives'):
            continue
        cid = clip['id']
        cam = clip['camera']
        fps = clip['nominal_fps'][0] / float(clip['nominal_fps'][1])
        rows = pq.read_table(preds_dir / f'{cid}.parquet').to_pylist()
        rows_by_idx = {int(r['display_index']): r for r in rows}

        # Load raw target rows to preserve track_id for exact-repeat and recency checks.
        raw_rows = pq.read_table(root / clip['positives']).to_pylist()
        targets_by_frame, _ = load_clip_targets(clip, root=root)

        # Group raw rows by frame while keeping track_id and exact scorer speed/xyxy.
        raw_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
        by_track_pts: dict[int, list[tuple[int, float, float, float, list[float]]]] = defaultdict(list)
        for idx_r, r in enumerate(raw_rows):
            x1, y1, x2, y2 = [float(v) for v in r['xyxy']]
            raw_by_frame[int(r['display_index'])].append({
                'row_idx': idx_r,
                'xyxy': [x1, y1, x2, y2],
                'track_id': int(r['track_id']),
                'identity_valid': bool(r['identity_valid']),
            })
            if r['identity_valid'] and r['track_id'] >= 0:
                by_track_pts[int(r['track_id'])].append(
                    (int(r['display_index']), int(r['display_index']) / fps, 0.5 * (x1 + x2), 0.5 * (y1 + y2), [x1, y1, x2, y2])
                )

        speed_by_row: dict[int, float | None] = {}
        exact_repeat_by_row: dict[int, bool] = {}
        for tid, pts in by_track_pts.items():
            pts.sort(key=lambda x: x[0])
            # Map display_index -> xyxy for exact preceding frame repeat check.
            frame_to_box = {f: b for f, _, _, _, b in pts}
            for k, (f_idx, t, cx, cy, box) in enumerate(pts):
                prev_box = frame_to_box.get(f_idx - 1)
                exact_repeat_by_row[f_idx * 1_000_000 + tid] = (prev_box == box)
                if len(pts) < 2:
                    sp = None
                elif k == 0:
                    dt = pts[1][1] - t
                    sp = np.hypot(pts[1][2] - cx, pts[1][3] - cy) / dt if dt > 0 else None
                elif k == len(pts) - 1:
                    dt = t - pts[k - 1][1]
                    sp = np.hypot(cx - pts[k - 1][2], cy - pts[k - 1][3]) / dt if dt > 0 else None
                else:
                    dt = pts[k + 1][1] - pts[k - 1][1]
                    sp = np.hypot(pts[k + 1][2] - pts[k - 1][2], pts[k + 1][3] - pts[k - 1][3]) / dt if dt > 0 else None
                speed_by_row[f_idx * 1_000_000 + tid] = float(sp) if sp is not None else None

        last_match_by_tid: dict[int, tuple[int, np.ndarray]] = {}
        for f_idx in sorted(targets_by_frame):
            pred_row = rows_by_idx[f_idx]
            if target_mode == 'observations':
                p_list = pred_row['obs_boxes_xyxy']
            else:
                p_list = pred_row['track_boxes_xyxy']
            pred_boxes = np.asarray(p_list, dtype=np.float64).reshape(-1, 4) if p_list else np.zeros((0, 4), dtype=np.float64)

            items = raw_by_frame[f_idx]
            tgt_boxes = np.array([it['xyxy'] for it in items], dtype=np.float64)
            ious = compute_iou_matrix(pred_boxes, tgt_boxes)
            best_ious = ious.max(axis=0) if len(pred_boxes) else np.zeros(len(tgt_boxes), dtype=np.float64)
            # Hungarian one-to-one assignment at IoU >= 0.50 returning matched (pred_idx, tgt_idx).
            valid = ious >= 0.50
            matched_pred_for_tgt: dict[int, int] = {}
            if len(pred_boxes) and len(tgt_boxes) and np.any(valid):
                cost = np.where(valid, 1.0 - ious, 1e6)
                rs, cs = __import__('scipy.optimize', fromlist=['linear_sum_assignment']).linear_sum_assignment(cost)
                for r, c in zip(rs, cs):
                    if valid[r, c]:
                        matched_pred_for_tgt[int(c)] = int(r)

            for j, it in enumerate(items):
                bi = float(best_ious[j])
                is_matched = j in matched_pred_for_tgt
                if len(pred_boxes) == 0:
                    bins['no_proposal_on_frame'] += 1
                elif bi == 0.0:
                    bins['proposals_elsewhere_zero_overlap'] += 1
                elif bi < 0.10:
                    bins['iou_gt0_lt010'] += 1
                elif bi < 0.30:
                    bins['iou_010_lt030'] += 1
                elif bi < 0.50:
                    bins['iou_030_lt050'] += 1
                elif not is_matched:
                    bins['iou_ge050_unmatched'] += 1
                else:
                    bins['matched_one_to_one_050'] += 1

                tid = it['track_id']
                if it['identity_valid'] and tid >= 0:
                    key = f_idx * 1_000_000 + tid
                    sp = speed_by_row.get(key)
                    if sp is not None and sp <= 1.0:
                        low_speed_total += 1
                        if exact_repeat_by_row.get(key, False):
                            low_speed_exact_repeat += 1
                        if cam == 'G299':
                            g299_low_speed += 1
                        if not is_matched:
                            low_speed_missed_050 += 1
                            prev = last_match_by_tid.get(tid)
                            if prev is None:
                                missed_without_earlier_match += 1
                            else:
                                missed_with_earlier_match += 1
                                prev_f, prev_box = prev
                                age_s = (f_idx - prev_f) / fps
                                ov = float(compute_iou_matrix(prev_box[None, :], tgt_boxes[j:j + 1])[0, 0])
                                if age_s <= 1.0:
                                    missed_match_1s += 1
                                    if ov >= 0.50:
                                        missed_overlap_1s += 1
                                if age_s <= 5.0:
                                    missed_match_5s += 1
                                    if ov >= 0.50:
                                        missed_overlap_5s += 1

            # Update earlier match strictly after scoring current frame.
            for j, it in enumerate(items):
                if it['identity_valid'] and it['track_id'] >= 0 and j in matched_pred_for_tgt:
                    last_match_by_tid[it['track_id']] = (f_idx, pred_boxes[matched_pred_for_tgt[j]].copy())

    return {
        'target_bins': bins,
        'total_targets': sum(bins.values()),
        'low_speed_total': low_speed_total,
        'low_speed_exact_repeat': low_speed_exact_repeat,
        'g299_low_speed': g299_low_speed,
        'low_speed_missed_050': low_speed_missed_050,
        'missed_with_earlier_match': missed_with_earlier_match,
        'missed_without_earlier_match': missed_without_earlier_match,
        'missed_match_1s': missed_match_1s,
        'missed_overlap_1s': missed_overlap_1s,
        'missed_match_5s': missed_match_5s,
        'missed_overlap_5s': missed_overlap_5s,
    }
