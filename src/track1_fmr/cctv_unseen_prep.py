"""Phase A training-ready dataset preparation for Unseen-Evidence and Track 1 fitting on MEVA development."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.common import ROOT, atomic_json, digest
from track1_fmr.cctv_data import CATALOG, iter_clip
from track1_fmr.cctv_scorer import _motion_stratum, _size_stratum, compute_iou_matrix, match_one_to_one

FORECAST_ANCHOR_SCHEMA = pa.schema([
    ('clip_id', pa.string()),
    ('camera', pa.string()),
    ('date', pa.string()),
    ('cam_fold', pa.string()),
    ('date_fold', pa.string()),
    ('joint_embargo_id', pa.string()),
    ('native_w', pa.int32()),
    ('native_h', pa.int32()),
    ('display_index', pa.int32()),
    ('track_id', pa.int64()),
    ('box_t_xyxy', pa.list_(pa.float32(), 4)),
    ('cx_t', pa.float32()),
    ('cy_t', pa.float32()),
    ('cx_tm1', pa.float32()),
    ('cy_tm1', pa.float32()),
    ('cx_tp1', pa.float32()),
    ('cy_tp1', pa.float32()),
    ('cx_tp5', pa.float32()),
    ('cy_tp5', pa.float32()),
    ('speed_px_s', pa.float32()),
    ('motion_stratum', pa.string()),
    ('size_stratum', pa.string()),
    ('common_init_mog640', pa.bool_()),
    ('common_init_pyr640', pa.bool_()),
    ('peer_count_valid', pa.int32()),
])

POLICY_EPISODE_SCHEMA = pa.schema([
    ('clip_id', pa.string()),
    ('camera', pa.string()),
    ('date', pa.string()),
    ('cam_fold', pa.string()),
    ('date_fold', pa.string()),
    ('joint_embargo_id', pa.string()),
    ('track_id', pa.int64()),
    ('t_last_obs', pa.int32()),
    ('t_gap_start', pa.int32()),
    ('last_obs_box_xyxy', pa.list_(pa.float32(), 4)),
    ('gt_present_t1', pa.bool_()),
    ('gt_present_t5', pa.bool_()),
    ('gt_present_any_5s', pa.bool_()),
    ('gt_supervised_t1', pa.bool_()),
    ('gt_supervised_any_5s', pa.bool_()),
    ('mog640_reacquired_5s', pa.bool_()),
    ('gt_gap_frames_until_exit', pa.int32()),
])


def _fold_lookup(folds_doc: dict[str, Any]) -> tuple[dict[str, str], dict[str, str], dict[tuple[str, str], str]]:
    folds = folds_doc['folds']
    cam_fold_by_cam: dict[str, str] = {}
    for fname, fmeta in folds['camera_folds'].items():
        for cam in fmeta['labeled_cameras'] + fmeta['unlabeled_cameras']:
            cam_fold_by_cam[cam] = fname
    date_fold_by_date = {dmeta['held_out_date']: dname for dname, dmeta in folds['date_folds'].items()}
    joint_by_pair: dict[tuple[str, str], str] = {}
    for jname, jmeta in folds['joint_embargo_folds'].items():
        d = jmeta['held_out_date']
        for cam in jmeta['held_out_cameras']:
            joint_by_pair[(cam, d)] = jname
    return cam_fold_by_cam, date_fold_by_date, joint_by_pair


def _causal_match_track_ids(
    gt_frame_rows: list[dict[str, Any]],
    pred_boxes_xyxy: list[list[float]],
    iou_thresh: float = 0.50,
) -> set[int]:
    if not gt_frame_rows or not pred_boxes_xyxy:
        return set()
    gt_boxes = np.asarray([r['xyxy'] for r in gt_frame_rows], dtype=np.float64).reshape(-1, 4)
    p_boxes = np.asarray(pred_boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    matched = match_one_to_one(compute_iou_matrix(p_boxes, gt_boxes), iou_thresh)
    return {int(gt_frame_rows[i]['track_id']) for i, m in enumerate(matched) if m and gt_frame_rows[i]['identity_valid']}


def build_fit_training_tables(
    *,
    root: Path = ROOT,
    catalog: Path = CATALOG,
    preds_tag_dir: Path | None = None,
    burst_manifest_path: Path | None = None,
    folds_path: Path | None = None,
    out_dir: Path,
) -> dict[str, Any]:
    """Build fit_clips-only forecast anchors and H_present/H_departed policy transition tables."""
    root = Path(root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_dir = preds_tag_dir or (root / 'work/track1_fmr/next_exp_v1/predictions')
    b_path = burst_manifest_path or (root / 'work/track1_fmr/cctv_bursts_v1/burst_manifest.json')
    f_path = folds_path or (root / 'reports/track1_fmr/cctv_curation/frozen_dev_folds.json')

    bman = json.loads(b_path.read_text())
    fit_ids = set(bman['fit_clips'])
    eval_ids = set(bman['burst_eval_clips'])
    if fit_ids & eval_ids:
        raise ValueError(f'Leakage between fit_clips and burst_eval_clips: {sorted(fit_ids & eval_ids)}')

    folds_doc = json.loads(f_path.read_text())
    cam_fold_map, date_fold_map, joint_map = _fold_lookup(folds_doc)

    train_manifest = json.loads((root / catalog / 'train.json').read_text())
    fit_clips = sorted((c for c in train_manifest['streams'] if c['id'] in fit_ids), key=lambda c: c['id'])
    if len(fit_clips) != len(fit_ids):
        raise ValueError(f'Expected {len(fit_ids)} fit_clips, found {len(fit_clips)}')

    forecast_rows: list[dict[str, Any]] = []
    policy_rows: list[dict[str, Any]] = []

    for clip in fit_clips:
        if not clip.get('positives'):
            continue
        cid = clip['id']
        cam = clip['camera']
        date = clip['date']
        nw, nh = int(clip['native_wh'][0]), int(clip['native_wh'][1])
        fps = clip['nominal_fps'][0] / float(clip['nominal_fps'][1])
        cf = cam_fold_map[cam]
        df = date_fold_map[date]
        jf = joint_map[(cam, date)]

        pos_rows = pq.read_table(root / clip['positives']).to_pylist()
        by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
        by_track: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)
        for r in pos_rows:
            fidx = int(r['display_index'])
            by_frame[fidx].append(r)
            if r['identity_valid'] and int(r['track_id']) >= 0:
                by_track[int(r['track_id'])][fidx] = r

        mog_p = preds_dir / 'mog2_640' / f'{cid}.parquet'
        pyr_p = preds_dir / 'pyr_mog2_640' / f'{cid}.parquet'
        mog_obs = (
            {int(r['display_index']): r['obs_boxes_xyxy'] for r in pq.read_table(mog_p, columns=['display_index', 'obs_boxes_xyxy']).to_pylist()}
            if mog_p.is_file() else {}
        )
        pyr_obs = (
            {int(r['display_index']): r['obs_boxes_xyxy'] for r in pq.read_table(pyr_p, columns=['display_index', 'obs_boxes_xyxy']).to_pylist()}
            if pyr_p.is_file() else {}
        )

        # Precompute causal common-init matches per frame once.
        mog_matched_by_f: dict[int, set[int]] = {}
        pyr_matched_by_f: dict[int, set[int]] = {}
        for fidx, frows in by_frame.items():
            mog_matched_by_f[fidx] = _causal_match_track_ids(frows, mog_obs.get(fidx, []))
            pyr_matched_by_f[fidx] = _causal_match_track_ids(frows, pyr_obs.get(fidx, []))

        # 1. Eligible forecast anchors (t-1, t, t+1, t+5 all annotated for the same identity-valid track).
        for tid, tmap in by_track.items():
            for t in sorted(tmap):
                if not ((t - 1) in tmap and (t + 1) in tmap and (t + 5) in tmap):
                    continue
                b_tm1 = tmap[t - 1]['xyxy']
                b_t = tmap[t]['xyxy']
                b_tp1 = tmap[t + 1]['xyxy']
                b_tp5 = tmap[t + 5]['xyxy']
                cx_tm1, cy_tm1 = 0.5 * (b_tm1[0] + b_tm1[2]), 0.5 * (b_tm1[1] + b_tm1[3])
                cx_t, cy_t = 0.5 * (b_t[0] + b_t[2]), 0.5 * (b_t[1] + b_t[3])
                cx_tp1, cy_tp1 = 0.5 * (b_tp1[0] + b_tp1[2]), 0.5 * (b_tp1[1] + b_tp1[3])
                cx_tp5, cy_tp5 = 0.5 * (b_tp5[0] + b_tp5[2]), 0.5 * (b_tp5[1] + b_tp5[3])
                speed = float(np.hypot(cx_tp1 - cx_tm1, cy_tp1 - cy_tm1) * (fps / 2.0))
                peers = sum(1 for ptid, ptmap in by_track.items() if ptid != tid and (t - 1) in ptmap and t in ptmap)
                forecast_rows.append({
                    'clip_id': cid, 'camera': cam, 'date': date, 'cam_fold': cf, 'date_fold': df, 'joint_embargo_id': jf,
                    'native_w': nw, 'native_h': nh, 'display_index': t, 'track_id': tid,
                    'box_t_xyxy': [float(v) for v in b_t],
                    'cx_t': float(cx_t), 'cy_t': float(cy_t),
                    'cx_tm1': float(cx_tm1), 'cy_tm1': float(cy_tm1),
                    'cx_tp1': float(cx_tp1), 'cy_tp1': float(cy_tp1),
                    'cx_tp5': float(cx_tp5), 'cy_tp5': float(cy_tp5),
                    'speed_px_s': speed,
                    'motion_stratum': _motion_stratum(speed),
                    'size_stratum': _size_stratum(b_t),
                    'common_init_mog640': tid in mog_matched_by_f.get(t, ()),
                    'common_init_pyr640': tid in pyr_matched_by_f.get(t, ()),
                    'peer_count_valid': int(peers),
                })

            # 2. Policy ambiguity episodes (track had MOG2(640) support at t, then loses detector support at t+1).
            matched_frames = sorted(f for f in tmap if tid in mog_matched_by_f.get(f, ()))
            horizon_5s = max(1, int(round(5.0 * fps)))
            for f_obs in matched_frames:
                f_next = f_obs + 1
                if f_next >= int(clip['frames']):
                    continue
                if tid in mog_matched_by_f.get(f_next, ()):
                    continue  # Still observed by detector, no loss-of-support transition.
                gt_t1 = f_next in tmap
                gt_t5 = (f_obs + 5) in tmap
                gt_5s = any((f_next + dt) in tmap for dt in range(horizon_5s))
                sup_t1 = f_next in by_frame
                sup_5s = any((f_next + dt) in by_frame for dt in range(horizon_5s))
                reacq_5s = any(tid in mog_matched_by_f.get(f_next + dt, ()) for dt in range(horizon_5s))
                last_gt = f_obs
                while (last_gt + 1) in tmap and (last_gt - f_obs) <= horizon_5s:
                    last_gt += 1
                policy_rows.append({
                    'clip_id': cid, 'camera': cam, 'date': date, 'cam_fold': cf, 'date_fold': df, 'joint_embargo_id': jf,
                    'track_id': tid, 't_last_obs': int(f_obs), 't_gap_start': int(f_next),
                    'last_obs_box_xyxy': [float(v) for v in tmap[f_obs]['xyxy']],
                    'gt_present_t1': bool(gt_t1),
                    'gt_present_t5': bool(gt_t5),
                    'gt_present_any_5s': bool(gt_5s),
                    'gt_supervised_t1': bool(sup_t1),
                    'gt_supervised_any_5s': bool(sup_5s),
                    'mog640_reacquired_5s': bool(reacq_5s),
                    'gt_gap_frames_until_exit': int(last_gt - f_obs),
                })

    anc_path = out_dir / 'fit_forecast_anchors.parquet'
    pol_path = out_dir / 'fit_policy_episodes.parquet'
    pq.write_table(pa.Table.from_pylist(forecast_rows, schema=FORECAST_ANCHOR_SCHEMA), anc_path, compression='zstd', version='2.6')
    pq.write_table(pa.Table.from_pylist(policy_rows, schema=POLICY_EPISODE_SCHEMA), pol_path, compression='zstd', version='2.6')

    by_motion = Counter(r['motion_stratum'] for r in forecast_rows)
    summary = {
        'fit_clips_count': len(fit_clips),
        'fit_clips_with_positives': sum(1 for c in fit_clips if c['positive_boxes'] > 0),
        'forecast_anchors_total': len(forecast_rows),
        'forecast_anchors_common_init_mog640': sum(1 for r in forecast_rows if r['common_init_mog640']),
        'forecast_anchors_common_init_pyr640': sum(1 for r in forecast_rows if r['common_init_pyr640']),
        'forecast_anchors_with_peers': sum(1 for r in forecast_rows if r['peer_count_valid'] >= 1),
        'forecast_anchors_by_motion': dict(by_motion),
        'policy_episodes_total': len(policy_rows),
        'policy_episodes_supervised_t1': sum(1 for r in policy_rows if r['gt_supervised_t1']),
        'policy_episodes_supervised_5s': sum(1 for r in policy_rows if r['gt_supervised_any_5s']),
        'policy_episodes_gt_present_t1': sum(1 for r in policy_rows if r['gt_present_t1']),
        'policy_episodes_gt_present_5s': sum(1 for r in policy_rows if r['gt_present_any_5s']),
        'policy_episodes_reacquired_5s': sum(1 for r in policy_rows if r['mog640_reacquired_5s']),
        'fit_forecast_anchors_sha256': digest(anc_path),
        'fit_policy_episodes_sha256': digest(pol_path),
    }
    return summary


def build_eval_dense_horizon_and_adjudication_pack(
    *,
    root: Path = ROOT,
    catalog: Path = CATALOG,
    burst_dir: Path | None = None,
    out_dir: Path,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Prepare dense [t-5..t+5] unseen-horizon evaluation windows on burst_eval_clips and disagreement adjudication pack."""
    root = Path(root)
    bdir = burst_dir or (root / 'work/track1_fmr/cctv_bursts_v1')
    out_dir = Path(out_dir)
    img_dir = out_dir / 'dense_frames'
    img_dir.mkdir(parents=True, exist_ok=True)

    bman = json.loads((bdir / 'burst_manifest.json').read_text())
    dis = json.loads((bdir / 'disagreements.json').read_text())
    fit_ids = set(bman['fit_clips'])
    eval_ids = set(bman['burst_eval_clips'])
    if fit_ids & eval_ids:
        raise ValueError('fit_clips and burst_eval_clips must be strictly disjoint')

    train_manifest = json.loads((root / catalog / 'train.json').read_text())
    clip_lookup = {c['id']: c for c in train_manifest['streams']}
    rng = np.random.default_rng(seed)

    # Select dense 11-frame evaluation bursts from burst_eval_clips:
    # - All 16 challenge bursts (centered at burst midpoint where t-5..t+5 fits inside [first, stop))
    # - 16 stratified natural bursts (1 per camera from the natural cohort not already covered)
    selected_specs: list[dict[str, Any]] = []
    seen_cams_nat: set[str] = set()
    for b in bman['bursts']:
        cid = b['clip_id']
        if cid not in eval_ids:
            raise ValueError(f'Burst {b["burst_id"]} is not in burst_eval_clips')
        clip = clip_lookup[cid]
        if b['cohort'] == 'challenge':
            mid = min(clip['frames'] - 6, max(5, (b['first'] + b['stop']) // 2))
            selected_specs.append({
                'dense_id': f'dense_{b["burst_id"]}',
                'source_burst_id': b['burst_id'],
                'cohort': 'challenge',
                'category': b['challenge_category'],
                'clip_id': cid,
                'camera': b['camera'],
                'origin_index': int(mid),
                'first': int(mid - 5),
                'stop': int(mid + 6),
            })

    nat_pool = sorted((b for b in bman['bursts'] if b['cohort'] == 'natural'), key=lambda x: x['burst_id'])
    for b in nat_pool:
        cam = b['camera']
        if cam in seen_cams_nat:
            continue
        seen_cams_nat.add(cam)
        cid = b['clip_id']
        clip = clip_lookup[cid]
        lo = max(5, b['first'] + 5)
        hi = min(clip['frames'] - 6, b['stop'] - 6)
        origin = int(rng.integers(lo, max(lo + 1, hi)))
        selected_specs.append({
            'dense_id': f'dense_{b["burst_id"]}',
            'source_burst_id': b['burst_id'],
            'cohort': 'natural',
            'category': 'natural_dense',
            'clip_id': cid,
            'camera': cam,
            'origin_index': origin,
            'first': int(origin - 5),
            'stop': int(origin + 6),
        })

    by_clip: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for spec in selected_specs:
        by_clip[spec['clip_id']].append(spec)

    for cid, specs in sorted(by_clip.items()):
        clip = clip_lookup[cid]
        needed_ranges = [(s['first'], s['stop']) for s in specs]
        needed_idx = {idx for a, b_idx in needed_ranges for idx in range(a, b_idx)}
        max_idx = max(needed_idx)
        frames_cache: dict[int, tuple[int, float, Path, str]] = {}
        for samp in iter_clip(clip, root, stop=max_idx + 1, with_targets=False):
            fidx = int(samp['display_index'])
            if fidx not in needed_idx:
                continue
            p = img_dir / f'{cid}_{fidx:05d}.jpg'
            if not p.is_file():
                im = Image.fromarray(samp['rgb'])
                im.thumbnail((960, 960), Image.Resampling.LANCZOS)
                im.save(p, 'JPEG', quality=95)
            frames_cache[fidx] = (int(samp['raw_pts']), float(samp['time_seconds']), p, digest(p))
        for spec in specs:
            spec['native_wh'] = list(clip['native_wh'])
            spec['frames'] = []
            for offset, fidx in enumerate(range(spec['first'], spec['stop']), start=-5):
                pts, ts, p, sha = frames_cache[fidx]
                spec['frames'].append({
                    'rel_offset': offset,
                    'display_index': fidx,
                    'raw_pts': pts,
                    'time_seconds': ts,
                    'image_path': str(p.relative_to(root)),
                    'image_sha256': sha,
                })

    eval_manifest = {
        'version': 1,
        'seed': seed,
        'fit_clips_count': len(fit_ids),
        'burst_eval_clips_count': len(eval_ids),
        'dense_windows_count': len(selected_specs),
        'total_extracted_frames': sum(len(s['frames']) for s in selected_specs),
        'windows': selected_specs,
    }
    eval_path = out_dir / 'eval_unseen_horizons.json'
    atomic_json(eval_path, eval_manifest)

    # Human adjudication bundle combining 12 double-review bursts (disagreements) with extracted dense origin frames.
    adjudication_items = []
    burst_by_id = {b['burst_id']: b for b in bman['bursts']}
    for bid in bman['double_review_burst_ids']:
        b = burst_by_id[bid]
        adjudication_items.append({
            'burst_id': bid,
            'clip_id': b['clip_id'],
            'camera': b['camera'],
            'category': b['challenge_category'],
            'samples': b['samples'],
            'disagreement': dis['per_burst'].get(bid, {}),
            'qwen_review_path': f'work/track1_fmr/cctv_bursts_v1/qwen_reviews/{bid}.json',
            'gemma_review_path': f'work/track1_fmr/cctv_bursts_v1/gemma_reviews/{bid}.json',
            'human_adjudicated': False,
        })
    adj_path = out_dir / 'adjudication_pack.json'
    atomic_json(adj_path, {
        'double_review_bursts': len(adjudication_items),
        'raw_agreement_f1_iou30': dis.get('agreement_f1_iou30'),
        'items': adjudication_items,
    })

    return {
        'dense_windows_count': len(selected_specs),
        'total_extracted_frames': eval_manifest['total_extracted_frames'],
        'eval_unseen_horizons_sha256': digest(eval_path),
        'adjudication_pack_sha256': digest(adj_path),
    }
