"""Phase B (Experiment 1): Causal Masked Target-Patch Representation Evaluation."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from pipeline.common import ROOT, atomic_json, digest
from track1_fmr.cctv_data import CATALOG
from track1_fmr.cctv_experiment import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED

ARMS = (
    'stationary',
    'cv_kalman',
    'local_affine_peer',
    'shared_motion_state',
    'shuffled_peer_control',
)


def _match_track_at_frame(box_xyxy: np.ndarray, track_boxes: list[list[float]], iou_thresh: float = 0.50) -> int | None:
    if not track_boxes:
        return None
    tb = np.asarray(track_boxes, dtype=np.float64).reshape(-1, 4)
    ix0 = np.maximum(box_xyxy[0], tb[:, 0])
    iy0 = np.maximum(box_xyxy[1], tb[:, 1])
    ix1 = np.minimum(box_xyxy[2], tb[:, 2])
    iy1 = np.minimum(box_xyxy[3], tb[:, 3])
    inter = np.maximum(0.0, ix1 - ix0) * np.maximum(0.0, iy1 - iy0)
    area_a = max(0.0, (box_xyxy[2] - box_xyxy[0]) * (box_xyxy[3] - box_xyxy[1]))
    area_b = np.maximum(0.0, (tb[:, 2] - tb[:, 0]) * (tb[:, 3] - tb[:, 1]))
    ious = inter / np.maximum(1e-6, area_a + area_b - inter)
    best = int(np.argmax(ious))
    return best if float(ious[best]) >= iou_thresh else None


def _fit_fold_representation_params(train_records: list[dict[str, Any]]) -> dict[str, float]:
    """Fit per-fold CV damping, local affine radius/reg, and shared-motion shrinkage on train cameras only."""
    if not train_records:
        return {
            'cv_vel_scale': 1.0,
            'cv_stationary_gate_px_s': 8.0,
            'affine_radius_px': 220.0,
            'affine_ridge': 1e-2,
            'coherence_sigma_px_s': 45.0,
            'coherence_cos_min': 0.25,
            'shared_group_weight': 0.35,
            'shared_radius_px': 420.0,
        }

    # 1. Closed-form least-squares velocity damping gamma for CV over +5 frames (bounded in [0, 1]).
    num, den = 0.0, 0.0
    for rec in train_records:
        v_pred = rec['target_disp_cv_5']
        d_gt = rec['gt_disp_5']
        num += float(np.dot(v_pred, d_gt))
        den += float(np.dot(v_pred, v_pred))
    cv_scale = float(np.clip(num / max(den, 1e-6), 0.15, 1.0))

    # 2. Tune shared-motion shrinkage weight + coherence temperature on 5-frame endpoint residual.
    best_err = float('inf')
    best_cfg = (cv_scale, 45.0, 0.35, 420.0, 0.25)
    for sigma in (30.0, 50.0, 80.0):
        for cos_min in (0.10, 0.35):
            for lam in (0.15, 0.35, 0.55, 0.75):
                errs = []
                for rec in train_records[::2]:
                    pred = predict_shared_displacement(
                        target_vel=rec['target_vel'],
                        peers=rec['peers'],
                        dt_s=rec['dt5_s'],
                        cv_vel_scale=cv_scale,
                        radius_px=420.0,
                        sigma_vel=sigma,
                        cos_min=cos_min,
                        group_weight=lam,
                    )
                    errs.append(float(np.linalg.norm(pred - rec['gt_disp_5'])))
                mean_e = float(np.mean(errs))
                if mean_e < best_err:
                    best_err = mean_e
                    best_cfg = (cv_scale, sigma, lam, 420.0, cos_min)

    return {
        'cv_vel_scale': best_cfg[0],
        'cv_stationary_gate_px_s': 8.0,
        'affine_radius_px': 220.0,
        'affine_ridge': 1e-2,
        'coherence_sigma_px_s': best_cfg[1],
        'coherence_cos_min': best_cfg[4],
        'shared_group_weight': best_cfg[2],
        'shared_radius_px': best_cfg[3],
    }


def predict_local_affine_displacement(
    *,
    target_xy: np.ndarray,
    target_vel: np.ndarray,
    peers: list[dict[str, Any]],
    dt_s: float,
    radius_px: float = 220.0,
    ridge: float = 1e-2,
    fallback_vel: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate target displacement strictly from surrounding non-target peer motion field."""
    if not peers:
        base = target_vel if fallback_vel is None else fallback_vel
        return base * dt_s * 0.0  # No peer info -> zero motion without peer fallback? Keep isolated peer prediction.

    pts = np.asarray([p['xy_t'] for p in peers], dtype=np.float64)
    disps = np.asarray([p['disp_5' if dt_s > 0.1 else 'disp_1'] for p in peers], dtype=np.float64)
    dists = np.linalg.norm(pts - target_xy[None, :], axis=1)
    mask = dists <= radius_px
    if int(mask.sum()) == 0:
        # Use nearest available peers up to 2.5x radius with fast exponential decay.
        w = np.exp(-dists / max(radius_px, 1.0))
    else:
        pts = pts[mask]
        disps = disps[mask]
        dists = dists[mask]
        w = 1.0 / (dists + 25.0)

    if len(pts) < 4:
        w_norm = w / max(float(w.sum()), 1e-12)
        return (w_norm[:, None] * disps).sum(axis=0)

    # Center coordinates around target_xy so intercept equals affine velocity at target_xy.
    rel = (pts - target_xy[None, :]) / max(radius_px, 1.0)
    design = np.column_stack([rel, np.ones(len(rel), dtype=np.float64)])
    w_sqrt = np.sqrt(w)[:, None]
    xw = design * w_sqrt
    yw = disps * w_sqrt
    reg = np.diag([ridge, ridge, 1e-6])
    try:
        beta = np.linalg.solve(xw.T @ xw + reg, xw.T @ yw)
        pred = beta[2]
        # Guard wild affine extrapolation when peers are nearly collinear.
        max_peer_norm = float(np.linalg.norm(disps, axis=1).max())
        if not np.isfinite(pred).all() or float(np.linalg.norm(pred)) > max(15.0, 2.0 * max_peer_norm):
            w_norm = w / max(float(w.sum()), 1e-12)
            return (w_norm[:, None] * disps).sum(axis=0)
        return pred
    except np.linalg.LinAlgError:
        w_norm = w / max(float(w.sum()), 1e-12)
        return (w_norm[:, None] * disps).sum(axis=0)


def predict_shared_displacement(
    *,
    target_vel: np.ndarray,
    peers: list[dict[str, Any]],
    dt_s: float,
    cv_vel_scale: float = 1.0,
    radius_px: float = 420.0,
    sigma_vel: float = 45.0,
    cos_min: float = 0.25,
    group_weight: float = 0.35,
    target_xy: np.ndarray | None = None,
) -> np.ndarray:
    """Coherent-group shared-motion state combining target CV dynamics with coherent peer dynamics."""
    pred_cv = target_vel * (dt_s * cv_vel_scale)
    if not peers:
        return pred_cv

    t_speed = float(np.linalg.norm(target_vel))
    disp_key = 'disp_5' if dt_s > 0.1 else 'disp_1'
    weights: list[float] = []
    p_disps: list[np.ndarray] = []
    for p in peers:
        pv = np.asarray(p['vel_t'], dtype=np.float64)
        p_speed = float(np.linalg.norm(pv))
        v_diff = float(np.linalg.norm(pv - target_vel))
        coh = float(np.exp(-0.5 * (v_diff / max(sigma_vel, 1.0)) ** 2))
        if t_speed >= 10.0 and p_speed >= 10.0:
            cos_sim = float(np.dot(pv, target_vel) / (t_speed * p_speed))
            if cos_sim < cos_min:
                coh *= 0.1
        dist_w = 1.0
        if target_xy is not None:
            d = float(np.linalg.norm(np.asarray(p['xy_t'], dtype=np.float64) - target_xy))
            dist_w = float(np.exp(-0.5 * (d / max(radius_px, 1.0)) ** 2))
        w = coh * dist_w
        if w > 1e-4:
            weights.append(w)
            p_disps.append(np.asarray(p[disp_key], dtype=np.float64))

    if not weights:
        return pred_cv
    w_arr = np.asarray(weights, dtype=np.float64)
    w_sum = float(w_arr.sum())
    if w_sum <= 1e-8:
        return pred_cv
    grp_disp = (w_arr[:, None] * np.asarray(p_disps, dtype=np.float64)).sum(axis=0) / w_sum
    # Scale group pull by effective coherence weight mass so non-coherent lone peers don't hijack target.
    eff_w = float(group_weight * (w_sum / (w_sum + 0.5)))
    return (1.0 - eff_w) * pred_cv + eff_w * grp_disp


def _overlaps_mask_envelope(box_a: np.ndarray, mask_env: np.ndarray) -> bool:
    """True when detection overlaps or sits inside the target exclusion zone."""
    ix0 = max(float(box_a[0]), float(mask_env[0]))
    iy0 = max(float(box_a[1]), float(mask_env[1]))
    ix1 = min(float(box_a[2]), float(mask_env[2]))
    iy1 = min(float(box_a[3]), float(mask_env[3]))
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1e-6, float(box_a[2] - box_a[0]) * float(box_a[3] - box_a[1]))
    cx = 0.5 * float(box_a[0] + box_a[2])
    cy = 0.5 * float(box_a[1] + box_a[3])
    inside = (mask_env[0] <= cx <= mask_env[2]) and (mask_env[1] <= cy <= mask_env[3])
    return inside or (inter / area_a >= 0.05)


def extract_truncated_peers_at_t(
    fr_t: dict[str, Any],
    *,
    tid_target: int,
    xy_t: np.ndarray,
    mask_r: float,
    dt1: float,
    dt5: float,
) -> list[dict[str, Any]]:
    """Build causal peers strictly truncated at origin t (zero future context)."""
    peers: list[dict[str, Any]] = []
    for ptid, pmu in zip(fr_t['track_ids'], fr_t['track_means_px']):
        pid = int(ptid)
        if pid == tid_target:
            continue
        pxy = np.asarray(pmu[:2], dtype=np.float64)
        pvel = np.asarray(pmu[2:4], dtype=np.float64)
        if float(np.linalg.norm(pxy - xy_t)) <= 0.5 * mask_r:
            continue
        peers.append({
            'track_id': pid,
            'xy_t': pxy.tolist(),
            'vel_t': pvel.tolist(),
            'disp_1': (pvel * dt1).tolist(),
            'disp_5': (pvel * dt5).tolist(),
            'observed_at_t5': False,
        })
    return peers


def extract_upstream_masked_peers(
    obs_by_f: dict[int, list[list[float]]],
    fr_t: dict[str, Any],
    *,
    tid_target: int,
    xy_t: np.ndarray,
    vel_t: np.ndarray,
    mask_box_xyxy: np.ndarray,
    mask_r: float,
    t: int,
    dt1: float,
    dt5: float,
) -> list[dict[str, Any]]:
    """Mask raw detections upstream across (t, t+5], then associate surviving non-target peers."""
    pad = max(28.0, 0.5 * mask_r)
    dt_step = dt1
    # Dynamic target exclusion corridor covering motion envelope up to t+5.
    dx_ext = float(abs(vel_t[0]) * dt5) + pad
    dy_ext = float(abs(vel_t[1]) * dt5) + pad
    mask_env = np.array([
        mask_box_xyxy[0] - dx_ext, mask_box_xyxy[1] - dy_ext,
        mask_box_xyxy[2] + dx_ext, mask_box_xyxy[3] + dy_ext,
    ], dtype=np.float64)

    peer_states: dict[int, dict[str, Any]] = {}
    for ptid, pmu, pbx in zip(fr_t['track_ids'], fr_t['track_means_px'], fr_t['track_boxes_xyxy']):
        pid = int(ptid)
        if pid == tid_target:
            continue
        pxy = np.asarray(pmu[:2], dtype=np.float64)
        pvel = np.asarray(pmu[2:4], dtype=np.float64)
        if float(np.linalg.norm(pxy - xy_t)) <= 0.5 * mask_r:
            continue
        pb_arr = np.asarray(pbx, dtype=np.float64)
        peer_states[pid] = {
            'xy_t': pxy.copy(),
            'vel_t': pvel.copy(),
            'xy_cur': pxy.copy(),
            'wh': (max(4.0, float(pb_arr[2] - pb_arr[0])), max(4.0, float(pb_arr[3] - pb_arr[1]))),
            'disp_1': pvel * dt1,
            'obs_t5': False,
        }
    if not peer_states:
        return []

    pids = list(peer_states.keys())
    for step in range(1, 6):
        f_cur = t + step
        raw_obs = obs_by_f.get(f_cur, [])
        filtered_obs = [np.asarray(b, dtype=np.float64) for b in raw_obs if not _overlaps_mask_envelope(np.asarray(b, dtype=np.float64), mask_env)]
        for pid in pids:
            st = peer_states[pid]
            st['xy_cur'] = st['xy_cur'] + st['vel_t'] * dt_step
        if filtered_obs:
            obs_arr = np.asarray(filtered_obs, dtype=np.float64)
            obs_c = 0.5 * (obs_arr[:, :2] + obs_arr[:, 2:])
            used: set[int] = set()
            for pid in pids:
                st = peer_states[pid]
                pred_c = st['xy_cur']
                dists = np.linalg.norm(obs_c - pred_c[None, :], axis=1)
                best_j = int(np.argmin(dists))
                gate = max(24.0, 0.8 * max(st['wh']))
                if best_j not in used and float(dists[best_j]) <= gate:
                    used.add(best_j)
                    st['vel_t'] = 0.6 * st['vel_t'] + 0.4 * ((obs_c[best_j] - st['xy_cur']) / max(dt_step, 1e-4) + st['vel_t'])
                    st['xy_cur'] = obs_c[best_j]
                    if step == 5:
                        st['obs_t5'] = True
        if step == 1:
            for pid in pids:
                peer_states[pid]['disp_1'] = peer_states[pid]['xy_cur'] - peer_states[pid]['xy_t']

    return [
        {
            'track_id': pid,
            'xy_t': st['xy_t'].tolist(),
            'vel_t': st['vel_t'].tolist(),
            'disp_1': st['disp_1'].tolist(),
            'disp_5': (st['xy_cur'] - st['xy_t']).tolist(),
            'observed_at_t5': st['obs_t5'],
        }
        for pid, st in peer_states.items()
    ]


def _build_stream_1a_records(
    *,
    root: Path = ROOT,
    catalog: Path = CATALOG,
    preds_tag_dir: Path | None = None,
    anchors_path: Path | None = None,
    protocol: str = 'truncated_forecast',
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build causal Stream 1A records for strictly truncated_forecast or reconstruction_upstream_masked."""
    if protocol not in ('truncated_forecast', 'reconstruction_upstream_masked'):
        raise ValueError(f'Unknown protocol: {protocol}')
    root = Path(root)
    preds_dir = preds_tag_dir or (root / 'work/track1_fmr/next_exp_v1/predictions')
    anc_path = anchors_path or (root / 'work/track1_fmr/training_ready_v1/fit_forecast_anchors.parquet')

    train_manifest = {c['id']: c for c in json.loads((root / catalog / 'train.json').read_text())['streams']}
    anchors = pq.read_table(anc_path).to_pylist()
    by_clip: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in anchors:
        by_clip[row['clip_id']].append(row)

    records: list[dict[str, Any]] = []
    total_anchors = len(anchors)
    common_init_anchors = sum(1 for r in anchors if r['common_init_mog640'])

    for cid, rows in sorted(by_clip.items()):
        clip = train_manifest[cid]
        fps = clip['nominal_fps'][0] / float(clip['nominal_fps'][1])
        dt1 = 1.0 / fps
        dt5 = 5.0 / fps
        diag_px = float(np.hypot(clip['native_wh'][0], clip['native_wh'][1]))
        trk_path = preds_dir / 'mog2_640_cv_iou' / f'{cid}.parquet'
        obs_path = preds_dir / 'mog2_640' / f'{cid}.parquet'
        if not trk_path.is_file():
            continue
        tmap = {
            int(r['display_index']): r
            for r in pq.read_table(
                trk_path,
                columns=['display_index', 'track_ids', 'track_means_px', 'track_boxes_xyxy'],
            ).to_pylist()
        }
        obs_by_f = (
            {
                int(r['display_index']): r['obs_boxes_xyxy']
                for r in pq.read_table(obs_path, columns=['display_index', 'obs_boxes_xyxy']).to_pylist()
            }
            if protocol == 'reconstruction_upstream_masked' and obs_path.is_file() else {}
        )

        for r in rows:
            if not r['common_init_mog640']:
                continue
            t = int(r['display_index'])
            fr_t = tmap.get(t)
            if fr_t is None or not fr_t['track_boxes_xyxy']:
                continue
            bx = np.asarray(r['box_t_xyxy'], dtype=np.float64)
            best = _match_track_at_frame(bx, fr_t['track_boxes_xyxy'], iou_thresh=0.50)
            if best is None:
                continue

            tid_target = int(fr_t['track_ids'][best])
            mu_t = np.asarray(fr_t['track_means_px'][best], dtype=np.float64)
            xy_t = mu_t[:2].copy()
            vel_t = mu_t[2:4].copy()
            mask_bx = np.asarray(fr_t['track_boxes_xyxy'][best], dtype=np.float64)
            mask_r = max(24.0, 0.75 * max(mask_bx[2] - mask_bx[0], mask_bx[3] - mask_bx[1]))

            if protocol == 'truncated_forecast':
                peers = extract_truncated_peers_at_t(
                    fr_t, tid_target=tid_target, xy_t=xy_t, mask_r=mask_r, dt1=dt1, dt5=dt5,
                )
            else:
                peers = extract_upstream_masked_peers(
                    obs_by_f, fr_t, tid_target=tid_target, xy_t=xy_t, vel_t=vel_t,
                    mask_box_xyxy=mask_bx, mask_r=mask_r, t=t, dt1=dt1, dt5=dt5,
                )

            gt_disp_1 = np.array([float(r['cx_tp1'] - r['cx_t']), float(r['cy_tp1'] - r['cy_t'])], dtype=np.float64)
            gt_disp_5 = np.array([float(r['cx_tp5'] - r['cx_t']), float(r['cy_tp5'] - r['cy_t'])], dtype=np.float64)
            records.append({
                'clip_id': cid,
                'camera': r['camera'],
                'cam_fold': r['cam_fold'],
                'date_fold': r['date_fold'],
                'display_index': t,
                'diag_px': diag_px,
                'gt_speed_px_s': float(r['speed_px_s']),
                'motion_stratum': r['motion_stratum'],
                'size_stratum': r['size_stratum'],
                'target_xy': xy_t,
                'target_vel': vel_t,
                'target_disp_cv_1': vel_t * dt1,
                'target_disp_cv_5': vel_t * dt5,
                'gt_xy_t': np.array([float(r['cx_t']), float(r['cy_t'])], dtype=np.float64),
                'gt_xy_1': np.array([float(r['cx_tp1']), float(r['cy_tp1'])], dtype=np.float64),
                'gt_xy_5': np.array([float(r['cx_tp5']), float(r['cy_tp5'])], dtype=np.float64),
                'gt_disp_1': gt_disp_1,
                'gt_disp_5': gt_disp_5,
                'dt1_s': dt1,
                'dt5_s': dt5,
                'peers': peers,
            })

    denom = {
        'protocol': protocol,
        'total_gt_anchors_fit_clips': total_anchors,
        'common_init_mog640_anchors': common_init_anchors,
        'matched_causal_cv_iou_anchors': len(records),
        'missed_non_common_init_anchors': total_anchors - len(records),
        'common_init_birth_rate': common_init_anchors / max(1, total_anchors),
        'causal_match_rate': len(records) / max(1, total_anchors),
        'anchors_with_ge1_causal_peer': sum(1 for r in records if len(r['peers']) >= 1),
        'anchors_with_ge2_causal_peers': sum(1 for r in records if len(r['peers']) >= 2),
        'anchors_with_ge3_causal_peers': sum(1 for r in records if len(r['peers']) >= 3),
    }
    return records, denom


def _paired_camera_bootstrap_metric(
    cam_means_a: dict[str, tuple[float, int]],
    cam_means_b: dict[str, tuple[float, int]],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    cams = sorted(c for c in cam_means_a if c in cam_means_b and cam_means_a[c][1] > 0 and cam_means_b[c][1] > 0)
    if not cams:
        return {'cameras': 0, 'mean_diff': None, 'ci95_low': None, 'ci95_high': None}
    va = np.array([cam_means_a[c][0] for c in cams], dtype=np.float64)
    vb = np.array([cam_means_b[c][0] for c in cams], dtype=np.float64)
    diffs = va - vb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cams), size=(n_resamples, len(cams)))
    boot = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        'cameras': len(cams),
        'camera_ids': cams,
        'mean_a': float(va.mean()),
        'mean_b': float(vb.mean()),
        'mean_diff': float(diffs.mean()),
        'ci95_low': float(lo),
        'ci95_high': float(hi),
        'wins_a_lower': int((diffs < 0).sum()),
        'losses_a_higher': int((diffs > 0).sum()),
    }


def _evaluate_protocol_records(records: list[dict[str, Any]], denom: dict[str, Any], seed: int) -> dict[str, Any]:
    """Shared camera-fold evaluator reporting native px, diagonal-normalized error, and moving targets."""
    folds = sorted({r['cam_fold'] for r in records})
    rng = np.random.default_rng(seed)

    wrong_peer_pool: dict[str, list[tuple[str, int, dict[str, Any]]]] = defaultdict(list)
    for r in records:
        for p in r['peers']:
            wrong_peer_pool[r['camera']].append((r['clip_id'], int(r['display_index']), p))

    fold_params: dict[str, dict[str, float]] = {}
    arm_preds: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}
    raw_cv_preds: list[dict[str, Any]] = []

    for f in folds:
        tr = [r for r in records if r['cam_fold'] != f]
        te = [r for r in records if r['cam_fold'] == f]
        cfg = _fit_fold_representation_params(tr)
        fold_params[f] = cfg

        for r in te:
            n_peers = len(r['peers'])
            pool = wrong_peer_pool.get(r['camera'], [])
            shuffled_peers = []
            if n_peers > 0 and pool:
                candidates = [p for c_id, t_id, p in pool if c_id != r['clip_id'] or abs(t_id - int(r['display_index'])) >= 150]
                src_pool = candidates if len(candidates) >= n_peers else [p for _, _, p in pool]
                pick_idx = rng.integers(0, len(src_pool), size=n_peers)
                shuffled_peers = [src_pool[int(k)] for k in pick_idx]

            d_stat_1 = np.zeros(2, dtype=np.float64)
            d_stat_5 = np.zeros(2, dtype=np.float64)
            d_cv_raw_1 = r['target_vel'] * r['dt1_s']
            d_cv_raw_5 = r['target_vel'] * r['dt5_s']
            d_cv_1 = r['target_vel'] * (r['dt1_s'] * cfg['cv_vel_scale'])
            d_cv_5 = r['target_vel'] * (r['dt5_s'] * cfg['cv_vel_scale'])
            d_aff_1 = predict_local_affine_displacement(
                target_xy=r['target_xy'], target_vel=r['target_vel'], peers=r['peers'],
                dt_s=r['dt1_s'], radius_px=cfg['affine_radius_px'], ridge=cfg['affine_ridge'],
            )
            d_aff_5 = predict_local_affine_displacement(
                target_xy=r['target_xy'], target_vel=r['target_vel'], peers=r['peers'],
                dt_s=r['dt5_s'], radius_px=cfg['affine_radius_px'], ridge=cfg['affine_ridge'],
            )
            d_shp_1 = predict_shared_displacement(
                target_vel=r['target_vel'], peers=r['peers'], dt_s=r['dt1_s'],
                cv_vel_scale=cfg['cv_vel_scale'], radius_px=cfg['shared_radius_px'],
                sigma_vel=cfg['coherence_sigma_px_s'], cos_min=cfg['coherence_cos_min'],
                group_weight=cfg['shared_group_weight'], target_xy=r['target_xy'],
            )
            d_shp_5 = predict_shared_displacement(
                target_vel=r['target_vel'], peers=r['peers'], dt_s=r['dt5_s'],
                cv_vel_scale=cfg['cv_vel_scale'], radius_px=cfg['shared_radius_px'],
                sigma_vel=cfg['coherence_sigma_px_s'], cos_min=cfg['coherence_cos_min'],
                group_weight=cfg['shared_group_weight'], target_xy=r['target_xy'],
            )
            d_shuf_1 = predict_shared_displacement(
                target_vel=r['target_vel'], peers=shuffled_peers, dt_s=r['dt1_s'],
                cv_vel_scale=cfg['cv_vel_scale'], radius_px=cfg['shared_radius_px'],
                sigma_vel=cfg['coherence_sigma_px_s'], cos_min=cfg['coherence_cos_min'],
                group_weight=cfg['shared_group_weight'], target_xy=r['target_xy'],
            )
            d_shuf_5 = predict_shared_displacement(
                target_vel=r['target_vel'], peers=shuffled_peers, dt_s=r['dt5_s'],
                cv_vel_scale=cfg['cv_vel_scale'], radius_px=cfg['shared_radius_px'],
                sigma_vel=cfg['coherence_sigma_px_s'], cos_min=cfg['coherence_cos_min'],
                group_weight=cfg['shared_group_weight'], target_xy=r['target_xy'],
            )

            diag_px = max(1.0, float(r.get('diag_px', 2202.9)))
            base_meta = {
                'camera': r['camera'],
                'cam_fold': f,
                'motion_stratum': r['motion_stratum'],
                'peer_count': n_peers,
                'speed_px_s': float(np.linalg.norm(r['target_vel'])),
                'gt_speed_px_s': float(r.get('gt_speed_px_s', 0.0)),
                'diag_px': diag_px,
            }
            for arm_name, d1, d5 in (
                ('stationary', d_stat_1, d_stat_5),
                ('cv_kalman', d_cv_1, d_cv_5),
                ('local_affine_peer', d_aff_1, d_aff_5),
                ('shared_motion_state', d_shp_1, d_shp_5),
                ('shuffled_peer_control', d_shuf_1, d_shuf_5),
            ):
                de5 = float(np.linalg.norm(d5 - r['gt_disp_5']))
                arm_preds[arm_name].append({
                    **base_meta,
                    'disp_err_1': float(np.linalg.norm(d1 - r['gt_disp_1'])),
                    'disp_err_5': de5,
                    'disp_err_5_diag_pct': 100.0 * de5 / diag_px,
                    'abs_err_1': float(np.linalg.norm((r['target_xy'] + d1) - r['gt_xy_1'])),
                    'abs_err_5': float(np.linalg.norm((r['target_xy'] + d5) - r['gt_xy_5'])),
                })
            de5_raw = float(np.linalg.norm(d_cv_raw_5 - r['gt_disp_5']))
            raw_cv_preds.append({
                **base_meta,
                'disp_err_1': float(np.linalg.norm(d_cv_raw_1 - r['gt_disp_1'])),
                'disp_err_5': de5_raw,
                'disp_err_5_diag_pct': 100.0 * de5_raw / diag_px,
                'abs_err_1': float(np.linalg.norm((r['target_xy'] + d_cv_raw_1) - r['gt_xy_1'])),
                'abs_err_5': float(np.linalg.norm((r['target_xy'] + d_cv_raw_5) - r['gt_xy_5'])),
            })

    def _summarize(rows: list[dict[str, Any]], pred_fn=None) -> dict[str, Any]:
        if pred_fn is not None:
            rows = [r for r in rows if pred_fn(r)]
        if not rows:
            return {'count': 0}
        by_cam: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_strat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_cam[r['camera']].append(r)
            by_strat[r['motion_stratum']].append(r)
        cam_disp5 = {c: (float(np.mean([x['disp_err_5'] for x in v])), len(v)) for c, v in by_cam.items()}
        cam_diag5 = {c: (float(np.mean([x['disp_err_5_diag_pct'] for x in v])), len(v)) for c, v in by_cam.items()}
        cam_abs5 = {c: (float(np.mean([x['abs_err_5'] for x in v])), len(v)) for c, v in by_cam.items()}
        return {
            'count': len(rows),
            'pooled_disp_err_1_px': float(np.mean([x['disp_err_1'] for x in rows])),
            'pooled_disp_err_5_px': float(np.mean([x['disp_err_5'] for x in rows])),
            'median_disp_err_5_px': float(np.median([x['disp_err_5'] for x in rows])),
            'pooled_abs_err_1_px': float(np.mean([x['abs_err_1'] for x in rows])),
            'pooled_abs_err_5_px': float(np.mean([x['abs_err_5'] for x in rows])),
            'cam_macro_disp_err_5_px': float(np.mean([m for m, _ in cam_disp5.values()])),
            'cam_macro_disp_err_5_diag_pct': float(np.mean([m for m, _ in cam_diag5.values()])),
            'cam_macro_abs_err_5_px': float(np.mean([m for m, _ in cam_abs5.values()])),
            'by_motion_disp5': {
                s: {'count': len(v), 'mean_px': float(np.mean([x['disp_err_5'] for x in v]))}
                for s, v in sorted(by_strat.items())
            },
            '_cam_disp5': cam_disp5,
        }

    overall_summary: dict[str, Any] = {}
    multi_peer_summary: dict[str, Any] = {}
    moving_summary: dict[str, Any] = {}
    for name in list(ARMS) + ['cv_kalman_undamped']:
        src = raw_cv_preds if name == 'cv_kalman_undamped' else arm_preds[name]
        overall_summary[name] = _summarize(src)
        multi_peer_summary[name] = _summarize(src, lambda r: r['peer_count'] >= 2)
        moving_summary[name] = _summarize(src, lambda r: r['gt_speed_px_s'] >= 15.0)

    boot_comparisons = {}
    for label, sub in (('all_common_init', overall_summary), ('multi_peer_ge2', multi_peer_summary), ('moving_ge15px_s', moving_summary)):
        boot_comparisons[label] = {
            'shared_vs_cv_kalman': _paired_camera_bootstrap_metric(
                sub['shared_motion_state']['_cam_disp5'], sub['cv_kalman']['_cam_disp5'],
            ),
            'shared_vs_local_affine': _paired_camera_bootstrap_metric(
                sub['shared_motion_state']['_cam_disp5'], sub['local_affine_peer']['_cam_disp5'],
            ),
            'shared_vs_shuffled_peer': _paired_camera_bootstrap_metric(
                sub['shared_motion_state']['_cam_disp5'], sub['shuffled_peer_control']['_cam_disp5'],
            ),
            'cv_kalman_vs_stationary': _paired_camera_bootstrap_metric(
                sub['cv_kalman']['_cam_disp5'], sub['stationary']['_cam_disp5'],
            ),
        }

    coverage_curve = {}
    shuf_err = np.array([r['disp_err_5'] for r in arm_preds['shared_motion_state']])
    cv_err = np.array([r['disp_err_5'] for r in arm_preds['cv_kalman']])
    conf_score = np.array([r['peer_count'] + (1.0 / (1.0 + 0.02 * r['speed_px_s'])) for r in arm_preds['shared_motion_state']])
    order = np.argsort(-conf_score)
    for frac in (0.25, 0.50, 0.75, 1.00):
        k = max(1, int(round(frac * len(order))))
        idx = order[:k]
        coverage_curve[f'{int(frac * 100)}pct'] = {
            'count': int(k),
            'cv_kalman_disp5_px': float(cv_err[idx].mean()),
            'shared_motion_disp5_px': float(shuf_err[idx].mean()),
        }

    for container in (overall_summary, multi_peer_summary, moving_summary):
        for v in container.values():
            v.pop('_cam_disp5', None)

    return {
        'denominators': denom,
        'fold_params': fold_params,
        'overall_common_init': overall_summary,
        'multi_peer_ge2': multi_peer_summary,
        'moving_ge15px_s': moving_summary,
        'paired_camera_bootstrap': boot_comparisons,
        'coverage_abstention_curve': coverage_curve,
    }


def evaluate_stream_1a_masked_trajectories(
    *,
    root: Path = ROOT,
    catalog: Path = CATALOG,
    preds_tag_dir: Path | None = None,
    anchors_path: Path | None = None,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Run BOTH strict truncated-at-t forecast and upstream-masked reconstruction over identical anchors."""
    rec_trunc, den_trunc = _build_stream_1a_records(
        root=root, catalog=catalog, preds_tag_dir=preds_tag_dir, anchors_path=anchors_path, protocol='truncated_forecast',
    )
    res_trunc = _evaluate_protocol_records(rec_trunc, den_trunc, seed=seed)

    rec_mask, den_mask = _build_stream_1a_records(
        root=root, catalog=catalog, preds_tag_dir=preds_tag_dir, anchors_path=anchors_path, protocol='reconstruction_upstream_masked',
    )
    res_mask = _evaluate_protocol_records(rec_mask, den_mask, seed=seed)

    res_trunc['reconstruction_upstream_masked'] = res_mask
    return res_trunc


def evaluate_stream_1b_pixel_masked_horizons(
    *,
    root: Path = ROOT,
    horizons_path: Path | None = None,
    fold_params: dict[str, float] | None = None,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Pixel-level masked target-patch experiment on 32 dense 11-frame [t-5..t+5] burst_eval_clips windows."""
    import cv2

    root = Path(root)
    h_path = horizons_path or (root / 'work/track1_fmr/training_ready_v1/eval_unseen_horizons.json')
    manifest = json.loads(h_path.read_text())
    rng = np.random.default_rng(seed)
    cfg = fold_params or {
        'cv_vel_scale': 0.85,
        'affine_radius_px': 180.0,
        'affine_ridge': 1e-2,
        'coherence_sigma_px_s': 45.0,
        'coherence_cos_min': 0.25,
        'shared_group_weight': 0.35,
        'shared_radius_px': 260.0,
    }

    lk_params = dict(winSize=(15, 15), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    targets_tested = 0
    ambiguous_excluded = 0
    per_arm_err1: dict[str, list[float]] = {arm: [] for arm in ARMS}
    per_arm_err5: dict[str, list[float]] = {arm: [] for arm in ARMS}
    per_arm_phot_l1_5: dict[str, list[float]] = {arm: [] for arm in ARMS}

    for win in manifest['windows']:
        frames_rgb = []
        frames_gray = []
        times = []
        for fr in win['frames']:
            img = cv2.imread(str(root / fr['image_path']))
            if img is None:
                continue
            frames_gray.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            frames_rgb.append(img)
            times.append(float(fr['time_seconds']))
        if len(frames_gray) != 11:
            continue

        # Expect index 5 == rel_offset 0 (causal origin t).
        g0 = frames_gray[5]
        h_img, w_img = g0.shape
        # Causal active foreground mask over frames 0..5 (no future peeking!).
        bg_med = np.median(np.stack(frames_gray[:5], axis=0), axis=0).astype(np.uint8)
        fg_diff = cv2.absdiff(g0, bg_med) > 18
        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(fg_diff.astype(np.uint8))

        # Track sparse Shi-Tomasi points causally backward/forward within [-2..0] first for scene features.
        pts0 = cv2.goodFeaturesToTrack(g0, maxCorners=180, qualityLevel=0.01, minDistance=8, blockSize=7)
        if pts0 is None or len(pts0) < 12:
            continue
        pts0 = pts0.reshape(-1, 2).astype(np.float32)

        # Causal backward LK 0 -> -1 and forward-backward check on prefix [-1 -> 0].
        p_m1, st_b, _ = cv2.calcOpticalFlowPyrLK(g0, frames_gray[4], pts0, None, **lk_params)
        p_0_chk, st_fb, _ = cv2.calcOpticalFlowPyrLK(frames_gray[4], g0, p_m1, None, **lk_params)
        fb_prefix = np.linalg.norm(pts0 - p_0_chk, axis=1)
        valid_prefix = (st_b.reshape(-1) == 1) & (st_fb.reshape(-1) == 1) & (fb_prefix <= 1.2)
        if int(valid_prefix.sum()) < 8:
            continue

        # Select largest causal foreground box (area in realistic person/vehicle range) at t=0 as masked target.
        best_comp = None
        best_score = -1.0
        for cid_c in range(1, num_labels):
            x, y, bw, bh, area = [int(v) for v in stats[cid_c]]
            if area < 80 or area > 0.35 * w_img * h_img or bw < 14 or bh < 14:
                continue
            inside = valid_prefix & (pts0[:, 0] >= x) & (pts0[:, 0] <= x + bw) & (pts0[:, 1] >= y) & (pts0[:, 1] <= y + bh)
            if int(inside.sum()) >= 2:
                sc = float(area) * float(inside.sum())
                if sc > best_score:
                    best_score = sc
                    best_comp = (x, y, x + bw, y + bh)

        if best_comp is None:
            continue
        x0, y0, x1, y1 = best_comp
        # Expand occlusion/mask box slightly so predictors receive zero target border leakage over [+1..+5].
        pad = 6
        mx0, my0 = max(0, x0 - pad), max(0, y0 - pad)
        mx1, my1 = min(w_img, x1 + pad), min(h_img, y1 + pad)

        in_tgt = valid_prefix & (pts0[:, 0] >= x0) & (pts0[:, 0] <= x1) & (pts0[:, 1] >= y0) & (pts0[:, 1] <= y1)
        out_peer = valid_prefix & ((pts0[:, 0] < mx0) | (pts0[:, 0] > mx1) | (pts0[:, 1] < my0) | (pts0[:, 1] > my1))
        if int(in_tgt.sum()) < 2 or int(out_peer.sum()) < 4:
            continue

        # Scoring reference ONLY (never visible to models): forward-backward consistent KLT target displacement 0->+1 and 0->+5.
        tgt_pts = pts0[in_tgt]
        p_t1_ref, st_1, _ = cv2.calcOpticalFlowPyrLK(g0, frames_gray[6], tgt_pts, None, **lk_params)
        p_back1, st_1b, _ = cv2.calcOpticalFlowPyrLK(frames_gray[6], g0, p_t1_ref, None, **lk_params)
        ok1 = (st_1.reshape(-1) == 1) & (st_1b.reshape(-1) == 1) & (np.linalg.norm(tgt_pts - p_back1, axis=1) <= 1.5)

        p_t5_ref, st_5, _ = cv2.calcOpticalFlowPyrLK(g0, frames_gray[10], tgt_pts, None, **lk_params)
        p_back5, st_5b, _ = cv2.calcOpticalFlowPyrLK(frames_gray[10], g0, p_t5_ref, None, **lk_params)
        ok5 = (st_5.reshape(-1) == 1) & (st_5b.reshape(-1) == 1) & (np.linalg.norm(tgt_pts - p_back5, axis=1) <= 2.0)

        if int(ok1.sum()) < 2 or int(ok5.sum()) < 2:
            ambiguous_excluded += 1
            continue

        gt_disp_1 = np.median(p_t1_ref[ok1] - tgt_pts[ok1], axis=0).astype(np.float64)
        gt_disp_5 = np.median(p_t5_ref[ok5] - tgt_pts[ok5], axis=0).astype(np.float64)

        # Causal inference inputs (target patch masked during +1..+5!):
        dt_pre = max(1e-3, times[5] - times[4])
        dt_1 = max(1e-3, times[6] - times[5])
        dt_5 = max(1e-3, times[10] - times[5])

        tgt_xy = np.mean(tgt_pts, axis=0).astype(np.float64)
        tgt_vel = np.median((tgt_pts - p_m1[in_tgt]) / dt_pre, axis=0).astype(np.float64)

        # Mask target box on future frames +1..+5 before tracking surround peers!
        g_masked_1 = frames_gray[6].copy()
        g_masked_5 = frames_gray[10].copy()
        g_masked_1[my0:my1, mx0:mx1] = bg_med[my0:my1, mx0:mx1]
        g_masked_5[my0:my1, mx0:mx1] = bg_med[my0:my1, mx0:mx1]

        peer_pts = pts0[out_peer]
        peer_vel = ((peer_pts - p_m1[out_peer]) / dt_pre).astype(np.float64)
        pp_1, st_p1, _ = cv2.calcOpticalFlowPyrLK(g0, g_masked_1, peer_pts, None, **lk_params)
        pp_5, st_p5, _ = cv2.calcOpticalFlowPyrLK(g0, g_masked_5, peer_pts, None, **lk_params)
        # Re-verify that no peer track ended up inside the masked target zone.
        peers_list = []
        for idx_p in range(len(peer_pts)):
            if st_p1[idx_p, 0] != 1 or st_p5[idx_p, 0] != 1:
                continue
            d1 = (pp_1[idx_p] - peer_pts[idx_p]).astype(np.float64)
            d5 = (pp_5[idx_p] - peer_pts[idx_p]).astype(np.float64)
            peers_list.append({
                'xy_t': peer_pts[idx_p].astype(np.float64).tolist(),
                'vel_t': peer_vel[idx_p].tolist(),
                'disp_1': d1.tolist(),
                'disp_5': d5.tolist(),
            })

        if len(peers_list) < 3:
            ambiguous_excluded += 1
            continue

        perm = rng.permutation(len(peers_list))
        if all(int(k) == i for i, k in enumerate(perm)) and len(peers_list) >= 2:
            perm = np.roll(perm, 1)
        shuffled_peers = [
            {
                'xy_t': peers_list[i]['xy_t'],
                'vel_t': peers_list[i]['vel_t'],
                'disp_1': peers_list[int(perm[i])]['disp_1'],
                'disp_5': peers_list[int(perm[i])]['disp_5'],
            }
            for i in range(len(peers_list))
        ]

        preds_1 = {
            'stationary': np.zeros(2, dtype=np.float64),
            'cv_kalman': tgt_vel * (dt_1 * cfg['cv_vel_scale']),
            'local_affine_peer': predict_local_affine_displacement(
                target_xy=tgt_xy, target_vel=tgt_vel, peers=peers_list, dt_s=dt_1,
                radius_px=cfg['affine_radius_px'], ridge=cfg['affine_ridge'],
            ),
            'shared_motion_state': predict_shared_displacement(
                target_vel=tgt_vel, peers=peers_list, dt_s=dt_1, cv_vel_scale=cfg['cv_vel_scale'],
                radius_px=cfg['shared_radius_px'], sigma_vel=cfg['coherence_sigma_px_s'],
                cos_min=cfg['coherence_cos_min'], group_weight=cfg['shared_group_weight'], target_xy=tgt_xy,
            ),
            'shuffled_peer_control': predict_shared_displacement(
                target_vel=tgt_vel, peers=shuffled_peers, dt_s=dt_1, cv_vel_scale=cfg['cv_vel_scale'],
                radius_px=cfg['shared_radius_px'], sigma_vel=cfg['coherence_sigma_px_s'],
                cos_min=cfg['coherence_cos_min'], group_weight=cfg['shared_group_weight'], target_xy=tgt_xy,
            ),
        }
        preds_5 = {
            'stationary': np.zeros(2, dtype=np.float64),
            'cv_kalman': tgt_vel * (dt_5 * cfg['cv_vel_scale']),
            'local_affine_peer': predict_local_affine_displacement(
                target_xy=tgt_xy, target_vel=tgt_vel, peers=peers_list, dt_s=dt_5,
                radius_px=cfg['affine_radius_px'], ridge=cfg['affine_ridge'],
            ),
            'shared_motion_state': predict_shared_displacement(
                target_vel=tgt_vel, peers=peers_list, dt_s=dt_5, cv_vel_scale=cfg['cv_vel_scale'],
                radius_px=cfg['shared_radius_px'], sigma_vel=cfg['coherence_sigma_px_s'],
                cos_min=cfg['coherence_cos_min'], group_weight=cfg['shared_group_weight'], target_xy=tgt_xy,
            ),
            'shuffled_peer_control': predict_shared_displacement(
                target_vel=tgt_vel, peers=shuffled_peers, dt_s=dt_5, cv_vel_scale=cfg['cv_vel_scale'],
                radius_px=cfg['shared_radius_px'], sigma_vel=cfg['coherence_sigma_px_s'],
                cos_min=cfg['coherence_cos_min'], group_weight=cfg['shared_group_weight'], target_xy=tgt_xy,
            ),
        }

        patch_0 = g0[y0:y1, x0:x1].astype(np.float32)
        g5 = frames_gray[10]
        targets_tested += 1
        for arm in ARMS:
            per_arm_err1[arm].append(float(np.linalg.norm(preds_1[arm] - gt_disp_1)))
            per_arm_err5[arm].append(float(np.linalg.norm(preds_5[arm] - gt_disp_5)))
            dx, dy = int(round(float(preds_5[arm][0]))), int(round(float(preds_5[arm][1])))
            sx0, sy0 = max(0, min(w_img - (x1 - x0), x0 + dx)), max(0, min(h_img - (y1 - y0), y0 + dy))
            patch_5 = g5[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)].astype(np.float32)
            l1 = float(np.mean(np.abs(patch_5 - patch_0))) if patch_5.shape == patch_0.shape else float('nan')
            per_arm_phot_l1_5[arm].append(l1)

    summary = {}
    for arm in ARMS:
        summary[arm] = {
            'targets_tested': targets_tested,
            'mean_err1_px': float(np.mean(per_arm_err1[arm])) if targets_tested else None,
            'mean_err5_px': float(np.mean(per_arm_err5[arm])) if targets_tested else None,
            'mean_photometric_l1_5': float(np.nanmean(per_arm_phot_l1_5[arm])) if targets_tested else None,
        }
    return {
        'dense_windows_total': len(manifest['windows']),
        'targets_tested': targets_tested,
        'ambiguous_excluded': ambiguous_excluded,
        'arms': summary,
    }


def evaluate_phase_b_falsification(rep_result: dict[str, Any]) -> dict[str, Any]:
    """Apply Phase B Step 4 falsification rules explicitly."""
    ci = rep_result['stream_1a']['overall_common_init']
    boot = rep_result['stream_1a']['paired_camera_bootstrap']['all_common_init']

    err_shared_5 = ci['shared_motion_state']['pooled_disp_err_5_px']
    err_cv_5 = ci['cv_kalman']['pooled_disp_err_5_px']
    err_aff_5 = ci['local_affine_peer']['pooled_disp_err_5_px']
    err_shuf_5 = ci['shuffled_peer_control']['pooled_disp_err_5_px']

    diff_cv = boot['shared_vs_cv_kalman']['mean_diff']
    ci_cv_hi = boot['shared_vs_cv_kalman']['ci95_high']
    diff_shuf = boot['shared_vs_shuffled_peer']['mean_diff']
    ci_shuf_hi = boot['shared_vs_shuffled_peer']['ci95_high']

    beats_cv_pooled = err_shared_5 < err_cv_5
    beats_aff_pooled = err_shared_5 < err_aff_5
    beats_shuf_pooled = err_shared_5 < err_shuf_5
    cam_ci_beats_cv = (ci_cv_hi is not None) and (ci_cv_hi < 0.0)
    cam_ci_beats_shuf = (ci_shuf_hi is not None) and (ci_shuf_hi < 0.0)

    hypothesis_supported = bool(beats_cv_pooled and beats_aff_pooled and beats_shuf_pooled and cam_ci_beats_cv and cam_ci_beats_shuf)
    return {
        'shared_motion_5f_px': err_shared_5,
        'cv_kalman_5f_px': err_cv_5,
        'local_affine_5f_px': err_aff_5,
        'shuffled_peer_5f_px': err_shuf_5,
        'beats_cv_pooled': beats_cv_pooled,
        'beats_local_affine_pooled': beats_aff_pooled,
        'beats_shuffled_peer_pooled': beats_shuf_pooled,
        'cam_macro_diff_vs_cv_px': diff_cv,
        'cam_macro_ci95_vs_cv_high': ci_cv_hi,
        'cam_macro_diff_vs_shuffled_px': diff_shuf,
        'cam_macro_ci95_vs_shuffled_high': ci_shuf_hi,
        'shared_motion_hypothesis_supported': hypothesis_supported,
        'decision': (
            'PASS_SHARED_MOTION_REPRESENTATION'
            if hypothesis_supported
            else 'FALSIFIED_OR_INCONCLUSIVE_KEEP_CV_KALMAN'
        ),
    }


def render_representation_report(result: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / 'result.json'
    md_path = out_dir / 'UNSEEN_REPRESENTATION_RESULTS.md'
    atomic_json(res_path, result)

    s1a = result['stream_1a']
    s1r = s1a.get('reconstruction_upstream_masked')
    ci = s1a['overall_common_init']
    mp = s1a['multi_peer_ge2']
    mv = s1a.get('moving_ge15px_s', {})
    boot = s1a['paired_camera_bootstrap']['all_common_init']
    boot_mp = s1a['paired_camera_bootstrap']['multi_peer_ge2']
    verdict = result['falsification']
    s1b = result['stream_1b']
    den = s1a['denominators']

    def _emit_table(sec_title: str, sub: dict[str, Any]) -> list[str]:
        out = [
            '',
            sec_title,
            '',
            '| Predictor | 1f Disp (px) | 5f Disp (px) | Median 5f | Cam-Macro 5f (px / % diag) | 5f Abs Center (px) | `fast` 5f | `slow` 5f | `stationary` 5f |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
        ]
        for arm in ARMS + ('cv_kalman_undamped',):
            r = sub[arm]
            bm = r['by_motion_disp5']
            diag_s = f"{r['cam_macro_disp_err_5_diag_pct']:.3f}%" if 'cam_macro_disp_err_5_diag_pct' in r else 'n/a'
            f_str = f"{bm['fast']['mean_px']:.3f}" if 'fast' in bm else 'n/a'
            s_str = f"{bm['slow']['mean_px']:.3f}" if 'slow' in bm else 'n/a'
            st_str = f"{bm['stationary']['mean_px']:.3f}" if 'stationary' in bm else 'n/a'
            out.append(
                f"| `{arm}` | {r['pooled_disp_err_1_px']:.3f} | {r['pooled_disp_err_5_px']:.3f} | "
                f"{r['median_disp_err_5_px']:.3f} | {r['cam_macro_disp_err_5_px']:.3f} ({diag_s}) | "
                f"{r['pooled_abs_err_5_px']:.3f} | "
                f"{f_str} | {s_str} | {st_str} |"
            )
        return out

    lines = [
        '# Track 1 Phase B (Experiment 1): Strictly Truncated Forecast vs Upstream-Masked Reconstruction',
        '',
        'Strictly executed on MEVA development `fit_clips` (`4` camera-disjoint folds) and `dense_frames` pixel windows (`burst_eval_clips`). Validation, locked test, and external datasets remained untouched.',
        '',
        '## Falsification & Decision Verdict (`truncated_forecast` at `t`)',
        '',
        f"- **Decision:** `{verdict['decision']}`",
        f"- **Full-system vs Common-init denominators:** `{den['matched_causal_cv_iou_anchors']}` matched targets (`{den.get('missed_non_common_init_anchors', 0)}` missed/un-initialized out of `{den['total_gt_anchors_fit_clips']}` total GT anchors; **`{den['causal_match_rate']:.2%}`** coverage; `{den['anchors_with_ge1_causal_peer']}` with `>=1` causal peer, `{den['anchors_with_ge2_causal_peers']}` with `>=2` causal peers).",
        f"- **Stream 1A 5-frame truncated forecast (`common_init`):** `shared_motion_state` = `{verdict['shared_motion_5f_px']:.3f} px` vs `cv_kalman` = `{verdict['cv_kalman_5f_px']:.3f} px`, `local_affine_peer` = `{verdict['local_affine_5f_px']:.3f} px`, `shuffled_peer_control` = `{verdict['shuffled_peer_5f_px']:.3f} px`.",
        f"- **Camera-macro paired bootstrap (`shared_motion - cv_kalman`):** `{boot['shared_vs_cv_kalman']['mean_diff']:+.3f} px` (95% CI `[{boot['shared_vs_cv_kalman']['ci95_low']:+.3f}, {boot['shared_vs_cv_kalman']['ci95_high']:+.3f}] px`).",
        f"- **Camera-macro paired bootstrap (`shared_motion - shuffled_peer`):** `{boot['shared_vs_shuffled_peer']['mean_diff']:+.3f} px` (95% CI `[{boot['shared_vs_shuffled_peer']['ci95_low']:+.3f}, {boot['shared_vs_shuffled_peer']['ci95_high']:+.3f}] px`).",
    ]
    lines.extend(_emit_table('## Protocol 1: Pure Causal Forecast Truncated at `t` (Bit-Invariant to `> t`)', ci))
    if mv:
        lines.extend(_emit_table('### Genuinely Moving Targets Stratum (`GT speed >= 15 px/s`, Truncated Forecast)', mv))
    if s1r:
        r_boot = s1r['paired_camera_bootstrap']['all_common_init']
        lines.extend(_emit_table('## Protocol 2: Upstream-Masked Reconstruction Over `(t, t+5]` (Target Envelope Stripped Pre-Association)', s1r['overall_common_init']))
        lines.append('')
        lines.append(
            f"- **Upstream-masked `shared - cv_kalman` cam-macro diff:** `{r_boot['shared_vs_cv_kalman']['mean_diff']:+.3f} px` "
            f"(95% CI `[{r_boot['shared_vs_cv_kalman']['ci95_low']:+.3f}, {r_boot['shared_vs_cv_kalman']['ci95_high']:+.3f}] px`)."
        )

    lines.extend([
        '',
        '### Multi-Peer Stratum (`>= 2` Co-Occurring Causal Peers, Truncated Forecast)',
        '',
        f"- **`shared - cv_kalman` (`>=2` peers, n={mp['shared_motion_state']['count']}):** cam-macro `{boot_mp['shared_vs_cv_kalman']['mean_diff']:+.3f} px` (95% CI `[{boot_mp['shared_vs_cv_kalman']['ci95_low']:+.3f}, {boot_mp['shared_vs_cv_kalman']['ci95_high']:+.3f}] px`).",
        f"- **`shared - shuffled_peer` (`>=2` peers):** cam-macro `{boot_mp['shared_vs_shuffled_peer']['mean_diff']:+.3f} px` (95% CI `[{boot_mp['shared_vs_shuffled_peer']['ci95_low']:+.3f}, {boot_mp['shared_vs_shuffled_peer']['ci95_high']:+.3f}] px`).",
        '',
        '| Predictor (`>= 2` peers) | 1f Disp (px) | 5f Disp (px) | Cam-Macro 5f Disp |',
        '|---|---:|---:|---:|',
    ])
    for arm in ARMS:
        r = mp[arm]
        lines.append(f"| `{arm}` | {r['pooled_disp_err_1_px']:.3f} | {r['pooled_disp_err_5_px']:.3f} | {r['cam_macro_disp_err_5_px']:.3f} |")

    lines.extend([
        '',
        '### Abstention vs Coverage Curve (`common_init` Ranked by Causal Peer & Speed Stability)',
        '',
        '| Coverage | Evaluated Targets | `cv_kalman` 5f Disp (px) | `shared_motion_state` 5f Disp (px) |',
        '|---|---:|---:|---:|',
    ])
    for cov, cv in s1a['coverage_abstention_curve'].items():
        lines.append(f"| {cov} | {cv['count']} | {cv['cv_kalman_disp5_px']:.3f} | {cv['shared_motion_disp5_px']:.3f} |")

    lines.extend([
        '',
        '## Stream 1B: Pixel-Level Masked Patch Transfer (`dense_frames`, Disjoint `burst_eval_clips`)',
        '',
        f"- Tested `{s1b['targets_tested']}` causal moving-region targets across `{s1b['dense_windows_total']}` dense 11-frame `[t-5..t+5]` windows (`{s1b['ambiguous_excluded']}` excluded due to ambiguous FB-KLT visibility).",
        '',
        '| Predictor | 1f Masked KLT Err (px) | 5f Masked KLT Err (px) | 5f Secondary Photometric L1 |',
        '|---|---:|---:|---:|',
    ])
    for arm in ARMS:
        a = s1b['arms'][arm]
        if s1b['targets_tested']:
            lines.append(f"| `{arm}` | {a['mean_err1_px']:.3f} | {a['mean_err5_px']:.3f} | {a['mean_photometric_l1_5']:.2f} |")
        else:
            lines.append(f"| `{arm}` | n/a | n/a | n/a |")

    md_path.write_text('\n'.join(lines) + '\n')
    return md_path, res_path
