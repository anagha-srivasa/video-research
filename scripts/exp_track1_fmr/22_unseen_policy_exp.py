"""Run Phase C (Experiment 2): Velocity-Preserving CV Verifier + Information-Guided (EVI) Policy."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment

from pipeline.common import ROOT, atomic_json
from track1_fmr.cctv_bursts import score_predictions_on_bursts
from track1_fmr.cctv_data import CATALOG, MEVAFrames, iter_clip, native_batch
from track1_fmr.cctv_experiment import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED
from track1_fmr.cctv_models import preprocess_pyramid_gray
from track1_fmr.cctv_runner import PREDICTION_SCHEMA, collect_provenance, output_to_row
from track1_fmr.cctv_scorer import compute_iou_matrix, match_one_to_one
from track1_fmr.cctv_unseen_policy import (
    BayesianPolicyTracker,
    POLICIES,
    binary_log_loss_and_brier,
    build_phase_c_candidate,
    fit_fold_policy_config,
    render_policy_report,
)


def _pin_threads() -> None:
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    import cv2
    import torch
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    torch.set_num_threads(1)


def _check_decode_worker(worker_id: int) -> None:
    import av
    import sys
    if not av.__version__ or 'cv2' in sys.modules:
        raise RuntimeError(f'Codec isolation failed in worker {worker_id}')


def _clip_loader(clip: dict[str, Any], stop: int | None = None):
    from torch.utils.data import DataLoader
    ds = MEVAFrames('train', root=ROOT, catalog=CATALOG, with_targets=False)
    ds.clips = [clip]
    return DataLoader(
        ds,
        batch_size=16,
        num_workers=1,
        collate_fn=native_batch,
        multiprocessing_context='spawn',
        prefetch_factor=4,
        worker_init_fn=_check_decode_worker,
    )


def _load_gt_index(clip: dict[str, Any]) -> tuple[dict[int, list[dict[str, Any]]], dict[int, set[int]], dict[int, dict[int, list[float]]]]:
    raw = pq.read_table(ROOT / clip['positives']).to_pylist()
    by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_frame_tids: dict[int, set[int]] = defaultdict(set)
    by_track: dict[int, dict[int, list[float]]] = defaultdict(dict)
    for r in raw:
        f = int(r['display_index'])
        by_frame[f].append(r)
        tid = int(r['track_id'])
        if r['identity_valid'] and tid >= 0:
            by_frame_tids[f].add(tid)
            by_track[tid][f] = [float(v) for v in r['xyxy']]
    return by_frame, by_frame_tids, by_track


def _calib_clip_worker(clip: dict[str, Any], cam_fold: str) -> list[dict[str, Any]]:
    """Collect unconditional MOSSE outcome samples (y_bin, gap_age_s, label_present) on fit_clip."""
    _pin_threads()
    cid = clip['id']
    obs_path = ROOT / 'work/track1_fmr/next_exp_v1/predictions/pyr_mog2_640' / f'{cid}.parquet'
    obs_by_f = {
        int(r['display_index']): r['obs_boxes_xyxy']
        for r in pq.read_table(obs_path, columns=['display_index', 'obs_boxes_xyxy']).to_pylist()
    }
    by_frame, _, _ = _load_gt_index(clip)
    probe_cfg = {
        'l_present': [0.22, 0.28, 0.50],
        'l_departed': [0.76, 0.19, 0.05],
        'hazard_per_s': 0.55,
        'p_det_confirmed': 0.92,
        'p_exit_thresh': 0.0,  # Keep alive for full 5s coasting span during calibration probe.
        'cost_kappa': 0.08,
    }
    trk = BayesianPolicyTracker('recency', policy_config=probe_cfg, max_active_patches=16, max_search_pixels=16 * 576)
    samples: list[dict[str, Any]] = []

    for batch in _clip_loader(clip):
      for s in batch:
        f = int(s['display_index'])
        ts = float(s['time_seconds'])
        gray, _ = preprocess_pyramid_gray(s['rgb'], max_long_edge=640, no_upscale=True)
        obs = obs_by_f.get(f, [])
        trk.step_with_gray(obs, ts, tuple(clip['native_wh']), gray)

        gts = by_frame.get(f)
        if not gts:
            continue
        gt_arr = np.asarray([g['xyxy'] for g in gts], dtype=np.float64).reshape(-1, 4)
        for tid, st in trk._tracks.items():
            if st.last_checked_time != ts or st._last_y_bin < 0 or st.support_source == 'detector':
                continue
            tw, th = st.wh
            tb = np.array([[st.mean[0] - 0.5 * tw, st.mean[1] - 0.5 * th, st.mean[0] + 0.5 * tw, st.mean[1] + 0.5 * th]], dtype=np.float64)
            ious = compute_iou_matrix(tb, gt_arr)[0]
            max_iou = float(ious.max()) if ious.size else 0.0
            if max_iou >= 0.30:
                samples.append({'cam_fold': cam_fold, 'y_bin': int(st._last_y_bin), 'gap_age_s': float(ts - st.last_det_time), 'label_present': True})
            elif max_iou < 0.10:
                samples.append({'cam_fold': cam_fold, 'y_bin': int(st._last_y_bin), 'gap_age_s': float(ts - st.last_det_time), 'label_present': False})
    return samples


def _eval_fit_clip_worker(args: tuple[dict[str, Any], str, dict[str, Any], tuple[int, ...]]) -> dict[str, Any]:
    """Replay all 5 equal-budget policies side-by-side on one held-out fit_clip."""
    clip, cam_fold, fold_cfg, budgets = args
    _pin_threads()
    cid = clip['id']
    cam = clip['camera']
    n_frames = int(clip['frames'])
    fps = clip['nominal_fps'][0] / float(clip['nominal_fps'][1])

    obs_path = ROOT / 'work/track1_fmr/next_exp_v1/predictions/pyr_mog2_640' / f'{cid}.parquet'
    obs_by_f = {
        int(r['display_index']): r['obs_boxes_xyxy']
        for r in pq.read_table(obs_path, columns=['display_index', 'obs_boxes_xyxy']).to_pylist()
    }
    by_frame, by_frame_tids, by_track = _load_gt_index(clip)
    max_gt_f = {tid: max(fs) for tid, fs in by_track.items()}

    # Pre-index fixed transition origins (confirmed det-matched GT track losing PyrMOG2(640) at f+1) and true exits.
    obs_matched_by_f: dict[int, set[int]] = {}
    for f, rows in by_frame.items():
        gt_arr = np.asarray([r['xyxy'] for r in rows], dtype=np.float64).reshape(-1, 4)
        o_arr = np.asarray(obs_by_f.get(f, []), dtype=np.float64).reshape(-1, 4)
        m = match_one_to_one(compute_iou_matrix(o_arr, gt_arr), 0.50)
        obs_matched_by_f[f] = {int(rows[i]['track_id']) for i, hit in enumerate(m) if hit and rows[i]['identity_valid']}

    # Map transition anchors at f_obs -> list of (gt_tid, gt_box, list_of_eval_checkpoints)
    anchors_by_fobs: dict[int, list[dict[str, Any]]] = defaultdict(list)
    checkpoints_by_feval: dict[int, list[dict[str, Any]]] = defaultdict(list)
    deltas = (15, 30, 60, 90)
    last_trans_by_tid: dict[int, int] = {}
    for tid, fdict in by_track.items():
        m_gt = max_gt_f[tid]
        det_frames = sorted(f for f in fdict if tid in obs_matched_by_f.get(f, ()))
        for f in det_frames:
            if (f + 1) >= n_frames or tid in obs_matched_by_f.get(f + 1, ()):
                continue
            if f - last_trans_by_tid.get(tid, -999) < 30:
                continue  # Spacing prevents correlated single-gap overweighting.
            last_trans_by_tid[tid] = f
            cps = []
            for d in deltas:
                fe = f + d
                if fe not in by_frame:
                    continue
                if fe <= m_gt and (tid in by_frame_tids[fe] or any((fe + k) in fdict for k in range(-5, 6))):
                    y_true = True
                elif fe > m_gt:
                    y_true = False
                else:
                    continue
                cps.append({'fe': fe, 'delta': d, 'y_true': y_true})
            if cps:
                ep = {'gt_tid': tid, 'f_obs': f, 'box': fdict[f], 'checkpoints': cps}
                anchors_by_fobs[f].append(ep)
                for cp in cps:
                    checkpoints_by_feval[cp['fe']].append({'ep': ep, 'y_true': cp['y_true'], 'delta': cp['delta']})

    # Verified true physical exit anchors (GT track span >= 15 frames ending > 5s before clip end).
    exit_watch_by_f: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for tid, fdict in by_track.items():
        if len(fdict) < 15:
            continue
        mf = max_gt_f[tid]
        if mf >= n_frames - 150:
            continue
        exit_watch_by_f[mf].append({'gt_tid': tid, 'max_f': mf, 'last_box': np.asarray(fdict[mf], dtype=np.float64)})

    models: dict[tuple[int, str], BayesianPolicyTracker] = {}
    ep_track_bind: dict[tuple[int, str], dict[int, int | None]] = {}
    ep_prune_info: dict[tuple[int, str], dict[int, tuple[float, float]]] = {}
    exit_track_bind: dict[tuple[int, str], dict[int, tuple[int, int, int]]] = {}  # gt_tid -> (trk_id, alive_frames, max_f)
    ep_records: dict[tuple[int, str], list[tuple[float, bool]]] = {}
    usage: dict[tuple[int, str], dict[str, int]] = {}
    metrics: dict[tuple[int, str], dict[str, Any]] = {}
    last_det_gt_frame: dict[int, int] = {}

    for k in budgets:
        for pol in POLICIES:
            key = (k, pol)
            models[key] = BayesianPolicyTracker(
                policy=pol,
                policy_config=fold_cfg,
                max_active_patches=k,
                max_search_pixels=k * 576,
            )
            ep_track_bind[key] = {}
            ep_prune_info[key] = {}
            exit_track_bind[key] = {}
            ep_records[key] = []
            usage[key] = {'frames': 0, 'patches': 0, 'search_px': 0, 'abstained': 0}
            metrics[key] = {
                'known_boxes': 0, 'matched50': 0, 'props': 0,
                'obs_matched50': 0, 'pred_matched50': 0,
                'age_buckets': {
                    'direct_0s': [0, 0],
                    'missed_0_to_1s': [0, 0],
                    'missed_1_to_5s': [0, 0],
                    'missed_gt5s': [0, 0],
                    'never_matched': [0, 0],
                },
            }

    for batch in _clip_loader(clip):
      for s in batch:
        f = int(s['display_index'])
        ts = float(s['time_seconds'])
        gray, _ = preprocess_pyramid_gray(s['rgb'], max_long_edge=640, no_upscale=True)
        obs = obs_by_f.get(f, [])

        gt_rows = by_frame.get(f)
        if gt_rows:
            gt_arr = np.asarray([r['xyxy'] for r in gt_rows], dtype=np.float64).reshape(-1, 4)
            det_arr = np.asarray(obs, dtype=np.float64).reshape(-1, 4)
            det_hits = match_one_to_one(compute_iou_matrix(det_arr, gt_arr), 0.50)
            for j, r in enumerate(gt_rows):
                gt_tid = int(r['track_id'])
                if r['identity_valid'] and gt_tid >= 0 and det_hits[j]:
                    last_det_gt_frame[gt_tid] = f
        else:
            gt_arr = np.zeros((0, 4), dtype=np.float64)

        for key, trk in models.items():
            out = trk.step_with_gray(obs, ts, tuple(clip['native_wh']), gray)
            tel = trk.last_telemetry
            usage[key]['frames'] += 1
            usage[key]['patches'] += int(tel.get('patches_checked', 0))
            usage[key]['search_px'] += int(tel.get('search_pixels_used', 0))
            usage[key]['abstained'] += int(tel.get('abstained_count', 0))

            t_boxes = np.asarray(out.track_boxes_xyxy, dtype=np.float64).reshape(-1, 4) if out.track_boxes_xyxy else np.zeros((0, 4))
            # Track pruning events for attrition-free episode survival estimation.
            for tid_key, trk_id_val in list(ep_track_bind[key].items()):
                if trk_id_val is not None and trk_id_val not in trk._tracks and trk_id_val not in ep_prune_info[key]:
                    ep_prune_info[key][trk_id_val] = (float(fold_cfg['p_exit_thresh']) * 0.5, ts)

            # Bind transition anchors originating at frame f.
            if f in anchors_by_fobs and len(t_boxes):
                for ep in anchors_by_fobs[f]:
                    bx = np.asarray(ep['box'], dtype=np.float64).reshape(1, 4)
                    ious = compute_iou_matrix(bx, t_boxes)[0]
                    bi = int(np.argmax(ious))
                    if float(ious[bi]) >= 0.50:
                        trk_id_b = int(out.track_ids[bi])
                        if trk_id_b in trk._tracks and trk._tracks[trk_id_b].observed_count >= trk.min_confirmed_hits:
                            ep_track_bind[key][id(ep)] = trk_id_b

            # Evaluate fixed-horizon checkpoints at frame f (identical denominator across policies!).
            if f in checkpoints_by_feval:
                for item in checkpoints_by_feval[f]:
                    ep = item['ep']
                    bound_tid = ep_track_bind[key].get(id(ep))
                    if bound_tid is None:
                        continue
                    if bound_tid in trk._tracks:
                        p_val = float(trk._tracks[bound_tid].p_present)
                    elif bound_tid in ep_prune_info[key]:
                        p0_ex, t_ex = ep_prune_info[key][bound_tid]
                        p_val = float(max(1e-4, p0_ex * np.exp(-float(fold_cfg['hazard_per_s']) * max(0.0, ts - t_ex))))
                    else:
                        p_val = 1e-4
                    ep_records[key].append((p_val, bool(item['y_true'])))

            # Bind exiting tracks at max_gt_frame.
            if f in exit_watch_by_f and len(t_boxes):
                for exw in exit_watch_by_f[f]:
                    ious = compute_iou_matrix(exw['last_box'].reshape(1, 4), t_boxes)[0]
                    bi = int(np.argmax(ious))
                    if float(ious[bi]) >= 0.30:
                        trk_id_ex = int(out.track_ids[bi])
                        if trk_id_ex in trk._tracks and trk._tracks[trk_id_ex].observed_count >= trk.min_confirmed_hits:
                            exit_track_bind[key][exw['gt_tid']] = [trk_id_ex, 0, exw['max_f']]

            # Update false-alive counts after exit (up to +150 frames).
            for gt_tid, ex_state in list(exit_track_bind[key].items()):
                trk_id_ex, alive_f, mf = ex_state
                if mf < f <= mf + 150:
                    if trk_id_ex in trk._tracks and trk._tracks[trk_id_ex].support_source != 'detector':
                        ex_state[1] = alive_f + 1

            # Score live tracking coverage & 0-1s / 1-5s missed-det recall on annotated frame f.
            if gt_rows:
                m = metrics[key]
                m['props'] += len(t_boxes)
                matched_map: dict[int, int] = {}
                if len(t_boxes):
                    ious_m = compute_iou_matrix(t_boxes, gt_arr)
                    valid_m = ious_m >= 0.50
                    if np.any(valid_m):
                        rs, cs = linear_sum_assignment(np.where(valid_m, 1.0 - ious_m, 1e6))
                        for r_i, c_i in zip(rs, cs):
                            if valid_m[r_i, c_i]:
                                matched_map[int(c_i)] = int(r_i)
                for j, gr in enumerate(gt_rows):
                    m['known_boxes'] += 1
                    hit = 1 if j in matched_map else 0
                    m['matched50'] += hit
                    if hit:
                        if out.track_status[matched_map[j]] == 'OBSERVED':
                            m['obs_matched50'] += 1
                        else:
                            m['pred_matched50'] += 1
                    gt_tid = int(gr['track_id'])
                    if gr['identity_valid'] and gt_tid >= 0:
                        if gt_tid not in last_det_gt_frame:
                            bkt = 'never_matched'
                        elif last_det_gt_frame[gt_tid] == f:
                            bkt = 'direct_0s'
                        else:
                            age = (f - last_det_gt_frame[gt_tid]) / fps
                            if age <= 1.0:
                                bkt = 'missed_0_to_1s'
                            elif age <= 5.0:
                                bkt = 'missed_1_to_5s'
                            else:
                                bkt = 'missed_gt5s'
                        m['age_buckets'][bkt][0] += 1
                        m['age_buckets'][bkt][1] += hit

    out_summary = {}
    for key in models:
        k, pol = key
        out_summary[f'{pol}__k{k}'] = {
            'camera': cam,
            'fps': fps,
            'usage': usage[key],
            'metrics': metrics[key],
            'ep_records': ep_records[key],
            'false_alive_exit_s': [st[1] / fps for st in exit_track_bind[key].values()],
        }
    return out_summary


def _paired_cam_boot(vals_a: dict[str, float], vals_b: dict[str, float], *, seed: int = BOOTSTRAP_SEED) -> dict[str, Any]:
    cams = sorted(c for c in vals_a if c in vals_b)
    if not cams:
        return {'cameras': 0, 'mean_diff': None, 'ci95_low': None, 'ci95_high': None}
    va = np.array([vals_a[c] for c in cams], dtype=np.float64)
    vb = np.array([vals_b[c] for c in cams], dtype=np.float64)
    diffs = va - vb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cams), size=(BOOTSTRAP_RESAMPLES, len(cams)))
    boot = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {'cameras': len(cams), 'mean_diff': float(diffs.mean()), 'ci95_low': float(lo), 'ci95_high': float(hi)}


def _burst_eval_clip_worker(args: tuple[dict[str, Any], dict[str, Any], str]) -> dict[str, Any]:
    """Run K=1 policies over one burst_eval_clip and write parquet for burst scorer."""
    clip, mean_cfg, out_root_str = args
    _pin_threads()
    cid = clip['id']
    obs_path = ROOT / 'work/track1_fmr/next_exp_v1/predictions/pyr_mog2_640' / f'{cid}.parquet'
    obs_by_f = {
        int(r['display_index']): r['obs_boxes_xyxy']
        for r in pq.read_table(obs_path, columns=['display_index', 'obs_boxes_xyxy']).to_pylist()
    }
    models = {
        pol: BayesianPolicyTracker(policy=pol, policy_config=mean_cfg, max_active_patches=1, max_search_pixels=576)
        for pol in POLICIES
    }
    rows_by_pol: dict[str, list[dict[str, Any]]] = {pol: [] for pol in POLICIES}
    counts: dict[str, dict[str, int]] = {pol: {'frames': 0, 'patches': 0} for pol in POLICIES}

    for batch in _clip_loader(clip):
      for s in batch:
        f = int(s['display_index'])
        ts = float(s['time_seconds'])
        gray, _ = preprocess_pyramid_gray(s['rgb'], max_long_edge=640, no_upscale=True)
        obs = obs_by_f.get(f, [])
        for pol, trk in models.items():
            out = trk.step_with_gray(obs, ts, tuple(clip['native_wh']), gray)
            rows_by_pol[pol].append(output_to_row(s, out))
            counts[pol]['frames'] += 1
            counts[pol]['patches'] += int(trk.last_telemetry.get('patches_checked', 0))

    out_root = Path(out_root_str)
    for pol, rows in rows_by_pol.items():
        pdir = out_root / f'{pol}_k1'
        pdir.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows, schema=PREDICTION_SCHEMA), pdir / f'{cid}.parquet', compression='zstd', version='2.6')
    return counts


def _e2e_decode_worker(clip: dict[str, Any], stop: int, conn: Any) -> None:
    import sys
    if 'cv2' in sys.modules:
        raise RuntimeError('OpenCV loaded in decode worker')
    t_open0 = time.perf_counter_ns()
    it = iter_clip(clip, ROOT, stop=stop, with_targets=False)
    while True:
        t_ing = time.perf_counter_ns()
        try:
            sample = next(it)
        except StopIteration:
            break
        t_dec = time.perf_counter_ns()
        conn.send((sample['display_index'], sample['raw_pts'], sample['time_seconds'], sample['rgb'], t_open0, t_ing, t_dec))
    conn.send(None)
    conn.close()


def _e2e_policy_worker(
    clip: dict[str, Any], stop: int, policies: list[str], cfg: dict[str, Any], q: Any,
) -> None:
    _pin_threads()
    ctx = mp.get_context('spawn')
    out_res = {}
    for pol in policies:
        parent_conn, child_conn = ctx.Pipe(duplex=False)
        dp = ctx.Process(target=_e2e_decode_worker, args=(clip, stop, child_conn))
        dp.start()
        child_conn.close()
        model = build_phase_c_candidate(pol, detector_name='pyr_mog2_640', max_active_patches=1, policy_config=cfg)
        model.reset()
        model_ms, e2e_ms = [], []
        rows = []
        while True:
            item = parent_conn.recv()
            if item is None:
                break
            d_idx, raw_pts, ts, rgb, _, t_ing, t_dec = item
            t_del = time.perf_counter_ns()
            out = model.step(rgb, ts)
            t_mod = time.perf_counter_ns()
            rows.append(output_to_row({'clip_id': clip['id'], 'display_index': d_idx, 'raw_pts': raw_pts, 'time_seconds': ts}, out))
            t_ser = time.perf_counter_ns()
            model_ms.append((t_mod - t_del) / 1e6)
            e2e_ms.append((t_ser - t_ing) / 1e6)
        parent_conn.close()
        dp.join()
        out_res[pol] = {'model_ms': model_ms, 'e2e_ms': e2e_ms}
    q.put(out_res)


def _queue_sim(arr: np.ndarray, budget_ms: float) -> dict[str, Any]:
    b, mb, misses = 0.0, 0.0, 0
    for x in arr:
        b = max(0.0, b + float(x) - budget_ms)
        if b > 0.0:
            misses += 1
        mb = max(mb, b)
    return {'miss_rate': misses / max(len(arr), 1), 'max_queue_frames': int(np.ceil(mb / budget_ms))}


def run_policy_e2e_latency(clips: list[dict[str, Any]], cfg: dict[str, Any], *, stop: int = 300) -> dict[str, Any]:
    by_wh: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for c in clips:
        by_wh[tuple(c['native_wh'])].append(c)
    selected = [sorted(g, key=lambda c: (-c['positive_boxes'], c['id']))[0] for _, g in sorted(by_wh.items())]

    ctx = mp.get_context('spawn')
    pol_list = list(POLICIES)
    pooled = {p: {'model': [], 'e2e': []} for p in pol_list}
    by_res = {p: {} for p in pol_list}

    for clip in selected:
        wh = f"{clip['native_wh'][0]}x{clip['native_wh'][1]}"
        fps = clip['nominal_fps'][0] / float(clip['nominal_fps'][1])
        budget_ms = 1000.0 / fps
        reps = []
        for order in (pol_list, list(reversed(pol_list)), pol_list):
            q = ctx.Queue()
            p = ctx.Process(target=_e2e_policy_worker, args=(clip, stop, order, cfg, q))
            p.start()
            reps.append(q.get())
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f'E2E latency worker failed on {clip["id"]}')
        for pol in pol_list:
            m_arr = np.mean([r[pol]['model_ms'] for r in reps], axis=0)[30:]
            e_arr = np.mean([r[pol]['e2e_ms'] for r in reps], axis=0)[30:]
            qsim = _queue_sim(e_arr, budget_ms)
            by_res[pol][wh] = {
                'model_p95_ms': float(np.percentile(m_arr, 95)),
                'e2e_p95_ms': float(np.percentile(e_arr, 95)),
                'deadline_miss_rate_30fps': qsim['miss_rate'],
            }
            pooled[pol]['model'].extend(m_arr.tolist())
            pooled[pol]['e2e'].extend(e_arr.tolist())

    out = {}
    for pol in pol_list:
        m = np.asarray(pooled[pol]['model'], dtype=np.float64)
        e = np.asarray(pooled[pol]['e2e'], dtype=np.float64)
        qsim = _queue_sim(e, 1000.0 / 30.0)
        out[f'{pol}_k1'] = {
            'overall': {
                'model_p50_ms': float(np.percentile(m, 50)),
                'model_p95_ms': float(np.percentile(m, 95)),
                'e2e_p50_ms': float(np.percentile(e, 50)),
                'e2e_p95_ms': float(np.percentile(e, 95)),
                'e2e_p99_ms': float(np.percentile(e, 99)),
                'warm_fps': float(len(e) / (e.sum() / 1000.0)),
                'deadline_miss_rate_30fps': qsim['miss_rate'],
                'max_queue_frames': qsim['max_queue_frames'],
                'max_queue_backlog': qsim['max_queue_frames'],
            },
            'by_resolution': by_res[pol],
        }
    return out


def main() -> None:
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('OMP_NUM_THREADS', '1')

    bman = json.loads((ROOT / 'work/track1_fmr/cctv_bursts_v1/burst_manifest.json').read_text())
    folds_doc = json.loads((ROOT / 'reports/track1_fmr/cctv_curation/frozen_dev_folds.json').read_text())['folds']
    cam_fold_map = {}
    for fn, fm in folds_doc['camera_folds'].items():
        for cam in fm['labeled_cameras'] + fm['unlabeled_cameras']:
            cam_fold_map[cam] = fn

    train_clips = json.loads((ROOT / CATALOG / 'train.json').read_text())['streams']
    fit_ids = set(bman['fit_clips'])
    eval_ids = set(bman['burst_eval_clips'])
    fit_ann_clips = sorted((c for c in train_clips if c['id'] in fit_ids and c['positive_boxes'] > 0), key=lambda c: (-int(c['frames']), c['id']))
    burst_clips = sorted((c for c in train_clips if c['id'] in eval_ids), key=lambda c: (-int(c['frames']), c['id']))

    cache_dir = ROOT / 'work/track1_fmr/unseen_policy_v1/cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context('spawn')
    folds = sorted(folds_doc['camera_folds'].keys())

    # Pass 1: Collect MOSSE likelihood calibration samples across fit_clips.
    p1_cache = cache_dir / 'pass1_calib.json'
    if p1_cache.is_file():
        fold_calibration = json.loads(p1_cache.read_text())['fold_calibration']
        print(f'[Pass 1 Calibration] Loaded cached fold calibration from {p1_cache}', flush=True)
    else:
        t0 = time.perf_counter()
        calib_samples: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=8, mp_context=ctx) as ex:
            futs = [ex.submit(_calib_clip_worker, c, cam_fold_map[c['camera']]) for c in fit_ann_clips]
            for fut in as_completed(futs):
                calib_samples.extend(fut.result())

        fold_calibration = {}
        for fn in folds:
            tr = [s for s in calib_samples if s['cam_fold'] != fn]
            fold_calibration[fn] = fit_fold_policy_config(tr)
        atomic_json(p1_cache, {'samples_count': len(calib_samples), 'fold_calibration': fold_calibration})
        print(f'[Pass 1 Calibration] {len(calib_samples)} samples across {len(folds)} folds in {time.perf_counter() - t0:.1f}s', flush=True)

    # Pass 2: Evaluate all 5 policies side-by-side on held-out camera folds across K=1 and K=2.
    budgets = (1, 2)
    p2_cache = cache_dir / 'pass2_fit.json'
    if p2_cache.is_file():
        budget_summaries = json.loads(p2_cache.read_text())
        print(f'[Pass 2 Policy Replay] Loaded cached fit summaries from {p2_cache}', flush=True)
    else:
        t1 = time.perf_counter()
        clip_results = []
        with ProcessPoolExecutor(max_workers=8, mp_context=ctx) as ex:
            futs = [
                ex.submit(_eval_fit_clip_worker, (c, cam_fold_map[c['camera']], fold_calibration[cam_fold_map[c['camera']]], budgets))
                for c in fit_ann_clips
            ]
            for fut in as_completed(futs):
                clip_results.append(fut.result())
        print(f'[Pass 2 Policy Replay] {len(clip_results)} fit_clips replayed in {time.perf_counter() - t1:.1f}s', flush=True)

        # Aggregate Pass 2 results by budget and policy.
        budget_summaries = {}
        for k in budgets:
            pol_out: dict[str, Any] = {}
            cam_ll: dict[str, dict[str, float]] = {}
            cam_br: dict[str, dict[str, float]] = {}
            cam_io: dict[str, dict[str, float]] = {}
            for pol in POLICIES:
                key = f'{pol}__k{k}'
                all_probs, all_labels = [], []
                by_cam_ep: dict[str, tuple[list[float], list[bool]]] = defaultdict(lambda: ([], []))
                by_cam_m: dict[str, list[int]] = defaultdict(lambda: [0, 0])
                tot_u = {'frames': 0, 'patches': 0, 'search_px': 0, 'abstained': 0}
                age_sum = {'direct_0s': [0, 0], 'missed_0_to_1s': [0, 0], 'missed_1_to_5s': [0, 0], 'missed_gt5s': [0, 0], 'never_matched': [0, 0]}
                ex_s: list[float] = []
                tot_known, tot_hit, tot_props, obs_h, pred_h = 0, 0, 0, 0, 0
                for cr in clip_results:
                    rec = cr[key]
                    cam = rec['camera']
                    for u_k in tot_u:
                        tot_u[u_k] += int(rec['usage'][u_k])
                    ex_s.extend(rec['false_alive_exit_s'])
                    for pv, yv in rec['ep_records']:
                        all_probs.append(pv)
                        all_labels.append(1.0 if yv else 0.0)
                        by_cam_ep[cam][0].append(pv)
                        by_cam_ep[cam][1].append(yv)
                    m = rec['metrics']
                    tot_known += m['known_boxes']
                    tot_hit += m['matched50']
                    tot_props += m['props']
                    obs_h += m['obs_matched50']
                    pred_h += m['pred_matched50']
                    by_cam_m[cam][0] += m['known_boxes']
                    by_cam_m[cam][1] += m['matched50']
                    for bk, bv in m['age_buckets'].items():
                        age_sum[bk][0] += bv[0]
                        age_sum[bk][1] += bv[1]

                ep_stat = binary_log_loss_and_brier(np.asarray(all_probs), np.asarray(all_labels))
                cam_ll[pol] = {}
                cam_br[pol] = {}
                for cam, (ps, ys) in by_cam_ep.items():
                    cs = binary_log_loss_and_brier(np.asarray(ps), np.asarray(ys, dtype=np.float64))
                    if cs['log_loss'] is not None:
                        cam_ll[pol][cam] = cs['log_loss']
                        cam_br[pol][cam] = cs['brier']
                cam_io[pol] = {cam: h / max(1, kn) for cam, (kn, h) in by_cam_m.items() if kn > 0}
                f_cnt = max(1, tot_u['frames'])
                m15_kn, m15_h = age_sum['missed_1_to_5s']
                m01_kn, m01_h = age_sum['missed_0_to_1s']
                pol_out[pol] = {
                    'fixed_episode_calibration': ep_stat,
                    'verified_exit_persistence': {
                        'exits_watched': len(ex_s),
                        'mean_false_alive_s': float(np.mean(ex_s)) if ex_s else None,
                        'frac_gt_1s': float(np.mean([x > 1.0 for x in ex_s])) if ex_s else None,
                    },
                    'tracking_accuracy': {
                        'cam_macro_iou50': float(np.mean(list(cam_io[pol].values()))),
                        'pooled_iou50': float(tot_hit / max(1, tot_known)),
                        'props_per_frame': float(tot_props / f_cnt),
                        'observed_matched50': int(obs_h),
                        'predicted_matched50': int(pred_h),
                        'missed_det_0_to_1s_recall50': (m01_h / m01_kn) if m01_kn else None,
                        'missed_det_1_to_5s_recall50': (m15_h / m15_kn) if m15_kn else None,
                    },
                    'usage': {
                        'frames': tot_u['frames'],
                        'patches_checked_per_100f': 100.0 * tot_u['patches'] / f_cnt,
                        'search_px_per_frame': tot_u['search_px'] / f_cnt,
                        'abstained_per_100f': 100.0 * tot_u['abstained'] / f_cnt,
                    },
                }

            paired = {}
            for comp in POLICIES:
                if comp == 'evi_foveal':
                    continue
                paired[comp] = {
                    'log_loss_diff': _paired_cam_boot(cam_ll['evi_foveal'], cam_ll[comp]),
                    'brier_diff': _paired_cam_boot(cam_br['evi_foveal'], cam_br[comp]),
                    'iou50_diff': _paired_cam_boot(cam_io['evi_foveal'], cam_io[comp]),
                }
            budget_summaries[f'K={k}'] = {
                'max_active_patches': k,
                'max_search_pixels': k * 576,
                'policies': pol_out,
                'paired_comparisons': paired,
            }
        atomic_json(p2_cache, budget_summaries)

    # Mean fold config (fit_clips ONLY) for disjoint burst_eval_clips proxy & E2E timing.
    mean_cfg = {
        'l_present': np.mean([c['l_present'] for c in fold_calibration.values()], axis=0).tolist(),
        'l_departed': np.mean([c['l_departed'] for c in fold_calibration.values()], axis=0).tolist(),
        'hazard_per_s': float(np.mean([c['hazard_per_s'] for c in fold_calibration.values()])),
        'p_det_confirmed': float(np.mean([c['p_det_confirmed'] for c in fold_calibration.values()])),
        'p_exit_thresh': float(np.mean([c['p_exit_thresh'] for c in fold_calibration.values()])),
        'cost_kappa': float(np.mean([c['cost_kappa'] for c in fold_calibration.values()])),
    }

    # Pass 3: Disjoint burst_eval_clips proxy evaluation (48 Qwen bursts).
    p3_cache = cache_dir / 'pass3_bursts.json'
    if p3_cache.is_file():
        burst_eval_proxy = json.loads(p3_cache.read_text())
        print(f'[Pass 3 Burst Proxy] Loaded cached burst proxy scores from {p3_cache}', flush=True)
    else:
        t2 = time.perf_counter()
        burst_preds_root = ROOT / 'work/track1_fmr/unseen_policy_v1/predictions'
        burst_usage = {pol: {'frames': 0, 'patches': 0} for pol in POLICIES}
        with ProcessPoolExecutor(max_workers=8, mp_context=ctx) as ex:
            futs = [ex.submit(_burst_eval_clip_worker, (c, mean_cfg, str(burst_preds_root))) for c in burst_clips]
            for fut in as_completed(futs):
                res_c = fut.result()
                for pol in POLICIES:
                    burst_usage[pol]['frames'] += res_c[pol]['frames']
                    burst_usage[pol]['patches'] += res_c[pol]['patches']

        qwen_dir = ROOT / 'work/track1_fmr/cctv_bursts_v1/qwen_reviews'
        qwen_reviews = {p.stem: json.loads(p.read_text()) for p in sorted(qwen_dir.glob('*.json'))}
        burst_eval_proxy = {}
        for pol in POLICIES:
            sc = score_predictions_on_bursts(bman, qwen_reviews, burst_preds_root / f'{pol}_k1', target_mode='tracks_all')
            burst_eval_proxy[pol] = {
                'qwen_primary': sc,
                'patches_checked_per_100f': 100.0 * burst_usage[pol]['patches'] / max(1, burst_usage[pol]['frames']),
            }
        atomic_json(p3_cache, burst_eval_proxy)
        print(f'[Pass 3 Burst Proxy] {len(burst_clips)} burst_eval_clips scored in {time.perf_counter() - t2:.1f}s', flush=True)

    # Pass 4: Real measured uncontended single-stream E2E latency on 4 native resolutions.
    p4_cache = cache_dir / 'pass4_latency.json'
    if p4_cache.is_file():
        e2e_lat = json.loads(p4_cache.read_text())
        print(f'[Pass 4 E2E Latency] Loaded cached E2E latency from {p4_cache}', flush=True)
    else:
        t3 = time.perf_counter()
        e2e_lat = run_policy_e2e_latency(train_clips, mean_cfg, stop=300)
        atomic_json(p4_cache, e2e_lat)
        print(f'[Pass 4 E2E Latency] 4 resolutions benchmarked in {time.perf_counter() - t3:.1f}s', flush=True)

    # Phase C decision verdict against registered acceptance rule (K=1).
    k1 = budget_summaries['K=1']
    evi_ll = k1['policies']['evi_foveal']['fixed_episode_calibration']['log_loss']
    evi_ex = k1['policies']['evi_foveal']['verified_exit_persistence']['mean_false_alive_s']
    rec_ll = k1['policies']['recency']['fixed_episode_calibration']['log_loss']
    rec_ex = k1['policies']['recency']['verified_exit_persistence']['mean_false_alive_s']
    unc_ll = k1['policies']['uncertainty_only']['fixed_episode_calibration']['log_loss']
    per_ll = k1['policies']['periodic']['fixed_episode_calibration']['log_loss']
    evi_p95 = e2e_lat['evi_foveal_k1']['overall']['e2e_p95_ms']
    beats_all_ll = (evi_ll is not None) and all(evi_ll < x for x in (rec_ll, unc_ll, per_ll) if x is not None)
    keeps_exit = (evi_ex is None) or (rec_ex is None) or (evi_ex <= rec_ex + 0.05)
    meets_rt = evi_p95 <= 33.33
    decision = 'PASS_EVI_POLICY' if (beats_all_ll and keeps_exit and meets_rt) else 'MIXED_OR_INCONCLUSIVE'

    result = {
        'experiment': 'track1_phase_c_evi_policy_v1',
        'detector_frontend': 'pyr_mog2_640',
        'fold_calibration': fold_calibration,
        'mean_fold_config_fit_only': mean_cfg,
        'budgets': budget_summaries,
        'burst_eval_proxy': burst_eval_proxy,
        'e2e_latency': e2e_lat,
        'phase_c_verdict': {
            'decision': decision,
            'beats_all_comparators_logloss_k1': beats_all_ll,
            'keeps_or_reduces_post_exit_alive': keeps_exit,
            'evi_k1_e2e_p95_ms': evi_p95,
            'meets_30fps_realtime': meets_rt,
            'summary': f'EVI log_loss={evi_ll:.4f} vs recency={rec_ll:.4f}, uncertainty={unc_ll:.4f}, periodic={per_ll:.4f}; E2E p95={evi_p95:.2f}ms',
        },
        'provenance': collect_provenance(root=ROOT, extra={'phase': 'phase_c_experiment_2'}),
    }
    out_dir = ROOT / 'reports/track1_fmr/cctv_unseen_policy_v1'
    md_path, res_path = render_policy_report(result, out_dir)
    curation_md = ROOT / 'reports/track1_fmr/cctv_curation/UNSEEN_POLICY_RESULTS.md'
    curation_md.write_text(md_path.read_text())

    print(json.dumps({
        'report_md': str(md_path),
        'result_json': str(res_path),
        'phase_c_verdict': result['phase_c_verdict'],
    }, indent=2))


if __name__ == '__main__':
    main()
