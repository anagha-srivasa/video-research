"""Steps 3-6: Persistence verifiers, dual foreground discovery, pyramid control, and E2E latency."""
from __future__ import annotations

import argparse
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

from pipeline.common import ROOT, atomic_json, digest
from track1_fmr.cctv_bursts import score_predictions_on_bursts
from track1_fmr.cctv_data import CATALOG, MEVAFrames, iter_clip, native_batch
from track1_fmr.cctv_experiment import paired_camera_bootstrap
from track1_fmr.cctv_models import (
    DualForegroundDetector,
    PersistenceControlTracker,
    PyramidMOG2Detector,
    build_step3_5_candidate,
)
from track1_fmr.cctv_report import render_next_experiment_report
from track1_fmr.cctv_runner import (
    MotionDetectorModel,
    PREDICTION_SCHEMA,
    collect_provenance,
    output_to_row,
)
from track1_fmr.cctv_scorer import compute_iou_matrix, load_clip_targets, match_one_to_one, score_predictions

CANDIDATE_EVALS = [
    # Step 3: fixed MOG2(320) births + equal max_coast_s=5.0, max_tracks=40
    ('mog2_320', 'observations', 'MOG2 (320, obs)'),
    ('mog2_320_cv_iou', 'tracks_all', 'MOG2(320) + CV-IoU'),
    ('mog2_320_last_box_hold', 'tracks_all', 'MOG2(320) + LastBoxHold'),
    ('mog2_320_ncc', 'tracks_all', 'MOG2(320) + NCC'),
    ('mog2_320_mosse', 'tracks_all', 'MOG2(320) + MOSSE'),
    # Step 3: fixed MOG2(640) births + equal max_coast_s=5.0, max_tracks=40
    ('mog2_640', 'observations', 'MOG2 (640, obs)'),
    ('mog2_640_cv_iou', 'tracks_all', 'MOG2(640) + CV-IoU'),
    ('mog2_640_last_box_hold', 'tracks_all', 'MOG2(640) + LastBoxHold'),
    ('mog2_640_ncc', 'tracks_all', 'MOG2(640) + NCC'),
    ('mog2_640_mosse', 'tracks_all', 'MOG2(640) + MOSSE'),
    # Step 5 preprocessing controls
    ('pyr_mog2_320', 'observations', 'PyrMOG2 (320)'),
    ('pyr_mog2_640', 'observations', 'PyrMOG2 (640)'),
    # Step 4 dual foreground discovery + ablation + MOSSE combination
    ('dual_fg_640_nostop', 'observations', 'FastEMA (640, no dual stop)'),
    ('dual_fg_640', 'observations', 'DualFG (640, obs)'),
    ('dual_fg_640_mosse', 'tracks_all', 'DualFG(640) + MOSSE'),
]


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


def _run_one_clip_worker(clip_id: str, preds_dir_str: str) -> tuple[str, float]:
    _pin_threads()
    from torch.utils.data import DataLoader

    t0 = time.perf_counter()
    preds_dir = Path(preds_dir_str)
    ds = MEVAFrames('train', root=ROOT, catalog=CATALOG, with_targets=False)
    ds.clips = [c for c in ds.clips if c['id'] == clip_id]
    loader = DataLoader(ds, batch_size=1, num_workers=1, collate_fn=native_batch,
                        multiprocessing_context='spawn', prefetch_factor=1,
                        worker_init_fn=_check_decode_worker)

    det_m320 = build_step3_5_candidate('mog2_320')
    det_m640 = build_step3_5_candidate('mog2_640')
    det_p320 = build_step3_5_candidate('pyr_mog2_320')
    det_p640 = build_step3_5_candidate('pyr_mog2_640')
    det_dfg = build_step3_5_candidate('dual_fg_640')
    det_dfg_nostop = build_step3_5_candidate('dual_fg_640_nostop')

    trackers_320 = {
        name: build_step3_5_candidate(name).tracker
        for name in ('mog2_320_cv_iou', 'mog2_320_last_box_hold', 'mog2_320_ncc', 'mog2_320_mosse')
    }
    trackers_640 = {
        name: build_step3_5_candidate(name).tracker
        for name in ('mog2_640_cv_iou', 'mog2_640_last_box_hold', 'mog2_640_ncc', 'mog2_640_mosse')
    }
    trk_dfg_mosse = build_step3_5_candidate('dual_fg_640_mosse').tracker

    buffers: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in CANDIDATE_EVALS}

    for batch in loader:
        sample = batch[0]
        rgb = sample['rgb']
        ts = float(sample['time_seconds'])

        o_m320, g_m320 = det_m320.step_with_gray(rgb, ts)
        o_m640, g_m640 = det_m640.step_with_gray(rgb, ts)
        o_p320, _ = det_p320.step_with_gray(rgb, ts)
        o_p640, _ = det_p640.step_with_gray(rgb, ts)
        o_dfg, g_dfg = det_dfg.step_with_gray(rgb, ts)
        o_dfg_ns, _ = det_dfg_nostop.step_with_gray(rgb, ts)

        buffers['mog2_320'].append(output_to_row(sample, o_m320))
        buffers['mog2_640'].append(output_to_row(sample, o_m640))
        buffers['pyr_mog2_320'].append(output_to_row(sample, o_p320))
        buffers['pyr_mog2_640'].append(output_to_row(sample, o_p640))
        buffers['dual_fg_640'].append(output_to_row(sample, o_dfg))
        buffers['dual_fg_640_nostop'].append(output_to_row(sample, o_dfg_ns))

        for tname, trk in trackers_320.items():
            tout = trk.step_with_gray(o_m320.obs_boxes_xyxy, ts, o_m320.native_wh, g_m320)
            buffers[tname].append(output_to_row(sample, tout))
        for tname, trk in trackers_640.items():
            tout = trk.step_with_gray(o_m640.obs_boxes_xyxy, ts, o_m640.native_wh, g_m640)
            buffers[tname].append(output_to_row(sample, tout))

        tout_dfg = trk_dfg_mosse.step_with_gray(o_dfg.obs_boxes_xyxy, ts, o_dfg.native_wh, g_dfg)
        buffers['dual_fg_640_mosse'].append(output_to_row(sample, tout_dfg))

    for name, rows in buffers.items():
        (preds_dir / name).mkdir(parents=True, exist_ok=True)
        dest = preds_dir / name / f'{clip_id}.parquet'
        tmp = dest.with_suffix('.parquet.tmp')
        pq.write_table(pa.Table.from_pylist(rows, schema=PREDICTION_SCHEMA), tmp, compression='zstd', version='2.6')
        tmp.replace(dest)

    return clip_id, time.perf_counter() - t0


def _all_clip_preds_exist(preds_dir: Path, clip_id: str) -> bool:
    return all((preds_dir / name / f'{clip_id}.parquet').is_file() for name, _, _ in CANDIDATE_EVALS)


def score_persistence_age_and_track_balanced(
    preds_dir: Path,
    base_obs_dir: Path,
    *,
    split: str = 'train',
    clip_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Measure Step 3 matched coverage by elapsed time since last MOG2 match & track-balanced recall."""
    manifest = json.loads((ROOT / CATALOG / f'{split}.json').read_text())
    clips = [c for c in manifest['streams'] if clip_ids is None or c['id'] in clip_ids]

    by_age = {
        'direct_mog2_0s': {'known': 0, 'matched50': 0},
        'missed_mog2_0_to_1s': {'known': 0, 'matched50': 0},
        'missed_mog2_1_to_5s': {'known': 0, 'matched50': 0},
        'missed_mog2_gt5s': {'known': 0, 'matched50': 0},
        'no_prior_mog2_match': {'known': 0, 'matched50': 0},
    }
    track_recalls_50: list[float] = []
    track_recalls_no_g299_50: list[float] = []
    observed_only_50 = 0
    predicted_only_50 = 0
    total_known = 0

    for clip in clips:
        if not clip.get('positives'):
            continue
        cid = clip['id']
        cam = clip['camera']
        fps = clip['nominal_fps'][0] / float(clip['nominal_fps'][1])
        pred_rows = {int(r['display_index']): r for r in pq.read_table(Path(preds_dir) / f'{cid}.parquet').to_pylist()}
        obs_rows = {int(r['display_index']): r for r in pq.read_table(Path(base_obs_dir) / f'{cid}.parquet').to_pylist()}
        raw_rows = pq.read_table(ROOT / clip['positives']).to_pylist()
        raw_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in raw_rows:
            raw_by_frame[int(r['display_index'])].append(r)

        last_mog2_frame_by_tid: dict[int, int] = {}
        track_hits: dict[int, list[int]] = defaultdict(list)

        for f_idx in sorted(raw_by_frame):
            items = raw_by_frame[f_idx]
            tgt_boxes = np.array([[float(v) for v in it['xyxy']] for it in items], dtype=np.float64)
            p_row = pred_rows[f_idx]
            o_row = obs_rows[f_idx]

            # Track predictions
            t_boxes = np.asarray(p_row['track_boxes_xyxy'], dtype=np.float64).reshape(-1, 4) if p_row['track_boxes_xyxy'] else np.zeros((0, 4))
            t_status = p_row['track_status']
            ious_t = compute_iou_matrix(t_boxes, tgt_boxes)
            valid_t = ious_t >= 0.50
            matched_t_map: dict[int, int] = {}
            if len(t_boxes) and len(tgt_boxes) and np.any(valid_t):
                from scipy.optimize import linear_sum_assignment
                rs, cs = linear_sum_assignment(np.where(valid_t, 1.0 - ious_t, 1e6))
                for r, c in zip(rs, cs):
                    if valid_t[r, c]:
                        matched_t_map[int(c)] = int(r)

            # Base MOG2 observations
            o_boxes = np.asarray(o_row['obs_boxes_xyxy'], dtype=np.float64).reshape(-1, 4) if o_row['obs_boxes_xyxy'] else np.zeros((0, 4))
            ious_o = compute_iou_matrix(o_boxes, tgt_boxes)
            m_mog2 = match_one_to_one(ious_o, 0.50)

            for j, it in enumerate(items):
                total_known += 1
                hit = 1 if j in matched_t_map else 0
                if hit:
                    st = t_status[matched_t_map[j]]
                    if st == 'OBSERVED':
                        observed_only_50 += 1
                    else:
                        predicted_only_50 += 1

                tid = int(it['track_id'])
                if it['identity_valid'] and tid >= 0:
                    track_hits[tid].append(hit)
                    if m_mog2[j]:
                        bucket = 'direct_mog2_0s'
                        last_mog2_frame_by_tid[tid] = f_idx
                    elif tid not in last_mog2_frame_by_tid:
                        bucket = 'no_prior_mog2_match'
                    else:
                        age = (f_idx - last_mog2_frame_by_tid[tid]) / fps
                        if age <= 1.0:
                            bucket = 'missed_mog2_0_to_1s'
                        elif age <= 5.0:
                            bucket = 'missed_mog2_1_to_5s'
                        else:
                            bucket = 'missed_mog2_gt5s'
                    by_age[bucket]['known'] += 1
                    by_age[bucket]['matched50'] += hit

        for hits in track_hits.values():
            mean_h = float(np.mean(hits))
            track_recalls_50.append(mean_h)
            if cam != 'G299':
                track_recalls_no_g299_50.append(mean_h)

    return {
        'total_known': total_known,
        'observed_status_matched50': observed_only_50,
        'predicted_status_matched50': predicted_only_50,
        'track_balanced_recall50': float(np.mean(track_recalls_50)) if track_recalls_50 else None,
        'track_balanced_count': len(track_recalls_50),
        'track_balanced_no_g299_recall50': float(np.mean(track_recalls_no_g299_50)) if track_recalls_no_g299_50 else None,
        'by_elapsed_since_mog2': {
            k: {'known': v['known'], 'matched50': v['matched50'], 'recall50': (v['matched50'] / v['known'] if v['known'] else None)}
            for k, v in by_age.items()
        },
    }


def _e2e_decode_worker(clip: dict[str, Any], stop: int, conn: Any) -> None:
    """Isolated PyAV worker stamping decode_ingress and sending raw RGB + timestamps across pipe."""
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
        conn.send((
            sample['display_index'],
            sample['raw_pts'],
            sample['time_seconds'],
            sample['rgb'],
            t_open0,
            t_ing,
            t_dec,
        ))
    conn.send(None)
    conn.close()


def _e2e_model_worker(clip: dict[str, Any], stop: int, candidate_order: list[str], out_dir_str: str, q: Any) -> None:
    """Measure true E2E single-stream timestamps: decode ingress, worker delivery, model done, serialized done."""
    _pin_threads()
    import psutil

    proc = psutil.Process()
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context('spawn')

    results = {}
    for name in candidate_order:
        parent_conn, child_conn = ctx.Pipe(duplex=False)
        dp = ctx.Process(target=_e2e_decode_worker, args=(clip, stop, child_conn))
        t_proc0 = time.perf_counter_ns()
        dp.start()
        child_conn.close()

        model = build_step3_5_candidate(name)
        model.reset()
        decode_ms, delivery_ms, model_ms, ser_ms, e2e_ms = [], [], [], [], []
        rows = []
        peak_rss = proc.memory_info().rss
        startup_ms = 0.0
        idx = 0

        while True:
            item = parent_conn.recv()
            if item is None:
                break
            d_idx, raw_pts, ts, rgb, t_open0, t_ing, t_dec = item
            t_del = time.perf_counter_ns()
            out = model.step(rgb, ts)
            t_mod = time.perf_counter_ns()
            row = output_to_row({'clip_id': clip['id'], 'display_index': d_idx, 'raw_pts': raw_pts, 'time_seconds': ts}, out)
            rows.append(row)
            t_ser = time.perf_counter_ns()

            if idx == 0:
                startup_ms = (t_ser - t_open0) / 1e6
            decode_ms.append((t_dec - t_ing) / 1e6)
            delivery_ms.append((t_del - t_dec) / 1e6)
            model_ms.append((t_mod - t_del) / 1e6)
            ser_ms.append((t_ser - t_mod) / 1e6)
            e2e_ms.append((t_ser - t_ing) / 1e6)
            if idx % 50 == 0:
                peak_rss = max(peak_rss, proc.memory_info().rss)
            idx += 1

        # Include final Parquet flush cost separately.
        t_flush0 = time.perf_counter_ns()
        p_out = out_dir / f'{clip["id"]}.{name}.parquet'
        pq.write_table(pa.Table.from_pylist(rows, schema=PREDICTION_SCHEMA), p_out, compression='zstd', version='2.6')
        flush_ms = (time.perf_counter_ns() - t_flush0) / 1e6
        p_out.unlink(missing_ok=True)
        parent_conn.close()
        dp.join()
        wall_s = (time.perf_counter_ns() - t_proc0) / 1e9
        results[name] = {
            'frames': idx,
            'startup_ms': startup_ms,
            'flush_ms': flush_ms,
            'wall_s': wall_s,
            'decode_ms': decode_ms,
            'delivery_ms': delivery_ms,
            'model_ms': model_ms,
            'ser_ms': ser_ms,
            'e2e_ms': e2e_ms,
            'peak_rss_mib': peak_rss / (1024.0 ** 2),
        }
    q.put(results)


def _pct(arr: list[float] | np.ndarray) -> dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return {}
    return {'mean': float(a.mean()), 'p50': float(np.percentile(a, 50)), 'p95': float(np.percentile(a, 95)), 'p99': float(np.percentile(a, 99))}


def _queue_sim(frame_times_ms: np.ndarray, budget_ms: float) -> dict[str, Any]:
    backlog = 0.0
    max_b = 0.0
    misses = 0
    for x in frame_times_ms:
        backlog = max(0.0, backlog + float(x) - budget_ms)
        if backlog > 0.0:
            misses += 1
        max_b = max(max_b, backlog)
    return {
        'misses': misses,
        'count': int(len(frame_times_ms)),
        'miss_rate': float(misses / max(len(frame_times_ms), 1)),
        'max_backlog_ms': float(max_b),
        'max_queue_frames': int(np.ceil(max_b / budget_ms)),
    }


def run_e2e_latency(clips: list[dict[str, Any]], work_dir: Path, *, stop: int = 300) -> dict[str, Any]:
    by_wh: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for c in clips:
        by_wh.setdefault(tuple(c['native_wh']), []).append(c)
    selected = [sorted(g, key=lambda c: (-c['positive_boxes'], c['id']))[0] for _, g in sorted(by_wh.items())]

    candidates = ['mog2_320', 'mog2_640', 'pyr_mog2_320', 'pyr_mog2_640', 'dual_fg_640', 'mog2_640_cv_iou', 'mog2_640_ncc', 'mog2_640_mosse']
    ctx = mp.get_context('spawn')
    pooled = {c: {'decode': [], 'delivery': [], 'model': [], 'ser': [], 'e2e': [], 'rss': [], 'startup': [], 'flush': []} for c in candidates}
    per_clip = {}

    for clip in selected:
        cid = clip['id']
        fps = clip['nominal_fps'][0] / float(clip['nominal_fps'][1])
        budget_ms = 1000.0 / fps
        reps = []
        for order in (candidates, list(reversed(candidates))):
            q = ctx.Queue()
            p = ctx.Process(target=_e2e_model_worker, args=(clip, stop, order, str(work_dir / 'e2e_tmp'), q))
            p.start()
            reps.append(q.get())
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f'E2E bench failed on {cid}')

        clip_out = {'native_wh': clip['native_wh'], 'candidates': {}}
        for name in candidates:
            dec = np.mean([r[name]['decode_ms'] for r in reps], axis=0)
            deliv = np.mean([r[name]['delivery_ms'] for r in reps], axis=0)
            mod = np.mean([r[name]['model_ms'] for r in reps], axis=0)
            ser = np.mean([r[name]['ser_ms'] for r in reps], axis=0)
            e2e = np.mean([r[name]['e2e_ms'] for r in reps], axis=0)
            clip_out['candidates'][name] = {
                'startup_ms': float(np.mean([r[name]['startup_ms'] for r in reps])),
                'flush_ms': float(np.mean([r[name]['flush_ms'] for r in reps])),
                'warm_decode_ms': _pct(dec[30:]),
                'warm_delivery_ms': _pct(deliv[30:]),
                'warm_model_ms': _pct(mod[30:]),
                'warm_ser_ms': _pct(ser[30:]),
                'warm_e2e_ms': _pct(e2e[30:]),
                'warm_fps': float(len(e2e[30:]) / (e2e[30:].sum() / 1000.0)),
                'queue_30fps': _queue_sim(e2e[30:], budget_ms),
                'peak_rss_mib': float(max(r[name]['peak_rss_mib'] for r in reps)),
            }
            pooled[name]['decode'].extend(dec[30:].tolist())
            pooled[name]['delivery'].extend(deliv[30:].tolist())
            pooled[name]['model'].extend(mod[30:].tolist())
            pooled[name]['ser'].extend(ser[30:].tolist())
            pooled[name]['e2e'].extend(e2e[30:].tolist())
            pooled[name]['rss'].append(max(r[name]['peak_rss_mib'] for r in reps))
            pooled[name]['startup'].append(clip_out['candidates'][name]['startup_ms'])
            pooled[name]['flush'].append(clip_out['candidates'][name]['flush_ms'])
        per_clip[cid] = clip_out

    pooled_out = {}
    for name in candidates:
        e2e = np.asarray(pooled[name]['e2e'], dtype=np.float64)
        pooled_out[name] = {
            'startup_mean_ms': float(np.mean(pooled[name]['startup'])),
            'flush_mean_ms': float(np.mean(pooled[name]['flush'])),
            'warm_decode_ms': _pct(pooled[name]['decode']),
            'warm_delivery_ms': _pct(pooled[name]['delivery']),
            'warm_model_ms': _pct(pooled[name]['model']),
            'warm_ser_ms': _pct(pooled[name]['ser']),
            'warm_e2e_ms': _pct(e2e),
            'warm_fps': float(len(e2e) / (e2e.sum() / 1000.0)),
            'queue_30fps': _queue_sim(e2e, 1000.0 / 30.0),
            'max_peak_rss_mib': float(max(pooled[name]['rss'])),
        }
    return {
        'consumer_boundary': {
            'per_frame_emit': 'in_memory_arrow_row_dict (ser_ms)',
            'batch_flush': 'end_of_clip_zstd_parquet_write (flush_ms)',
            'shared_factory': 'track1_fmr.cctv_models.build_step3_5_candidate',
        },
        'per_clip': per_clip,
        'pooled': pooled_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', default='next_exp_v1')
    parser.add_argument('--clip-workers', type=int, default=10)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--score-only', action='store_true')
    parser.add_argument('--report-only', action='store_true')
    parser.add_argument('--skip-bench', action='store_true')
    parser.add_argument('--bench-frames', type=int, default=300)
    args = parser.parse_args()

    _pin_threads()
    work_dir = ROOT / 'work/track1_fmr' / args.tag
    preds_dir = work_dir / 'predictions'
    report_dir = ROOT / 'reports/track1_fmr/cctv_next_exp' / args.tag
    report_dir.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        md_path = render_next_experiment_report(tag=args.tag, result_path=report_dir / 'result.json', out_md_path=report_dir / 'RESULTS.md')
        print(f'Wrote {md_path}', flush=True)
        return
    if work_dir.exists() and not (args.resume or args.score_only):
        raise FileExistsError(f'Run directory exists: {work_dir}')
    work_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((ROOT / CATALOG / 'train.json').read_text())
    clips = manifest['streams']
    burst_manifest_path = ROOT / 'work/track1_fmr/cctv_bursts_v1/burst_manifest.json'
    burst_manifest = json.loads(burst_manifest_path.read_text())
    fit_ids = set(burst_manifest['fit_clips'])
    eval_ids = set(burst_manifest['burst_eval_clips'])
    folds = json.loads((ROOT / 'reports/track1_fmr/cctv_curation/frozen_dev_folds.json').read_text())['folds']

    prov = collect_provenance(extra={'tag': args.tag, 'burst_manifest_sha256': digest(burst_manifest_path)})
    atomic_json(work_dir / 'provenance.json', prov)

    if not args.score_only:
        todo = [c['id'] for c in clips if not (args.resume and _all_clip_preds_exist(preds_dir, c['id']))]
        print(f'Running Steps 3-5 predictions for {len(todo)}/{len(clips)} clips (workers={args.clip_workers})...', flush=True)
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.clip_workers) as pool:
            futs = {pool.submit(_run_one_clip_worker, cid, str(preds_dir)): cid for cid in todo}
            done = 0
            for fut in as_completed(futs):
                cid, elapsed = fut.result()
                done += 1
                print(f'  [{done}/{len(todo)}] {cid} ({elapsed:.1f}s)', flush=True)
        print(f'Prediction pass finished in {time.perf_counter() - t0:.1f}s', flush=True)

    # Load Qwen burst draft reviews if present.
    qwen_dir = ROOT / 'work/track1_fmr/cctv_bursts_v1/qwen_reviews'
    qwen_reviews = {}
    if qwen_dir.is_dir():
        for p in qwen_dir.glob('*.json'):
            if not p.name.endswith('.failed.json'):
                d = json.loads(p.read_text())
                qwen_reviews[d['burst_id']] = d

    print('Scoring all candidates on sparse MEVA positives, recency, track-balanced, G299-excluded, folds, and VLM bursts...', flush=True)
    scores = {}
    persistence_diag = {}
    burst_scores = {}

    for name, target_mode, label in CANDIDATE_EVALS:
        key = f'{name}:{target_mode}'
        sc = score_predictions(preds_dir / name, split='train', root=ROOT, catalog=CATALOG, target_mode=target_mode)
        sc_fit = score_predictions(preds_dir / name, split='train', root=ROOT, catalog=CATALOG, target_mode=target_mode, clip_ids=fit_ids)
        sc_eval = score_predictions(preds_dir / name, split='train', root=ROOT, catalog=CATALOG, target_mode=target_mode, clip_ids=eval_ids)
        sc['label'] = label
        sc['fit_clips_pooled'] = sc_fit['pooled']
        sc['burst_eval_clips_pooled'] = sc_eval['pooled']
        sc['camera_macro_no_g299_iou50'] = float(np.mean([v['recall_iou50'] for c, v in sc['per_camera'].items() if c != 'G299' and v['known_boxes'] > 0]))
        scores[key] = sc
        p = sc['pooled']
        cm = sc['camera_macro_labeled']
        print(f'  {label:28s} | prop/f={p["proposals_per_frame"]:5.2f} | pooled50={100*p["recall_iou50"]:5.2f}% | macro50={100*cm["recall_iou50"]:5.2f}% | noG299={100*sc["camera_macro_no_g299_iou50"]:5.2f}%', flush=True)

        if target_mode == 'tracks_all':
            base_name = 'mog2_320' if '320' in name else ('mog2_640' if '640' in name and 'dual' not in name else 'dual_fg_640')
            persistence_diag[key] = score_persistence_age_and_track_balanced(preds_dir / name, preds_dir / base_name)

        if qwen_reviews:
            burst_scores[key] = score_predictions_on_bursts(burst_manifest, qwen_reviews, preds_dir / name, target_mode=target_mode, iou_thresh=0.30)

    # Paired-camera bootstrap comparisons against frozen controls.
    comparisons = {}
    pairs = [
        ('mog2_320_cv_iou:tracks_all', 'mog2_320:observations'),
        ('mog2_320_last_box_hold:tracks_all', 'mog2_320_cv_iou:tracks_all'),
        ('mog2_320_ncc:tracks_all', 'mog2_320_cv_iou:tracks_all'),
        ('mog2_320_mosse:tracks_all', 'mog2_320_cv_iou:tracks_all'),
        ('mog2_320_mosse:tracks_all', 'mog2_320_last_box_hold:tracks_all'),
        ('mog2_640_cv_iou:tracks_all', 'mog2_640:observations'),
        ('mog2_640_last_box_hold:tracks_all', 'mog2_640_cv_iou:tracks_all'),
        ('mog2_640_ncc:tracks_all', 'mog2_640_cv_iou:tracks_all'),
        ('mog2_640_mosse:tracks_all', 'mog2_640_cv_iou:tracks_all'),
        ('mog2_640_mosse:tracks_all', 'mog2_640_last_box_hold:tracks_all'),
        ('pyr_mog2_640:observations', 'mog2_640:observations'),
        ('dual_fg_640:observations', 'mog2_640:observations'),
        ('dual_fg_640:observations', 'pyr_mog2_640:observations'),
        ('dual_fg_640:observations', 'dual_fg_640_nostop:observations'),
        ('dual_fg_640_mosse:tracks_all', 'mog2_640_cv_iou:tracks_all'),
    ]
    for cand_k, ref_k in pairs:
        comparisons[f'{cand_k}__vs__{ref_k}'] = {
            'all_12_cams': paired_camera_bootstrap(scores[cand_k]['per_camera'], scores[ref_k]['per_camera']),
            'no_g299_11_cams': paired_camera_bootstrap(scores[cand_k]['per_camera'], scores[ref_k]['per_camera'], exclude_cameras={'G299'}),
        }

    # Fold breakdowns for primary candidates.
    fold_evals = {}
    for fname, fmeta in folds['camera_folds'].items():
        held_cams = set(fmeta['labeled_cameras'])
        fold_evals[fname] = {
            k: float(np.mean([sc['per_camera'][c]['recall_iou50'] for c in held_cams]))
            for k, sc in scores.items()
        }

    latency = None
    if not args.skip_bench:
        print('Running E2E 4-timestamp single-stream latency benchmark (batch_size=1)...', flush=True)
        latency = run_e2e_latency(clips, work_dir, stop=args.bench_frames)

    disagreements_path = ROOT / 'work/track1_fmr/cctv_bursts_v1/disagreements.json'
    gemma_dir = ROOT / 'work/track1_fmr/cctv_bursts_v1/gemma_reviews'
    n_gemma = sum(1 for p in gemma_dir.glob('*.json') if not p.name.endswith('.failed.json')) if gemma_dir.is_dir() else 0
    manifest_consumed = {
        'burst_manifest_sha256': digest(burst_manifest_path),
        'expected_bursts': len(burst_manifest['bursts']),
        'qwen_reviewed_bursts': len(qwen_reviews),
        'gemma_double_review_bursts': n_gemma,
        'disagreements_sha256': digest(disagreements_path) if disagreements_path.is_file() else None,
        'human_adjudicated': False,
        'proxy_only': True,
        'sampling_design_note': (
            '32 natural bursts drawn as 1 random >=150-frame window from 2 clips/camera (stratified 1 non-pilot annotated '
            '+ 1 unannotated when available); frozen burst_manifest.json stored clip_sampling_prob=2/len(cam_clips); '
            'new manifests record exact stratified inclusion probabilities.'
        ),
    }

    result = {
        'provenance': prov,
        'manifest_consumed': manifest_consumed,
        'scores': scores,
        'persistence_diagnostics': persistence_diag,
        'burst_proxy_scores': burst_scores,
        'paired_comparisons': comparisons,
        'camera_fold_macro_iou50': fold_evals,
        'latency_e2e': latency,
    }
    atomic_json(report_dir / 'result.json', result)
    print(f'Wrote {report_dir / "result.json"}', flush=True)
    md_path = render_next_experiment_report(tag=args.tag, result_path=report_dir / 'result.json', out_md_path=report_dir / 'RESULTS.md')
    print(f'Wrote {md_path}', flush=True)


if __name__ == '__main__':
    main()
