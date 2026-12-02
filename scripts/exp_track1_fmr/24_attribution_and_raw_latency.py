"""Single-factor attribution (MOG2->PyrMOG2 vs Kalman q_acc/r_frac vs hazard pruning) and raw per-run E2E consumer latency."""
from __future__ import annotations

from collections import defaultdict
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
from track1_fmr.cctv_data import CATALOG, iter_clip
from track1_fmr.cctv_experiment import paired_camera_bootstrap
from track1_fmr.cctv_models import PersistenceControlTracker
from track1_fmr.cctv_runner import PREDICTION_SCHEMA, collect_provenance, output_to_row
from track1_fmr.cctv_scorer import compute_iou_matrix
from track1_fmr.cctv_unseen_policy import BayesianPolicyTracker, build_phase_c_candidate


def _score_cached_step_sequence(
    clips: list[dict[str, Any]],
    det_tag: str,
    tracker_factory,
    *,
    label: str,
) -> dict[str, Any]:
    """Run tracker purely over cached observations (gray=None) across annotated clips."""
    preds_dir = ROOT / 'work/track1_fmr/next_exp_v1/predictions' / det_tag
    by_cam: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [known, matched50]
    tot_props = 0
    tot_frames = 0
    obs_m50 = 0
    pred_m50 = 0

    for clip in clips:
        cid = clip['id']
        cam = clip['camera']
        obs_rows = pq.read_table(preds_dir / f'{cid}.parquet', columns=['display_index', 'time_seconds', 'obs_boxes_xyxy']).to_pylist()
        gt_by_f: dict[int, np.ndarray] = {}
        tmp_gt: dict[int, list[list[float]]] = defaultdict(list)
        for r in pq.read_table(ROOT / clip['positives']).to_pylist():
            tmp_gt[int(r['display_index'])].append([float(v) for v in r['xyxy']])
        for fidx, boxes in tmp_gt.items():
            gt_by_f[fidx] = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)

        trk = tracker_factory()
        trk.reset()
        prev_t = None
        for row in obs_rows:
            fidx = int(row['display_index'])
            ts = float(row['time_seconds'])
            if prev_t is not None and ts <= prev_t:
                ts = prev_t + 1e-4
            prev_t = ts
            out = trk.step_with_gray(row['obs_boxes_xyxy'], ts, tuple(clip['native_wh']), None)
            tot_frames += 1
            gt_arr = gt_by_f.get(fidx)
            if gt_arr is None:
                continue
            t_boxes = np.asarray(out.track_boxes_xyxy, dtype=np.float64).reshape(-1, 4) if out.track_boxes_xyxy else np.zeros((0, 4))
            tot_props += len(t_boxes)
            by_cam[cam][0] += len(gt_arr)
            if len(t_boxes):
                ious = compute_iou_matrix(t_boxes, gt_arr)
                valid = ious >= 0.50
                if np.any(valid):
                    rs, cs = linear_sum_assignment(np.where(valid, 1.0 - ious, 1e6))
                    for r_i, c_i in zip(rs, cs):
                        if valid[r_i, c_i]:
                            by_cam[cam][1] += 1
                            if out.track_status[r_i] == 'OBSERVED':
                                obs_m50 += 1
                            else:
                                pred_m50 += 1

    per_cam = {c: {'known_boxes': kn, 'matched50': ht, 'recall_iou50': ht / kn} for c, (kn, ht) in sorted(by_cam.items()) if kn > 0}
    tot_known = sum(v['known_boxes'] for v in per_cam.values())
    tot_hit = sum(v['matched50'] for v in per_cam.values())
    return {
        'label': label,
        'per_camera': per_cam,
        'cam_macro_iou50': float(np.mean([v['recall_iou50'] for v in per_cam.values()])),
        'pooled_iou50': tot_hit / max(1, tot_known),
        'props_per_frame_on_gt': tot_props / max(1, sum(len(pq.read_table(ROOT / c['positives'], columns=['display_index'])) for c in clips)),
        'observed_matched50': obs_m50,
        'predicted_matched50': pred_m50,
    }


def _raw_e2e_decode_worker(clip: dict[str, Any], stop: int, conn: Any) -> None:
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


def _raw_e2e_consumer_worker(clip: dict[str, Any], stop: int, candidate_name: str, cfg: dict[str, Any], tmp_dir: str, q: Any) -> None:
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    import cv2
    import psutil
    import torch

    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    torch.set_num_threads(1)

    proc = psutil.Process()
    ctx = mp.get_context('spawn')
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    dp = ctx.Process(target=_raw_e2e_decode_worker, args=(clip, stop, child_conn))
    dp.start()
    child_conn.close()

    if candidate_name == 'pyr_mog2_640_no_tracker':
        from track1_fmr.cctv_models import build_step3_5_candidate
        model = build_step3_5_candidate('pyr_mog2_640')
    else:
        pol = candidate_name.replace('pyr_mog2_640_', '').replace('_k1', '')
        model = build_phase_c_candidate(pol, detector_name='pyr_mog2_640', max_active_patches=1, policy_config=cfg)
    model.reset()

    raw_e2e_ms: list[float] = []
    raw_model_ms: list[float] = []
    rows = []
    startup_ms = 0.0
    peak_rss = proc.memory_info().rss

    idx = 0
    while True:
        item = parent_conn.recv()
        if item is None:
            break
        d_idx, raw_pts, ts, rgb, t_open0, t_ing, _ = item
        t_m0 = time.perf_counter_ns()
        out = model.step(rgb, ts)
        t_m1 = time.perf_counter_ns()
        rows.append(output_to_row({'clip_id': clip['id'], 'display_index': d_idx, 'raw_pts': raw_pts, 'time_seconds': ts}, out))
        t_end = time.perf_counter_ns()
        if idx == 0:
            startup_ms = (t_end - t_open0) / 1e6
        raw_model_ms.append((t_m1 - t_m0) / 1e6)
        raw_e2e_ms.append((t_end - t_ing) / 1e6)
        if idx % 50 == 0:
            peak_rss = max(peak_rss, proc.memory_info().rss)
        idx += 1

    # Measure actual Zstd Parquet consumer flush write cost!
    t_f0 = time.perf_counter_ns()
    p_out = Path(tmp_dir) / f'{clip["id"]}.{candidate_name}.parquet'
    p_out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=PREDICTION_SCHEMA), p_out, compression='zstd', version='2.6')
    flush_ms = (time.perf_counter_ns() - t_f0) / 1e6
    p_out.unlink(missing_ok=True)

    parent_conn.close()
    dp.join()
    q.put({
        'frames': idx,
        'cold_startup_ms': startup_ms,
        'flush_ms': flush_ms,
        'peak_rss_mib': peak_rss / (1024.0 ** 2),
        'raw_e2e_ms': raw_e2e_ms,
        'raw_model_ms': raw_model_ms,
    })


def _paced_queue_sim(raw_e2e_ms: list[float], fps: float = 30.0) -> dict[str, Any]:
    """Simulate real-time paced 30fps stream arrival where frame i arrives at i / fps."""
    budget = 1000.0 / fps
    finish_t = 0.0
    latencies = []
    misses = 0
    max_q = 0.0
    for i, proc_ms in enumerate(raw_e2e_ms):
        arrival_ms = i * budget
        start_ms = max(arrival_ms, finish_t)
        finish_t = start_ms + float(proc_ms)
        tot_lat = finish_t - arrival_ms
        latencies.append(tot_lat)
        if tot_lat > budget:
            misses += 1
        max_q = max(max_q, max(0.0, start_ms - arrival_ms))
    arr = np.asarray(latencies, dtype=np.float64)
    return {
        'paced_miss_rate': misses / max(1, len(raw_e2e_ms)),
        'max_wait_backlog_ms': float(max_q),
        'paced_p95_ms': float(np.percentile(arr, 95)),
        'paced_p99_ms': float(np.percentile(arr, 99)),
    }


def run_attribution_and_raw_latency() -> dict[str, Any]:
    bman = json.loads((ROOT / 'work/track1_fmr/cctv_bursts_v1/burst_manifest.json').read_text())
    fit_ids = set(bman['fit_clips'])
    train_clips = json.loads((ROOT / CATALOG / 'train.json').read_text())['streams']
    fit_ann = sorted((c for c in train_clips if c['id'] in fit_ids and c['positive_boxes'] > 0), key=lambda c: c['id'])
    all_ann = sorted((c for c in train_clips if c['positive_boxes'] > 0), key=lambda c: c['id'])

    # Mean fold config from Phase C (fit_clips ONLY)
    p1 = json.loads((ROOT / 'work/track1_fmr/unseen_policy_v1/cache/pass1_calib.json').read_text())['fold_calibration']
    mean_cfg = {
        'l_present': np.mean([c['l_present'] for c in p1.values()], axis=0).tolist(),
        'l_departed': np.mean([c['l_departed'] for c in p1.values()], axis=0).tolist(),
        'hazard_per_s': float(np.mean([c['hazard_per_s'] for c in p1.values()])),
        'p_det_confirmed': float(np.mean([c['p_det_confirmed'] for c in p1.values()])),
        'p_exit_thresh': float(np.mean([c['p_exit_thresh'] for c in p1.values()])),
        'cost_kappa': float(np.mean([c['cost_kappa'] for c in p1.values()])),
    }

    # 1. Clean one-change-at-a-time attribution ladder (reported on BOTH 19 fit_ann and 31 full train_ann)
    ladder_specs = [
        ('A0_mog2_640_cv_old', 'mog2_640', lambda: PersistenceControlTracker('cv_iou', q_acc=4000.0, r_frac=0.10, v_init_std=100.0)),
        ('A1_pyr640_cv_old', 'pyr_mog2_640', lambda: PersistenceControlTracker('cv_iou', q_acc=4000.0, r_frac=0.10, v_init_std=100.0)),
        ('A2_pyr640_cv_tuned_q1200_r12', 'pyr_mog2_640', lambda: PersistenceControlTracker('cv_iou', q_acc=1200.0, r_frac=0.12, v_init_std=80.0)),
        ('A3_pyr640_cv_tuned_plus_hazard', 'pyr_mog2_640', lambda: BayesianPolicyTracker('evi_foveal', policy_config=mean_cfg, max_active_patches=1, max_search_pixels=576)),
    ]

    attribution: dict[str, Any] = {}
    for cohort_name, clip_sub in (('fit_clips_19', fit_ann), ('all_train_ann_31', all_ann)):
        steps = {}
        for sname, det_tag, fac in ladder_specs:
            steps[sname] = _score_cached_step_sequence(clip_sub, det_tag, fac, label=sname)
        boot = {
            'A1_vs_A0_detector_pyr': paired_camera_bootstrap(steps['A1_pyr640_cv_old']['per_camera'], steps['A0_mog2_640_cv_old']['per_camera']),
            'A2_vs_A1_kalman_noise': paired_camera_bootstrap(steps['A2_pyr640_cv_tuned_q1200_r12']['per_camera'], steps['A1_pyr640_cv_old']['per_camera']),
            'A3_vs_A2_hazard_pruning': paired_camera_bootstrap(steps['A3_pyr640_cv_tuned_plus_hazard']['per_camera'], steps['A2_pyr640_cv_tuned_q1200_r12']['per_camera']),
            'A3_vs_A0_total': paired_camera_bootstrap(steps['A3_pyr640_cv_tuned_plus_hazard']['per_camera'], steps['A0_mog2_640_cv_old']['per_camera']),
        }
        attribution[cohort_name] = {'steps': steps, 'paired_deltas': boot}

    # 2. Raw per-run un-averaged E2E latency across all 4 resolutions (3 independent runs per resolution).
    by_wh: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for c in train_clips:
        by_wh[tuple(c['native_wh'])].append(c)
    selected = [sorted(g, key=lambda c: (-c['positive_boxes'], c['id']))[0] for _, g in sorted(by_wh.items())]

    ctx = mp.get_context('spawn')
    cands = ['pyr_mog2_640_no_tracker', 'pyr_mog2_640_evi_foveal_k1', 'pyr_mog2_640_recency_k1']
    raw_latency: dict[str, Any] = {}
    for cname in cands:
        by_res = {}
        all_warm_e2e_unavg: list[float] = []
        worst_run_p95 = 0.0
        worst_run_p99 = 0.0
        worst_paced_miss = 0.0
        for clip in selected:
            wh = f"{clip['native_wh'][0]}x{clip['native_wh'][1]}"
            fps = clip['nominal_fps'][0] / float(clip['nominal_fps'][1])
            runs = []
            for rep_i in range(3):
                q = ctx.Queue()
                p = ctx.Process(
                    target=_raw_e2e_consumer_worker,
                    args=(clip, 300, cname, mean_cfg, str(ROOT / 'work/track1_fmr/unseen_policy_v1/raw_lat_tmp'), q),
                )
                p.start()
                runs.append(q.get())
                p.join()
                if p.exitcode != 0:
                    raise RuntimeError(f'Raw E2E consumer worker failed on {wh}')

            # Concatenate un-averaged raw runs and ALSO track worst individual run (DISCOVERY_PERFORMANCE_REVIEW gate!).
            per_run_stats = []
            unavg_warm = []
            for r in runs:
                warm = np.asarray(r['raw_e2e_ms'][30:], dtype=np.float64)
                unavg_warm.extend(warm.tolist())
                psim = _paced_queue_sim(warm.tolist(), fps=fps)
                p95_r = float(np.percentile(warm, 95))
                p99_r = float(np.percentile(warm, 99))
                worst_run_p95 = max(worst_run_p95, p95_r)
                worst_run_p99 = max(worst_run_p99, p99_r)
                worst_paced_miss = max(worst_paced_miss, psim['paced_miss_rate'])
                per_run_stats.append({
                    'cold_startup_ms': float(r['cold_startup_ms']),
                    'flush_ms': float(r['flush_ms']),
                    'peak_rss_mib': float(r['peak_rss_mib']),
                    'raw_p50_ms': float(np.percentile(warm, 50)),
                    'raw_p95_ms': p95_r,
                    'raw_p99_ms': p99_r,
                    **psim,
                })
            all_warm_e2e_unavg.extend(unavg_warm)
            arr_u = np.asarray(unavg_warm, dtype=np.float64)
            by_res[wh] = {
                'raw_pooled_p50_ms': float(np.percentile(arr_u, 50)),
                'raw_pooled_p95_ms': float(np.percentile(arr_u, 95)),
                'raw_pooled_p99_ms': float(np.percentile(arr_u, 99)),
                'worst_run_p95_ms': max(s['raw_p95_ms'] for s in per_run_stats),
                'worst_run_p99_ms': max(s['raw_p99_ms'] for s in per_run_stats),
                'worst_paced_miss_rate': max(s['paced_miss_rate'] for s in per_run_stats),
                'cold_startup_max_ms': max(s['cold_startup_ms'] for s in per_run_stats),
                'flush_max_ms': max(s['flush_ms'] for s in per_run_stats),
                'runs': per_run_stats,
            }
        arr_all = np.asarray(all_warm_e2e_unavg, dtype=np.float64)
        passes_gate = all(
            v['raw_pooled_p95_ms'] <= 20.0 and v['raw_pooled_p99_ms'] <= 33.33 and v['worst_paced_miss_rate'] <= 0.01
            for v in by_res.values()
        )
        raw_latency[cname] = {
            'overall_unavg_p50_ms': float(np.percentile(arr_all, 50)),
            'overall_unavg_p95_ms': float(np.percentile(arr_all, 95)),
            'overall_unavg_p99_ms': float(np.percentile(arr_all, 99)),
            'worst_single_run_p95_ms': worst_run_p95,
            'worst_single_run_p99_ms': worst_run_p99,
            'worst_paced_30fps_miss_rate': worst_paced_miss,
            'passes_prospective_runtime_gate_all_res': passes_gate,
            'by_resolution': by_res,
        }

    return {
        'attribution': attribution,
        'raw_per_run_latency': raw_latency,
        'provenance': collect_provenance(root=ROOT, extra={'phase': 'attribution_and_raw_latency'}),
    }


def render_attribution_report(res: dict[str, Any]) -> tuple[Path, Path]:
    out_dir = ROOT / 'reports/track1_fmr/cctv_attribution_raw_lat_v1'
    out_dir.mkdir(parents=True, exist_ok=True)
    res_p = out_dir / 'result.json'
    md_p = out_dir / 'ATTRIBUTION_AND_RAW_LATENCY.md'
    atomic_json(res_p, res)

    fit_att = res['attribution']['fit_clips_19']
    all_att = res['attribution']['all_train_ann_31']
    lines = [
        '# Track 1 Single-Factor Attribution (`28.63% -> 31.60%`) & Raw Per-Run Consumer Latency',
        '',
        'Clean one-change-at-a-time isolation across MEVA `fit_clips` (`19` annotated) and `all_train_ann` (`31` annotated), plus un-averaged per-run raw E2E consumer latency.',
        '',
        '## One-Change-at-a-Time Attribution (`IoU >= 0.50` 12-Camera Macro)',
        '',
        '| Step | Description | `fit_clips` (`19`) Macro | `fit_clips` Pooled | `all_train` (`31`) Macro | `all_train` Pooled |',
        '|---|---|---:|---:|---:|---:|',
    ]
    for sname in ('A0_mog2_640_cv_old', 'A1_pyr640_cv_old', 'A2_pyr640_cv_tuned_q1200_r12', 'A3_pyr640_cv_tuned_plus_hazard'):
        fs = fit_att['steps'][sname]
        als = all_att['steps'][sname]
        lines.append(
            f"| `{sname}` | `{fs['label']}` | {fs['cam_macro_iou50']*100:.2f}% | {fs['pooled_iou50']*100:.2f}% | "
            f"{als['cam_macro_iou50']*100:.2f}% | {als['pooled_iou50']*100:.2f}% |"
        )

    lines.extend(['', '### Paired Camera-Block Deltas (`fit_clips` `19` / `all_train` `31`)', ''])
    for dkey in ('A1_vs_A0_detector_pyr', 'A2_vs_A1_kalman_noise', 'A3_vs_A2_hazard_pruning', 'A3_vs_A0_total'):
        df = fit_att['paired_deltas'][dkey]
        da = all_att['paired_deltas'][dkey]
        lines.append(
            f"- **`{dkey}`:** `fit_clips` `{df['mean_diff']*100:+.2f} pp` (`[{df['ci95_low']*100:+.2f}, {df['ci95_high']*100:+.2f}]`) | "
            f"`all_train` `{da['mean_diff']*100:+.2f} pp` (`[{da['ci95_low']*100:+.2f}, {da['ci95_high']*100:+.2f}]`)"
        )

    lines.extend([
        '',
        '## Raw Per-Run Un-Averaged Consumer E2E Latency & Paced 30fps Gate (`<=20ms` p95, `<=33.3ms` p99, `<=1%` miss)',
        '',
        '| Candidate | Un-Avg Pooled p50 / p95 / p99 (ms) | Worst Single Run p95 / p99 | Worst Paced 30fps Miss | Passes Gate? |',
        '|---|---:|---:|---:|---|',
    ])
    for cname, cv in res['raw_per_run_latency'].items():
        lines.append(
            f"| `{cname}` | {cv['overall_unavg_p50_ms']:.2f} / {cv['overall_unavg_p95_ms']:.2f} / {cv['overall_unavg_p99_ms']:.2f} | "
            f"{cv['worst_single_run_p95_ms']:.2f} / {cv['worst_single_run_p99_ms']:.2f} | "
            f"{cv['worst_paced_30fps_miss_rate']*100:.2f}% | `{cv['passes_prospective_runtime_gate_all_res']}` |"
        )
        for wh, rv in sorted(cv['by_resolution'].items()):
            lines.append(
                f"  - `{wh}`: raw p95={rv['raw_pooled_p95_ms']:.2f}ms (worst {rv['worst_run_p95_ms']:.2f}), "
                f"p99={rv['raw_pooled_p99_ms']:.2f}ms (worst {rv['worst_run_p99_ms']:.2f}), "
                f"paced miss={rv['worst_paced_miss_rate']*100:.2f}%, startup max={rv['cold_startup_max_ms']:.1f}ms, flush max={rv['flush_max_ms']:.2f}ms"
            )

    md_p.write_text('\n'.join(lines) + '\n')
    curation_copy = ROOT / 'reports/track1_fmr/cctv_curation/ATTRIBUTION_AND_RAW_LATENCY.md'
    curation_copy.write_text(md_p.read_text())
    return md_p, res_p


def main() -> None:
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    res = run_attribution_and_raw_latency()
    md_p, res_p = render_attribution_report(res)
    print(json.dumps({
        'report_md': str(md_p),
        'result_json': str(res_p),
        'fit_attribution': {k: round(v['cam_macro_iou50'] * 100, 2) for k, v in res['attribution']['fit_clips_19']['steps'].items()},
        'all_attribution': {k: round(v['cam_macro_iou50'] * 100, 2) for k, v in res['attribution']['all_train_ann_31']['steps'].items()},
        'runtime_gate': {k: {'p95': round(v['overall_unavg_p95_ms'], 2), 'worst_p99': round(v['worst_single_run_p99_ms'], 2), 'pass': v['passes_prospective_runtime_gate_all_res']} for k, v in res['raw_per_run_latency'].items()},
    }, indent=2))


if __name__ == '__main__':
    main()
