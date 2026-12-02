"""Run Step 5 Offline Multi-Sensor Channel-Capacity Screen (Fit + Dense Windows)."""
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
import pyarrow.parquet as pq

from pipeline.common import ROOT, atomic_json
from track1_fmr.cctv_data import CATALOG, MEVAFrames, native_batch
from track1_fmr.cctv_models import _hann_2d, _mosse_gaussian_target, _mosse_preprocess, preprocess_pyramid_gray, _crop_padded_patch
from track1_fmr.cctv_runner import collect_provenance
from track1_fmr.cctv_scorer import compute_iou_matrix
from track1_fmr.cctv_sensor_screen import (
    PreArrivalBackgroundBank,
    evaluate_offline_sensor_capacities,
    extract_candidate_sensor_readings,
)
from track1_fmr.cctv_unseen_policy import BayesianPolicyTracker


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


def _sensor_collect_worker(clip: dict[str, Any], cam_fold: str) -> list[dict[str, Any]]:
    """Collect offline sensor outcomes (MOSSE, Pre-Arrival BG Reappearance, Boundary Contrast, Joint) on one clip."""
    _pin_threads()
    import cv2
    from torch.utils.data import DataLoader

    cid = clip['id']
    obs_path = ROOT / 'work/track1_fmr/next_exp_v1/predictions/pyr_mog2_640' / f'{cid}.parquet'
    obs_by_f = {
        int(r['display_index']): r['obs_boxes_xyxy']
        for r in pq.read_table(obs_path, columns=['display_index', 'obs_boxes_xyxy']).to_pylist()
    }
    gt_by_f: dict[int, np.ndarray] = {}
    tmp: dict[int, list[list[float]]] = defaultdict(list)
    for r in pq.read_table(ROOT / clip['positives']).to_pylist():
        tmp[int(r['display_index'])].append([float(v) for v in r['xyxy']])
    for fidx, bxs in tmp.items():
        gt_by_f[fidx] = np.asarray(bxs, dtype=np.float64).reshape(-1, 4)

    probe_cfg = {
        'l_present': [0.22, 0.28, 0.50],
        'l_departed': [0.76, 0.19, 0.05],
        'hazard_per_s': 0.50,
        'p_det_confirmed': 0.92,
        'p_exit_thresh': 0.0,  # Never drop track during offline sensor screening.
        'cost_kappa': 0.04,
    }
    # Never inspect internally inside tracker; we want pure prior propagation and inspect all candidates offline cleanly.
    trk = BayesianPolicyTracker('recency', policy_config=probe_cfg, max_active_patches=0, max_search_pixels=0)
    mosse_G = _mosse_gaussian_target(24, sigma=2.0)
    mosse_hann = _hann_2d(24)

    ds = MEVAFrames('train', root=ROOT, catalog=CATALOG, with_targets=False)
    ds.clips = [clip]
    loader = DataLoader(
        ds, batch_size=16, num_workers=1, collate_fn=native_batch,
        multiprocessing_context='spawn', prefetch_factor=4, worker_init_fn=_check_decode_worker,
    )

    bg_bank: PreArrivalBackgroundBank | None = None
    obj_bank: dict[int, tuple[np.ndarray, float]] = {}  # track_id -> (patch, grad_mean)
    nw, nh = int(clip['native_wh'][0]), int(clip['native_wh'][1])
    out_records: list[dict[str, Any]] = []

    for batch in loader:
        for s in batch:
            f = int(s['display_index'])
            ts = float(s['time_seconds'])
            gray, (gw, gh) = preprocess_pyramid_gray(s['rgb'], max_long_edge=640, no_upscale=True)
            sx, sy = gw / float(nw), gh / float(nh)
            if bg_bank is None:
                bg_bank = PreArrivalBackgroundBank((gh, gw), min_clean_frames=8, alpha=0.04)

            obs = obs_by_f.get(f, [])
            trk.step_with_gray(obs, ts, (nw, nh), gray)

            # Compute gradient map once per frame ONLY if needed on annotated frames or confirmed tracks exist.
            need_sensors = (f in gt_by_f) and any(
                st.observed_count >= trk.min_confirmed_hits and st.support_source != 'detector' and (ts - st.last_det_time) <= 5.0
                for st in trk._tracks.values()
            )
            need_obj_cache = any(
                st.observed_count >= trk.min_confirmed_hits and st.support_source == 'detector'
                for st in trk._tracks.values()
            )
            grad_mag = None
            if need_sensors or need_obj_cache:
                gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
                grad_mag = np.abs(gx) + np.abs(gy)

            # Cache latest detector-supported object core patch & edge intensity for S1/S2 sensors.
            if need_obj_cache and grad_mag is not None:
                for tid, st in trk._tracks.items():
                    if st.observed_count >= trk.min_confirmed_hits and st.support_source == 'detector':
                        tw, th = st.wh
                        ix0 = max(0, int(np.floor((st.mean[0] - 0.5 * tw) * sx)))
                        iy0 = max(0, int(np.floor((st.mean[1] - 0.5 * th) * sy)))
                        ix1 = min(gw, max(ix0 + 2, int(np.ceil((st.mean[0] + 0.5 * tw) * sx))))
                        iy1 = min(gh, max(iy0 + 2, int(np.ceil((st.mean[1] + 0.5 * th) * sy))))
                        p_crop = gray[iy0:iy1, ix0:ix1].copy()
                        g_mean = float(grad_mag[iy0:iy1, ix0:ix1].mean())
                        obj_bank[tid] = (p_crop, g_mean)

            # Evaluate all offline sensors at verified annotated frames where confirmed track lost detector support.
            if need_sensors and grad_mag is not None:
                gt_arr = gt_by_f[f]
                for tid, st in trk._tracks.items():
                    if st.observed_count < trk.min_confirmed_hits or st.support_source == 'detector' or (ts - st.last_det_time) > 5.0:
                        continue
                    tw, th = st.wh
                    bx_nat = np.array([[st.mean[0] - 0.5 * tw, st.mean[1] - 0.5 * th, st.mean[0] + 0.5 * tw, st.mean[1] + 0.5 * th]], dtype=np.float64)
                    ious = compute_iou_matrix(bx_nat, gt_arr)[0]
                    max_iou = float(ious.max()) if ious.size else 0.0
                    if 0.10 <= max_iou < 0.30:
                        continue  # Ambiguous band excluded cleanly.
                    label_present = (max_iou >= 0.30)

                    obj_entry = obj_bank.get(tid)
                    readings = extract_candidate_sensor_readings(
                        gray=gray,
                        grad_mag=grad_mag,
                        bg_bank=bg_bank,
                        box_grid_xyxy=(bx_nat[0, 0] * sx, bx_nat[0, 1] * sy, bx_nat[0, 2] * sx, bx_nat[0, 3] * sy),
                        obj_patch=(obj_entry[0] if obj_entry else None),
                        obj_grad_mean=(obj_entry[1] if obj_entry else 8.0),
                        mosse_num=st.mosse_num,
                        mosse_den=st.mosse_den,
                        mosse_G=mosse_G,
                        mosse_hann=mosse_hann,
                    )
                    readings['cam_fold'] = cam_fold
                    readings['camera'] = clip['camera']
                    readings['label_present'] = label_present
                    readings['runtime_prior'] = float(st.p_present)
                    readings['gap_age_s'] = float(ts - st.last_det_time)
                    out_records.append(readings)

            # Update pre-arrival background ONLY on pixels free of active detections/tracks AFTER scoring.
            occ = []
            for b in obs:
                occ.append([b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy])
            for st in trk._tracks.values():
                tw, th = st.wh
                occ.append([(st.mean[0] - 0.5 * tw) * sx, (st.mean[1] - 0.5 * th) * sy, (st.mean[0] + 0.5 * tw) * sx, (st.mean[1] + 0.5 * th) * sy])
            occ_arr = np.asarray(occ, dtype=np.float64).reshape(-1, 4) if occ else np.zeros((0, 4), dtype=np.float64)
            bg_bank.update(gray, occ_arr)

    return out_records


def render_sensor_screen_report(res: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    res_p = out_dir / 'result.json'
    md_p = out_dir / 'SENSOR_CAPACITY_SCREEN.md'
    atomic_json(res_p, res)

    sc = res['screen']
    lines = [
        '# Track 1 Offline Multi-Sensor Channel-Capacity Screen (`fit_clips`, `4` Camera-Disjoint Folds)',
        '',
        f"- **Evaluated transition probe instances:** `{sc['total_events']}` (`{sc['bg_known_events']}` with valid pre-arrival background `bg_known=True`, `{sc['total_events'] - sc['bg_known_events']}` `unknown_bg`).",
        f"- **Conditional `S1_bg_reapp` capacity when `bg_known=True` (`n={sc.get('s1_bg_known_only_count', 0)}`):** `{sc.get('s1_bg_known_only_mean_capacity_bits', 0.0):.5f} bits`.",
        '',
        '## Sensor Channel Capacity, Actual Runtime Prior EVI, & Log-Loss Screen',
        '',
        '| Sensor | Fold Max Capacity `max I(p)` (bits) | Mean Max Cap | Runtime Prior `E[I]` (p95) | Cost `k=0.04` Clear % | Median/p95 CPU (us) | Always LogLoss | EVI(`0.04`) LogLoss | Never LogLoss | Advance? |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    for sname, sv in sc['sensors'].items():
        caps = '/'.join(f"{sv['max_capacity_bits_by_fold'][f]:.4f}" for f in sorted(sv['max_capacity_bits_by_fold']))
        clr = sv['cost_frontier']['kappa_0.04']['clear_fraction'] * 100.0
        lines.append(
            f"| `{sname}` | `{caps}` | {sv['mean_max_capacity_bits']:.4f} | "
            f"{sv['runtime_prior_mean_mi_bits']:.4f} ({sv['runtime_prior_p95_mi_bits']:.4f}) | "
            f"{clr:.1f}% | {sv['median_cpu_us']:.1f} / {sv['p95_cpu_us']:.1f} | "
            f"{sv['always_inspect_log_loss']:.4f} | {sv['evi_k04_log_loss']:.4f} | {sv['never_inspect_log_loss']:.4f} | "
            f"`{sv['clears_k04_at_runtime']}` |"
        )

    lines.extend([
        '',
        '## Decision Rule (`DISCOVERY_PERFORMANCE_REVIEW.md` Step 3)',
        '',
        'Only channels clearing `cost = 0.04` bits at actual runtime priors cleanly across folds earn live scheduler evaluation (`clears_k04_at_runtime = True`). Channels failing below cost throughout are retired cleanly.',
    ])
    md_p.write_text('\n'.join(lines) + '\n')
    curation_p = ROOT / 'reports/track1_fmr/cctv_curation/SENSOR_CAPACITY_SCREEN.md'
    curation_p.write_text(md_p.read_text())
    return md_p, res_p


def main() -> None:
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    bman = json.loads((ROOT / 'work/track1_fmr/cctv_bursts_v1/burst_manifest.json').read_text())
    folds_doc = json.loads((ROOT / 'reports/track1_fmr/cctv_curation/frozen_dev_folds.json').read_text())['folds']
    cam_fold_map = {cam: fn for fn, fm in folds_doc['camera_folds'].items() for cam in fm['labeled_cameras'] + fm['unlabeled_cameras']}

    train_clips = json.loads((ROOT / CATALOG / 'train.json').read_text())['streams']
    fit_ids = set(bman['fit_clips'])
    fit_ann_clips = sorted((c for c in train_clips if c['id'] in fit_ids and c['positive_boxes'] > 0), key=lambda c: (-int(c['frames']), c['id']))

    cache_p = ROOT / 'work/track1_fmr/unseen_sensor_screen_v1/raw_records.json'
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    if cache_p.is_file():
        records = json.loads(cache_p.read_text())
        print(f'[Sensor Screen] Loaded {len(records)} cached records', flush=True)
    else:
        t0 = time.perf_counter()
        ctx = mp.get_context('spawn')
        records = []
        with ProcessPoolExecutor(max_workers=8, mp_context=ctx) as ex:
            futs = [ex.submit(_sensor_collect_worker, c, cam_fold_map[c['camera']]) for c in fit_ann_clips]
            for fut in as_completed(futs):
                records.extend(fut.result())
        atomic_json(cache_p, records)
        print(f'[Sensor Screen] Collected {len(records)} records in {time.perf_counter() - t0:.1f}s', flush=True)

    screen = evaluate_offline_sensor_capacities(records)
    res = {
        'experiment': 'track1_offline_sensor_capacity_screen_v1',
        'screen': screen,
        'provenance': collect_provenance(root=ROOT, extra={'phase': 'step5_offline_sensor_screen'}),
    }
    md_p, res_p = render_sensor_screen_report(res, ROOT / 'reports/track1_fmr/cctv_sensor_screen_v1')
    print(json.dumps({
        'report_md': str(md_p),
        'result_json': str(res_p),
        'summary': {
            s: {
                'mean_max_cap': round(v['mean_max_capacity_bits'], 5),
                'runtime_mi': round(v['runtime_prior_mean_mi_bits'], 5),
                'clr_04_pct': round(v['cost_frontier']['kappa_0.04']['clear_fraction'] * 100, 1),
                'evi04_ll': round(v['evi_k04_log_loss'], 4),
                'never_ll': round(v['never_inspect_log_loss'], 4),
                'clears': v['clears_k04_at_runtime'],
            }
            for s, v in screen['sensors'].items()
        },
        's1_bg_known_cap': round(screen.get('s1_bg_known_only_mean_capacity_bits', 0.0), 5),
    }, indent=2))


if __name__ == '__main__':
    main()
