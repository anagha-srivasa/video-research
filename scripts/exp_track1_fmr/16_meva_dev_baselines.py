"""Milestone 1: Reproducible MEVA development baselines, sparse-positive scoring, and latency frontier."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from pipeline.common import ROOT, atomic_json, digest
from track1_fmr.cctv_data import CATALOG, MEVAFrames, iter_clip
from track1_fmr.cctv_runner import (
    DorsalPipelineModel,
    MotionDetectorModel,
    collect_provenance,
    run_blind_stream,
)
from track1_fmr.cctv_scorer import score_predictions


BASE_MODEL_NAMES = ('frame_diff_320', 'frame_diff_640', 'mog2_320', 'mog2_640', 'dorsal_160')
SHARED_CONTROLS = {
    'mog2_640_cv_iou': ('mog2_640', 'cv_iou'),
    'mog2_640_stationary': ('mog2_640', 'stationary'),
}

EVALUATIONS = [
    ('frame_diff_320', 'observations', 'FrameDiff (320)'),
    ('frame_diff_640', 'observations', 'FrameDiff (640)'),
    ('mog2_320', 'observations', 'MOG2 (320)'),
    ('mog2_640', 'observations', 'MOG2 (640)'),
    ('dorsal_160', 'observations', 'DorsalFlux (160, proposals)'),
    ('dorsal_160', 'tracks_all', 'DorsalPipeline (160, all tracks)'),
    ('dorsal_160', 'tracks_observed', 'DorsalPipeline (160, observed)'),
    ('dorsal_160', 'tracks_predicted', 'DorsalPipeline (160, predicted)'),
    ('mog2_640_cv_iou', 'tracks_all', 'MOG2(640) + CV-IoU (all tracks)'),
    ('mog2_640_cv_iou', 'tracks_observed', 'MOG2(640) + CV-IoU (observed)'),
    ('mog2_640_cv_iou', 'tracks_predicted', 'MOG2(640) + CV-IoU (predicted)'),
    ('mog2_640_stationary', 'tracks_all', 'MOG2(640) + Stationary (all tracks)'),
    ('mog2_640_stationary', 'tracks_observed', 'MOG2(640) + Stationary (observed)'),
    ('mog2_640_stationary', 'tracks_predicted', 'MOG2(640) + Stationary (predicted)'),
]


def make_model_factories() -> dict[str, Any]:
    return {
        'frame_diff_320': lambda: MotionDetectorModel('frame_diff', 320),
        'frame_diff_640': lambda: MotionDetectorModel('frame_diff', 640),
        'mog2_320': lambda: MotionDetectorModel('mog2', 320),
        'mog2_640': lambda: MotionDetectorModel('mog2', 640),
        'dorsal_160': lambda: DorsalPipelineModel(dorsal_grid=160),
    }


def _pin_threads() -> None:
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    import cv2
    import torch
    # OpenCV 5.0 on macOS GCD ignores setNumThreads(1) (stays 16); 0 disables pool -> getNumThreads() == 1.
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    torch.set_num_threads(1)


def _run_one_clip_worker(clip_id: str, out_dir_str: str) -> tuple[str, float]:
    _pin_threads()
    t0 = time.perf_counter()
    run_blind_stream(
        make_model_factories(),
        split='train',
        root=ROOT,
        catalog=CATALOG,
        num_workers=1,
        batch_size=1,
        prefetch_factor=1,
        shared_tracker_controls=SHARED_CONTROLS,
        clip_ids={clip_id},
        out_dir=Path(out_dir_str),
    )
    return clip_id, time.perf_counter() - t0


def _all_clip_preds_exist(preds_dir: Path, clip_id: str) -> bool:
    names = list(BASE_MODEL_NAMES) + list(SHARED_CONTROLS)
    return all((preds_dir / name / f'{clip_id}.parquet').is_file() for name in names)


def _isolated_decode_worker(clip: dict[str, Any], stop: int | None, q: Any) -> None:
    """Measure pure PyAV single-stream decode in an isolated process without OpenCV."""
    import sys
    if 'cv2' in sys.modules:
        raise RuntimeError('OpenCV loaded in decode worker')
    t_open0 = time.perf_counter_ns()
    decode_ms: list[float] = []
    it = iter_clip(clip, ROOT, stop=stop, with_targets=False)
    prev = time.perf_counter_ns()
    startup_ms = 0.0
    for idx, sample in enumerate(it):
        now = time.perf_counter_ns()
        if idx == 0:
            startup_ms = (now - t_open0) / 1e6
        decode_ms.append((now - prev) / 1e6)
        prev = time.perf_counter_ns()
    q.put({'startup_ms': startup_ms, 'decode_ms': decode_ms})


def _isolated_model_worker(
    clip: dict[str, Any],
    stop: int | None,
    candidate_order: list[str],
    q: Any,
) -> None:
    """Measure pinned single-thread single-stream model latency and spawned prefetch latency."""
    _pin_threads()
    import psutil
    from torch.utils.data import DataLoader
    from track1_fmr.cctv_data import native_batch
    from track1_fmr.cctv_runner import BoxTrackerControl

    proc = psutil.Process()

    def _build_candidate(name: str):
        factories = make_model_factories()
        if name in factories:
            return factories[name]()
        base_name, mode = SHARED_CONTROLS[name]
        return BoxTrackerControl(factories[base_name](), mode=mode)

    prefetch_throughputs = []
    prefetch_waits_warm = []
    results = {}
    for name in candidate_order:
        ds = MEVAFrames('train', root=ROOT, catalog=CATALOG, with_targets=False)
        ds.clips = [dict(clip)]
        loader = DataLoader(ds, batch_size=1, num_workers=1, collate_fn=native_batch,
                            multiprocessing_context='spawn', prefetch_factor=1)
        t_init0 = time.perf_counter_ns()
        model = _build_candidate(name)
        init_ms = (time.perf_counter_ns() - t_init0) / 1e6

        pre_ms, mod_ms, emit_ms, tot_ms, wait_ms, e2e_ms = [], [], [], [], [], []
        peak_rss = proc.memory_info().rss
        it = iter(loader)
        t_stream0 = time.perf_counter_ns()
        idx = 0
        while True:
            t_req = time.perf_counter_ns()
            try:
                batch = next(it)
            except StopIteration:
                break
            t_got = time.perf_counter_ns()
            s = batch[0]
            out = model.step(s['rgb'], float(s['time_seconds']))
            t_done = time.perf_counter_ns()

            wait_ms.append((t_got - t_req) / 1e6)
            pre_ms.append(out.preprocess_ms)
            mod_ms.append(out.model_ms)
            emit_ms.append(out.emit_ms)
            tot_ms.append(out.total_ms)
            e2e_ms.append((t_done - t_req) / 1e6)
            if idx % 50 == 0:
                peak_rss = max(peak_rss, proc.memory_info().rss)
            idx += 1
            if stop is not None and idx >= stop:
                break
        stream_s = (time.perf_counter_ns() - t_stream0) / 1e9
        del it
        peak_rss = max(peak_rss, proc.memory_info().rss)
        prefetch_throughputs.append(idx / stream_s if stream_s > 0 else 0.0)
        prefetch_waits_warm.extend(wait_ms[30:])
        results[name] = {
            'init_ms': init_ms,
            'preprocess_ms': pre_ms,
            'model_ms': mod_ms,
            'emit_ms': emit_ms,
            'total_ms': tot_ms,
            'capture_to_result_ms': e2e_ms,
            'peak_rss_bytes': int(peak_rss),
        }

    q.put({
        'frames': idx,
        'prefetch_wait_ms': prefetch_waits_warm,
        'prefetch_wall_s': float(np.mean([idx / tp for tp in prefetch_throughputs if tp > 0])),
        'candidates': results,
    })


def _percentiles(values: list[float] | np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {}
    return {
        'count': int(arr.size),
        'mean': float(arr.mean()),
        'p50': float(np.percentile(arr, 50)),
        'p95': float(np.percentile(arr, 95)),
        'p99': float(np.percentile(arr, 99)),
        'max': float(arr.max()),
    }


def _queue_simulation(frame_times_ms: np.ndarray, budget_ms: float) -> dict[str, Any]:
    """Simulate FIFO stream queue at fixed source cadence (1000 / source_fps ms)."""
    backlog_ms = 0.0
    max_backlog_ms = 0.0
    max_queue_frames = 0
    deadline_misses = 0
    for dt_proc in frame_times_ms:
        backlog_ms = max(0.0, backlog_ms + float(dt_proc) - budget_ms)
        if backlog_ms > 0.0:
            deadline_misses += 1
        max_backlog_ms = max(max_backlog_ms, backlog_ms)
        max_queue_frames = max(max_queue_frames, int(np.ceil(backlog_ms / budget_ms)))
    return {
        'budget_ms_per_frame': float(budget_ms),
        'deadline_misses': int(deadline_misses),
        'deadline_miss_rate': float(deadline_misses / max(len(frame_times_ms), 1)),
        'end_backlog_ms': float(backlog_ms),
        'max_backlog_ms': float(max_backlog_ms),
        'max_queue_frames': int(max_queue_frames),
    }


def run_latency_benchmark(clips: list[dict[str, Any]], *, stop: int | None = None) -> dict[str, Any]:
    """Benchmark pinned single-stream batch=1 latency across resolutions with alternating order."""
    import multiprocessing as mp
    ctx = mp.get_context('spawn')
    candidates = list(BASE_MODEL_NAMES) + list(SHARED_CONTROLS)

    # Pick one representative clip per native resolution (preferring annotated / pilot first).
    by_wh: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for c in clips:
        by_wh.setdefault(tuple(c['native_wh']), []).append(c)
    selected_clips = []
    for wh, group in sorted(by_wh.items()):
        group_sorted = sorted(group, key=lambda c: (-c['positive_boxes'], c['id']))
        selected_clips.append(group_sorted[0])

    per_clip_bench = {}
    pooled_warm: dict[str, dict[str, list[float]]] = {
        name: {'decode_ms': [], 'model_total_ms': [], 'preprocess_ms': [], 'core_ms': [], 'emit_ms': [], 'decode_inclusive_ms': [], 'rss_bytes': []}
        for name in candidates
    }
    pooled_cold: dict[str, dict[str, list[float]]] = {
        name: {'decode_ms': [], 'model_total_ms': [], 'decode_inclusive_ms': []}
        for name in candidates
    }

    for clip in selected_clips:
        cid = clip['id']
        fps = clip['nominal_fps'][0] / float(clip['nominal_fps'][1])
        budget_ms = 1000.0 / fps

        # 1. Isolated pure PyAV decode timing.
        dq = ctx.Queue()
        dp = ctx.Process(target=_isolated_decode_worker, args=(clip, stop, dq))
        dp.start()
        dec_res = dq.get()
        dp.join()
        if dp.exitcode != 0:
            raise RuntimeError(f'Decode benchmark failed on {cid}')
        decode_arr = np.asarray(dec_res['decode_ms'], dtype=np.float64)

        # 2. Two repeats in alternating candidate order in clean model subprocesses.
        orders = [candidates, list(reversed(candidates))]
        rep_runs = []
        for order in orders:
            mq = ctx.Queue()
            mp_proc = ctx.Process(target=_isolated_model_worker, args=(clip, stop, order, mq))
            mp_proc.start()
            m_res = mq.get()
            mp_proc.join()
            if mp_proc.exitcode != 0:
                raise RuntimeError(f'Model benchmark failed on {cid}')
            rep_runs.append(m_res)

        clip_summary = {
            'clip_id': cid,
            'camera': clip['camera'],
            'native_wh': clip['native_wh'],
            'nominal_fps': fps,
            'frame_budget_ms': budget_ms,
            'frames': int(len(decode_arr)),
            'decode_startup_ms': dec_res['startup_ms'],
            'decode_cold30_ms': _percentiles(decode_arr[:30]),
            'decode_warm_ms': _percentiles(decode_arr[30:]),
            'worker_prefetch_throughput_fps': [
                r['frames'] / r['prefetch_wall_s'] for r in rep_runs
            ],
            'worker_prefetch_wait_warm_ms': [
                _percentiles(r['prefetch_wait_ms']) for r in rep_runs
            ],
            'candidates': {},
        }

        for name in candidates:
            # Average paired frame timings across the 2 alternating-order repeats.
            tot_mat = np.array([r['candidates'][name]['total_ms'] for r in rep_runs], dtype=np.float64)
            pre_mat = np.array([r['candidates'][name]['preprocess_ms'] for r in rep_runs], dtype=np.float64)
            mod_mat = np.array([r['candidates'][name]['model_ms'] for r in rep_runs], dtype=np.float64)
            emi_mat = np.array([r['candidates'][name]['emit_ms'] for r in rep_runs], dtype=np.float64)
            n = min(len(decode_arr), tot_mat.shape[1])
            tot_mean = tot_mat[:, :n].mean(axis=0)
            pre_mean = pre_mat[:, :n].mean(axis=0)
            mod_mean = mod_mat[:, :n].mean(axis=0)
            emi_mean = emi_mat[:, :n].mean(axis=0)
            dec_n = decode_arr[:n]
            inc_mean = dec_n + tot_mean

            warm_inc = inc_mean[30:]
            cold_inc = inc_mean[:30]
            warm_tot_s = warm_inc.sum() / 1000.0
            rss_max = max(r['candidates'][name]['peak_rss_bytes'] for r in rep_runs)

            clip_summary['candidates'][name] = {
                'init_ms': float(np.mean([r['candidates'][name]['init_ms'] for r in rep_runs])),
                'cold30_model_ms': _percentiles(tot_mean[:30]),
                'cold30_decode_inclusive_ms': _percentiles(cold_inc),
                'warm_preprocess_ms': _percentiles(pre_mean[30:]),
                'warm_core_ms': _percentiles(mod_mean[30:]),
                'warm_emit_ms': _percentiles(emi_mean[30:]),
                'warm_model_total_ms': _percentiles(tot_mean[30:]),
                'warm_decode_inclusive_ms': _percentiles(warm_inc),
                'warm_throughput_fps': float(len(warm_inc) / warm_tot_s) if warm_tot_s > 0 else None,
                'queue_simulation_full': _queue_simulation(inc_mean, budget_ms),
                'peak_rss_mib': rss_max / (1024.0 ** 2),
            }

            pooled_warm[name]['decode_ms'].extend(dec_n[30:].tolist())
            pooled_warm[name]['model_total_ms'].extend(tot_mean[30:].tolist())
            pooled_warm[name]['preprocess_ms'].extend(pre_mean[30:].tolist())
            pooled_warm[name]['core_ms'].extend(mod_mean[30:].tolist())
            pooled_warm[name]['emit_ms'].extend(emi_mean[30:].tolist())
            pooled_warm[name]['decode_inclusive_ms'].extend(warm_inc.tolist())
            pooled_warm[name]['rss_bytes'].append(rss_max)
            pooled_cold[name]['decode_ms'].extend(dec_n[:30].tolist())
            pooled_cold[name]['model_total_ms'].extend(tot_mean[:30].tolist())
            pooled_cold[name]['decode_inclusive_ms'].extend(cold_inc.tolist())

        per_clip_bench[cid] = clip_summary

    pooled_summary = {}
    for name in candidates:
        w = pooled_warm[name]
        c = pooled_cold[name]
        warm_inc = np.asarray(w['decode_inclusive_ms'], dtype=np.float64)
        pooled_summary[name] = {
            'cold30_model_ms': _percentiles(c['model_total_ms']),
            'cold30_decode_inclusive_ms': _percentiles(c['decode_inclusive_ms']),
            'warm_decode_ms': _percentiles(w['decode_ms']),
            'warm_preprocess_ms': _percentiles(w['preprocess_ms']),
            'warm_core_ms': _percentiles(w['core_ms']),
            'warm_emit_ms': _percentiles(w['emit_ms']),
            'warm_model_total_ms': _percentiles(w['model_total_ms']),
            'warm_decode_inclusive_ms': _percentiles(warm_inc),
            'warm_throughput_fps': float(len(warm_inc) / (warm_inc.sum() / 1000.0)) if warm_inc.sum() > 0 else None,
            'queue_simulation_30fps': _queue_simulation(warm_inc, 1000.0 / 30.0),
            'max_peak_rss_mib': float(max(w['rss_bytes']) / (1024.0 ** 2)),
        }

    return {'per_clip': per_clip_bench, 'pooled': pooled_summary}


def _fmt_pct(val: float | None) -> str:
    return '—' if val is None else f'{100.0 * val:.2f}%'


def _fmt_num(val: float | None, digits: int = 2) -> str:
    return '—' if val is None else f'{val:.{digits}f}'


def render_report(result: dict[str, Any]) -> str:
    prov = result['provenance']
    scores = result['scores']
    latency = result.get('latency')
    lines = [
        '# MEVA Development Baseline Run (Milestone 1)',
        '',
        '## Frozen Environment and Data Contract',
        '',
        f"- **Catalog generation:** `{prov['catalog_generation']}`",
        f"- **Git revision:** `{prov['git_head']}`",
        f"- **Host:** `{prov['host']['platform']}` (`{prov['host']['cpu_count']}` CPUs)",
        f"- **Pinned threads:** `OPENBLAS={prov['threads']['OPENBLAS_NUM_THREADS']}`, `OMP={prov['threads']['OMP_NUM_THREADS']}`, `cv2={prov['threads']['cv2_threads']}`, `OpenCL={prov['threads']['cv2_opencl']}`, `torch={prov['threads']['torch_threads']}`",
        f"- **Coordinate contract:** `{prov['coordinate_frame']}` (`{prov['coordinate_units']}`)",
        f"- **Earlier pilot exposure ({len(prov['pilot_exposed_clips'])} clips):** {', '.join(f'`{c}`' for c in prov['pilot_exposed_clips'])}",
        '',
        '## Sparse-Positive Coverage (One-to-One Matching, Cold-Start Preserved)',
        '',
        '| Candidate | Mode | Frames | Prop/Frame | Known Boxes | IoU≥0.30 | IoU≥0.50 | Cam-Macro ≥0.30 | Cam-Macro ≥0.50 | Untouched Clips ≥0.50 | Untouched Cams Macro ≥0.50 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]

    for key, entry in scores.items():
        p = entry['pooled']
        cm = entry['camera_macro_labeled']
        uc = entry['untouched_clips']
        ucm = entry['untouched_cameras_macro_labeled']
        lines.append(
            f"| {entry['label']} | `{entry['target_mode']}` | {p['frames']:,} | {_fmt_num(p['proposals_per_frame'])} | "
            f"{p['known_boxes']:,} | {_fmt_pct(p['recall_iou30'])} | {_fmt_pct(p['recall_iou50'])} | "
            f"{_fmt_pct(cm['recall_iou30'])} | {_fmt_pct(cm['recall_iou50'])} | "
            f"{_fmt_pct(uc['recall_iou50'])} | {_fmt_pct(ucm['recall_iou50'])} |"
        )

    lines.extend([
        '',
        '## Target Size and Motion Strata (Pooled IoU≥0.50 / IoU≥0.30)',
        '',
        'Denominators in `train` (total 294,333 boxes across 57,491 positive frames):',
        '',
    ])

    first_score = next(iter(scores.values()))['pooled']
    lines.append('- **Size (`sqrt(area)` px):** ' + ', '.join(
        f"`{k}`={v['known']:,}" for k, v in first_score['size_strata'].items()
    ))
    lines.append('- **Motion (`px/s`):** ' + ', '.join(
        f"`{k}`={v['known']:,}" for k, v in first_score['motion_strata'].items()
    ))
    lines.append('- **Identity validity:** ' + ', '.join(
        f"`{k}`={v['known']:,}" for k, v in first_score['identity_valid_strata'].items()
    ))
    lines.extend([
        '',
        '| Candidate | Small ≥0.50 | Medium ≥0.50 | Large ≥0.50 | Stationary ≥0.50 | Slow ≥0.50 | Fast ≥0.50 | Unknown Motion ≥0.50 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for entry in scores.values():
        p = entry['pooled']
        ss = p['size_strata']
        ms = p['motion_strata']
        lines.append(
            f"| {entry['label']} | {_fmt_pct(ss['small']['recall_iou50'])} | {_fmt_pct(ss['medium']['recall_iou50'])} | "
            f"{_fmt_pct(ss['large']['recall_iou50'])} | {_fmt_pct(ms['stationary']['recall_iou50'])} | "
            f"{_fmt_pct(ms['slow']['recall_iou50'])} | {_fmt_pct(ms['fast']['recall_iou50'])} | "
            f"{_fmt_pct(ms['unknown']['recall_iou50'])} |"
        )

    lines.extend([
        '',
        '## Per-Camera Breakdown (Primary Candidates)',
        '',
        '| Camera | Clips | Frames | Known Boxes | MOG2(320) ≥0.50 | MOG2(640) ≥0.50 | FrameDiff(640) ≥0.50 | Dorsal(160, obs) ≥0.50 | MOG2(640)+CV ≥0.50 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ])
    cam_keys = sorted(next(iter(scores.values()))['per_camera'])
    for cam in cam_keys:
        c0 = scores['mog2_320:observations']['per_camera'][cam]
        c_m640 = scores['mog2_640:observations']['per_camera'][cam]
        c_fd640 = scores['frame_diff_640:observations']['per_camera'][cam]
        c_d160 = scores['dorsal_160:observations']['per_camera'][cam]
        c_cv = scores['mog2_640_cv_iou:tracks_all']['per_camera'][cam]
        lines.append(
            f"| {cam} | {c0['clips']} | {c0['frames']:,} | {c0['known_boxes']:,} | "
            f"{_fmt_pct(c0['recall_iou50'])} | {_fmt_pct(c_m640['recall_iou50'])} | "
            f"{_fmt_pct(c_fd640['recall_iou50'])} | {_fmt_pct(c_d160['recall_iou50'])} | {_fmt_pct(c_cv['recall_iou50'])} |"
        )

    if latency is not None:
        lines.extend([
            '',
            '## Pinned Single-Stream Latency Table (Batch Size 1, CPU 1-Thread)',
            '',
            '| Candidate | Warm Model p50 / p95 / p99 (ms) | Warm Decode-Inc p50 / p95 / p99 (ms) | Cold-30 Inc Mean (ms) | Throughput (fps) | Misses @33.3ms | Max Backlog (ms) | Peak RSS (MiB) |',
            '|---|---|---|---:|---:|---:|---:|---:|',
        ])
        for name, vals in latency['pooled'].items():
            wm = vals['warm_model_total_ms']
            wi = vals['warm_decode_inclusive_ms']
            ci = vals['cold30_decode_inclusive_ms']
            q = vals['queue_simulation_30fps']
            lines.append(
                f"| `{name}` | {wm['p50']:.2f} / {wm['p95']:.2f} / {wm['p99']:.2f} | "
                f"{wi['p50']:.2f} / {wi['p95']:.2f} / {wi['p99']:.2f} | "
                f"{ci['mean']:.2f} | {_fmt_num(vals['warm_throughput_fps'], 1)} | "
                f"{q['deadline_misses']}/{wm['count']} ({100*q['deadline_miss_rate']:.1f}%) | "
                f"{q['max_backlog_ms']:.1f} | {vals['max_peak_rss_mib']:.1f} |"
            )
        lines.extend([
            '',
            '### Per-Resolution Decode and Worker Prefetch Summary',
            '',
            '| Clip | Resolution | Frames | Decode Startup (ms) | Decode Warm p50 / p95 (ms) | Spawned Prefetch Throughput (fps) |',
            '|---|---|---:|---:|---:|---|',
        ])
        for cid, info in latency['per_clip'].items():
            dw = info['decode_warm_ms']
            tps = ', '.join(f'{v:.1f}' for v in info['worker_prefetch_throughput_fps'])
            lines.append(
                f"| `{cid}` | {info['native_wh'][0]}x{info['native_wh'][1]} | {info['frames']} | "
                f"{info['decode_startup_ms']:.2f} | {dw['p50']:.2f} / {dw['p95']:.2f} | {tps} |"
            )

    return '\n'.join(lines) + '\n'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', required=True, help='Immutable run tag')
    parser.add_argument('--max-clips', type=int, default=None, help='Optional limit on clips (for smoke check)')
    parser.add_argument('--pilot-only', action='store_true', help='Run only on the 3 earlier pilot clips')
    parser.add_argument('--clip-workers', type=int, default=4, help='Parallel clip worker processes for prediction generation')
    parser.add_argument('--resume', action='store_true', help='Skip clips whose immutable Parquet outputs already exist')
    parser.add_argument('--score-only', action='store_true', help='Recompute scoring/report from existing predictions')
    parser.add_argument('--skip-bench', action='store_true', help='Skip single-stream latency benchmark')
    parser.add_argument('--bench-frames', type=int, default=600, help='Frames per representative clip for latency benchmark (None for full clip)')
    args = parser.parse_args()

    _pin_threads()
    work_dir = ROOT / 'work/track1_fmr' / args.tag
    preds_dir = work_dir / 'predictions'
    report_dir = ROOT / 'reports/track1_fmr/cctv_dev_baselines' / args.tag

    if work_dir.exists() and not (args.resume or args.score_only):
        raise FileExistsError(f'Run directory already exists (use a new --tag or --resume): {work_dir}')

    manifest = json.loads((ROOT / CATALOG / 'train.json').read_text())
    clips = manifest['streams']
    if args.pilot_only:
        pilot_ids = {c['clip_id'] for c in json.loads((ROOT / 'work/track1_cctv/meva/pilot.json').read_text())['clips']}
        clips = [c for c in clips if c['id'] in pilot_ids]
    elif args.max_clips is not None:
        clips = clips[:args.max_clips]
    selected_ids = {c['id'] for c in clips}

    provenance = collect_provenance(
        extra={
            'tag': args.tag,
            'split': 'train',
            'selected_clips': len(clips),
            'clip_workers': args.clip_workers,
            'bench_frames': args.bench_frames,
        }
    )
    work_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(work_dir / 'provenance.json', provenance)

    if not args.score_only:
        todo = [c['id'] for c in clips if not (args.resume and _all_clip_preds_exist(preds_dir, c['id']))]
        print(f'Running predictions for {len(todo)}/{len(clips)} clips (workers={args.clip_workers})...', flush=True)
        t0 = time.perf_counter()
        if args.clip_workers <= 1:
            for i, cid in enumerate(todo, 1):
                _, elapsed = _run_one_clip_worker(cid, str(preds_dir))
                print(f'  [{i}/{len(todo)}] {cid} ({elapsed:.1f}s)', flush=True)
        else:
            with ProcessPoolExecutor(max_workers=args.clip_workers) as pool:
                futs = {pool.submit(_run_one_clip_worker, cid, str(preds_dir)): cid for cid in todo}
                done = 0
                for fut in as_completed(futs):
                    cid, elapsed = fut.result()
                    done += 1
                    print(f'  [{done}/{len(todo)}] {cid} ({elapsed:.1f}s)', flush=True)
        print(f'Prediction pass finished in {time.perf_counter() - t0:.1f}s', flush=True)

    print('Scoring immutable predictions against deduplicated MEVA training catalog...', flush=True)
    scores: dict[str, Any] = {}
    for model_name, target_mode, label in EVALUATIONS:
        key = f'{model_name}:{target_mode}'
        res = score_predictions(
            preds_dir / model_name,
            split='train',
            root=ROOT,
            catalog=CATALOG,
            target_mode=target_mode,
            clip_ids=selected_ids,
        )
        res['label'] = label
        scores[key] = res
        p = res['pooled']
        print(
            f'  {label:38s} | prop/f={p["proposals_per_frame"]:5.2f} | '
            f'IoU30={100*(p["recall_iou30"] or 0):5.2f}% | IoU50={100*(p["recall_iou50"] or 0):5.2f}%',
            flush=True,
        )

    latency = None
    if not args.skip_bench:
        print('Running pinned single-stream latency benchmark (batch_size=1)...', flush=True)
        stop = None if args.bench_frames <= 0 else args.bench_frames
        latency = run_latency_benchmark(clips, stop=stop)

    result = {
        'provenance': provenance,
        'scores': scores,
        'latency': latency,
    }
    atomic_json(report_dir / 'result.json', result)
    report_md = render_report(result)
    (report_dir / 'RESULTS.md').parent.mkdir(parents=True, exist_ok=True)
    (report_dir / 'RESULTS.md').write_text(report_md)
    print(f'Wrote {report_dir / "RESULTS.md"} and {report_dir / "result.json"}', flush=True)


if __name__ == '__main__':
    main()
