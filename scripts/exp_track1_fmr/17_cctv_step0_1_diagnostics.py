"""Step 0 & Step 1: Verify saved diagnostics, DorsalFlux stage support, and freeze folds/protocol."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from pipeline.common import ROOT, atomic_json, digest
from track1_fmr.cctv_data import CATALOG, iter_clip
from track1_fmr.cctv_experiment import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    build_development_folds,
    decompose_saved_predictions,
    paired_camera_bootstrap,
)
from track1_fmr.cctv_runner import collect_provenance, norm_xyxy_to_native
from track1_fmr.cctv_scorer import compute_iou_matrix, load_clip_targets, match_one_to_one
from track1_fmr.dorsal_flux import DorsalFluxExtractor


def _pin_threads() -> None:
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)


def _cc_boxes_native(mask: np.ndarray, native_wh: tuple[int, int]) -> np.ndarray:
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return np.zeros((0, 4), dtype=np.float64)
    gh, gw = mask.shape
    boxes = []
    for lbl in range(1, num_labels):
        x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
        y0 = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if bw > 0 and bh > 0:
            boxes.append(norm_xyxy_to_native((x0 / gw, y0 / gh, (x0 + bw) / gw, (y0 + bh) / gh), native_wh))
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 4)


def _analyze_dorsal_clip(clip: dict[str, Any]) -> dict[str, Any]:
    _pin_threads()
    targets_by_frame, total_boxes = load_clip_targets(clip, root=ROOT)
    if not targets_by_frame:
        return {}
    ext = DorsalFluxExtractor(dorsal_grid=160)
    max_frame = max(targets_by_frame)
    native_wh = tuple(clip['native_wh'])
    nw, nh = native_wh

    counts = {
        'total_boxes': 0,
        'frame0_boxes': 0,
        'unsupported_bg_boxes': 0,
        'pixel_support_gt0_flow_thresh': 0,
        'pixel_support_gt0_morph': 0,
        'match30_flow_thresh': 0,
        'match50_flow_thresh': 0,
        'match30_morph': 0,
        'match50_morph': 0,
        'match30_area_sal_merge': 0,
        'match50_area_sal_merge': 0,
        'match30_topk': 0,
        'match50_topk': 0,
    }
    max_speeds: list[float] = []
    mean_speeds: list[float] = []
    v_effs: list[float] = []
    bg_medians: list[float] = []
    border_rejected_frames = 0
    area_rejected_total = 0
    pre_nms_total = 0
    kept_total = 0

    for sample in iter_clip(clip, ROOT, stop=max_frame + 1, with_targets=False):
        idx = int(sample['display_index'])
        rgb = sample['rgb']
        gray_grid, _ = ext.preprocess_frame(rgb)
        if ext._prev_gray_grid is None:
            ext._prev_gray_grid = gray_grid
            tgt = targets_by_frame.get(idx)
            if tgt is not None:
                counts['total_boxes'] += len(tgt['boxes'])
                counts['frame0_boxes'] += len(tgt['boxes'])
            continue

        prev_gray = ext._prev_gray_grid
        grid_h, grid_w = gray_grid.shape
        tgt = targets_by_frame.get(idx)
        if tgt is None:
            # Keep exact extractor state up to date with minimal work when not scoring this frame.
            ext._prev_gray_grid = gray_grid
            continue

        dis = ext._ensure_dis(grid_h, grid_w)
        flow_px = dis.calc(prev_gray, gray_grid, None)
        flow_norm = np.empty_like(flow_px, dtype=np.float32)
        flow_norm[..., 0] = flow_px[..., 0] / float(grid_w)
        flow_norm[..., 1] = flow_px[..., 1] / float(grid_h)
        known_spatial = np.zeros((grid_h, grid_w), dtype=np.float32)
        residual_flow, _, background_flow, background_mode = ext._estimate_ego_residual(flow_norm, known_spatial)
        speed_norm = np.linalg.norm(residual_flow, axis=-1)
        yy, xx = np.mgrid[:grid_h, :grid_w]
        support = (
            (xx + flow_px[..., 0] >= 0) & (xx + flow_px[..., 0] <= grid_w - 1)
            & (yy + flow_px[..., 1] >= 0) & (yy + flow_px[..., 1] <= grid_h - 1)
        )
        bg_speed_median = float(np.median(np.linalg.norm(background_flow, axis=-1)))
        v_eff = ext.v_min + ext.ego_speed_scale * bg_speed_median
        v_effs.append(v_eff)
        bg_medians.append(bg_speed_median)

        raw_motion_mask = (speed_norm > v_eff) & support
        # Stage 2: morphology (with standalone active_tracks=[], novel_energy == speed_norm on raw_motion_mask).
        novel_binary = raw_motion_mask.astype(np.uint8)
        morph_r = max(1, int(round(ext.radius_frac * min(grid_h, grid_w))))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * morph_r + 1, 2 * morph_r + 1))
        morph_mask = cv2.morphologyEx(novel_binary, cv2.MORPH_CLOSE, kernel).astype(bool) & support

        # Stage 3 & 4 via exact extractor _analyze on same prev_gray, gray_grid.
        res = ext._analyze(prev_gray, gray_grid, [])
        ext._prev_gray_grid = gray_grid

        tgt_boxes = tgt['boxes']
        n_tgt = len(tgt_boxes)
        counts['total_boxes'] += n_tgt
        if background_mode not in ('affine', 'bg_lattice', 'bg_sparse_pixels'):
            counts['unsupported_bg_boxes'] += n_tgt

        # Target speed support on the 160x160 grid.
        for b in tgt_boxes:
            gx0 = max(0, int(np.floor(b[0] / nw * grid_w)))
            gy0 = max(0, int(np.floor(b[1] / nh * grid_h)))
            gx1 = min(grid_w, max(gx0 + 1, int(np.ceil(b[2] / nw * grid_w))))
            gy1 = min(grid_h, max(gy0 + 1, int(np.ceil(b[3] / nh * grid_h))))
            patch_sp = speed_norm[gy0:gy1, gx0:gx1]
            max_speeds.append(float(patch_sp.max()))
            mean_speeds.append(float(patch_sp.mean()))
            if raw_motion_mask[gy0:gy1, gx0:gx1].any():
                counts['pixel_support_gt0_flow_thresh'] += 1
            if morph_mask[gy0:gy1, gx0:gx1].any():
                counts['pixel_support_gt0_morph'] += 1

        # Component matching at stages 1, 2, 3, 4.
        # Note: to measure stage 3 before top-K, re-run component pruning without top-K cap if needed,
        # or inspect proposals_before_nms vs proposals_after_merge vs kept.
        boxes_s1 = _cc_boxes_native(raw_motion_mask, native_wh)
        boxes_s2 = _cc_boxes_native(morph_mask, native_wh)

        # Exact stage 3 (post-area/saliency/border/merge before top-K): use _analyze internals directly.
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(morph_mask.astype(np.uint8), connectivity=8)
        grid_area = float(grid_h * grid_w)
        min_pixels = max(4, int(np.ceil(ext.min_area_frac * grid_area)))
        max_pixels = int(np.floor(ext.max_area_frac * grid_area))
        raw_props = []
        for lbl in range(1, num_labels):
            area_px = int(stats[lbl, cv2.CC_STAT_AREA])
            if area_px < min_pixels or area_px > max_pixels:
                area_rejected_total += 1
                continue
            x0, y0, bw, bh = [int(stats[lbl, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT)]
            comp_mask = labels == lbl
            mean_energy = float(speed_norm[comp_mask].mean())
            if mean_energy <= 0.0:
                continue
            sub_u8 = comp_mask[y0:y0 + bh, x0:x0 + bw].astype(np.uint8)
            contours, _ = cv2.findContours(sub_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            perim = float(sum(cv2.arcLength(c, closed=True) for c in contours))
            compactness = float(np.clip((4.0 * np.pi * area_px) / max(perim * perim, 1.0), 0.05, 1.0))
            saliency = mean_energy * float(np.sqrt(area_px / grid_area)) * compactness
            if saliency < ext.min_saliency:
                continue
            box_norm = (x0 / grid_w, y0 / grid_h, (x0 + bw) / grid_w, (y0 + bh) / grid_h)
            if ext._is_border_strip(box_norm):
                border_rejected_frames += 1
                continue
            from track1_fmr.dorsal_flux import FluxProposal
            raw_props.append(FluxProposal(
                box_norm=box_norm, mask_grid=comp_mask, area_frac=area_px / grid_area,
                mean_novel_energy=mean_energy,
                mean_vel_norm=(float(residual_flow[..., 0][comp_mask].mean()), float(residual_flow[..., 1][comp_mask].mean())),
                compactness=compactness, saliency_score=saliency,
                mean_image_vel_norm=(0.0, 0.0),
            ))
        merged = ext._merge_comoving_proposals(raw_props, grid_h, grid_w)
        pre_nms_total += len(raw_props)
        kept_total += len(res.proposals)
        boxes_s3 = np.asarray([norm_xyxy_to_native(p.box_norm, native_wh) for p in merged], dtype=np.float64).reshape(-1, 4)
        boxes_s4 = np.asarray([norm_xyxy_to_native(p.box_norm, native_wh) for p in res.proposals], dtype=np.float64).reshape(-1, 4)

        for suffix, pboxes in (('flow_thresh', boxes_s1), ('morph', boxes_s2), ('area_sal_merge', boxes_s3), ('topk', boxes_s4)):
            ious = compute_iou_matrix(pboxes, tgt_boxes)
            counts[f'match30_{suffix}'] += int(match_one_to_one(ious, 0.30).sum())
            counts[f'match50_{suffix}'] += int(match_one_to_one(ious, 0.50).sum())

    return {
        'clip_id': clip['id'],
        'camera': clip['camera'],
        'counts': counts,
        'max_speeds': max_speeds,
        'mean_speeds': mean_speeds,
        'v_effs': v_effs,
        'bg_medians': bg_medians,
        'area_rejected_total': area_rejected_total,
        'border_rejected_frames': border_rejected_frames,
        'pre_nms_total': pre_nms_total,
        'kept_total': kept_total,
    }


def run_dorsal_stage_diagnostic(*, workers: int = 8) -> dict[str, Any]:
    manifest = json.loads((ROOT / CATALOG / 'train.json').read_text())
    ann_clips = [c for c in manifest['streams'] if c['positive_boxes'] > 0]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_analyze_dorsal_clip, c): c['id'] for c in ann_clips}
        for fut in as_completed(futs):
            res = fut.result()
            if res:
                results.append(res)

    agg = {k: 0 for k in results[0]['counts']}
    all_max_sp, all_mean_sp, all_veff, all_bg = [], [], [], []
    area_rej = border_rej = pre_nms = kept = 0
    for r in results:
        for k, v in r['counts'].items():
            agg[k] += v
        all_max_sp.extend(r['max_speeds'])
        all_mean_sp.extend(r['mean_speeds'])
        all_veff.extend(r['v_effs'])
        all_bg.extend(r['bg_medians'])
        area_rej += r['area_rejected_total']
        border_rej += r['border_rejected_frames']
        pre_nms += r['pre_nms_total']
        kept += r['kept_total']

    max_sp = np.asarray(all_max_sp, dtype=np.float64)
    mean_sp = np.asarray(all_mean_sp, dtype=np.float64)
    veff_arr = np.asarray(all_veff, dtype=np.float64)
    bg_arr = np.asarray(all_bg, dtype=np.float64)

    return {
        'annotated_clips': len(results),
        'counts': agg,
        'rates': {k: (v / agg['total_boxes'] if agg['total_boxes'] else 0.0) for k, v in agg.items() if k != 'total_boxes'},
        'target_max_speed_norm_quantiles': dict(zip(('p10', 'p25', 'p50', 'p75', 'p90', 'p95', 'p99'), np.percentile(max_sp, [10, 25, 50, 75, 90, 95, 99]).tolist())),
        'target_mean_speed_norm_quantiles': dict(zip(('p10', 'p25', 'p50', 'p75', 'p90', 'p95', 'p99'), np.percentile(mean_sp, [10, 25, 50, 75, 90, 95, 99]).tolist())),
        'v_eff_quantiles': dict(zip(('p10', 'p50', 'p90', 'p95'), np.percentile(veff_arr, [10, 50, 90, 95]).tolist())),
        'bg_speed_median_quantiles': dict(zip(('p10', 'p50', 'p90', 'p95'), np.percentile(bg_arr, [10, 50, 90, 95]).tolist())),
        'pruning_diagnostics': {
            'area_rejected_components': area_rej,
            'border_rejected_components': border_rej,
            'pre_nms_components': pre_nms,
            'kept_proposals': kept,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', default='next_exp_step0_1_v1')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--skip-dorsal', action='store_true')
    args = parser.parse_args()

    _pin_threads()
    out_dir = ROOT / 'reports/track1_fmr/cctv_next_exp' / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline_json = ROOT / 'reports/track1_fmr/cctv_dev_baselines/dev_baseline_v1/result.json'
    baseline = json.loads(baseline_json.read_text())
    mog640_cam = baseline['scores']['mog2_640:observations']['per_camera']
    mog320_cam = baseline['scores']['mog2_320:observations']['per_camera']

    boot_all = paired_camera_bootstrap(mog640_cam, mog320_cam, metric_key='recall_iou50',
                                       n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
    boot_no_g299 = paired_camera_bootstrap(mog640_cam, mog320_cam, metric_key='recall_iou50',
                                           exclude_cameras={'G299'}, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)

    print('Building frozen development folds...', flush=True)
    folds = build_development_folds(root=ROOT, catalog=CATALOG)
    atomic_json(ROOT / 'reports/track1_fmr/cctv_curation/frozen_dev_folds.json', {
        'provenance': collect_provenance(extra={'baseline_result_sha256': digest(baseline_json)}),
        'folds': folds,
        'baseline_mog640_vs_mog320_bootstrap': boot_all,
        'baseline_mog640_vs_mog320_bootstrap_no_g299': boot_no_g299,
    })

    print('Reproducing saved MOG2(640) target decomposition...', flush=True)
    decomp = decompose_saved_predictions(
        ROOT / 'work/track1_fmr/dev_baseline_v1/predictions/mog2_640',
        split='train', root=ROOT, catalog=CATALOG, target_mode='observations',
    )

    dorsal_diag = None
    if not args.skip_dorsal:
        print('Running DorsalFlux stage-by-stage target support diagnostic across all 31 annotated clips...', flush=True)
        t0 = time.perf_counter()
        dorsal_diag = run_dorsal_stage_diagnostic(workers=args.workers)
        print(f'DorsalFlux diagnostic finished in {time.perf_counter() - t0:.1f}s', flush=True)

    summary = {
        'baseline_result_sha256': digest(baseline_json),
        'mog640_vs_mog320_bootstrap': boot_all,
        'mog640_vs_mog320_bootstrap_no_g299': boot_no_g299,
        'mog640_decomposition': decomp,
        'dorsal_stage_diagnostic': dorsal_diag,
        'folds_summary': {
            'camera_folds': {k: {'labeled_cameras': v['labeled_cameras'], 'unlabeled_cameras': v['unlabeled_cameras'], 'held_out_positive_boxes': v['held_out_positive_boxes'], 'clips': len(v['held_out_clips'])} for k, v in folds['camera_folds'].items()},
            'date_folds': {k: {'held_out_date': v['held_out_date'], 'held_out_positive_boxes': v['held_out_positive_boxes'], 'clips': len(v['held_out_clips'])} for k, v in folds['date_folds'].items()},
        },
    }
    atomic_json(out_dir / 'step0_1_diagnostics.json', summary)
    print(json.dumps({
        'boot_all_diff_pp': round(100 * boot_all['mean_diff'], 2),
        'boot_all_ci95_pp': [round(100 * boot_all['ci95_low'], 2), round(100 * boot_all['ci95_high'], 2)],
        'decomp_bins': decomp['target_bins'],
        'low_speed': {
            'total': decomp['low_speed_total'],
            'exact_repeat': decomp['low_speed_exact_repeat'],
            'g299': decomp['g299_low_speed'],
            'missed': decomp['low_speed_missed_050'],
            'earlier_match': decomp['missed_with_earlier_match'],
            'no_earlier_match': decomp['missed_without_earlier_match'],
            '1s': [decomp['missed_match_1s'], decomp['missed_overlap_1s']],
            '5s': [decomp['missed_match_5s'], decomp['missed_overlap_5s']],
        },
        'dorsal_counts': None if dorsal_diag is None else dorsal_diag['counts'],
    }, indent=2))


if __name__ == '__main__':
    main()
