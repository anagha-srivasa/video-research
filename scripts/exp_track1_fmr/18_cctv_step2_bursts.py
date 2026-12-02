"""Step 2: Sample natural & diagnostic bursts, extract blinded frames, and run VLM draft review."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from pipeline.common import ROOT, atomic_json, digest
from track1_fmr.cctv_bursts import (
    build_burst_manifest,
    extract_burst_images,
    query_lm_studio_burst,
)
from track1_fmr.cctv_data import CATALOG
from track1_fmr.cctv_scorer import compute_iou_matrix, match_one_to_one


def compute_disagreements(
    manifest: dict[str, Any],
    qwen_reviews: dict[str, dict[str, Any]],
    gemma_reviews: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Quantify box, count, and occlusion disagreements on the predefined double-review subset."""
    per_burst = {}
    tot_q = tot_g = matched30 = matched50 = occ_agree = occ_total = 0
    for b in manifest['bursts']:
        bid = b['burst_id']
        if not b.get('double_review_assigned') or bid not in qwen_reviews or bid not in gemma_reviews:
            continue
        w, h = b['native_wh']
        qf = qwen_reviews[bid]['frames']
        gf = gemma_reviews[bid]['frames']
        bq = bg = bm30 = bm50 = 0
        for q_entry, g_entry in zip(qf, gf):
            q_objs = q_entry['objects']
            g_objs = g_entry['objects']
            bq += len(q_objs)
            bg += len(g_objs)
            if not q_objs or not g_objs:
                continue
            qb = np.array([[o['bbox_norm'][0] * w, o['bbox_norm'][1] * h, o['bbox_norm'][2] * w, o['bbox_norm'][3] * h] for o in q_objs])
            gb = np.array([[o['bbox_norm'][0] * w, o['bbox_norm'][1] * h, o['bbox_norm'][2] * w, o['bbox_norm'][3] * h] for o in g_objs])
            ious = compute_iou_matrix(qb, gb)
            m30 = match_one_to_one(ious, 0.30)
            m50 = match_one_to_one(ious, 0.50)
            bm30 += int(m30.sum())
            bm50 += int(m50.sum())
            # Check occlusion agreement on IoU>=0.50 pairs.
            from scipy.optimize import linear_sum_assignment
            valid = ious >= 0.50
            if np.any(valid):
                rs, cs = linear_sum_assignment(np.where(valid, 1.0 - ious, 1e6))
                for r, c in zip(rs, cs):
                    if valid[r, c]:
                        occ_total += 1
                        occ_agree += int(q_objs[r]['occlusion'] == g_objs[c]['occlusion'])
        tot_q += bq
        tot_g += bg
        matched30 += bm30
        matched50 += bm50
        per_burst[bid] = {
            'qwen_boxes': bq,
            'gemma_boxes': bg,
            'matched_iou30': bm30,
            'matched_iou50': bm50,
            'f1_iou30': (2 * bm30 / (bq + bg)) if (bq + bg) else 1.0,
            'f1_iou50': (2 * bm50 / (bq + bg)) if (bq + bg) else 1.0,
        }
    return {
        'double_review_bursts': len(per_burst),
        'qwen_total_boxes': tot_q,
        'gemma_total_boxes': tot_g,
        'matched_iou30': matched30,
        'matched_iou50': matched50,
        'agreement_f1_iou30': (2 * matched30 / (tot_q + tot_g)) if (tot_q + tot_g) else 1.0,
        'agreement_f1_iou50': (2 * matched50 / (tot_q + tot_g)) if (tot_q + tot_g) else 1.0,
        'occlusion_agreement_rate': (occ_agree / occ_total) if occ_total else None,
        'occlusion_pairs': occ_total,
        'per_burst': per_burst,
    }


def _run_reviews(
    manifest: dict[str, Any],
    out_dir: Path,
    *,
    model_id: str,
    subdir: str,
    subset_only: bool = False,
) -> dict[str, dict[str, Any]]:
    rev_dir = out_dir / subdir
    rev_dir.mkdir(parents=True, exist_ok=True)
    reviews: dict[str, dict[str, Any]] = {}
    targets = [b for b in manifest['bursts'] if (not subset_only or b.get('double_review_assigned'))]
    for idx, b in enumerate(targets, 1):
        bid = b['burst_id']
        cache = rev_dir / f'{bid}.json'
        if cache.is_file():
            reviews[bid] = json.loads(cache.read_text())
            continue
        t0 = time.perf_counter()
        last_err = None
        temps = (0.0, 0.15, 0.3)
        for attempt, temp in enumerate(temps):
            try:
                reasoning = 'low' if 'qwen' in model_id.lower() else None
                res = query_lm_studio_burst(
                    b,
                    model_id=model_id,
                    root=ROOT,
                    reasoning=reasoning,
                    temperature=temp,
                )
                res['elapsed_s'] = time.perf_counter() - t0
                atomic_json(cache, res)
                reviews[bid] = res
                n_obj = sum(len(f['objects']) for f in res['frames'])
                print(f'  [{idx}/{len(targets)}] {bid} ({res["elapsed_s"]:.1f}s, {n_obj} boxes)', flush=True)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                print(f'  [{idx}/{len(targets)}] {bid} attempt {attempt + 1} failed: {exc}', flush=True)
        if last_err is not None:
            atomic_json(rev_dir / f'{bid}.failed.json', {'burst_id': bid, 'error': str(last_err), 'model': model_id})
    return reviews


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'work/track1_fmr/cctv_bursts_v1')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--review-qwen', action='store_true')
    parser.add_argument('--qwen-model', default='qwen/qwen3.8-27b')
    parser.add_argument('--double-review-gemma', action='store_true')
    parser.add_argument('--gemma-model', default='google/gemma-4-31b-qat')
    args = parser.parse_args()

    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    manifest_path = out_dir / 'burst_manifest.json'
    if not manifest_path.is_file():
        print('Freezing whole-clip fit/burst partition and 48 sampled bursts...', flush=True)
        raw_manifest = build_burst_manifest(root=ROOT, catalog=CATALOG)
        manifest = extract_burst_images(raw_manifest, out_dir, root=ROOT, catalog=CATALOG)
    else:
        manifest = json.loads(manifest_path.read_text())

    nat = [b for b in manifest['bursts'] if b['cohort'] == 'natural']
    chl = [b for b in manifest['bursts'] if b['cohort'] == 'challenge']
    assert not (set(manifest['fit_clips']) & set(manifest['burst_eval_clips']))
    print(json.dumps({
        'fit_clips': len(manifest['fit_clips']),
        'burst_eval_clips': len(manifest['burst_eval_clips']),
        'natural_bursts': len(nat),
        'challenge_bursts': len(chl),
        'challenge_categories': dict(Counter(b['challenge_category'] for b in chl)),
        'double_review_bursts': len(manifest['double_review_burst_ids']),
        'total_sampled_frames': sum(len(b['samples']) for b in manifest['bursts']),
    }, indent=2))

    if args.prepare_only:
        return

    qwen_reviews = {}
    if args.review_qwen:
        print(f'Running blinded Qwen draft review ({args.qwen_model}) on {len(manifest["bursts"])} bursts...', flush=True)
        qwen_reviews = _run_reviews(manifest, out_dir, model_id=args.qwen_model, subdir='qwen_reviews', subset_only=False)
    else:
        qdir = out_dir / 'qwen_reviews'
        if qdir.is_dir():
            for p in qdir.glob('*.json'):
                if not p.name.endswith('.failed.json'):
                    d = json.loads(p.read_text())
                    qwen_reviews[d['burst_id']] = d

    if args.double_review_gemma:
        print(f'Running independent double-review ({args.gemma_model}) on {len(manifest["double_review_burst_ids"])} bursts...', flush=True)
        gemma_reviews = _run_reviews(manifest, out_dir, model_id=args.gemma_model, subdir='gemma_reviews', subset_only=True)
        dis = compute_disagreements(manifest, qwen_reviews, gemma_reviews)
        atomic_json(out_dir / 'disagreements.json', dis)
        print('Double-review disagreement summary:', json.dumps({k: v for k, v in dis.items() if k != 'per_burst'}, indent=2))


if __name__ == '__main__':
    main()
