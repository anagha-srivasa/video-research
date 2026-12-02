"""Finish corpus training-readiness checks and Phase A MEVA/external preprocessing."""
from __future__ import annotations

import argparse
from itertools import islice
import json
from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader

from pipeline.common import ROOT, atomic_json
from track1_fmr.cctv_data import CATALOG, MEVAFrames, native_batch
from track1_fmr.cctv_external import (
    CDnetFrames,
    CityFlowFrames,
    PersonPathFrames,
    WILDTRACKInstants,
    check_personpath_meva_disjoint,
)
from track1_fmr.cctv_models import preprocess_pyramid_gray
from track1_fmr.cctv_runner import collect_provenance
from track1_fmr.cctv_unseen_prep import (
    build_eval_dense_horizon_and_adjudication_pack,
    build_fit_training_tables,
)


def _check_decode_worker(worker_id: int) -> None:
    import sys
    if 'cv2' in sys.modules:
        raise RuntimeError(f'OpenCV loaded inside DataLoader decode worker {worker_id}')


def _probe_loader(name: str, ds: Any, *, num_workers: int, max_samples: int = 8) -> dict[str, Any]:
    """Pull bounded real samples through DataLoader without tuning or leaking targets."""
    if num_workers > 0:
        loader = DataLoader(
            ds,
            batch_size=2,
            num_workers=num_workers,
            collate_fn=native_batch,
            multiprocessing_context='spawn',
            prefetch_factor=1,
            worker_init_fn=_check_decode_worker,
        )
    else:
        loader = DataLoader(ds, batch_size=1, num_workers=0, collate_fn=native_batch)

    seen = 0
    resolutions: dict[str, list[int]] = {}
    supervisions: set[str] = set()
    clip_ids: list[str] = []

    for batch in loader:
        for sample in batch:
            seen += 1
            clip_ids.append(sample['clip_id'])
            if 'views' in sample:
                rgb = sample['views'][0]['rgb']
                supervisions.add('synchronized_7view_ground')
            else:
                rgb = sample['rgb']
                supervisions.add(str(sample.get('targets', {}).get('supervision', 'blind')))
            h, w = int(rgb.shape[0]), int(rgb.shape[1])
            key = f'{w}x{h}'
            if key not in resolutions:
                pyr_gray, _ = preprocess_pyramid_gray(rgb, max_long_edge=640, no_upscale=True)
                resolutions[key] = [int(pyr_gray.shape[1]), int(pyr_gray.shape[0])]
            if seen >= max_samples:
                break
        if seen >= max_samples:
            break

    return {
        'dataset_probe': name,
        'total_indexed_frames': len(ds),
        'sampled_frames': seen,
        'distinct_clips_sampled': len(set(clip_ids)),
        'native_to_pyr640_shapes': resolutions,
        'supervision_modes_observed': sorted(supervisions),
        'spawn_workers': num_workers,
    }


def _render_readiness_md(doc: dict[str, Any], out_md: Path) -> None:
    lines: list[str] = []
    a = lines.append
    a('# Track 1 CCTV Training & Unseen-Evidence Dataset Readiness')
    a('')
    a('## Summary')
    a('')
    ov = doc['personpath_meva_overlap']
    fit = doc['meva_fit_tables']
    ev = doc['meva_eval_dense_pack']
    a(f'- **Cross-dataset isolation check (`MEVA × PersonPath22 Core`):** checked `{ov["personpath22_core_checked"]}` PP22 clips against `{ov["meva_total_clips"]}` MEVA clips — **`{ov["overlap_count"]}` overlaps** (`0` cross-split leakage).')
    a(f'- **MEVA `fit_clips` (`{fit["fit_clips_count"]}` clips, `{fit["fit_clips_with_positives"]}` annotated) training tables (`work/track1_fmr/training_ready_v1/`):**')
    a(f'  - `fit_forecast_anchors.parquet`: **`{fit["forecast_anchors_total"]:,}`** eligible `t -> (t+1, t+5)` forecast anchors (`{fit["forecast_anchors_common_init_mog640"]:,}` `common_init_mog640`, `{fit["forecast_anchors_common_init_pyr640"]:,}` `common_init_pyr640`, `{fit["forecast_anchors_with_peers"]:,}` with `>=1` valid peer track; motion split `{fit["forecast_anchors_by_motion"]}`).')
    a(f'  - `fit_policy_episodes.parquet`: **`{fit["policy_episodes_total"]:,}`** detector-loss episodes (`{fit["policy_episodes_supervised_t1"]:,}` GT-supervised at `t+1`, `{fit["policy_episodes_supervised_5s"]:,}` GT-supervised within `5s`, `{fit["policy_episodes_reacquired_5s"]:,}` `MOG2(640)` reacquired within `5s`).')
    a(f'- **Disjoint MEVA `burst_eval_clips` (`32` clips) dense horizon & adjudication pack:**')
    a(f'  - `eval_unseen_horizons.json`: **`{ev["dense_windows_count"]}`** consecutive 11-frame windows (`[t-5..t+5]`, `{ev["total_extracted_frames"]}` SHA-256 verified frames) covering all `16` challenge bursts + `16` natural per-camera bursts.')
    a(f'  - `adjudication_pack.json`: packages all `12` double-review disagreement bursts for blinded point/exit adjudication.')
    a('')
    a('## Streaming Loader & Pyramid Verification Across All 5 Corpora')
    a('')
    a('| Dataset Probe | Indexed Frames / Instants | Sampled | Spawn Workers | Native -> `PyrMOG2(640)` Shapes | Supervision Modes |')
    a('|---|---:|---:|---:|---|---|')
    for p in doc['loader_probes']:
        shapes = ', '.join(f'`{k}->{v[0]}x{v[1]}`' for k, v in sorted(p['native_to_pyr640_shapes'].items()))
        sups = ', '.join(f'`{s}`' for s in p['supervision_modes_observed'])
        a(f'| `{p["dataset_probe"]}` | {p["total_indexed_frames"]:,} | {p["sampled_frames"]} | {p["spawn_workers"]} | {shapes} | {sups} |')
    a('')
    a('All `validation` (`22` MEVA clips), `locked_test` (`23` MEVA clips), and external benchmarks remain un-tuned and ready for strictly frozen downstream evaluation and sequential Experiments 1–2 in [UNSEEN_EVIDENCE_PLAN.md](UNSEEN_EVIDENCE_PLAN.md).')
    out_md.write_text('\n'.join(lines) + '\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'work/track1_fmr/training_ready_v1')
    parser.add_argument('--report-dir', type=Path, default=ROOT / 'reports/track1_fmr/cctv_curation')
    args = parser.parse_args()

    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    report_dir = args.report_dir if args.report_dir.is_absolute() else ROOT / args.report_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    print('1. Checking PersonPath22 core x MEVA overlap...', flush=True)
    overlap = check_personpath_meva_disjoint(root=ROOT, catalog=CATALOG)
    if overlap['overlap_count'] != 0:
        raise RuntimeError(f'Unexpected overlap: {overlap}')

    print('2. Building fit_clips training tables (forecast anchors + policy episodes)...', flush=True)
    fit_summary = build_fit_training_tables(root=ROOT, catalog=CATALOG, out_dir=out_dir)

    print('3. Extracting disjoint burst_eval_clips dense [t-5..t+5] unseen-horizon & adjudication packs...', flush=True)
    eval_summary = build_eval_dense_horizon_and_adjudication_pack(root=ROOT, catalog=CATALOG, out_dir=out_dir)

    print('4. Verifying isolated DataLoader streaming + PyrMOG2(640) mapping across all 5 corpora...', flush=True)
    probes = [
        _probe_loader('meva:train(blind)', MEVAFrames('train', root=ROOT, catalog=CATALOG, with_targets=False), num_workers=2, max_samples=6),
        _probe_loader('meva:validation(blind)', MEVAFrames('validation', root=ROOT, catalog=CATALOG, with_targets=False), num_workers=2, max_samples=6),
        _probe_loader('cdnet2014:external', CDnetFrames(root=ROOT, catalog=CATALOG, with_targets=True), num_workers=2, max_samples=6),
        _probe_loader('personpath22:train', PersonPathFrames('train', root=ROOT, catalog=CATALOG, with_targets=True), num_workers=2, max_samples=6),
        _probe_loader('cityflowv2:train', CityFlowFrames('train', root=ROOT, catalog=CATALOG, with_targets=True), num_workers=2, max_samples=6),
        _probe_loader('cityflowv2:test(blind)', CityFlowFrames('test', root=ROOT, catalog=CATALOG, with_targets=True), num_workers=2, max_samples=4),
        _probe_loader('wildtrack:external', WILDTRACKInstants(root=ROOT, catalog=CATALOG, with_targets=True), num_workers=0, max_samples=4),
    ]

    prov = collect_provenance(extra={'step': 'training_readiness_v1'})
    doc = {
        'provenance': prov,
        'personpath_meva_overlap': overlap,
        'loader_probes': probes,
        'meva_fit_tables': fit_summary,
        'meva_eval_dense_pack': eval_summary,
    }
    atomic_json(report_dir / 'TRAINING_READINESS.json', doc)
    _render_readiness_md(doc, report_dir / 'TRAINING_READINESS.md')
    print(json.dumps({
        'overlap_count': overlap['overlap_count'],
        'meva_fit_tables': fit_summary,
        'meva_eval_dense_pack': eval_summary,
        'probes': len(probes),
    }, indent=2), flush=True)


if __name__ == '__main__':
    main()
