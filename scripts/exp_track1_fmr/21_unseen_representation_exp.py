"""Run Phase B (Experiment 1): Masked Target-Patch Representation Experiment."""
from __future__ import annotations

import json
import os
from pathlib import Path

from pipeline.common import ROOT
from track1_fmr.cctv_runner import collect_provenance
from track1_fmr.cctv_unseen_rep import (
    evaluate_phase_b_falsification,
    evaluate_stream_1a_masked_trajectories,
    evaluate_stream_1b_pixel_masked_horizons,
    render_representation_report,
)


def main() -> None:
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('OMP_NUM_THREADS', '1')

    s1a = evaluate_stream_1a_masked_trajectories(root=ROOT)
    # Use mean fold parameters from fit_clips ONLY when running Stream 1B on burst_eval_clips.
    mean_cfg = {
        key: float(sum(f[key] for f in s1a['fold_params'].values()) / max(1, len(s1a['fold_params'])))
        for key in next(iter(s1a['fold_params'].values())).keys()
    }
    s1b = evaluate_stream_1b_pixel_masked_horizons(root=ROOT, fold_params=mean_cfg)

    result: dict = {
        'experiment': 'track1_phase_b_unseen_representation_v1',
        'stream_1a': s1a,
        'stream_1b': s1b,
    }
    result['falsification'] = evaluate_phase_b_falsification(result)
    result['provenance'] = collect_provenance(
        root=ROOT,
        extra={'phase': 'phase_b_experiment_1', 'fit_clips_only': True},
    )

    out_dir = ROOT / 'reports/track1_fmr/cctv_unseen_exp_v1'
    md_path, res_path = render_representation_report(result, out_dir)
    curation_md = ROOT / 'reports/track1_fmr/cctv_curation/UNSEEN_REPRESENTATION_RESULTS.md'
    curation_md.write_text(md_path.read_text())

    print(json.dumps({
        'report_md': str(md_path),
        'result_json': str(res_path),
        'falsification': result['falsification'],
        'stream_1b': result['stream_1b'],
    }, indent=2))


if __name__ == '__main__':
    main()
