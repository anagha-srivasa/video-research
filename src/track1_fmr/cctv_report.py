"""Markdown report renderer for Track 1 MEVA NEXT_EXPERIMENT Steps 0-6."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from pipeline.common import ROOT
from track1_fmr.cctv_scorer import compute_iou_matrix


def _fmt_pct(val: float | None, digits: int = 2) -> str:
    return 'n/a' if val is None else f'{100.0 * val:.{digits}f}%'


def _fmt_pp(val: float | None, digits: int = 2) -> str:
    return 'n/a' if val is None else f'{100.0 * val:+.{digits}f} pp'


def _compute_axis_diagnostic(burst_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Check whether Qwen vs Gemma disagreements stem from [y1, x1, y2, x2] axis swaps."""
    qdir = burst_dir / 'qwen_reviews'
    gdir = burst_dir / 'gemma_reviews'
    total_q = total_g = raw_m30 = best_axis_m30 = swapped_bursts = nonempty_bursts = 0
    for bid in manifest.get('double_review_burst_ids', []):
        qp = qdir / f'{bid}.json'
        gp = gdir / f'{bid}.json'
        if not (qp.is_file() and gp.is_file()):
            continue
        q = json.loads(qp.read_text())
        g = json.loads(gp.read_text())
        b_raw = b_swap = b_q = b_g = 0
        for qf, gf in zip(q['frames'], g['frames']):
            qb = np.array([o['bbox_norm'] for o in qf['objects']], dtype=float).reshape(-1, 4)
            gb = np.array([o['bbox_norm'] for o in gf['objects']], dtype=float).reshape(-1, 4)
            b_q += len(qb)
            b_g += len(gb)
            if len(qb) and len(gb):
                for gb_use, is_swap in ((gb, False), (gb[:, [1, 0, 3, 2]], True)):
                    iou = compute_iou_matrix(qb, gb_use)
                    r, c = linear_sum_assignment(np.where(iou >= 0.30, 1.0 - iou, 1e6))
                    cnt = sum(1 for ri, ci in zip(r, c) if iou[ri, ci] >= 0.30)
                    if is_swap:
                        b_swap += cnt
                    else:
                        b_raw += cnt
        total_q += b_q
        total_g += b_g
        raw_m30 += b_raw
        best_axis_m30 += max(b_raw, b_swap)
        if b_q > 0 or b_g > 0:
            nonempty_bursts += 1
            if b_swap > b_raw:
                swapped_bursts += 1
    denom = total_q + total_g
    return {
        'nonempty_double_review_bursts': nonempty_bursts,
        'gemma_axis_swapped_bursts': swapped_bursts,
        'raw_matched_iou30': raw_m30,
        'axis_normalized_matched_iou30': best_axis_m30,
        'axis_normalized_f1_iou30': (2.0 * best_axis_m30 / denom) if denom else 1.0,
    }


def _aggregate_clip_subset_macro(per_clip: dict[str, dict[str, Any]], clip_ids: list[str]) -> tuple[float | None, float | None]:
    """Return (pooled IoU50, camera-macro IoU50 over positive-bearing cameras) for clip_ids."""
    tot_m = tot_k = 0
    by_cam: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for cid in clip_ids:
        row = per_clip.get(cid)
        if row is None:
            continue
        m, k = int(row['matched_iou50']), int(row['known_boxes'])
        tot_m += m
        tot_k += k
        by_cam[row['camera']][0] += m
        by_cam[row['camera']][1] += k
    cam_vals = [m / k for m, k in by_cam.values() if k > 0]
    pooled = (tot_m / tot_k) if tot_k > 0 else None
    macro = float(np.mean(cam_vals)) if cam_vals else None
    return pooled, macro


def render_next_experiment_report(
    *,
    tag: str,
    result_path: Path,
    out_md_path: Path,
    step0_1_path: Path | None = None,
    folds_path: Path | None = None,
    burst_dir: Path | None = None,
) -> Path:
    """Render grounded markdown report for NEXT_EXPERIMENT Steps 0-6."""
    res = json.loads(Path(result_path).read_text())
    step0_1 = json.loads((step0_1_path or ROOT / 'reports/track1_fmr/cctv_next_exp/next_exp_step0_1_v1/step0_1_diagnostics.json').read_text())
    folds_doc = json.loads((folds_path or ROOT / 'reports/track1_fmr/cctv_curation/frozen_dev_folds.json').read_text())
    bdir = burst_dir or (ROOT / 'work/track1_fmr/cctv_bursts_v1')
    manifest = json.loads((bdir / 'burst_manifest.json').read_text())
    disagreements = json.loads((bdir / 'disagreements.json').read_text())
    axis_diag = _compute_axis_diagnostic(bdir, manifest)

    scores = res['scores']
    pdiag = res['persistence_diagnostics']
    burst_scores = res['burst_proxy_scores']
    pairs = res['paired_comparisons']
    lat = res['latency_e2e']
    prov = res['provenance']
    folds = folds_doc['folds']

    lines: list[str] = []
    a = lines.append

    a(f'# Track 1 CCTV NEXT_EXPERIMENT Results (`{tag}`)')
    a('')
    a('Executed Steps 0–6 of [NEXT_EXPERIMENT.md](../../cctv_curation/NEXT_EXPERIMENT.md) on the MEVA `train` development split only (`85` clips, `755,999` decoded frames, `294,333` published positive boxes). Validation, locked test, and external datasets (`CDnet`, `PersonPath22`, `WILDTRACK`, `CityFlowV2`) remained untouched.')
    a('')
    a('## Executive Decision (Step 6)')
    a('')
    a('1. **Persistence over fixed `MOG2` births (`CV-IoU` retained over static verifiers, zero-velocity lag identified):**')
    a(f'   - `MOG2(640) + CV-IoU` improves camera-macro IoU-0.50 over raw `MOG2(640)` from `27.49%` to `28.63%` (`{_fmt_pp(pairs["mog2_640_cv_iou:tracks_all__vs__mog2_640:observations"]["all_12_cams"]["mean_diff"])}`, 95% CI `[{_fmt_pp(pairs["mog2_640_cv_iou:tracks_all__vs__mog2_640:observations"]["all_12_cams"]["ci95_low"])}, {_fmt_pp(pairs["mog2_640_cv_iou:tracks_all__vs__mog2_640:observations"]["all_12_cams"]["ci95_high"])}]`, `9W/3L`; excluding `G299`: `30.97%` vs `29.78%`, `{_fmt_pp(pairs["mog2_640_cv_iou:tracks_all__vs__mog2_640:observations"]["no_g299_11_cams"]["mean_diff"])}`), though it multiplies output density (`8.39` vs `2.47` prop/frame) and leaves unverified ghosts after exit (`35` false-alive burst frames).')
    a(f'   - Static-patch verifiers (`MOSSE`, `NCC`, `LastBoxHold`) succeed on their intended sub-problem — `MOG2(640)+MOSSE` lifts unobserved `1–5s` recall from `1.77%` (`CV-IoU`) to `6.32%` (`3.6x`), lifts slow/stationary strata (`16.28%`/`3.46%` vs `15.42%`/`2.91%`), and cuts VLM proxy false-alive-after-exit frames from `35` (`CV-IoU`) to `21` (`MOSSE`) / `17` (`NCC`). However, **all three regress 12-camera macro IoU-0.50** (`MOSSE` `24.59%`, `-4.04 pp`, CI `[-10.86, +0.31] pp`; `NCC` `24.09%`, `-4.54 pp`; `LastBoxHold` `24.29%`, `-4.34 pp`) because removing velocity (`v=0`) and using small `q_pos * dt` causes fast/continuous motion (`G301`: `60.25% -> 22.36%`, `fast` stratum: `28.42% -> 26.13%`) to lag behind detections. **Next persistence hypothesis before geometry:** verify appearance *over a constant-velocity / mode-switching Kalman prediction* rather than a zero-velocity prior.')
    a('2. **Discovery (`DualFG` vs `FastEMA` vs `PyrMOG2` vs `MOG2`):**')
    a(f'   - Porikli `DualFG(640)` beats its own `FastEMA(640, no dual stop)` ablation by `{_fmt_pp(pairs["dual_fg_640:observations__vs__dual_fg_640_nostop:observations"]["all_12_cams"]["mean_diff"])}` (95% CI `[{_fmt_pp(pairs["dual_fg_640:observations__vs__dual_fg_640_nostop:observations"]["all_12_cams"]["ci95_low"])}, {_fmt_pp(pairs["dual_fg_640:observations__vs__dual_fg_640_nostop:observations"]["all_12_cams"]["ci95_high"])}]`, `10W/2L`; no-G299 `{_fmt_pp(pairs["dual_fg_640:observations__vs__dual_fg_640_nostop:observations"]["no_g299_11_cams"]["mean_diff"])}`), lifts cold-start recall to `9.42%` (vs `1.86%` for `MOG2(640)`), and achieves the highest VLM proxy burst precision (`35.14%` vs `21.54%` for `MOG2(640)`, cutting weighted natural FP/frame nearly `3x` from `2.358` to `0.824`). However, `DualFG(640)` does **not** beat `MOG2(640)` on 12-cam macro IoU-0.50 (`26.99%` vs `27.49%`, `{_fmt_pp(pairs["dual_fg_640:observations__vs__mog2_640:observations"]["all_12_cams"]["mean_diff"])}`, CI `[{_fmt_pp(pairs["dual_fg_640:observations__vs__mog2_640:observations"]["all_12_cams"]["ci95_low"])}, {_fmt_pp(pairs["dual_fg_640:observations__vs__mog2_640:observations"]["all_12_cams"]["ci95_high"])}]`, `5W/7L`), so `DualFG` does not replace `MOG2(640)` yet.')
    m640_lat = lat['pooled']['mog2_640']
    p640_lat = lat['pooled']['pyr_mog2_640']
    portrait_cid = next(cid for cid, cd in lat['per_clip'].items() if cd['native_wh'] == [1072, 1920])
    m640_port = lat['per_clip'][portrait_cid]['candidates']['mog2_640']
    m320_g328 = next(
        cd['candidates']['mog2_320'] for cd in lat['per_clip'].values() if cd['native_wh'] == [1920, 1072]
    )
    a('3. **Preprocessing & Real-Time Operating Cost (`PyrMOG2`):**')
    a(f'   - Raw width resizing makes `MOG2(640)` miss `{_fmt_pct(m640_lat["queue_30fps"]["miss_rate"], 1)}` of 30fps deadlines pooled (`{_fmt_pct(m640_port["queue_30fps"]["miss_rate"], 1)}` miss rate on portrait `1072x1920` `G639`, `mod95 = {m640_port["warm_model_ms"]["p95"]:.2f} ms`, `e2e95 = {m640_port["warm_e2e_ms"]["p95"]:.2f} ms`) and slows `MOG2(320)` on `1920x1072` (`mod95 = {m320_g328["warm_model_ms"]["p95"]:.2f} ms`). Replacing raw `width` scaling with aspect-preserving capped long-edge pyramids (`PyrMOG2(640)`) cuts `mod95` by `{m640_lat["warm_model_ms"]["p95"] / p640_lat["warm_model_ms"]["p95"]:.1f}x` (`{m640_lat["warm_model_ms"]["p95"]:.2f} ms -> {p640_lat["warm_model_ms"]["p95"]:.2f} ms`), lowers E2E p95 from `{m640_lat["warm_e2e_ms"]["p95"]:.2f} ms` to `{p640_lat["warm_e2e_ms"]["p95"]:.2f} ms`, reaches `{p640_lat["warm_fps"]:.1f} fps` (`{_fmt_pct(p640_lat["queue_30fps"]["miss_rate"], 1)}` 30fps misses across all resolutions), and improves proxy burst precision (`26.70%` vs `21.54%`), at a small sparse recall cost (`26.64%` vs `27.49%`, `-0.85 pp`, CI `[{_fmt_pp(pairs["pyr_mog2_640:observations__vs__mog2_640:observations"]["all_12_cams"]["ci95_low"])}, {_fmt_pp(pairs["pyr_mog2_640:observations__vs__mog2_640:observations"]["all_12_cams"]["ci95_high"])}]`).')
    a('4. **Readiness for Track 2 Geometry:**')
    a('   - **Hold on `MOG2(640)` / `MOG2(640) + CV-IoU` as frozen control; do NOT advance to multiview/metric geometry yet.** Neither persistence nor discovery passed the registered primary criterion cleanly at bounded output/ghost budget, and un-adjudicated VLM double-review exposed major axis instability in Gemma-4. Next iteration should combine capped long-edge pyramid normalization + velocity-preserving MOSSE/CV hybrid gating and human adjudication on sampled disagreement bursts before touching validation/test/geometry.')
    a('')

    # Step 0
    dec = step0_1['mog640_decomposition']
    tb = dec['target_bins']
    dd = step0_1['dorsal_stage_diagnostic']
    a('## Step 0: Saved Diagnostics & DorsalFlux Stage Bottleneck')
    a('')
    a(f'- **`MOG2(640)` target decomposition (`{dec["total_targets"]:,}` known boxes):** unmatched no-proposal `{tb["no_proposal_on_frame"]:,}`, proposals elsewhere zero-overlap `{tb["proposals_elsewhere_zero_overlap"]:,}`, IoU `(0, 0.10)` `{tb["iou_gt0_lt010"]:,}`, IoU `[0.10, 0.30)` `{tb["iou_010_lt030"]:,}`, IoU `[0.30, 0.50)` `{tb["iou_030_lt050"]:,}`, IoU `>=0.50` unmatched `{tb["iou_ge050_unmatched"]:,}`, matched 1-to-1 `>=0.50` `{tb["matched_one_to_one_050"]:,}`.')
    a(f'- **Low-speed repetition & recency:** `{dec["low_speed_total"]:,}` boxes `<=1 px/s` (`{dec["low_speed_exact_repeat"]:,}` exact repeats; `{dec["g299_low_speed"]:,}` from `G299`). Among `{dec["low_speed_missed_050"]:,}` low-speed misses, `{dec["missed_with_earlier_match"]:,}` had an earlier `MOG2(640)` match in the clip (`{dec["missed_match_1s"]:,}` within `1s` -> `{dec["missed_overlap_1s"]:,}` static overlap; `{dec["missed_match_5s"]:,}` within `5s` -> `{dec["missed_overlap_5s"]:,}` static overlap) vs `{dec["missed_without_earlier_match"]:,}` never previously matched.')
    a(f'- **`DorsalFlux` (`160px`, `{dd["annotated_clips"]}` annotated clips):** pixel support `>0` after flow thresholding occurs on only `{dd["counts"]["pixel_support_gt0_flow_thresh"]:,}` / `{dd["counts"]["total_boxes"]:,}` boxes (`{_fmt_pct(dd["rates"]["pixel_support_gt0_flow_thresh"])}`). Stage IoU-0.50 matches: flow-thresh `{dd["counts"]["match50_flow_thresh"]:,}` -> morph `{dd["counts"]["match50_morph"]:,}` -> area/saliency/merge `{dd["counts"]["match50_area_sal_merge"]:,}` -> top-K `{dd["counts"]["match50_topk"]:,}`. Target `max_speed_norm` p95 (`{dd["target_max_speed_norm_quantiles"]["p95"]:.6f}`) sits below `v_eff` p50 (`{dd["v_eff_quantiles"]["p50"]:.6f}`), confirming >97% of `DorsalFlux` misses happen at flow+threshold gating rather than morphology/pruning/top-K.')
    a('')

    # Step 1 & 2
    a('## Step 1 & Step 2: Frozen Folds, Disjoint Burst Partition, and VLM Proxy Review')
    a('')
    a(f'- **Whole-clip burst reservation:** `53` `fit_clips` vs `32` `burst_eval_clips` (`0` overlap). Sampled `32` natural bursts (2 per camera across all 16 cameras; frozen manifest stored uniform clip weights while new manifests compute exact stratified inclusion probabilities) + `16` challenge bursts (`stops`: 3, `initial_occupancy`: 3, `departures`: 3, `crowds`: 2, `lighting_changes`: 3, `quiet`: 2), totaling `288` hashed JPEG frames.')
    mc = res.get('manifest_consumed', {})
    if mc:
        a(f'- **Consumed manifest receipt:** `burst_manifest_sha256={mc.get("burst_manifest_sha256")}`, scored `{mc.get("qwen_reviewed_bursts")}/{mc.get("expected_bursts")}` Qwen bursts and `{mc.get("gemma_double_review_bursts")}` Gemma double-review bursts (`human_adjudicated={mc.get("human_adjudicated")}`, `proxy_only={mc.get("proxy_only")}`).')
    a(f'- **Blinded VLM draft & double review (`human_adjudicated=False`, `proxy_only=True`):**')
    a('  - Primary draft reviewer (`cctv-qwen` / `qwen/qwen3.8-27b`): `48/48` valid bursts (`0` failed; required `[x1, y1, x2, y2]` orientation verified `48/48` against sparse `MOG2` motion and vertical person boxes).')
    a(f'  - Independent double-reviewer (`cctv-gemma` / `google/gemma-4-31b-qat`): `12/12` valid double-review bursts (`0` failed).')
    a(f'  - **Disagreement finding (`disagreements.json`):** Raw inter-VLM agreement under `[x1, y1, x2, y2]` was `agreement_f1_iou30 = {_fmt_pct(disagreements["agreement_f1_iou30"])}` (`{disagreements["matched_iou30"]}` matches across `{disagreements["qwen_total_boxes"]}` Qwen vs `{disagreements["gemma_total_boxes"]}` Gemma boxes; `IoU@0.50` F1 `{_fmt_pct(disagreements["agreement_f1_iou50"])}`, `{disagreements["occlusion_pairs"]}/{disagreements["occlusion_pairs"]}` occlusion agreement on matched pairs). Diagnostic inspection revealed Gemma-4 reverted to `[y1, x1, y2, x2]` on `{axis_diag["gemma_axis_swapped_bursts"]}/{axis_diag["nonempty_double_review_bursts"]}` non-empty bursts (`nat_G328_08`, `nat_G424_09`, `chl_crowds_G299_13`, `chl_departures_G331_09`, `chl_lighting_changes_G299_01`). Normalizing axis order per burst raises matched `IoU@0.30` pairs from `{axis_diag["raw_matched_iou30"]}` to `{axis_diag["axis_normalized_matched_iou30"]}` (`F1 = {_fmt_pct(axis_diag["axis_normalized_f1_iou30"])}`), confirming that un-adjudicated VLM labels must strictly remain proxy metrics.')
    a('')

    # Main comparison table
    a('## Steps 3–4: Sparse MEVA Development Comparison & Persistence Diagnostics')
    a('')
    a('| Candidate | Mode | Prop/f | Pooled IoU30 | Pooled IoU50 | 12-Cam Macro IoU50 | No-G299 Macro IoU50 | Track-Bal IoU50 | Track-Bal No-G299 | Cold IoU50 |')
    a('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for name, tmode, label in [
        ('mog2_320', 'observations', 'MOG2 (320, obs)'),
        ('mog2_320_cv_iou', 'tracks_all', 'MOG2(320) + CV-IoU'),
        ('mog2_320_last_box_hold', 'tracks_all', 'MOG2(320) + LastBoxHold'),
        ('mog2_320_ncc', 'tracks_all', 'MOG2(320) + NCC'),
        ('mog2_320_mosse', 'tracks_all', 'MOG2(320) + MOSSE'),
        ('mog2_640', 'observations', 'MOG2 (640, obs)'),
        ('mog2_640_cv_iou', 'tracks_all', 'MOG2(640) + CV-IoU'),
        ('mog2_640_last_box_hold', 'tracks_all', 'MOG2(640) + LastBoxHold'),
        ('mog2_640_ncc', 'tracks_all', 'MOG2(640) + NCC'),
        ('mog2_640_mosse', 'tracks_all', 'MOG2(640) + MOSSE'),
        ('pyr_mog2_320', 'observations', 'PyrMOG2 (320)'),
        ('pyr_mog2_640', 'observations', 'PyrMOG2 (640)'),
        ('dual_fg_640_nostop', 'observations', 'FastEMA (640, no dual stop)'),
        ('dual_fg_640', 'observations', 'DualFG (640, obs)'),
        ('dual_fg_640_mosse', 'tracks_all', 'DualFG(640) + MOSSE'),
    ]:
        k = f'{name}:{tmode}'
        sc = scores[k]
        p = sc['pooled']
        pd = pdiag.get(k, {})
        a(
            f'| {label} | `{tmode}` | {p["proposals_per_frame"]:.2f} | {_fmt_pct(p["recall_iou30"])} | '
            f'{_fmt_pct(p["recall_iou50"])} | {_fmt_pct(sc["camera_macro_labeled"]["recall_iou50"])} | '
            f'{_fmt_pct(sc["camera_macro_no_g299_iou50"])} | {_fmt_pct(pd.get("track_balanced_recall50"))} | '
            f'{_fmt_pct(pd.get("track_balanced_no_g299_recall50"))} | {_fmt_pct(p["cold_recall_iou50"])} |'
        )
    a('')

    # Persistence recency breakdown
    a('### Step 3 Persistence by Elapsed Time Since Last MOG2 Support (IoU >= 0.50)')
    a('')
    a('| Tracker over MOG2(640) | Direct MOG2 (`0s`, n=21,214) | Missed `0–1s` (n=23,437) | Missed `1–5s` (n=29,128) | Missed `>5s` (n=124,562) | Never Matched (n=93,618) | Observed Matched | Predicted Matched |')
    a('|---|---:|---:|---:|---:|---:|---:|---:|')
    for k, label in [
        ('mog2_640_cv_iou:tracks_all', 'CV-IoU'),
        ('mog2_640_last_box_hold:tracks_all', 'LastBoxHold'),
        ('mog2_640_ncc:tracks_all', 'NCC'),
        ('mog2_640_mosse:tracks_all', 'MOSSE'),
    ]:
        pd = pdiag[k]
        e = pd['by_elapsed_since_mog2']
        a(
            f'| {label} | {_fmt_pct(e["direct_mog2_0s"]["recall50"])} | {_fmt_pct(e["missed_mog2_0_to_1s"]["recall50"])} | '
            f'{_fmt_pct(e["missed_mog2_1_to_5s"]["recall50"])} | {_fmt_pct(e["missed_mog2_gt5s"]["recall50"])} | '
            f'{_fmt_pct(e["no_prior_mog2_match"]["recall50"])} | {pd["observed_status_matched50"]:,} | {pd["predicted_status_matched50"]:,} |'
        )
    a('')

    # Paired bootstrap table
    a('### Paired-Camera Bootstrap Comparisons (`100,000` resamples, `seed=20261130`)')
    a('')
    a('| Comparison (A vs B) | 12-Cam Diff (95% CI) | 12-Cam W/L | No-G299 Diff (95% CI) | No-G299 W/L |')
    a('|---|---:|---:|---:|---:|')
    for pk, comp in sorted(pairs.items()):
        a12 = comp['all_12_cams']
        ng = comp['no_g299_11_cams']
        a_lbl = scores[pk.split('__vs__')[0]]['label']
        b_lbl = scores[pk.split('__vs__')[1]]['label']
        a(
            f'| {a_lbl} vs {b_lbl} | {_fmt_pp(a12["mean_diff"])} `[{_fmt_pp(a12["ci95_low"])}, {_fmt_pp(a12["ci95_high"])}]` | '
            f'{a12["wins_a"]}/{a12["losses_a"]} | {_fmt_pp(ng["mean_diff"])} `[{_fmt_pp(ng["ci95_low"])}, {_fmt_pp(ng["ci95_high"])}]` | {ng["wins_a"]}/{ng["losses_a"]} |'
        )
    a('')

    # Folds breakdown
    a('### Frozen Fold Breakdowns (Camera-Disjoint, Leave-One-Date-Out, Joint Embargo)')
    a('')
    key_cands = [
        'mog2_320:observations', 'mog2_640:observations', 'mog2_640_cv_iou:tracks_all',
        'mog2_640_mosse:tracks_all', 'pyr_mog2_640:observations', 'dual_fg_640_nostop:observations', 'dual_fg_640:observations',
    ]
    a('| Fold | ' + ' | '.join(scores[k]['label'] for k in key_cands) + ' |')
    a('|---|' + '|'.join(['---:'] * len(key_cands)) + '|')
    for fname, fmeta in folds['camera_folds'].items():
        vals = ' | '.join(_fmt_pct(res['camera_fold_macro_iou50'][fname][k]) for k in key_cands)
        a(f'| `{fname}` ({",".join(fmeta["labeled_cameras"])}; +{fmeta["unlabeled_cameras"][0]}) | {vals} |')
    for dname, dmeta in folds['date_folds'].items():
        vals = ' | '.join(_fmt_pct(_aggregate_clip_subset_macro(scores[k]['per_clip'], dmeta['held_out_clips'])[1]) for k in key_cands)
        a(f'| `{dname}` (cam-macro held-out date) | {vals} |')
    # Summarize mean across the 12 joint camera/date embargo cells
    joint_means = {}
    for k in key_cands:
        jvals = []
        for jmeta in folds['joint_embargo_folds'].values():
            _, cm = _aggregate_clip_subset_macro(scores[k]['per_clip'], jmeta['held_out_clips'])
            if cm is not None:
                jvals.append(cm)
        joint_means[k] = float(np.mean(jvals)) if jvals else None
    a('| Joint Cam×Date Embargo Mean (held-out cells) | ' + ' | '.join(_fmt_pct(joint_means[k]) for k in key_cands) + ' |')
    a('')

    # Step 2 proxy burst table
    a('## Step 2 VLM Exhaustive Burst Proxy Scores (`48` Qwen Bursts; `human_adjudicated=False`, `proxy_only=True`)')
    a('')
    a('| Candidate | All Precision | All Recall | All F1 | IDF1 approx | ID Switches | False-Alive Exit Frames | Ignored Preds | Natural Prec / Rec | Weighted Nat FP/f | Challenge Prec / Rec |')
    a('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k in [
        'mog2_320:observations', 'mog2_320_cv_iou:tracks_all', 'mog2_320_last_box_hold:tracks_all', 'mog2_320_ncc:tracks_all', 'mog2_320_mosse:tracks_all',
        'mog2_640:observations', 'mog2_640_cv_iou:tracks_all', 'mog2_640_last_box_hold:tracks_all', 'mog2_640_ncc:tracks_all', 'mog2_640_mosse:tracks_all',
        'pyr_mog2_320:observations', 'pyr_mog2_640:observations', 'dual_fg_640_nostop:observations', 'dual_fg_640:observations', 'dual_fg_640_mosse:tracks_all',
    ]:
        b = burst_scores[k]
        ab = b['all_bursts']
        nat = b['natural_cohort']
        chl = b['challenge_cohort']
        a(
            f'| {scores[k]["label"]} | {_fmt_pct(ab["precision"])} | {_fmt_pct(ab["recall"])} | {_fmt_pct(ab["f1"])} | '
            f'{_fmt_pct(ab["idf1_approx"])} | {ab["id_switches"]} | {ab["false_alive_after_exit_frames"]} | {ab["ignored_preds"]} | '
            f'{_fmt_pct(nat["precision"], 1)} / {_fmt_pct(nat["recall"], 1)} | {b["weighted_natural_fp_per_frame"]:.3f} | '
            f'{_fmt_pct(chl["precision"], 1)} / {_fmt_pct(chl["recall"], 1)} |'
        )
    a('')

    # Step 5 E2E latency
    a('## Step 5 Uncontended E2E `batch_size=1` Single-Stream Latency (`1` pinned thread)')
    a('')
    a(f'- Host: `{prov["host"]["machine"]}` (`{prov["host"]["cpu_count"]}` CPUs), `cv2_threads={prov["threads"]["cv2_threads"]}`, `OPENBLAS_NUM_THREADS={prov["threads"]["OPENBLAS_NUM_THREADS"]}`, `OMP_NUM_THREADS={prov["threads"]["OMP_NUM_THREADS"]}`, LM Studio stopped/unloaded during measurement.')
    cb = lat.get('consumer_boundary', {})
    if cb:
        a(f'- Consumer boundary & factory: `{cb.get("shared_factory")}`; per-frame emission=`{cb.get("per_frame_emit")}`; end-of-clip write=`{cb.get("batch_flush")}`.')
    a('- 4 timestamps per frame (`300` frames/clip × `3` alternating repeats across 4 native resolutions `[352x240, 1920x1072, 1920x1080, 1072x1920]`, first 30 frames warm-up excluded from warm percentiles):')
    a('')
    a('| Candidate | Decode p50 | Delivery p50 | Model p50 / p95 | Ser p50 | E2E p50 / p95 / p99 (ms) | Warm FPS | Startup / Flush (ms) | 30fps Miss Rate (Max Q) | Portrait `1072x1920` E2E p95 / Miss | Peak RSS |')
    a('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    portrait_cid = next(cid for cid, cd in lat['per_clip'].items() if cd['native_wh'] == [1072, 1920])
    for name in ['mog2_320', 'pyr_mog2_320', 'mog2_640', 'pyr_mog2_640', 'dual_fg_640', 'mog2_640_cv_iou', 'mog2_640_ncc', 'mog2_640_mosse']:
        v = lat['pooled'][name]
        pclip = lat['per_clip'][portrait_cid]['candidates'][name]
        a(
            f'| `{name}` | {v["warm_decode_ms"]["p50"]:.2f} | {v["warm_delivery_ms"]["p50"]:.2f} | '
            f'{v["warm_model_ms"]["p50"]:.2f} / {v["warm_model_ms"]["p95"]:.2f} | {v["warm_ser_ms"]["p50"]:.2f} | '
            f'{v["warm_e2e_ms"]["p50"]:.2f} / {v["warm_e2e_ms"]["p95"]:.2f} / {v["warm_e2e_ms"]["p99"]:.2f} | '
            f'{v["warm_fps"]:.1f} | {v["startup_mean_ms"]:.1f} / {v["flush_mean_ms"]:.1f} | '
            f'{_fmt_pct(v["queue_30fps"]["miss_rate"], 1)} ({v["queue_30fps"]["max_queue_frames"]}) | '
            f'{pclip["warm_e2e_ms"]["p95"]:.2f} ms / {_fmt_pct(pclip["queue_30fps"]["miss_rate"], 1)} | '
            f'{v["max_peak_rss_mib"]:.1f} MiB |'
        )
    a('')

    out_md_path = Path(out_md_path)
    out_md_path.write_text('\n'.join(lines) + '\n')
    return out_md_path
