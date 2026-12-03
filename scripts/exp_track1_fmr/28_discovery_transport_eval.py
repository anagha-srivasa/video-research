"""Fit train-side parameters, evaluate paired discovery_backbone ledgers, and profile latency."""

from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from math import log2, sqrt
from pathlib import Path
import time
from typing import Any

import numpy as np

from pipeline.common import ROOT, atomic_json
from track1_fmr.cctv_data import MEVAFrames
from track1_fmr.discovery_backbone import ROLES, RUNS, _training_catalog, verify
from track1_fmr.discovery_births import ReviewedBirth, score_birth_window
from track1_fmr.discovery_replay import Frame, replay_clip
from track1_fmr.discovery_transport import (
    DEFAULT_PARAMS,
    TransportArm,
    TransportNominator,
    _bin_from_rgb,
    _native_mean_luma,
    make_experiment,
)

FIT_CLIPS_FOLD2 = [
    "2018-03-07.17-25-01.17-30-01.hospital.G436",
    "2018-03-11.16-30-00.16-35-00.school.G299",
    "2018-03-07.17-00-00.17-05-00.bus.G331",
    "2018-03-05.10-40-00.10-45-00.hospital.G479",
    "2018-03-11.17-10-00.17-15-00.school.G639",
]

HELD_OUT_CLIPS_FOLD2 = [
    "2018-03-05.13-20-01.13-25-01.school.G328",
    "2018-03-11.16-20-00.16-25-01.school.G423",
    "2018-03-11.16-20-00.16-25-00.bus.G505",
    "2018-03-05.11-10-00.11-15-00.hospital.G476",
]

OUT_DIR = ROOT / "reports/track1_fmr/cctv_curation"


def _cluster_ci95(per_camera_diffs: list[float], n_boot: int = 2000, seed: int = 20261202) -> tuple[float, float, float]:
    """Compute camera-macro mean and 95% cluster bootstrap confidence interval."""
    arr = np.asarray(per_camera_diffs, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mean = float(arr.mean())
    if len(arr) == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean, float(lo), float(hi)


def fit_fold(fit_clips: list[str], fit_frames: int, out_path: Path) -> dict[str, Any]:
    """Calibrate probabilistic transport parameters strictly on training-fold clips."""
    tr_path, index = _training_catalog()
    ds = MEVAFrames("train", catalog=tr_path.parent, with_targets=False)

    # First collect fixed training probes and true outcomes per clip so grid scoring reuses exact support.
    clip_data: list[tuple[str, list[dict], list[tuple[int, int, int, int, int, int]]]] = []
    for cid in fit_clips:
        ds.clips = [index[cid]]
        samples = [b for _, b in zip(range(fit_frames), ds)]
        clip_data.append((cid, samples, []))

    grid_motion_prob = (0.20, 0.45, 0.70)
    grid_sigma_adv = (16.0, 22.0)
    grid_sigma_stay = (10.0, 14.0)

    candidates = [
        {"motion_prob": mp, "sigma_adv": sa, "sigma_bg": sa, "sigma_stay": ss}
        for mp in grid_motion_prob
        for sa in grid_sigma_adv
        for ss in grid_sigma_stay
    ]
    results = []
    for cfg_idx, cfg in enumerate(candidates, 1):
        tot_bits = 0.0
        tot_probes = 0
        for cid, samples, _ in clip_data:
            nom = TransportNominator(cfg)
            coupled_arm = TransportArm("coupled", cfg)
            ind_arm = TransportArm("independent", cfg)
            for row in replay_clip(
                samples,
                nom,
                {"coupled": coupled_arm, "independent": ind_arm},
                clip_id=cid,
                expected_frames=len(samples),
                max_probes=16,
                max_pixels=8192,
            ):
                for p in row["probes"]:
                    tot_probes += 1
                    tot_bits += p["arms"]["coupled"]["total_bits"]
        mean_c = tot_bits / max(1, tot_probes)
        print(f"[fit-fold {cfg_idx}/{len(candidates)}] {cfg} -> probes={tot_probes} coupled={mean_c:.4f}", flush=True)
        results.append(
            {
                "params": cfg,
                "probes": tot_probes,
                "coupled_mean_bits": mean_c,
            }
        )
    results.sort(key=lambda r: r["coupled_mean_bits"])
    best = results[0]
    payload = {
        "fold": "cam_fold_2",
        "fit_clips": list(fit_clips),
        "fit_frames_per_clip": fit_frames,
        "best_params": best["params"],
        "best_summary": best,
        "top_candidates": results[:5],
    }
    atomic_json(out_path, payload)
    return payload


def _decode_frames_for_timing(clip: dict[str, Any], n_frames: int) -> list[dict]:
    tr_path, _ = _training_catalog()
    ds = MEVAFrames("train", catalog=tr_path.parent, with_targets=False)
    ds.clips = [clip]
    return [b for _, b in zip(range(n_frames), ds)]


def profile_runtime(clips_to_profile: list[dict[str, Any]], params: dict[str, Any], n_frames: int = 120) -> dict[str, Any]:
    """Measure raw per-frame latency (nominate + coupled arm) per resolution."""
    by_res: dict[str, Any] = {}
    for clip in clips_to_profile:
        wh = f"{clip['native_wh'][0]}x{clip['native_wh'][1]}"
        if wh in by_res:
            continue
        samples = _decode_frames_for_timing(clip, n_frames)
        nom = TransportNominator(params)
        arm = TransportArm("coupled", params)
        # Warm 5 frames before raw per-frame timing.
        raw_ms: list[float] = []
        for idx, b in enumerate(samples):
            fr = Frame(b["display_index"], b["time_seconds"], b["rgb"])
            t0 = time.perf_counter_ns()
            probes = nom(fr.view())
            _ = arm(fr.view(), probes)
            dt_ms = (time.perf_counter_ns() - t0) / 1e6
            if idx >= 5:
                raw_ms.append(dt_ms)
        arr = np.asarray(raw_ms, dtype=np.float64)
        misses = float(np.mean(arr > 33.3333))
        by_res[wh] = {
            "clip_id": clip["id"],
            "timed_frames": len(raw_ms),
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "max_ms": round(float(arr.max()), 3),
            "paced_30fps_miss_rate": round(misses, 4),
        }
    return by_res


def _decode_eval_context(
    decisions: list[dict[str, Any]],
    index: dict[str, Any],
) -> tuple[dict[tuple[str, int, int], dict[str, Any]], dict[str, Any]]:
    """Decode each evaluated clip once for frame-t probe bins/luma and MOG2 proxy overlap."""
    import cv2  # Local diagnostic-only import after replay finishes.

    by_clip_frame: dict[tuple[str, int], dict[str, Any]] = {
        (row["clip_id"], int(row["forecast_index"])): row for row in decisions
    }
    max_t_by_clip: dict[str, int] = defaultdict(int)
    for cid, fidx in by_clip_frame:
        if fidx > max_t_by_clip[cid]:
            max_t_by_clip[cid] = fidx

    tr_path, _ = _training_catalog()
    ds = MEVAFrames("train", catalog=tr_path.parent, with_targets=False)

    probe_t_info: dict[tuple[str, int, int], dict[str, Any]] = {}
    clip_stats = []
    for cid in sorted(max_t_by_clip):
        clip = index[cid]
        max_t = max_t_by_clip[cid]
        gt_by_track: dict[int, list[tuple[int, tuple[float, float, float, float]]]] = defaultdict(list)
        ref_rel = clip.get("references")
        if ref_rel and (ROOT / ref_rel).is_file():
            lbl = json.loads(gzip.decompress((ROOT / ref_rel).read_bytes()))
            cols = lbl["columns"]
            i_ts0, i_id1 = cols.index("ts0"), cols.index("id1")
            i_x1, i_y1, i_x2, i_y2 = cols.index("x1"), cols.index("y1"), cols.index("x2"), cols.index("y2")
            for r in lbl["rows"]:
                fidx = int(r[i_ts0])
                if 0 <= fidx <= max_t:
                    gt_by_track[int(r[i_id1])].append(
                        (fidx, (float(r[i_x1]), float(r[i_y1]), float(r[i_x2]), float(r[i_y2])))
                    )

        ds.clips = [clip]
        mog2 = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16.0, detectShadows=False)
        mog2_boxes_by_t: dict[int, list[tuple[float, float, float, float]]] = {}
        for b in ds:
            fidx = int(b["display_index"])
            rgb = b["rgb"]
            row = by_clip_frame.get((cid, fidx))
            if row:
                for p in row["probes"]:
                    sbox = tuple(p["source_xyxy"])
                    dbox = tuple(p["destination_xyxy"])
                    probe_t_info[(cid, fidx, str(p["probe_id"]))] = {
                        "src_bin_t": _bin_from_rgb(rgb, sbox),
                        "dst_bin_t": _bin_from_rgb(rgb, dbox),
                        "src_luma_t": _native_mean_luma(rgb, sbox),
                        "dst_luma_t": _native_mean_luma(rgb, dbox),
                    }
            mask = mog2.apply(rgb)
            n_lab, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8))
            boxes = []
            for k in range(1, n_lab):
                x, y, bw, bh, area = stats[k]
                if area >= 32:
                    boxes.append((float(x), float(y), float(x + bw), float(y + bh)))
            mog2_boxes_by_t[fidx] = boxes
            if fidx >= max_t:
                break

        if not gt_by_track:
            continue

        def _max_iou(box_gt, cands):
            best = 0.0
            for c in cands:
                ix = max(0.0, min(box_gt[2], c[2]) - max(box_gt[0], c[0]))
                iy = max(0.0, min(box_gt[3], c[3]) - max(box_gt[1], c[1]))
                u = (box_gt[2] - box_gt[0]) * (box_gt[3] - box_gt[1]) + (c[2] - c[0]) * (c[3] - c[1]) - ix * iy
                if u > 0:
                    best = max(best, ix * iy / u)
            return best

        tracks_seen = len(gt_by_track)
        matched_transport_props = 0
        matched_transport_births = 0
        matched_mog2 = 0
        for tid, seq in gt_by_track.items():
            prop_hit = birth_hit = mog_hit = False
            for fidx, gt_box in seq:
                row = by_clip_frame.get((cid, fidx))
                if row:
                    prop_spans = [
                        (
                            min(p["source_xyxy"][0], p["destination_xyxy"][0]),
                            min(p["source_xyxy"][1], p["destination_xyxy"][1]),
                            max(p["source_xyxy"][2], p["destination_xyxy"][2]),
                            max(p["source_xyxy"][3], p["destination_xyxy"][3]),
                        )
                        for p in row["probes"]
                    ]
                    if _max_iou(gt_box, prop_spans) >= 0.10:
                        prop_hit = True
                    births = [
                        p["arms"]["coupled"]["birth_xyxy"]
                        for p in row["probes"]
                        if p["arms"]["coupled"]["birth_xyxy"] is not None
                    ]
                    if _max_iou(gt_box, births) >= 0.10:
                        birth_hit = True
                if _max_iou(gt_box, mog2_boxes_by_t.get(fidx, [])) >= 0.10:
                    mog_hit = True
            matched_transport_props += int(prop_hit)
            matched_transport_births += int(birth_hit)
            matched_mog2 += int(mog_hit)

        clip_stats.append(
            {
                "clip_id": cid,
                "camera": clip["camera"],
                "annotated_tracks": tracks_seen,
                "matched_proposal_span_tracks": matched_transport_props,
                "matched_coupled_birth_tracks": matched_transport_births,
                "matched_mog2_tracks": matched_mog2,
            }
        )
    proxy = {
        "note": "Non-exhaustive publisher positive-track overlap diagnostic only; cannot certify false births/hr.",
        "clips": clip_stats,
    }
    return probe_t_info, proxy


def _summarize_stratum(rows: list[dict[str, float]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0, "mean_bits": {}}
    return {
        "n": len(rows),
        "mean_bits": {r: round(float(np.mean([x[r] for x in rows])), 4) for r in ROLES},
    }


def evaluate_tag(tag: str, runtime_profile: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute paired five-arm comparisons, strata, and camera-clustered CIs on a verified tag."""
    receipt = verify(tag)
    home = RUNS / tag
    protocol = json.loads((home / "protocol.json").read_text())
    _, index = _training_catalog()
    decisions = [json.loads(line) for line in (home / "replay/decisions.jsonl").open()]
    outcomes = [json.loads(line) for line in (home / "replay/outcomes.jsonl").open()]

    probe_t_info, proxy_pos = _decode_eval_context(decisions, index)

    clip_to_cam = {c["id"]: c["camera"] for c in protocol["clips"]}
    per_cam_probes: dict[str, list[dict[str, float]]] = defaultdict(list)
    per_arm_all: dict[str, list[float]] = {r: [] for r in ROLES}
    strata_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    per_clip_births: dict[str, dict[str, int]] = defaultdict(lambda: {r: 0 for r in ROLES})
    per_cam_support: dict[str, dict[str, int]] = defaultdict(
        lambda: {"transitions": 0, "supported_transitions": 0, "probes": 0}
    )

    for d, o in zip(decisions, outcomes, strict=True):
        cid = d["clip_id"]
        fidx = int(d["forecast_index"])
        cam = clip_to_cam[cid]
        per_cam_support[cam]["transitions"] += 1
        if d["probes"]:
            per_cam_support[cam]["supported_transitions"] += 1
            per_cam_support[cam]["probes"] += len(d["probes"])
        for p, (opid, src_bin, dst_bin) in zip(d["probes"], o["outcomes"], strict=True):
            assert str(p["probe_id"]) == str(opid)
            idx = 4 * src_bin + dst_bin
            losses = {
                r: -log2(max(1e-300, p["arms"][r]["probabilities"][idx])) + p["arms"][r]["cost_bits"]
                for r in ROLES
            }
            for r in ROLES:
                per_arm_all[r].append(losses[r])
                if p["arms"][r]["birth_xyxy"] is not None:
                    per_clip_births[cam][r] += 1
            per_cam_probes[cam].append(losses)

            info_t = probe_t_info[(cid, fidx, str(p["probe_id"]))]
            s0, d0 = info_t["src_bin_t"], info_t["dst_bin_t"]
            src_changed = s0 != src_bin
            dst_changed = d0 != dst_bin
            if not src_changed and not dst_changed:
                strata_rows["unchanged_from_t"].append(losses)
            else:
                strata_rows["any_bin_changed_from_t"].append(losses)
            if src_changed and dst_changed:
                strata_rows["both_bins_changed_from_t"].append(losses)
            elif src_changed:
                strata_rows["src_only_changed_from_t"].append(losses)
            elif dst_changed:
                strata_rows["dst_only_changed_from_t"].append(losses)

            if src_bin != dst_bin:
                strata_rows["outcome_src_ne_dst"].append(losses)
            else:
                strata_rows["outcome_src_eq_dst"].append(losses)

            contrast_t = abs(info_t["src_luma_t"] - info_t["dst_luma_t"])
            if contrast_t >= 32.0:
                strata_rows["high_contrast_t_ge32"].append(losses)
            else:
                strata_rows["low_contrast_t_lt32"].append(losses)

    total_probes = receipt["probes"]
    for r in ROLES:
        assert abs(sum(per_arm_all[r]) - receipt["summed_conditional_bits"][r]) < 1e-5, (
            r,
            sum(per_arm_all[r]),
            receipt["summed_conditional_bits"][r],
        )

    mean_by_arm = {r: float(np.mean(per_arm_all[r])) if total_probes else None for r in ROLES}

    per_cam_means = {}
    paired_diffs_cam: dict[str, list[float]] = {f"coupled_minus_{r}": [] for r in ROLES if r != "coupled"}
    for cam, items in sorted(per_cam_probes.items()):
        c_means = {r: float(np.mean([x[r] for x in items])) for r in ROLES}
        per_cam_means[cam] = {"probes": len(items), "mean_bits": c_means}
        for r in ROLES:
            if r != "coupled":
                paired_diffs_cam[f"coupled_minus_{r}"].append(c_means["coupled"] - c_means[r])

    macro_summary = {}
    for k, diffs in paired_diffs_cam.items():
        m, lo, hi = _cluster_ci95(diffs)
        macro_summary[k] = {
            "cam_macro_mean_bits": round(m, 5),
            "ci95": [round(lo, 5), round(hi, 5)],
            "n_cameras": len(diffs),
        }

    strata_order = [
        "unchanged_from_t",
        "any_bin_changed_from_t",
        "src_only_changed_from_t",
        "dst_only_changed_from_t",
        "both_bins_changed_from_t",
        "high_contrast_t_ge32",
        "low_contrast_t_lt32",
        "outcome_src_ne_dst",
        "outcome_src_eq_dst",
    ]
    strata = {k: _summarize_stratum(strata_rows.get(k, [])) for k in strata_order}

    out = {
        "tag": tag,
        "fold": protocol.get("development_fold"),
        "params": protocol.get("params"),
        "receipt": receipt,
        "mean_bits_by_arm_pooled": mean_by_arm,
        "camera_support": dict(per_cam_support),
        "per_camera_means": per_cam_means,
        "macro_paired_differences_vs_coupled": macro_summary,
        "births_declared_by_camera": dict(per_clip_births),
        "strata": strata,
        "proxy_positive_diagnostic": proxy_pos,
        "raw_runtime_profile": runtime_profile or {},
    }
    return out


def format_markdown_report(res: dict[str, Any], fit_summary: dict[str, Any] | None = None) -> str:
    """Format verified evaluation results into a concise Markdown report."""
    receipt = res["receipt"]
    lines = [
        f"# Discovery Transport Evaluation: `{res['tag']}`",
        "",
        "## Protocol & Verification",
        "",
        f"- **Fold:** `{res.get('fold')}`",
        f"- **Verified transitions / probes:** `{receipt['transitions']}` transitions, `{receipt['probes']}` probes, `{receipt['scored_patch_pixels']}` scored patch pixels (`pixel_evidence={receipt['pixel_evidence']}`)",
        f"- **Parameters:** `{json.dumps(res.get('params', {}), sort_keys=True)}`",
    ]
    if fit_summary:
        lines.append(
            f"- **Train calibration (`{fit_summary.get('fold')}`):** `{fit_summary.get('fit_frames_per_clip')}` frames/clip across `{len(fit_summary.get('fit_clips', []))}` train-side clips -> best `{fit_summary['best_summary']['coupled_mean_bits']:.4f}` bits/probe across `{fit_summary['best_summary']['probes']}` probes"
        )
    lines.extend(
        [
            "",
            "## Five-Arm Held-Out Scoreboard",
            "",
            "| Arm | Summed bits | Pooled mean bits/probe | Coupled minus arm (cam-macro, 95% cluster CI) |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    sums = receipt["summed_conditional_bits"]
    means = res["mean_bits_by_arm_pooled"]
    macro = res["macro_paired_differences_vs_coupled"]
    for r in ("coupled", "independent", "wrong_source", "destination_only", "path_only"):
        diff_cell = "reference"
        if r != "coupled":
            d = macro[f"coupled_minus_{r}"]
            diff_cell = f"`{d['cam_macro_mean_bits']:+.5f}` (`[{d['ci95'][0]:+.5f}, {d['ci95'][1]:+.5f}]`, n={d['n_cameras']})"
        mval = f"`{means[r]:.5f}`" if means[r] is not None else "n/a"
        lines.append(f"| `{r}` | `{sums[r]:.3f}` | {mval} | {diff_cell} |")

    lines.extend(
        [
            "",
            "## Per-Camera Support & Coupled Advantage",
            "",
            "| Camera | Supported / Transitions | Probes | `coupled` | `independent` | `wrong_source` | `destination_only` | `path_only` | Coupled births |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cam in sorted(res["camera_support"]):
        sup = res["camera_support"][cam]
        cm = res["per_camera_means"].get(cam, {}).get("mean_bits", {})
        births = res["births_declared_by_camera"].get(cam, {}).get("coupled", 0)
        lines.append(
            f"| `{cam}` | {sup['supported_transitions']}/{sup['transitions']} | {sup['probes']} | "
            f"{cm.get('coupled', float('nan')):.4f} | {cm.get('independent', float('nan')):.4f} | "
            f"{cm.get('wrong_source', float('nan')):.4f} | {cm.get('destination_only', float('nan')):.4f} | "
            f"{cm.get('path_only', float('nan')):.4f} | {births} |"
        )

    lines.extend(
        [
            "",
            "## Frame-`t` to Frame-`(t+1)` Transition Strata",
            "",
            "| Stratum | Probes | `coupled` | `independent` | `wrong_source` | `destination_only` | `path_only` |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, s in res["strata"].items():
        if s["n"] == 0:
            lines.append(f"| `{name}` | 0 | n/a | n/a | n/a | n/a | n/a |")
            continue
        mb = s["mean_bits"]
        lines.append(
            f"| `{name}` | {s['n']} | {mb['coupled']:.4f} | {mb['independent']:.4f} | {mb['wrong_source']:.4f} | {mb['destination_only']:.4f} | {mb['path_only']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Non-Exhaustive Positive-Track Overlap Diagnostic",
            "",
            f"> {res['proxy_positive_diagnostic']['note']}",
            "",
            "| Camera | Annotated tracks | Proposal span IoU>=0.10 | Coupled birth IoU>=0.10 | MOG2 box IoU>=0.10 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for c in res["proxy_positive_diagnostic"]["clips"]:
        lines.append(
            f"| `{c['camera']}` | {c['annotated_tracks']} | {c['matched_proposal_span_tracks']} | {c['matched_coupled_birth_tracks']} | {c['matched_mog2_tracks']} |"
        )

    if res.get("raw_runtime_profile"):
        lines.extend(
            [
                "",
                "## Raw Uncontended CPU Latency (`TransportNominator + TransportArm('coupled')`)",
                "",
                "| Resolution | Clip | Timed frames | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) | >33.33 ms miss rate |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for wh, r in sorted(res["raw_runtime_profile"].items()):
            lines.append(
                f"| `{wh}` | `{r['clip_id'].split('.')[-1]}` | {r['timed_frames']} | {r['p50_ms']:.3f} | {r['p95_ms']:.3f} | {r['p99_ms']:.3f} | {r['max_ms']:.3f} | {r['paced_30fps_miss_rate']:.4f} |"
            )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit-fold")
    f.add_argument("--frames", type=int, default=120)
    f.add_argument("--out", type=Path, default=OUT_DIR / "discovery_transport_fold2_fit.json")

    e = sub.add_parser("evaluate")
    e.add_argument("--tag", required=True)
    e.add_argument("--profile-runtime", action="store_true")
    e.add_argument("--out", type=Path, default=OUT_DIR / "discovery_transport_fold2_eval.json")
    e.add_argument("--md-out", type=Path, default=OUT_DIR / "DISCOVERY_TRANSPORT_RESULTS.md")
    args = parser.parse_args()

    if args.cmd == "fit-fold":
        res = fit_fold(FIT_CLIPS_FOLD2, args.frames, args.out)
        print(json.dumps(res, indent=2))
    else:
        _, index = _training_catalog()
        rt = None
        if args.profile_runtime:
            home = RUNS / args.tag
            protocol = json.loads((home / "protocol.json").read_text())
            # Include one train-catalog clip per frozen contract resolution for raw latency qualification.
            target_res = ("352x240", "1920x1072", "1920x1080", "1072x1920")
            prof_clips = []
            seen_wh: set[str] = set()
            preferred = [index[c] for c in FIT_CLIPS_FOLD2 if c in index] + [index[k] for k in sorted(index)]
            for c in preferred:
                wh = f"{c['native_wh'][0]}x{c['native_wh'][1]}"
                if wh in target_res and wh not in seen_wh:
                    seen_wh.add(wh)
                    prof_clips.append(c)
            rt = profile_runtime(prof_clips, protocol["params"], n_frames=120)
        res = evaluate_tag(args.tag, runtime_profile=rt)
        atomic_json(args.out, res)
        fit_path = OUT_DIR / "discovery_transport_fold2_fit.json"
        fit_summary = json.loads(fit_path.read_text()) if fit_path.is_file() else None
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(format_markdown_report(res, fit_summary=fit_summary))
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
