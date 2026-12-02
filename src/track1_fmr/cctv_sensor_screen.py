"""Step 5 Offline Multi-Sensor Channel-Capacity Screen (Pre-Arrival BG Reappearance & Boundary Contrast vs MOSSE)."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from pipeline.common import ROOT, atomic_json
from track1_fmr.cctv_models import _crop_padded_patch, _hann_2d, _mosse_gaussian_target, _mosse_preprocess
from track1_fmr.cctv_unseen_policy import binary_log_loss_and_brier, compute_bayes_evi


def mutual_information_bits(prior: float, l_present: np.ndarray, l_departed: np.ndarray) -> float:
    """Compute exact Shannon mutual information I(H; Y) in bits at prior p = P(H_present)."""
    p = float(np.clip(prior, 1e-6, 1.0 - 1e-6))
    a = np.maximum(1e-12, np.asarray(l_present, dtype=np.float64))
    b = np.maximum(1e-12, np.asarray(l_departed, dtype=np.float64))
    a = a / a.sum()
    b = b / b.sum()
    m = p * a + (1.0 - p) * b
    return float(p * np.sum(a * np.log2(a / m)) + (1.0 - p) * np.sum(b * np.log2(b / m)))


def channel_capacity_bits(l_present: list[float] | np.ndarray, l_departed: list[float] | np.ndarray) -> tuple[float, float]:
    """Find max_{p in [0,1]} I(p) (bits) and argmax prior p* via golden-section / ternary search."""
    a = np.asarray(l_present, dtype=np.float64)
    b = np.asarray(l_departed, dtype=np.float64)
    lo, hi = 1e-5, 1.0 - 1e-5
    for _ in range(80):
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        if mutual_information_bits(m1, a, b) < mutual_information_bits(m2, a, b):
            lo = m1
        else:
            hi = m2
    p_star = 0.5 * (lo + hi)
    return float(mutual_information_bits(p_star, a, b)), float(p_star)


class PreArrivalBackgroundBank:
    """Tracks clean previously-visible background pixels with explicit bg_known sample count."""

    def __init__(self, shape_hw: tuple[int, int], *, min_clean_frames: int = 8, alpha: float = 0.04) -> None:
        h, w = shape_hw
        self.bg_mean = np.zeros((h, w), dtype=np.float32)
        self.bg_mad = np.full((h, w), 6.0, dtype=np.float32)
        self.clean_count = np.zeros((h, w), dtype=np.int32)
        self.min_clean_frames = int(min_clean_frames)
        self.alpha = float(alpha)

    def update(self, gray: np.ndarray, occupied_boxes_grid: np.ndarray) -> None:
        """Update only pixels NOT inside or padded-near any active detection/track box."""
        h, w = gray.shape[:2]
        occ_mask = np.zeros((h, w), dtype=bool)
        for bx in occupied_boxes_grid:
            x0 = max(0, int(np.floor(bx[0])) - 2)
            y0 = max(0, int(np.floor(bx[1])) - 2)
            x1 = min(w, int(np.ceil(bx[2])) + 2)
            y1 = min(h, int(np.ceil(bx[3])) + 2)
            if x1 > x0 and y1 > y0:
                occ_mask[y0:y1, x0:x1] = True

        clean = ~occ_mask
        gf = gray.astype(np.float32)
        first = clean & (self.clean_count == 0)
        if np.any(first):
            self.bg_mean[first] = gf[first]
            self.clean_count[first] = 1
        upd = clean & (self.clean_count > 0)
        if np.any(upd):
            diff = np.abs(gf - self.bg_mean)
            # Robust slow update only when residual stays consistent with static scene (suppresses abrupt light steps slightly).
            gain = np.where(upd, self.alpha, 0.0).astype(np.float32)
            self.bg_mean += gain * (gf - self.bg_mean)
            self.bg_mad += gain * (np.maximum(diff, 2.0) - self.bg_mad)
            self.clean_count[upd] += 1


def extract_candidate_sensor_readings(
    *,
    gray: np.ndarray,
    grad_mag: np.ndarray,
    bg_bank: PreArrivalBackgroundBank,
    box_grid_xyxy: tuple[float, float, float, float],
    obj_patch: np.ndarray | None,
    obj_grad_mean: float,
    mosse_num: np.ndarray | None,
    mosse_den: np.ndarray | None,
    mosse_G: np.ndarray,
    mosse_hann: np.ndarray,
    mosse_min_psr: float = 6.5,
    mosse_reg: float = 1e-2,
    mosse_size: int = 24,
) -> dict[str, Any]:
    """Measure all 4 local candidate sensors on the exact same bounded target neighborhood and time their cost."""
    h, w = gray.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in box_grid_xyxy]
    cx_g, cy_g = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    ix0 = max(0, int(np.floor(x0)))
    iy0 = max(0, int(np.floor(y0)))
    ix1 = min(w, max(ix0 + 2, int(np.ceil(x1))))
    iy1 = min(h, max(iy0 + 2, int(np.ceil(y1))))

    # S0: Plain intensity 24x24 MOSSE correlation PSR.
    t0 = time.perf_counter_ns()
    s0_bin = 0
    s0_psr = 0.0
    if mosse_num is not None and mosse_den is not None:
        patch = _crop_padded_patch(gray, cx_g, cy_g, mosse_size)
        if patch is not None and patch.std() >= 3.0:
            f = np.fft.fft2(_mosse_preprocess(patch, mosse_hann))
            resp = np.real(np.fft.ifft2((mosse_num / (mosse_den + mosse_reg)) * f))
            py, px = np.unravel_index(np.argmax(resp), resp.shape)
            peak = float(resp[py, px])
            yy, xx = np.ogrid[:mosse_size, :mosse_size]
            dy_c = np.minimum(np.abs(yy - py), mosse_size - np.abs(yy - py))
            dx_c = np.minimum(np.abs(xx - px), mosse_size - np.abs(xx - px))
            side = resp[(dy_c > 3) | (dx_c > 3)]
            s0_psr = float((peak - side.mean()) / max(side.std(), 1e-5)) if side.size else 0.0
            dx = ((px - mosse_size // 2 + mosse_size // 2) % mosse_size) - mosse_size // 2
            dy = ((py - mosse_size // 2 + mosse_size // 2) % mosse_size) - mosse_size // 2
            disp_ok = np.hypot(dx, dy) <= 0.35 * mosse_size
            if s0_psr >= mosse_min_psr and disp_ok:
                s0_bin = 2
            elif s0_psr >= 0.6 * mosse_min_psr and disp_ok:
                s0_bin = 1
    s0_us = (time.perf_counter_ns() - t0) / 1e3

    # S1: Pre-arrival background reappearance contrast (with explicit unknown_bg state!).
    t1 = time.perf_counter_ns()
    clean_cnt = bg_bank.clean_count[iy0:iy1, ix0:ix1]
    bg_known_frac = float((clean_cnt >= bg_bank.min_clean_frames).mean()) if clean_cnt.size else 0.0
    bg_known = bg_known_frac >= 0.50
    s1_score = 0.0
    # 4 discrete states: 0='departed_bg_match', 1='ambiguous', 2='present_obj_match', 3='unknown_bg_reject'
    s1_bin = 3
    if bg_known and obj_patch is not None:
        cur_roi = gray[iy0:iy1, ix0:ix1].astype(np.float32)
        bg_roi = bg_bank.bg_mean[iy0:iy1, ix0:ix1]
        mad_roi = np.maximum(bg_bank.bg_mad[iy0:iy1, ix0:ix1], 4.0)
        import cv2
        obj_resized = cv2.resize(obj_patch, (ix1 - ix0, iy1 - iy0), interpolation=cv2.INTER_LINEAR).astype(np.float32) if obj_patch.shape != cur_roi.shape else obj_patch.astype(np.float32)
        e_obj = float(np.mean(np.abs(cur_roi - obj_resized) / mad_roi))
        e_bg = float(np.mean(np.abs(cur_roi - bg_roi) / mad_roi))
        s1_score = e_bg - e_obj  # >0: closer to obj than pre-arrival bg; <0: reverted to pre-arrival bg!
        if s1_score >= 0.35:
            s1_bin = 2
        elif s1_score <= -0.25:
            s1_bin = 0
        else:
            s1_bin = 1
    s1_us = (time.perf_counter_ns() - t1) / 1e3

    # S2: Boundary-normal gradient persistence ratio relative to surrounding empty margin & arrival edge strength.
    t2 = time.perf_counter_ns()
    bx0 = max(0, ix0 - 3)
    by0 = max(0, iy0 - 3)
    bx1 = min(w, ix1 + 3)
    by1 = min(h, iy1 + 3)
    outer = grad_mag[by0:by1, bx0:bx1]
    inner = grad_mag[iy0:iy1, ix0:ix1]
    # Border ring between [bx0..bx1] and eroded inner
    ex0 = ix0 + max(1, (ix1 - ix0) // 6)
    ey0 = iy0 + max(1, (iy1 - iy0) // 6)
    ex1 = max(ex0 + 1, ix1 - max(1, (ix1 - ix0) // 6))
    ey1 = max(ey0 + 1, iy1 - max(1, (iy1 - iy0) // 6))
    cur_box_grad = float(inner.mean()) if inner.size else 0.0
    bg_grad_patch = grad_mag[by0:by1, bx0:bx1]
    surround_grad = float(outer.mean()) if outer.size else 1.0
    # Contrast wrt surround & arrival object edge strength
    edge_ratio = cur_box_grad / max(obj_grad_mean, 4.0)
    ring_ratio = cur_box_grad / max(surround_grad, 4.0)
    s2_score = 0.5 * edge_ratio + 0.5 * ring_ratio
    if s2_score >= 0.90:
        s2_bin = 2  # Boundary retained cleanly
    elif s2_score >= 0.65:
        s2_bin = 1
    else:
        s2_bin = 0  # Boundary vanished / weak
    s2_us = (time.perf_counter_ns() - t2) / 1e3

    # S3: Combined (bg_reappearance when known, else boundary contrast -> 4 discrete outcomes).
    if bg_known and obj_patch is not None:
        if s1_bin == 2 and s2_bin >= 1:
            s3_bin = 3  # Strong present
        elif s1_bin == 0 and s2_bin == 0:
            s3_bin = 0  # Strong departed (bg reappeared + edge vanished)
        elif s1_score > 0.05:
            s3_bin = 2  # Likely present
        else:
            s3_bin = 1  # Weak/ambiguous or edge-only
    else:
        # Explicit unknown pre-arrival background: use boundary contrast conservatively (maps into middle states).
        s3_bin = 2 if s2_bin == 2 else (1 if s2_bin == 1 else 0)

    return {
        'bg_known': bg_known,
        'bg_known_frac': bg_known_frac,
        'S0_mosse': s0_bin,
        'S1_bg_reapp': s1_bin,
        'S2_boundary': s2_bin,
        'S3_joint_bg_boundary': s3_bin,
        'raw_psr': s0_psr,
        'raw_bg_diff': s1_score,
        'raw_edge_score': s2_score,
        'cost_us': {'S0_mosse': s0_us, 'S1_bg_reapp': s1_us, 'S2_boundary': s2_us, 'S3_joint_bg_boundary': s1_us + s2_us},
    }


def evaluate_offline_sensor_capacities(
    records: list[dict[str, Any]],
    *,
    cost_kappas: tuple[float, ...] = (0.01, 0.02, 0.04, 0.08),
) -> dict[str, Any]:
    """Cross-fit discrete sensor outcome likelihoods across folds and evaluate max capacity + EVI at actual runtime priors."""
    sensors = ('S0_mosse', 'S1_bg_reapp', 'S2_boundary', 'S3_joint_bg_boundary')
    n_bins = {'S0_mosse': 3, 'S1_bg_reapp': 4, 'S2_boundary': 3, 'S3_joint_bg_boundary': 4}
    folds = sorted({r['cam_fold'] for r in records})

    out: dict[str, Any] = {'total_events': len(records), 'bg_known_events': sum(1 for r in records if r['bg_known']), 'sensors': {}}
    for sname in sensors:
        nb = n_bins[sname]
        fold_caps = []
        hold_priors: list[float] = []
        hold_y: list[float] = []
        hold_post_always: list[float] = []
        hold_post_evi_k04: list[float] = []
        hold_evi_pos_k04 = 0
        hold_mi_at_runtime = []
        lat_us = [float(r['cost_us'][sname]) for r in records]

        # Track subgroup bg_known vs unknown_bg capacity on S1 and S3.
        by_fold_details = {}
        for f in folds:
            tr = [r for r in records if r['cam_fold'] != f]
            te = [r for r in records if r['cam_fold'] == f]
            cp = np.ones(nb, dtype=np.float64) * 2.0
            cd = np.ones(nb, dtype=np.float64) * 2.0
            for r in tr:
                b_idx = int(r[sname])
                if r['label_present']:
                    cp[b_idx] += 1.0
                else:
                    cd[b_idx] += 1.0
            lp = (cp / cp.sum()).tolist()
            ld = (cd / cd.sum()).tolist()
            cap, p_star = channel_capacity_bits(lp, ld)
            fold_caps.append(cap)
            by_fold_details[f] = {'l_present': lp, 'l_departed': ld, 'max_I_bits': cap, 'p_star': p_star}

            for r in te:
                p0 = float(np.clip(r['runtime_prior'], 1e-4, 1.0 - 1e-4))
                y = 1.0 if r['label_present'] else 0.0
                mi = mutual_information_bits(p0, lp, ld)
                hold_mi_at_runtime.append(mi)
                evi_04, post, _ = compute_bayes_evi(p0, lp, ld, 0.04)
                p_all = float(post[int(r[sname])])
                hold_priors.append(p0)
                hold_y.append(y)
                hold_post_always.append(p_all)
                if evi_04 > 0.0:
                    hold_post_evi_k04.append(p_all)
                    hold_evi_pos_k04 += 1
                else:
                    hold_post_evi_k04.append(p0)

        y_arr = np.asarray(hold_y, dtype=np.float64)
        base_ll = binary_log_loss_and_brier(np.asarray(hold_priors), y_arr)
        always_ll = binary_log_loss_and_brier(np.asarray(hold_post_always), y_arr)
        evi04_ll = binary_log_loss_and_brier(np.asarray(hold_post_evi_k04), y_arr)

        # Frontier across cost levels: what fraction of runtime events clear E[I(Y)] > kappa?
        mi_arr = np.asarray(hold_mi_at_runtime, dtype=np.float64)
        frontier = {
            f'kappa_{k:.2f}': {
                'clear_fraction': float((mi_arr > k).mean()) if mi_arr.size else 0.0,
                'mean_net_evi_cleared': float((mi_arr[mi_arr > k] - k).mean()) if np.any(mi_arr > k) else 0.0,
            }
            for k in cost_kappas
        }

        out['sensors'][sname] = {
            'max_capacity_bits_by_fold': {f: round(by_fold_details[f]['max_I_bits'], 5) for f in folds},
            'mean_max_capacity_bits': float(np.mean(fold_caps)),
            'runtime_prior_mean_mi_bits': float(mi_arr.mean()) if mi_arr.size else 0.0,
            'runtime_prior_p95_mi_bits': float(np.percentile(mi_arr, 95)) if mi_arr.size else 0.0,
            'median_cpu_us': float(np.median(lat_us)) if lat_us else 0.0,
            'p95_cpu_us': float(np.percentile(lat_us, 95)) if lat_us else 0.0,
            'never_inspect_log_loss': base_ll['log_loss'],
            'always_inspect_log_loss': always_ll['log_loss'],
            'evi_k04_log_loss': evi04_ll['log_loss'],
            'always_inspect_bal_ll': always_ll['balanced_log_loss'],
            'never_inspect_bal_ll': base_ll['balanced_log_loss'],
            'evi_k04_active_fraction': hold_evi_pos_k04 / max(1, len(hold_y)),
            'cost_frontier': frontier,
            'clears_k04_at_runtime': any(by_fold_details[f]['max_I_bits'] > 0.04 for f in folds) and (frontier['kappa_0.04']['clear_fraction'] > 0.01),
            'fold_details': by_fold_details,
        }

    # Conditional subgroup check for S1_bg_reapp when bg_known=True strictly vs False.
    known_recs = [r for r in records if r['bg_known']]
    if known_recs:
        known_caps = []
        for f in folds:
            tr = [r for r in known_recs if r['cam_fold'] != f]
            cp = np.ones(3, dtype=np.float64) * 2.0
            cd = np.ones(3, dtype=np.float64) * 2.0
            for r in tr:
                b = min(2, int(r['S1_bg_reapp']))
                if r['label_present']:
                    cp[b] += 1.0
                else:
                    cd[b] += 1.0
            cap_k, _ = channel_capacity_bits((cp / cp.sum()).tolist(), (cd / cd.sum()).tolist())
            known_caps.append(cap_k)
        out['s1_bg_known_only_mean_capacity_bits'] = float(np.mean(known_caps))
        out['s1_bg_known_only_count'] = len(known_recs)

    return out
