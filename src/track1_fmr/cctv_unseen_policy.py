"""Phase C (Experiment 2): Velocity-Preserving CV Verifier and Information-Guided (EVI) Policy."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from track1_fmr.cctv_models import (
    _crop_padded_patch,
    _hann_2d,
    _mosse_gaussian_target,
    _mosse_preprocess,
)
from track1_fmr.cctv_runner import FrameOutput, _box_iou_matrix, _clip_box_xyxy, _empty_tracks
from track1_fmr.foveal_lens import entropy, expected_value

POLICIES = ('evi_foveal', 'uncertainty_only', 'recency', 'periodic', 'random')


@dataclass
class _BayesTrack:
    track_id: int
    last_time: float
    last_det_time: float
    mean: np.ndarray        # [cx, cy, vx, vy]
    covariance: np.ndarray  # 4x4
    wh: tuple[float, float]
    observed_count: int
    unverified_coast_s: float
    p_present: float
    status: str
    support_source: str     # 'detector', 'mosse_verified', 'coast'
    last_checked_time: float = -1e9
    last_evi: float = 0.0
    mosse_num: np.ndarray | None = None
    mosse_den: np.ndarray | None = None
    _last_psr: float = 0.0
    _last_y_bin: int = -1


def default_likelihood_config() -> dict[str, Any]:
    """Conservative initial Bayesian observation model before per-fold calibration."""
    # Outcome bins Y: 0='miss_blank' (PSR < 0.6*thr), 1='weak_cue', 2='strong_lock' (PSR >= thr & disp ok)
    return {
        'l_present': [0.22, 0.28, 0.50],
        'l_departed': [0.76, 0.19, 0.05],
        'hazard_per_s': 0.55,
        'p_det_confirmed': 0.92,
        'p_exit_thresh': 0.12,
        'cost_kappa': 0.08,
    }


def compute_bayes_evi(
    prior: float,
    l_present: np.ndarray | list[float],
    l_departed: np.ndarray | list[float],
    cost: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact Bayesian outcome marginals & posteriors paired with foveal_lens.expected_value."""
    p0 = float(np.clip(prior, 1e-4, 1.0 - 1e-4))
    lp = np.asarray(l_present, dtype=np.float64)
    ld = np.asarray(l_departed, dtype=np.float64)
    lp = lp / max(float(lp.sum()), 1e-12)
    ld = ld / max(float(ld.sum()), 1e-12)
    weights = p0 * lp + (1.0 - p0) * ld
    weights = weights / max(float(weights.sum()), 1e-12)
    posteriors = np.clip((p0 * lp) / np.maximum(weights, 1e-12), 1e-6, 1.0 - 1e-6)
    # Enforce exact prior preservation within floating tolerance before calling expected_value.
    weights_norm = weights
    prior_exact = float(np.dot(posteriors, weights_norm))
    evi = expected_value(prior_exact, posteriors, weights_norm, float(max(0.0, cost)))
    return float(evi), posteriors, weights_norm


def fit_fold_policy_config(
    samples: list[dict[str, Any]],
    *,
    cost_kappas: tuple[float, ...] = (0.04, 0.08, 0.14),
    hazards: tuple[float, ...] = (0.35, 0.55, 0.85),
    exit_thresholds: tuple[float, ...] = (0.08, 0.15, 0.25),
) -> dict[str, Any]:
    """Fit discrete MOSSE outcome likelihoods, hazard, exit threshold, and EVI cost STRICTLY on train-fold samples."""
    if not samples:
        return default_likelihood_config()

    # Empirical Laplace-smoothed (alpha=2.0) class-conditional counts for Y in {0, 1, 2}.
    cnt_p = np.full(3, 2.0, dtype=np.float64)
    cnt_d = np.full(3, 2.0, dtype=np.float64)
    for s in samples:
        y = int(s['y_bin'])
        if s['label_present']:
            cnt_p[y] += 1.0
        else:
            cnt_d[y] += 1.0

    l_present = (cnt_p / cnt_p.sum()).tolist()
    l_departed = (cnt_d / cnt_d.sum()).tolist()
    lp_arr = np.asarray(l_present, dtype=np.float64)
    ld_arr = np.asarray(l_departed, dtype=np.float64)

    # Calibrate hazard, cost_kappa, and exit_thresh on training fold using balanced log-loss utility.
    best_loss = float('inf')
    best_tuple = (0.55, 0.08, 0.12)
    sub = samples[::2] if len(samples) > 4000 else samples
    w_pos = sum(1 for s in sub if s['label_present'])
    w_neg = max(1, len(sub) - w_pos)
    pos_weight = float(w_neg) / max(1.0, float(w_pos))

    for haz in hazards:
        for kap in cost_kappas:
            for ex_t in exit_thresholds:
                losses = []
                for s in sub:
                    dt_gap = float(s['gap_age_s'])
                    p0 = float(np.clip(0.92 * np.exp(-haz * max(0.0, dt_gap - 1.0 / 30.0)), 1e-3, 0.99))
                    evi, post, _ = compute_bayes_evi(p0, lp_arr, ld_arr, kap)
                    p_post = float(post[int(s['y_bin'])]) if evi > 0 else float(p0)
                    p_clip = float(np.clip(p_post, 1e-4, 1.0 - 1e-4))
                    y_true = 1.0 if s['label_present'] else 0.0
                    bce = -(y_true * np.log(p_clip) + (1.0 - y_true) * np.log(1.0 - p_clip))
                    # Small penalty on false persistence below exit_thresh mismatch
                    if (not s['label_present']) and p_clip >= ex_t:
                        bce += 0.05
                    losses.append(bce * (pos_weight if y_true > 0.5 else 1.0))
                score = float(np.mean(losses))
                if score < best_loss:
                    best_loss = score
                    best_tuple = (float(haz), float(kap), float(ex_t))

    return {
        'l_present': [float(v) for v in l_present],
        'l_departed': [float(v) for v in l_departed],
        'hazard_per_s': best_tuple[0],
        'p_det_confirmed': 0.92,
        'p_exit_thresh': best_tuple[2],
        'cost_kappa': best_tuple[1],
        'calib_n_present': int(cnt_p.sum() - 6.0),
        'calib_n_departed': int(cnt_d.sum() - 6.0),
    }


class BayesianPolicyTracker:
    """Velocity-preserving 4D CV-Kalman + Bayesian H_present persistence tracker with pluggable inspection policy.

    All five policy arms share IDENTICAL dynamics, MOSSE verifier, Bayes posterior update, and budget caps,
    differing strictly in how bounded patch-check slots are scheduled on unmatched confirmed tracks.
    """

    def __init__(
        self,
        policy: str = 'evi_foveal',
        *,
        policy_config: dict[str, Any] | None = None,
        iou_threshold: float = 0.10,
        min_confirmed_hits: int = 3,
        tentative_max_misses_s: float = 0.10,
        max_coast_s: float = 5.0,
        max_tracks: int = 40,
        max_active_patches: int = 2,
        max_search_pixels: int = 1152,  # 2 x 24x24 MOSSE patches
        q_acc: float = 1200.0,
        r_frac: float = 0.12,
        r_floor: float = 9.0,
        v_init_std: float = 80.0,
        mosse_size: int = 24,
        mosse_min_psr: float = 6.5,
        mosse_lr: float = 0.08,
        mosse_reg: float = 1e-2,
        seed: int = 20261201,
    ) -> None:
        if policy not in POLICIES:
            raise ValueError(f'Unsupported policy: {policy}')
        self.policy = policy
        cfg = policy_config or default_likelihood_config()
        self.l_present = np.asarray(cfg['l_present'], dtype=np.float64)
        self.l_departed = np.asarray(cfg['l_departed'], dtype=np.float64)
        self.hazard_per_s = float(cfg['hazard_per_s'])
        self.p_det_confirmed = float(cfg['p_det_confirmed'])
        self.p_exit_thresh = float(cfg['p_exit_thresh'])
        self.cost_kappa = float(cfg['cost_kappa'])

        self.iou_threshold = float(iou_threshold)
        self.min_confirmed_hits = int(min_confirmed_hits)
        self.tentative_max_misses_s = float(tentative_max_misses_s)
        self.max_coast_s = float(max_coast_s)
        self.max_tracks = int(max_tracks)
        self.max_active_patches = int(max_active_patches)
        self.max_search_pixels = int(max_search_pixels)
        self.q_acc = float(q_acc)
        self.r_frac = float(r_frac)
        self.r_floor = float(r_floor)
        self.v_init_std = float(v_init_std)
        self.mosse_size = int(mosse_size)
        self.mosse_min_psr = float(mosse_min_psr)
        self.mosse_lr = float(mosse_lr)
        self.mosse_reg = float(mosse_reg)
        self.seed = int(seed)
        self._mosse_G = _mosse_gaussian_target(self.mosse_size, sigma=2.0)
        self._mosse_hann = _hann_2d(self.mosse_size)
        self.name = f'{self.policy}_k{self.max_active_patches}'
        self.reset()

    def reset(self) -> None:
        self._tracks: dict[int, _BayesTrack] = {}
        self._next_id = 0
        self._last_time: float | None = None
        self._rr_cursor = 0
        self._rng = np.random.default_rng(self.seed)
        self.last_telemetry: dict[str, Any] = {}

    def _cache_mosse(self, trk: _BayesTrack, gray: np.ndarray, native_wh: tuple[int, int]) -> None:
        if gray is None:
            return
        gh, gw = gray.shape[:2]
        nw, nh = native_wh
        cx_g = trk.mean[0] * gw / float(nw)
        cy_g = trk.mean[1] * gh / float(nh)
        patch = _crop_padded_patch(gray, cx_g, cy_g, self.mosse_size)
        if patch is not None and patch.std() >= 4.0:
            f = np.fft.fft2(_mosse_preprocess(patch, self._mosse_hann))
            trk.mosse_num = self._mosse_G * np.conj(f)
            trk.mosse_den = f * np.conj(f) + self.mosse_reg

    def _inspect_mosse(
        self, trk: _BayesTrack, pred_mean: np.ndarray, gray: np.ndarray, native_wh: tuple[int, int], remaining_px: int,
    ) -> tuple[int, float, float, float, int]:
        """Run bounded MOSSE inspection; returns (y_bin, cx, cy, psr, used_px)."""
        s = self.mosse_size
        cost_px = s * s
        if trk.mosse_num is None or trk.mosse_den is None or cost_px > remaining_px:
            return 0, 0.0, 0.0, 0.0, 0
        gh, gw = gray.shape[:2]
        nw, nh = native_wh
        cx_g = pred_mean[0] * gw / float(nw)
        cy_g = pred_mean[1] * gh / float(nh)
        patch = _crop_padded_patch(gray, cx_g, cy_g, s)
        if patch is None or patch.std() < 3.0:
            return 0, 0.0, 0.0, 0.0, cost_px
        f = np.fft.fft2(_mosse_preprocess(patch, self._mosse_hann))
        filt = trk.mosse_num / (trk.mosse_den + self.mosse_reg)
        resp = np.real(np.fft.ifft2(filt * f))
        py, px = np.unravel_index(np.argmax(resp), resp.shape)
        peak = float(resp[py, px])
        yy, xx = np.ogrid[:s, :s]
        dy_c = np.minimum(np.abs(yy - py), s - np.abs(yy - py))
        dx_c = np.minimum(np.abs(xx - px), s - np.abs(xx - px))
        sidelobes = resp[(dy_c > 3) | (dx_c > 3)]
        psr = float((peak - sidelobes.mean()) / max(sidelobes.std(), 1e-5)) if sidelobes.size else 0.0
        if not np.isfinite(psr):
            psr = 0.0
        dx = ((px - s // 2 + s // 2) % s) - s // 2
        dy = ((py - s // 2 + s // 2) % s) - s // 2
        disp_ok = np.hypot(dx, dy) <= 0.35 * s
        if psr >= self.mosse_min_psr and disp_ok:
            new_cx_g = cx_g + dx
            new_cy_g = cy_g + dy
            new_cx = float(new_cx_g * nw / float(gw))
            new_cy = float(new_cy_g * nh / float(gh))
            aligned = _crop_padded_patch(gray, new_cx_g, new_cy_g, s)
            if aligned is not None and psr >= self.mosse_min_psr + 1.0:
                fa = np.fft.fft2(_mosse_preprocess(aligned, self._mosse_hann))
                trk.mosse_num = (1.0 - self.mosse_lr) * trk.mosse_num + self.mosse_lr * (self._mosse_G * np.conj(fa))
                trk.mosse_den = (1.0 - self.mosse_lr) * trk.mosse_den + self.mosse_lr * (fa * np.conj(fa))
            return 2, new_cx, new_cy, psr, cost_px
        if psr >= 0.6 * self.mosse_min_psr and disp_ok:
            return 1, float(pred_mean[0]), float(pred_mean[1]), psr, cost_px
        return 0, 0.0, 0.0, psr, cost_px

    def _kalman_condition_4d(
        self, mp: np.ndarray, cp: np.ndarray, z: np.ndarray, r_mat: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        h_mat = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64)
        gain = np.linalg.solve(h_mat @ cp @ h_mat.T + r_mat, h_mat @ cp).T
        mu = mp + gain @ (z - h_mat @ mp)
        a = np.eye(4) - gain @ h_mat
        cu = a @ cp @ a.T + gain @ r_mat @ gain.T
        return mu, 0.5 * (cu + cu.T)

    def _select_inspection_indices(
        self,
        eligible: list[int],
        track_ids_cur: list[int],
        priors_by_tid: dict[int, float],
        patch_cost_units: float,
    ) -> tuple[list[int], dict[int, float], int]:
        if not eligible:
            return [], {}, 0

        evis: dict[int, float] = {}
        abstained = 0
        if self.policy == 'evi_foveal':
            scored = []
            for idx in eligible:
                tid = track_ids_cur[idx]
                p0 = priors_by_tid[tid]
                evi, _, _ = compute_bayes_evi(p0, self.l_present, self.l_departed, patch_cost_units)
                evis[tid] = evi
                if evi > 0.0:
                    scored.append((evi, -tid, idx))
                else:
                    abstained += 1
            scored.sort(reverse=True)
            chosen = [idx for _, _, idx in scored[:self.max_active_patches]]
            return chosen, evis, abstained

        if self.policy == 'uncertainty_only':
            ranked = sorted(
                eligible,
                key=lambda idx: (-entropy(float(np.clip(priors_by_tid[track_ids_cur[idx]], 1e-4, 1.0 - 1e-4))), track_ids_cur[idx]),
            )
            return ranked[:self.max_active_patches], evis, 0

        if self.policy == 'recency':
            ranked = sorted(
                eligible,
                key=lambda idx: (-self._tracks[track_ids_cur[idx]].last_det_time, track_ids_cur[idx]),
            )
            return ranked[:self.max_active_patches], evis, 0

        if self.policy == 'periodic':
            ordered = sorted(eligible, key=lambda idx: track_ids_cur[idx])
            start = self._rr_cursor % len(ordered)
            rotated = ordered[start:] + ordered[:start]
            chosen = rotated[:self.max_active_patches]
            self._rr_cursor = (self._rr_cursor + max(1, len(chosen))) % len(ordered)
            return chosen, evis, 0

        # 'random'
        perm = self._rng.permutation(len(eligible))
        chosen = [eligible[int(i)] for i in perm[:self.max_active_patches]]
        return chosen, evis, 0

    def step_with_gray(
        self,
        obs_boxes_xyxy: list[list[float]],
        time_seconds: float,
        native_wh: tuple[int, int],
        gray: np.ndarray | None = None,
    ) -> FrameOutput:
        t_start = time.perf_counter_ns()
        w, h = int(native_wh[0]), int(native_wh[1])
        t = float(time_seconds)
        if not np.isfinite(t) or (self._last_time is not None and t <= self._last_time):
            raise ValueError(f'Strictly increasing time_seconds required ({t} after {self._last_time})')
        dt_global = 0.0 if self._last_time is None else t - self._last_time
        self._last_time = t

        obs_arr = np.asarray(obs_boxes_xyxy, dtype=np.float64).reshape(-1, 4) if obs_boxes_xyxy else np.zeros((0, 4), dtype=np.float64)
        track_ids_cur = list(self._tracks)
        pred_means: dict[int, np.ndarray] = {}
        pred_covs: dict[int, np.ndarray] = {}
        pred_boxes = np.zeros((len(track_ids_cur), 4), dtype=np.float64)

        eye = np.eye(2, dtype=np.float64)
        for idx, tid in enumerate(track_ids_cur):
            trk = self._tracks[tid]
            dt = t - trk.last_time
            f = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
            q = self.q_acc * np.block([[dt**3 / 3 * eye, dt**2 / 2 * eye], [dt**2 / 2 * eye, dt * eye]])
            mp = f @ trk.mean
            cp = 0.5 * (f @ trk.covariance @ f.T + q + (f @ trk.covariance @ f.T + q).T)
            pred_means[tid] = mp
            pred_covs[tid] = cp
            tw, th = trk.wh
            pred_boxes[idx] = [mp[0] - 0.5 * tw, mp[1] - 0.5 * th, mp[0] + 0.5 * tw, mp[1] + 0.5 * th]

        assigned: dict[int, int] = {}
        used_obs: set[int] = set()
        if len(track_ids_cur) and len(obs_arr):
            ious = _box_iou_matrix(pred_boxes, obs_arr)
            cost_mat = np.where(ious >= self.iou_threshold, 1.0 - ious, 1e6)
            rows, cols = linear_sum_assignment(cost_mat)
            for r, c in zip(rows, cols):
                if cost_mat[r, c] < 1e6 and ious[r, c] >= self.iou_threshold:
                    assigned[r] = c
                    used_obs.add(c)

        # Compute causal survival prior for unmatched confirmed tracks before inspection policy runs.
        eligible_inspect: list[int] = []
        priors_by_tid: dict[int, float] = {}
        for idx, tid in enumerate(track_ids_cur):
            if idx in assigned:
                continue
            trk = self._tracks[tid]
            if trk.observed_count >= self.min_confirmed_hits:
                p0 = float(np.clip(trk.p_present * np.exp(-self.hazard_per_s * max(0.0, dt_global)), 1e-4, 1.0 - 1e-4))
                priors_by_tid[tid] = p0
                if (t - trk.last_det_time) <= self.max_coast_s and trk.mosse_num is not None:
                    eligible_inspect.append(idx)

        patch_cost_units = self.cost_kappa * ((self.mosse_size * self.mosse_size) / 576.0)
        chosen_indices, evi_scores, abstained_count = self._select_inspection_indices(
            eligible_inspect, track_ids_cur, priors_by_tid, patch_cost_units,
        )
        chosen_set = set(chosen_indices)

        new_tracks: dict[int, _BayesTrack] = {}
        remaining_px = self.max_search_pixels
        patches_checked = 0
        verified_count = 0
        expired_count = 0

        for idx, tid in enumerate(track_ids_cur):
            trk = self._tracks[tid]
            mp = pred_means[tid]
            cp = pred_covs[tid]

            if idx in assigned:
                box = obs_arr[assigned[idx]]
                ow, oh = float(box[2] - box[0]), float(box[3] - box[1])
                z = np.array([0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])], dtype=np.float64)
                r_mat = np.diag([(self.r_frac * ow) ** 2 + self.r_floor, (self.r_frac * oh) ** 2 + self.r_floor])
                mu, cu = self._kalman_condition_4d(mp, cp, z, r_mat)
                hits = trk.observed_count + 1
                p_pres = self.p_det_confirmed if hits >= self.min_confirmed_hits else 0.72
                updated = _BayesTrack(
                    tid, t, t, mu, cu, (ow, oh), hits, 0.0, p_pres, 'OBSERVED', 'detector',
                    mosse_num=trk.mosse_num, mosse_den=trk.mosse_den,
                )
                if updated.observed_count >= self.min_confirmed_hits and gray is not None:
                    self._cache_mosse(updated, gray, (w, h))
                new_tracks[tid] = updated
                continue

            age_since_det = t - trk.last_det_time
            if trk.observed_count < self.min_confirmed_hits:
                if age_since_det <= self.tentative_max_misses_s:
                    new_tracks[tid] = _BayesTrack(
                        tid, t, trk.last_det_time, mp, cp, trk.wh, trk.observed_count,
                        trk.unverified_coast_s + dt_global, trk.p_present * 0.85, 'PREDICTED', 'coast',
                    )
                else:
                    expired_count += 1
                continue

            if age_since_det > self.max_coast_s:
                expired_count += 1
                continue

            p0 = priors_by_tid.get(tid, float(np.clip(trk.p_present * np.exp(-self.hazard_per_s * dt_global), 1e-4, 1.0 - 1e-4)))
            p_post = p0
            y_bin = -1
            used_px = 0
            verified = False
            vx, vy, psr = 0.0, 0.0, 0.0

            if gray is not None and idx in chosen_set:
                y_bin, vx, vy, psr, used_px = self._inspect_mosse(trk, mp, gray, (w, h), remaining_px)
                if used_px > 0:
                    patches_checked += 1
                    remaining_px -= used_px
                    _, posteriors, _ = compute_bayes_evi(p0, self.l_present, self.l_departed, patch_cost_units)
                    p_post = float(posteriors[y_bin])
                    verified = (y_bin == 2)

            if verified:
                verified_count += 1
                z = np.array([vx, vy], dtype=np.float64)
                r_mat = np.diag([self.r_floor * 2.5, self.r_floor * 2.5])
                mu, cu = self._kalman_condition_4d(mp, cp, z, r_mat)
                new_tracks[tid] = _BayesTrack(
                    tid, t, trk.last_det_time, mu, cu, trk.wh, trk.observed_count,
                    0.0, p_post, 'OBSERVED', 'mosse_verified',
                    last_checked_time=t, last_evi=evi_scores.get(tid, 0.0),
                    mosse_num=trk.mosse_num, mosse_den=trk.mosse_den, _last_psr=psr, _last_y_bin=y_bin,
                )
            elif p_post >= self.p_exit_thresh:
                new_tracks[tid] = _BayesTrack(
                    tid, t, trk.last_det_time, mp, cp, trk.wh, trk.observed_count,
                    trk.unverified_coast_s + dt_global, p_post, 'PREDICTED', 'coast',
                    last_checked_time=(t if used_px > 0 else trk.last_checked_time),
                    last_evi=evi_scores.get(tid, 0.0),
                    mosse_num=trk.mosse_num, mosse_den=trk.mosse_den, _last_psr=psr,
                    _last_y_bin=(y_bin if used_px > 0 else -1),
                )
            else:
                expired_count += 1

        for j, box in enumerate(obs_arr):
            if j in used_obs or len(new_tracks) >= self.max_tracks:
                continue
            ow, oh = float(box[2] - box[0]), float(box[3] - box[1])
            cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
            mu0 = np.array([cx, cy, 0.0, 0.0], dtype=np.float64)
            v_var = self.v_init_std ** 2
            c0 = np.diag([max((0.5 * ow) ** 2, self.r_floor), max((0.5 * oh) ** 2, self.r_floor), v_var, v_var])
            tid = self._next_id
            self._next_id += 1
            new_tracks[tid] = _BayesTrack(tid, t, t, mu0, c0, (ow, oh), 1, 0.0, 0.65, 'OBSERVED', 'detector')

        self._tracks = new_tracks
        t_ids, t_status, t_boxes, t_means, t_covs = _empty_tracks()
        t_sources: list[str] = []
        t_probs: list[float] = []
        for tid in sorted(self._tracks):
            trk = self._tracks[tid]
            tw, th = trk.wh
            raw_box = np.array([
                trk.mean[0] - 0.5 * tw, trk.mean[1] - 0.5 * th,
                trk.mean[0] + 0.5 * tw, trk.mean[1] + 0.5 * th,
            ], dtype=np.float64)
            clipped = _clip_box_xyxy(raw_box, (w, h))
            if clipped is None:
                continue
            t_ids.append(int(tid))
            t_status.append(trk.status)
            t_sources.append(trk.support_source)
            t_probs.append(float(trk.p_present))
            t_boxes.append(clipped.tolist())
            t_means.append(trk.mean.tolist())
            t_covs.append(trk.covariance.reshape(16).tolist())

        self.last_telemetry = {
            'patches_checked': patches_checked,
            'search_pixels_used': self.max_search_pixels - remaining_px,
            'verified_count': verified_count,
            'expired_count': expired_count,
            'abstained_count': abstained_count,
            'eligible_unmatched': len(eligible_inspect),
            'track_p_present': t_probs,
            'evi_scores': dict(evi_scores),
        }
        elapsed = (time.perf_counter_ns() - t_start) / 1e6
        return FrameOutput(
            native_wh=(w, h),
            time_seconds=t,
            obs_boxes_xyxy=[list(map(float, b)) for b in obs_boxes_xyxy],
            obs_scores=[1.0] * len(obs_boxes_xyxy),
            track_ids=t_ids,
            track_status=t_status,
            track_boxes_xyxy=t_boxes,
            track_means_px=t_means,
            track_covs_px=t_covs,
            preprocess_ms=0.0,
            model_ms=elapsed,
            emit_ms=0.0,
            total_ms=elapsed,
            track_support_source=t_sources,
        )


class DetectorBayesComposite:
    """Shared causal detector + BayesianPolicyTracker composite matching DetectorTrackerComposite API."""

    def __init__(self, detector: Any, tracker: BayesianPolicyTracker, name: str | None = None) -> None:
        self.detector = detector
        self.tracker = tracker
        self.name = name or f'{getattr(detector, "name", "det")}_{tracker.name}'

    def reset(self) -> None:
        self.detector.reset()
        self.tracker.reset()

    def step(self, rgb: np.ndarray, time_seconds: float) -> FrameOutput:
        det_out, gray = self.detector.step_with_gray(rgb, time_seconds)
        trk_out = self.tracker.step_with_gray(det_out.obs_boxes_xyxy, time_seconds, det_out.native_wh, gray)
        return FrameOutput(
            native_wh=det_out.native_wh,
            time_seconds=det_out.time_seconds,
            obs_boxes_xyxy=det_out.obs_boxes_xyxy,
            obs_scores=det_out.obs_scores,
            track_ids=trk_out.track_ids,
            track_status=trk_out.track_status,
            track_boxes_xyxy=trk_out.track_boxes_xyxy,
            track_means_px=trk_out.track_means_px,
            track_covs_px=trk_out.track_covs_px,
            preprocess_ms=det_out.preprocess_ms,
            model_ms=det_out.model_ms + trk_out.model_ms,
            emit_ms=det_out.emit_ms + trk_out.emit_ms,
            total_ms=det_out.total_ms + trk_out.total_ms,
            track_support_source=list(trk_out.track_support_source),
        )


def build_phase_c_candidate(
    policy: str,
    *,
    detector_name: str = 'pyr_mog2_640',
    max_active_patches: int = 1,
    policy_config: dict[str, Any] | None = None,
) -> DetectorBayesComposite:
    """Single shared Phase C candidate factory for accuracy and latency benchmarking."""
    from track1_fmr.cctv_models import PyramidMOG2Detector
    from track1_fmr.cctv_runner import MotionDetectorModel

    if detector_name == 'pyr_mog2_640':
        det: Any = PyramidMOG2Detector(640)
    elif detector_name == 'mog2_640':
        det = MotionDetectorModel('mog2', 640)
    else:
        raise ValueError(f'Unsupported detector_name: {detector_name}')

    trk = BayesianPolicyTracker(
        policy=policy,
        policy_config=policy_config,
        max_active_patches=int(max_active_patches),
        max_search_pixels=int(max_active_patches) * 576,
    )
    return DetectorBayesComposite(det, trk, name=f'{detector_name}_{policy}_k{max_active_patches}')


def binary_log_loss_and_brier(probs: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Compute unweighted log loss, class-balanced log loss, Brier score, and 10-bin ECE."""
    if len(probs) == 0:
        return {
            'count': 0, 'n_pos': 0, 'n_neg': 0,
            'log_loss': None, 'balanced_log_loss': None, 'brier': None, 'ece10': None,
        }
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    y = np.asarray(labels, dtype=np.float64)
    bce = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    brier = (p - y) ** 2
    n_pos = int((y > 0.5).sum())
    n_neg = int(len(y) - n_pos)
    if n_pos > 0 and n_neg > 0:
        bal_bce = 0.5 * (float(bce[y > 0.5].mean()) + float(bce[y <= 0.5].mean()))
    else:
        bal_bce = float(bce.mean())

    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (p >= b0) & (p <= b1 if b1 == 1.0 else p < b1)
        if np.any(mask):
            ece += (float(mask.sum()) / float(len(p))) * abs(float(y[mask].mean()) - float(p[mask].mean()))

    return {
        'count': int(len(y)),
        'n_pos': n_pos,
        'n_neg': n_neg,
        'log_loss': float(bce.mean()),
        'balanced_log_loss': float(bal_bce),
        'brier': float(brier.mean()),
        'ece10': float(ece),
    }


def render_policy_report(result: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Write Markdown & JSON Phase C policy experiment report."""
    from pipeline.common import atomic_json

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / 'result.json'
    md_path = out_dir / 'UNSEEN_POLICY_RESULTS.md'
    atomic_json(res_path, result)

    budgets = result['budgets']
    lat = result.get('e2e_latency', {})
    verdict = result.get('phase_c_verdict', {})
    calib = result.get('fold_calibration', {})

    lines = [
        '# Track 1 Phase C (Experiment 2): Information-Guided Measurement Policy Results (`PyrMOG2(640) + 4D CV-MOSSE`)',
        '',
        'Held-out camera-disjoint fold comparison (`fit_clips`) + uncontended E2E latency (`next_exp_v1` consumer contract). Validation (`22` clips), locked test (`23` clips), and external datasets remain untouched.',
        '',
        '## Verdict & Per-Fold Calibrated Likelihoods',
        '',
        f"- **Phase C Verdict:** `{verdict.get('decision', 'unknown')}` ({verdict.get('summary', '')})",
        '- **Per-fold class-conditional MOSSE likelihoods (`P(Y in {miss, weak, strong} | H)` fit strictly on held-in train cameras):**',
    ]
    for f, fc in sorted(calib.items()):
        lp = [round(x, 3) for x in fc['l_present']]
        ld = [round(x, 3) for x in fc['l_departed']]
        lines.append(
            f"  - `{f}`: `L_present={lp}`, `L_departed={ld}`, `hazard={fc['hazard_per_s']}/s`, "
            f"`kappa={fc['cost_kappa']}`, `p_exit={fc['p_exit_thresh']}` "
            f"(n_pos={fc.get('calib_n_present', 0)}, n_neg={fc.get('calib_n_departed', 0)})"
        )

    for bkey, bres in sorted(budgets.items()):
        lines.extend([
            '',
            f'## Equal Budget `{bkey}` (`max_active_patches={bres["max_active_patches"]}`, `max_search_pixels={bres["max_search_pixels"]}`)',
            '',
            '| Policy | Episode LogLoss | Bal LogLoss | Brier | ECE | Mean Post-Exit Alive (s) | Cam-Macro IoU50 | Missed 1–5s Rec50 | Patch Checks/100f | Abstained/100f |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
        ])
        for pol in POLICIES:
            p = bres['policies'][pol]
            ep = p['fixed_episode_calibration']
            ex = p['verified_exit_persistence']
            tr = p['tracking_accuracy']
            us = p['usage']
            ll_s = f"{ep['log_loss']:.4f}" if ep['log_loss'] is not None else 'n/a'
            bl_s = f"{ep['balanced_log_loss']:.4f}" if ep['balanced_log_loss'] is not None else 'n/a'
            br_s = f"{ep['brier']:.4f}" if ep['brier'] is not None else 'n/a'
            ec_s = f"{ep['ece10']:.4f}" if ep['ece10'] is not None else 'n/a'
            ex_s = f"{ex['mean_false_alive_s']:.3f}s" if ex['mean_false_alive_s'] is not None else 'n/a'
            r15 = f"{tr['missed_det_1_to_5s_recall50'] * 100:.2f}%" if tr['missed_det_1_to_5s_recall50'] is not None else 'n/a'
            lines.append(
                f"| `{pol}` | {ll_s} | {bl_s} | {br_s} | {ec_s} | {ex_s} | "
                f"{tr['cam_macro_iou50'] * 100:.2f}% | {r15} | "
                f"{us['patches_checked_per_100f']:.2f} | {us['abstained_per_100f']:.2f} |"
            )

        lines.extend([
            '',
            f'### Paired Camera-Block Bootstrap (`{bkey}`, `evi_foveal` minus Comparator)',
            '',
            '| Comparator | LogLoss Diff (negative = EVI better) | Brier Diff | Cam-Macro IoU50 Diff |',
            '|---|---:|---:|---:|',
        ])
        for comp_name, cvals in sorted(bres.get('paired_comparisons', {}).items()):
            ll_d = cvals['log_loss_diff']
            br_d = cvals['brier_diff']
            io_d = cvals['iou50_diff']
            ll_str = f"{ll_d['mean_diff']:+.4f} `[{ll_d['ci95_low']:+.4f}, {ll_d['ci95_high']:+.4f}]`" if ll_d['mean_diff'] is not None else 'n/a'
            br_str = f"{br_d['mean_diff']:+.4f} `[{br_d['ci95_low']:+.4f}, {br_d['ci95_high']:+.4f}]`" if br_d['mean_diff'] is not None else 'n/a'
            io_str = f"{io_d['mean_diff']*100:+.2f} pp `[{io_d['ci95_low']*100:+.2f}, {io_d['ci95_high']*100:+.2f}]`" if io_d['mean_diff'] is not None else 'n/a'
            lines.append(f"| `{comp_name}` | {ll_str} | {br_str} | {io_str} |")

    if bres_bursts := result.get('burst_eval_proxy'):
        lines.extend([
            '',
            '## Disjoint `burst_eval_clips` VLM Exit & Precision Proxy (`48` Qwen Bursts, `proxy_only=True`)',
            '',
            '| Policy (`K=1`) | All Prec | All Rec | All F1 | IDF1 | False-Alive Exit Frames | Patches/100f |',
            '|---|---:|---:|---:|---:|---:|---:|',
        ])
        for pol in POLICIES:
            bv = bres_bursts[pol]
            ov = bv['qwen_primary']['all_bursts']
            lines.append(
                f"| `{pol}` | {ov['precision']*100:.2f}% | {ov['recall']*100:.2f}% | {ov['f1']*100:.2f}% | "
                f"{ov['idf1_approx']*100:.2f}% | {ov['false_alive_after_exit_frames']} | {bv['patches_checked_per_100f']:.2f} |"
            )

    if lat:
        lines.extend([
            '',
            '## Uncontended `batch_size=1` Single-Stream E2E Latency (`1` Pinned Thread, `PyrMOG2(640)` Frontend)',
            '',
            '| Candidate | Model p50 / p95 (ms) | E2E p50 / p95 / p99 (ms) | Warm FPS | 30fps Miss Rate (Max Q) | Portrait `1072x1920` E2E p95 / Miss |',
            '|---|---:|---:|---:|---:|---:|',
        ])
        for cname, cv in lat.items():
            ov = cv['overall']
            port = cv['by_resolution'].get('1072x1920', {})
            port_s = f"{port.get('e2e_p95_ms', 0.0):.2f} / {port.get('deadline_miss_rate_30fps', 0.0)*100:.1f}%" if port else 'n/a'
            lines.append(
                f"| `{cname}` | {ov['model_p50_ms']:.2f} / {ov['model_p95_ms']:.2f} | "
                f"{ov['e2e_p50_ms']:.2f} / {ov['e2e_p95_ms']:.2f} / {ov['e2e_p99_ms']:.2f} | "
                f"{ov['warm_fps']:.1f} | {ov['deadline_miss_rate_30fps']*100:.1f}% ({ov['max_queue_backlog']}) | {port_s} |"
            )

    md_path.write_text('\n'.join(lines) + '\n')
    return md_path, res_path
