"""Causal persistence verifiers (NCC/MOSSE/LastBox/CV), dual foregrounds, and pyramid preprocessing."""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from track1_fmr.cctv_runner import (
    FrameOutput,
    MotionDetectorModel,
    _box_iou_matrix,
    _check_rgb_time,
    _clip_box_xyxy,
    _empty_tracks,
)


def preprocess_pyramid_gray(
    rgb: np.ndarray,
    *,
    max_long_edge: int = 640,
    no_upscale: bool = True,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Aspect-preserving grayscale pyramid decimation (pyrDown + INTER_LINEAR) capped on long edge."""
    import cv2
    h, w = rgb.shape[:2]
    long_edge = max(h, w)
    if no_upscale and long_edge <= max_long_edge:
        target_w, target_h = w, h
    elif w >= h:
        target_w = int(max_long_edge)
        target_h = max(32, round(h * max_long_edge / float(w)))
    else:
        target_h = int(max_long_edge)
        target_w = max(32, round(w * max_long_edge / float(h)))

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    while gray.shape[1] // 2 >= target_w and gray.shape[0] // 2 >= target_h:
        gray = cv2.pyrDown(gray)
    if gray.shape != (target_h, target_w):
        gray = cv2.resize(gray, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return gray, (target_w, target_h)


def _extract_components_native(
    fg_mask: np.ndarray,
    native_wh: tuple[int, int],
    kernel: np.ndarray,
    *,
    min_area_px_grid: int,
    max_area_px_grid: float,
) -> tuple[list[list[float]], list[float]]:
    """Morphological closing + connected components mapped to native pixel xyxy coordinates."""
    import cv2
    native_w, native_h = native_wh
    grid_h, grid_w = fg_mask.shape[:2]
    mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    stats = stats[1:]
    if len(stats) == 0:
        return [], []
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = (areas >= min_area_px_grid) & (areas < max_area_px_grid)
    if not np.any(keep):
        return [], []
    kept = stats[keep]
    sx = native_w / float(grid_w)
    sy = native_h / float(grid_h)
    boxes = kept[:, :4].astype(np.float64)
    boxes[:, 2] += boxes[:, 0]
    boxes[:, 3] += boxes[:, 1]
    boxes[:, [0, 2]] *= sx
    boxes[:, [1, 3]] *= sy
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, native_w)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, native_h)
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    scores = (kept[valid, 4] / float(grid_w * grid_h)).astype(float).tolist()
    return boxes[valid].tolist(), scores


class PyramidMOG2Detector:
    """Preprocessing control: MOG2 with capped long-edge pyrDown+LINEAR pyramid and native-scaled area."""

    def __init__(
        self,
        max_long_edge: int = 640,
        *,
        history: int = 500,
        var_threshold: float = 16.0,
        detect_shadows: bool = False,
        min_area_native_ref: float = 12.0 * (1920.0 / 320.0) ** 2,  # 432 px^2 at 1080p
        max_area_frac: float = 0.5,
    ) -> None:
        self.max_long_edge = int(max_long_edge)
        self.history = int(history)
        self.var_threshold = float(var_threshold)
        self.detect_shadows = bool(detect_shadows)
        self.min_area_native_ref = float(min_area_native_ref)
        self.max_area_frac = float(max_area_frac)
        self.name = f'pyr_mog2_{self.max_long_edge}'
        self.reset()

    def reset(self) -> None:
        import cv2
        self._last_time: float | None = None
        k_size = 3 if self.max_long_edge <= 320 else 5
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        self._mog2 = cv2.createBackgroundSubtractorMOG2(
            history=self.history,
            varThreshold=self.var_threshold,
            detectShadows=self.detect_shadows,
        )

    def step_with_gray(self, rgb: np.ndarray, time_seconds: float) -> tuple[FrameOutput, np.ndarray]:
        t_start = time.perf_counter_ns()
        native_w, native_h = _check_rgb_time(rgb, time_seconds, self._last_time)
        self._last_time = float(time_seconds)

        t_pre0 = time.perf_counter_ns()
        gray, (gw, gh) = preprocess_pyramid_gray(rgb, max_long_edge=self.max_long_edge, no_upscale=True)
        t_pre1 = time.perf_counter_ns()

        fg = self._mog2.apply(gray)
        if self.detect_shadows:
            fg = (fg == 255).astype(np.uint8) * 255
        # Scale native-equivalent min area to current grid resolution.
        scale_x = gw / float(native_w)
        scale_y = gh / float(native_h)
        min_area_grid = max(4, round(self.min_area_native_ref * scale_x * scale_y))
        boxes_xyxy, scores = _extract_components_native(
            fg, (native_w, native_h), self._kernel,
            min_area_px_grid=min_area_grid, max_area_px_grid=self.max_area_frac * gw * gh,
        )
        t_mod1 = time.perf_counter_ns()
        t_ids, t_status, t_boxes, t_means, t_covs = _empty_tracks()
        t_end = time.perf_counter_ns()
        out = FrameOutput(
            native_wh=(native_w, native_h),
            time_seconds=float(time_seconds),
            obs_boxes_xyxy=boxes_xyxy,
            obs_scores=scores,
            track_ids=t_ids,
            track_status=t_status,
            track_boxes_xyxy=t_boxes,
            track_means_px=t_means,
            track_covs_px=t_covs,
            preprocess_ms=(t_pre1 - t_pre0) / 1e6,
            model_ms=(t_mod1 - t_pre1) / 1e6,
            emit_ms=(t_end - t_mod1) / 1e6,
            total_ms=(t_end - t_start) / 1e6,
        )
        return out, gray

    def step(self, rgb: np.ndarray, time_seconds: float) -> FrameOutput:
        return self.step_with_gray(rgb, time_seconds)[0]


def _mosse_gaussian_target(size: int, sigma: float = 2.0) -> np.ndarray:
    c = size // 2
    yy, xx = np.mgrid[:size, :size]
    g = np.exp(-0.5 * (((xx - c) ** 2 + (yy - c) ** 2) / (sigma ** 2)))
    return np.fft.fft2(g.astype(np.float32))


def _hann_2d(size: int) -> np.ndarray:
    h1 = np.hanning(size).astype(np.float32)
    return np.outer(h1, h1)


def _crop_padded_patch(gray: np.ndarray, cx: float, cy: float, size: int) -> np.ndarray | None:
    import cv2
    gh, gw = gray.shape[:2]
    ix, iy = int(round(cx)), int(round(cy))
    if ix < 0 or iy < 0 or ix >= gw or iy >= gh:
        return None
    half = size // 2
    x0, y0 = ix - half, iy - half
    x1, y1 = x0 + size, y0 + size
    pad_l = max(0, -x0)
    pad_t = max(0, -y0)
    pad_r = max(0, x1 - gw)
    pad_b = max(0, y1 - gh)
    crop = gray[max(0, y0):min(gh, y1), max(0, x0):min(gw, x1)]
    if crop.size == 0:
        return None
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    if crop.shape != (size, size):
        crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)
    return crop


def _mosse_preprocess(patch: np.ndarray, hann: np.ndarray) -> np.ndarray:
    x = np.log1p(patch.astype(np.float32))
    x = (x - x.mean()) / (x.std() + 1e-5)
    return x * hann


@dataclass
class _PersistTrack:
    track_id: int
    last_time: float
    last_mog2_time: float
    mean: np.ndarray        # [cx, cy, vx, vy] in native px, px/s
    covariance: np.ndarray  # 4x4 in native px^2, px^2/s^2
    wh: tuple[float, float]
    observed_count: int
    unverified_coast_s: float
    status: str
    support_source: str     # 'mog2', 'ncc_verified', 'mosse_verified', 'coast'
    ncc_template: np.ndarray | None = None
    mosse_num: np.ndarray | None = None
    mosse_den: np.ndarray | None = None


class PersistenceControlTracker:
    """Step 3 persistence comparison over identical MOG2 births and equal max age/tracks.

    Modes:
      - 'cv_iou': constant-velocity Kalman coasting up to max_coast_s
      - 'last_box_hold': zero-velocity stationary hold up to max_coast_s
      - 'ncc_verify': capped local NCC verifier with PSR/sidelobe & displacement gating
      - 'mosse_verify': capped local MOSSE correlation filter verifier with PSR & displacement gating
    """

    def __init__(
        self,
        mode: str = 'cv_iou',
        *,
        iou_threshold: float = 0.10,
        min_confirmed_hits: int = 3,
        tentative_max_misses_s: float = 0.10,
        max_coast_s: float = 5.0,
        max_unverified_coast_s: float = 1.0,
        max_tracks: int = 40,
        max_active_patches: int = 12,
        max_search_pixels: int = 12288,
        q_acc: float = 4000.0,
        q_pos: float = 100.0,
        r_frac: float = 0.10,
        r_floor: float = 9.0,
        v_init_std: float = 100.0,
        ncc_min_peak: float = 0.72,
        ncc_min_psr: float = 3.5,
        ncc_min_margin: float = 0.06,
        mosse_size: int = 24,
        mosse_min_psr: float = 6.5,
        mosse_lr: float = 0.08,
        mosse_reg: float = 1e-2,
    ) -> None:
        if mode not in ('cv_iou', 'last_box_hold', 'ncc_verify', 'mosse_verify'):
            raise ValueError(f'Unsupported persistence mode: {mode}')
        self.mode = mode
        self.iou_threshold = float(iou_threshold)
        self.min_confirmed_hits = int(min_confirmed_hits)
        self.tentative_max_misses_s = float(tentative_max_misses_s)
        self.max_coast_s = float(max_coast_s)
        self.max_unverified_coast_s = float(max_unverified_coast_s)
        self.max_tracks = int(max_tracks)
        self.max_active_patches = int(max_active_patches)
        self.max_search_pixels = int(max_search_pixels)
        self.q_acc = float(q_acc)
        self.q_pos = float(q_pos)
        self.r_frac = float(r_frac)
        self.r_floor = float(r_floor)
        self.v_init_std = float(v_init_std)
        self.ncc_min_peak = float(ncc_min_peak)
        self.ncc_min_psr = float(ncc_min_psr)
        self.ncc_min_margin = float(ncc_min_margin)
        self.mosse_size = int(mosse_size)
        self.mosse_min_psr = float(mosse_min_psr)
        self.mosse_lr = float(mosse_lr)
        self.mosse_reg = float(mosse_reg)
        self._mosse_G = _mosse_gaussian_target(self.mosse_size, sigma=2.0)
        self._mosse_hann = _hann_2d(self.mosse_size)
        self.reset()

    def reset(self) -> None:
        self._tracks: dict[int, _PersistTrack] = {}
        self._next_id = 0
        self._last_time: float | None = None
        self.last_telemetry: dict[str, Any] = {}

    def _cache_template(self, trk: _PersistTrack, gray: np.ndarray, native_wh: tuple[int, int]) -> None:
        if self.mode not in ('ncc_verify', 'mosse_verify') or gray is None:
            return
        gh, gw = gray.shape[:2]
        nw, nh = native_wh
        cx_g = trk.mean[0] * gw / float(nw)
        cy_g = trk.mean[1] * gh / float(nh)
        if self.mode == 'ncc_verify':
            pw = int(np.clip(round(trk.wh[0] * gw / float(nw)), 8, 32))
            ph = int(np.clip(round(trk.wh[1] * gh / float(nh)), 8, 32))
            x0 = max(0, min(gw - pw, int(round(cx_g - 0.5 * pw))))
            y0 = max(0, min(gh - ph, int(round(cy_g - 0.5 * ph))))
            patch = gray[y0:y0 + ph, x0:x0 + pw]
            if patch.size and patch.std() >= 4.0:
                trk.ncc_template = patch.copy()
        else:
            patch = _crop_padded_patch(gray, cx_g, cy_g, self.mosse_size)
            if patch is not None and patch.std() >= 4.0:
                f = np.fft.fft2(_mosse_preprocess(patch, self._mosse_hann))
                trk.mosse_num = self._mosse_G * np.conj(f)
                trk.mosse_den = f * np.conj(f) + self.mosse_reg

    def _verify_ncc(
        self, trk: _PersistTrack, pred_mean: np.ndarray, gray: np.ndarray, native_wh: tuple[int, int], remaining_px: int,
    ) -> tuple[bool, float, float, int]:
        if trk.ncc_template is None:
            return False, 0.0, 0.0, 0
        th, tw = trk.ncc_template.shape[:2]
        gh, gw = gray.shape[:2]
        nw, nh = native_wh
        rad = max(6, min(14, max(tw, th) // 2))
        cx_g = int(round(pred_mean[0] * gw / float(nw)))
        cy_g = int(round(pred_mean[1] * gh / float(nh)))
        sx0 = max(0, cx_g - tw // 2 - rad)
        sy0 = max(0, cy_g - th // 2 - rad)
        sx1 = min(gw, cx_g + (tw - tw // 2) + rad)
        sy1 = min(gh, cy_g + (th - th // 2) + rad)
        sw, sh = sx1 - sx0, sy1 - sy0
        if sw <= tw + 2 or sh <= th + 2:
            return False, 0.0, 0.0, 0
        cost_px = sw * sh
        if cost_px > remaining_px:
            return False, 0.0, 0.0, 0
        roi = gray[sy0:sy1, sx0:sx1]
        if roi.std() < 3.0:
            return False, 0.0, 0.0, cost_px
        import cv2
        res = cv2.matchTemplate(roi, trk.ncc_template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if not np.isfinite(max_val) or max_val < self.ncc_min_peak:
            return False, 0.0, 0.0, cost_px
        rh, rw = res.shape
        px, py = max_loc
        # Exclude main-lobe neighborhood around peak when measuring sidelobes.
        ex_r = max(3, min(tw, th) // 4)
        side = res.copy()
        ex0, ey0 = max(0, px - ex_r), max(0, py - ex_r)
        ex1, ey1 = min(rw, px + ex_r + 1), min(rh, py + ex_r + 1)
        side[ey0:ey1, ex0:ex1] = np.nan
        valid_side = side[np.isfinite(side)]
        if valid_side.size < 4:
            return False, 0.0, 0.0, cost_px
        psr = float((max_val - valid_side.mean()) / max(valid_side.std(), 1e-4))
        margin = float(max_val - valid_side.max())
        if psr < self.ncc_min_psr or margin < self.ncc_min_margin:
            return False, 0.0, 0.0, cost_px

        best_cx_g = sx0 + px + 0.5 * tw
        best_cy_g = sy0 + py + 0.5 * th
        disp_g = np.hypot(best_cx_g - pred_mean[0] * gw / float(nw), best_cy_g - pred_mean[1] * gh / float(nh))
        if disp_g > max(4.0, 0.6 * max(tw, th)):
            return False, 0.0, 0.0, cost_px
        new_cx = best_cx_g * nw / float(gw)
        new_cy = best_cy_g * nh / float(gh)
        # Conservative template refresh only on strong lock with small displacement.
        if max_val >= 0.85 and disp_g <= 2.0:
            patch = roi[py:py + th, px:px + tw]
            if patch.shape == trk.ncc_template.shape:
                trk.ncc_template = np.clip(0.9 * trk.ncc_template + 0.1 * patch, 0, 255).astype(np.uint8)
        return True, float(new_cx), float(new_cy), cost_px

    def _verify_mosse(
        self, trk: _PersistTrack, pred_mean: np.ndarray, gray: np.ndarray, native_wh: tuple[int, int], remaining_px: int,
    ) -> tuple[bool, float, float, int]:
        if trk.mosse_num is None or trk.mosse_den is None:
            return False, 0.0, 0.0, 0
        s = self.mosse_size
        cost_px = s * s
        if cost_px > remaining_px:
            return False, 0.0, 0.0, 0
        gh, gw = gray.shape[:2]
        nw, nh = native_wh
        cx_g = pred_mean[0] * gw / float(nw)
        cy_g = pred_mean[1] * gh / float(nh)
        patch = _crop_padded_patch(gray, cx_g, cy_g, s)
        if patch is None or patch.std() < 3.0:
            return False, 0.0, 0.0, cost_px
        f = np.fft.fft2(_mosse_preprocess(patch, self._mosse_hann))
        filt = trk.mosse_num / (trk.mosse_den + self.mosse_reg)
        resp = np.real(np.fft.ifft2(filt * f))
        py, px = np.unravel_index(np.argmax(resp), resp.shape)
        peak = float(resp[py, px])
        # Circular peak exclusion (7x7 on 24x24 patch) for PSR.
        yy, xx = np.ogrid[:s, :s]
        dy_c = np.minimum(np.abs(yy - py), s - np.abs(yy - py))
        dx_c = np.minimum(np.abs(xx - px), s - np.abs(xx - px))
        sidelobes = resp[(dy_c > 3) | (dx_c > 3)]
        psr = float((peak - sidelobes.mean()) / max(sidelobes.std(), 1e-5)) if sidelobes.size else 0.0
        if not np.isfinite(psr) or psr < self.mosse_min_psr:
            return False, 0.0, 0.0, cost_px
        # Convert peak offset relative to patch center (periodic wrap).
        dx = ((px - s // 2 + s // 2) % s) - s // 2
        dy = ((py - s // 2 + s // 2) % s) - s // 2
        if np.hypot(dx, dy) > 0.35 * s:
            return False, 0.0, 0.0, cost_px
        new_cx_g = cx_g + dx
        new_cy_g = cy_g + dy
        new_cx = new_cx_g * nw / float(gw)
        new_cy = new_cy_g * nh / float(gh)
        # Update MOSSE numerator/denominator at aligned center only on confident lock.
        aligned = _crop_padded_patch(gray, new_cx_g, new_cy_g, s)
        if aligned is not None and psr >= self.mosse_min_psr + 1.0:
            fa = np.fft.fft2(_mosse_preprocess(aligned, self._mosse_hann))
            trk.mosse_num = (1.0 - self.mosse_lr) * trk.mosse_num + self.mosse_lr * (self._mosse_G * np.conj(fa))
            trk.mosse_den = (1.0 - self.mosse_lr) * trk.mosse_den + self.mosse_lr * (fa * np.conj(fa))
        return True, float(new_cx), float(new_cy), cost_px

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

        for idx, tid in enumerate(track_ids_cur):
            trk = self._tracks[tid]
            dt = t - trk.last_time
            if self.mode == 'cv_iou':
                f = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
                eye = np.eye(2, dtype=np.float64)
                q = self.q_acc * np.block([[dt**3 / 3 * eye, dt**2 / 2 * eye], [dt**2 / 2 * eye, dt * eye]])
                mp = f @ trk.mean
                cp = f @ trk.covariance @ f.T + q
            else:
                mp = np.array([trk.mean[0], trk.mean[1], 0.0, 0.0], dtype=np.float64)
                cp = trk.covariance.copy()
                cp[:2, :2] += self.q_pos * dt * np.eye(2, dtype=np.float64)
            cp = 0.5 * (cp + cp.T)
            pred_means[tid] = mp
            pred_covs[tid] = cp
            tw, th = trk.wh
            pred_boxes[idx] = [mp[0] - 0.5 * tw, mp[1] - 0.5 * th, mp[0] + 0.5 * tw, mp[1] + 0.5 * th]

        assigned: dict[int, int] = {}
        used_obs: set[int] = set()
        if len(track_ids_cur) and len(obs_arr):
            ious = _box_iou_matrix(pred_boxes, obs_arr)
            cost = np.where(ious >= self.iou_threshold, 1.0 - ious, 1e6)
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] < 1e6 and ious[r, c] >= self.iou_threshold:
                    assigned[r] = c
                    used_obs.add(c)

        h_mat = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64)
        new_tracks: dict[int, _PersistTrack] = {}
        remaining_px = self.max_search_pixels
        patches_checked = 0
        verified_count = 0
        expired_count = 0

        # Prioritize most recently MOG2-observed confirmed tracks for template verification budget.
        unmatched_confirmed_order = sorted(
            (
                idx for idx, tid in enumerate(track_ids_cur)
                if idx not in assigned and self._tracks[tid].observed_count >= self.min_confirmed_hits
            ),
            key=lambda idx: (-self._tracks[track_ids_cur[idx]].last_mog2_time, track_ids_cur[idx]),
        )
        verify_eligible = set(unmatched_confirmed_order[:self.max_active_patches])

        for idx, tid in enumerate(track_ids_cur):
            trk = self._tracks[tid]
            mp = pred_means[tid]
            cp = pred_covs[tid]
            if idx in assigned:
                box = obs_arr[assigned[idx]]
                ow, oh = float(box[2] - box[0]), float(box[3] - box[1])
                z = np.array([0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])], dtype=np.float64)
                r_mat = np.diag([(self.r_frac * ow) ** 2 + self.r_floor, (self.r_frac * oh) ** 2 + self.r_floor])
                if self.mode == 'cv_iou':
                    gain = np.linalg.solve(h_mat @ cp @ h_mat.T + r_mat, h_mat @ cp).T
                    mu = mp + gain @ (z - h_mat @ mp)
                    a = np.eye(4) - gain @ h_mat
                    cu = a @ cp @ a.T + gain @ r_mat @ gain.T
                else:
                    gain_p = np.linalg.solve(cp[:2, :2] + r_mat, cp[:2, :2]).T
                    mu = np.array([*(mp[:2] + gain_p @ (z - mp[:2])), 0.0, 0.0], dtype=np.float64)
                    a = np.eye(2) - gain_p
                    cu = cp.copy()
                    cu[:2, :2] = a @ cp[:2, :2] @ a.T + gain_p @ r_mat @ gain_p.T
                cu = 0.5 * (cu + cu.T)
                updated = _PersistTrack(
                    tid, t, t, mu, cu, (ow, oh), trk.observed_count + 1, 0.0, 'OBSERVED', 'detector',
                    trk.ncc_template, trk.mosse_num, trk.mosse_den,
                )
                if updated.observed_count >= self.min_confirmed_hits and gray is not None:
                    self._cache_template(updated, gray, (w, h))
                new_tracks[tid] = updated
                continue

            # Unmatched track.
            age_since_mog2 = t - trk.last_mog2_time
            if trk.observed_count < self.min_confirmed_hits:
                if age_since_mog2 <= self.tentative_max_misses_s:
                    new_tracks[tid] = _PersistTrack(
                        tid, t, trk.last_mog2_time, mp, cp, trk.wh, trk.observed_count,
                        trk.unverified_coast_s + dt_global, 'PREDICTED', 'coast',
                    )
                else:
                    expired_count += 1
                continue

            # Confirmed track: check total equal-duration cap first.
            if age_since_mog2 > self.max_coast_s:
                expired_count += 1
                continue

            verified = False
            vx, vy = 0.0, 0.0
            if gray is not None and idx in verify_eligible and self.mode in ('ncc_verify', 'mosse_verify'):
                if self.mode == 'ncc_verify':
                    verified, vx, vy, used_px = self._verify_ncc(trk, mp, gray, (w, h), remaining_px)
                else:
                    verified, vx, vy, used_px = self._verify_mosse(trk, mp, gray, (w, h), remaining_px)
                if used_px > 0:
                    patches_checked += 1
                    remaining_px -= used_px

            if verified:
                verified_count += 1
                z = np.array([vx, vy], dtype=np.float64)
                r_mat = np.diag([self.r_floor * 2.0, self.r_floor * 2.0])
                gain_p = np.linalg.solve(cp[:2, :2] + r_mat, cp[:2, :2]).T
                mu = np.array([*(mp[:2] + gain_p @ (z - mp[:2])), 0.0, 0.0], dtype=np.float64)
                a = np.eye(2) - gain_p
                cu = cp.copy()
                cu[:2, :2] = a @ cp[:2, :2] @ a.T + gain_p @ r_mat @ gain_p.T
                cu = 0.5 * (cu + cu.T)
                new_tracks[tid] = _PersistTrack(
                    tid, t, trk.last_mog2_time, mu, cu, trk.wh, trk.observed_count,
                    0.0, 'OBSERVED', 'ncc_verified' if self.mode == 'ncc_verify' else 'mosse_verified',
                    trk.ncc_template, trk.mosse_num, trk.mosse_den,
                )
            else:
                new_unv = trk.unverified_coast_s + dt_global
                coast_limit = self.max_coast_s if self.mode in ('cv_iou', 'last_box_hold') else self.max_unverified_coast_s
                if new_unv <= coast_limit:
                    new_tracks[tid] = _PersistTrack(
                        tid, t, trk.last_mog2_time, mp, cp, trk.wh, trk.observed_count,
                        new_unv, 'PREDICTED', 'coast',
                        trk.ncc_template, trk.mosse_num, trk.mosse_den,
                    )
                else:
                    expired_count += 1

        # Births (respecting equal max_tracks allowance).
        for j, box in enumerate(obs_arr):
            if j in used_obs or len(new_tracks) >= self.max_tracks:
                continue
            ow, oh = float(box[2] - box[0]), float(box[3] - box[1])
            cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
            mu0 = np.array([cx, cy, 0.0, 0.0], dtype=np.float64)
            v_var = self.v_init_std ** 2 if self.mode == 'cv_iou' else 1e-6
            c0 = np.diag([max((0.5 * ow) ** 2, self.r_floor), max((0.5 * oh) ** 2, self.r_floor), v_var, v_var])
            tid = self._next_id
            self._next_id += 1
            new_tracks[tid] = _PersistTrack(tid, t, t, mu0, c0, (ow, oh), 1, 0.0, 'OBSERVED', 'detector')

        self._tracks = new_tracks
        t_ids, t_status, t_boxes, t_means, t_covs = _empty_tracks()
        t_sources: list[str] = []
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
            t_boxes.append(clipped.tolist())
            t_means.append(trk.mean.tolist())
            t_covs.append(trk.covariance.reshape(16).tolist())

        self.last_telemetry = {
            'patches_checked': patches_checked,
            'search_pixels_used': self.max_search_pixels - remaining_px,
            'verified_count': verified_count,
            'expired_count': expired_count,
            'detector_supported': sum(1 for s in t_sources if s == 'detector'),
            'verifier_supported': sum(1 for s in t_sources if s in ('ncc_verified', 'mosse_verified')),
            'coasting_count': sum(1 for s in t_sources if s == 'coast'),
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


class DualForegroundDetector:
    """Step 4 discovery model: Porikli-style fast/slow exponential backgrounds scored before updating,
    with global illumination-shift compensation and uncovered-background ghost suppression."""

    def __init__(
        self,
        max_long_edge: int = 640,
        *,
        tau_fast: float = 1.0,
        tau_slow: float = 20.0,
        tau_scale: float = 5.0,
        k_fast: float = 3.2,
        k_slow: float = 3.2,
        sigma_floor: float = 6.0,
        global_shift_frac: float = 0.30,
        ghost_grad_ratio: float = 0.72,
        min_area_native_ref: float = 12.0 * (1920.0 / 320.0) ** 2,
        max_area_frac: float = 0.45,
        enable_dual_stop: bool = True,
    ) -> None:
        self.max_long_edge = int(max_long_edge)
        self.tau_fast = float(tau_fast)
        self.tau_slow = float(tau_slow)
        self.tau_scale = float(tau_scale)
        self.k_fast = float(k_fast)
        self.k_slow = float(k_slow)
        self.sigma_floor = float(sigma_floor)
        self.global_shift_frac = float(global_shift_frac)
        self.ghost_grad_ratio = float(ghost_grad_ratio)
        self.min_area_native_ref = float(min_area_native_ref)
        self.max_area_frac = float(max_area_frac)
        self.enable_dual_stop = bool(enable_dual_stop)
        self.name = f'dual_fg_{self.max_long_edge}'
        self.reset()

    def reset(self) -> None:
        import cv2
        self._last_time: float | None = None
        self._mu_fast: np.ndarray | None = None
        self._mu_slow: np.ndarray | None = None
        self._mad_fast: np.ndarray | None = None
        self._mad_slow: np.ndarray | None = None
        k_size = 3 if self.max_long_edge <= 320 else 5
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        self.last_telemetry: dict[str, Any] = {}

    def step_with_gray(self, rgb: np.ndarray, time_seconds: float) -> tuple[FrameOutput, np.ndarray]:
        t_start = time.perf_counter_ns()
        native_w, native_h = _check_rgb_time(rgb, time_seconds, self._last_time)
        dt = 0.0 if self._last_time is None else float(time_seconds) - self._last_time
        self._last_time = float(time_seconds)

        t_pre0 = time.perf_counter_ns()
        gray, (gw, gh) = preprocess_pyramid_gray(rgb, max_long_edge=self.max_long_edge, no_upscale=True)
        gray_f = gray.astype(np.float32)
        t_pre1 = time.perf_counter_ns()

        if self._mu_fast is None or self._mu_fast.shape != gray_f.shape:
            self._mu_fast = gray_f.copy()
            self._mu_slow = gray_f.copy()
            self._mad_fast = np.full_like(gray_f, self.sigma_floor)
            self._mad_slow = np.full_like(gray_f, self.sigma_floor)
            t_mod1 = time.perf_counter_ns()
            t_ids, t_status, t_boxes, t_means, t_covs = _empty_tracks()
            out = FrameOutput(
                native_wh=(native_w, native_h),
                time_seconds=float(time_seconds),
                obs_boxes_xyxy=[],
                obs_scores=[],
                track_ids=t_ids,
                track_status=t_status,
                track_boxes_xyxy=t_boxes,
                track_means_px=t_means,
                track_covs_px=t_covs,
                preprocess_ms=(t_pre1 - t_pre0) / 1e6,
                model_ms=(t_mod1 - t_pre1) / 1e6,
                emit_ms=0.0,
                total_ms=(t_mod1 - t_start) / 1e6,
            )
            self.last_telemetry = {'global_shift': False, 'moving_frac': 0.0, 'stopped_frac': 0.0}
            return out, gray

        # Score residuals BEFORE updating background estimates.
        diff_fast = np.abs(gray_f - self._mu_fast)
        diff_slow = np.abs(gray_f - self._mu_slow)
        thr_fast = self.k_fast * np.maximum(self._mad_fast, self.sigma_floor)
        thr_slow = self.k_slow * np.maximum(self._mad_slow, self.sigma_floor)

        fg_fast = diff_fast > thr_fast
        fg_slow = diff_slow > thr_slow
        global_shift = float(fg_fast.mean()) > self.global_shift_frac

        if global_shift:
            # Global illumination/exposure step: adapt mean shift and suppress false burst.
            med_f = float(np.median(gray_f - self._mu_fast))
            med_s = float(np.median(gray_f - self._mu_slow))
            self._mu_fast += med_f
            self._mu_slow += med_s
            fg_mask = np.zeros_like(gray, dtype=np.uint8)
            stopped_mask = np.zeros_like(fg_fast, dtype=bool)
        else:
            # Moving foreground vs settled-fast / persistent-slow stopped foreground.
            stopped_mask = (~fg_fast) & fg_slow if self.enable_dual_stop else np.zeros_like(fg_fast, dtype=bool)
            fg_combined = fg_fast | stopped_mask
            fg_mask = (fg_combined.astype(np.uint8)) * 255

        scale_x = gw / float(native_w)
        scale_y = gh / float(native_h)
        min_area_grid = max(4, round(self.min_area_native_ref * scale_x * scale_y))
        boxes_xyxy, scores = _extract_components_native(
            fg_mask, (native_w, native_h), self._kernel,
            min_area_px_grid=min_area_grid, max_area_px_grid=self.max_area_frac * gw * gh,
        )

        # Uncovered-background ghost check on purely-stopped detections:
        # if a component has zero fast-moving pixels AND substantially weaker image gradients than historical slow bg,
        # reject it as likely newly uncovered static background.
        if boxes_xyxy and self.enable_dual_stop and not global_shift:
            import cv2
            gx_cur = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
            gy_cur = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
            grad_cur = np.abs(gx_cur) + np.abs(gy_cur)
            gx_bg = cv2.Sobel(self._mu_slow, cv2.CV_32F, 1, 0, ksize=3)
            gy_bg = cv2.Sobel(self._mu_slow, cv2.CV_32F, 0, 1, ksize=3)
            grad_bg = np.abs(gx_bg) + np.abs(gy_bg)
            kept_boxes, kept_scores = [], []
            for b, sc in zip(boxes_xyxy, scores):
                x0 = max(0, int(np.floor(b[0] * scale_x)))
                y0 = max(0, int(np.floor(b[1] * scale_y)))
                x1 = min(gw, max(x0 + 1, int(np.ceil(b[2] * scale_x))))
                y1 = min(gh, max(y0 + 1, int(np.ceil(b[3] * scale_y))))
                has_motion = bool(fg_fast[y0:y1, x0:x1].any())
                if not has_motion:
                    g_c = float(grad_cur[y0:y1, x0:x1].mean())
                    g_b = float(grad_bg[y0:y1, x0:x1].mean())
                    if g_b > 8.0 and g_c < self.ghost_grad_ratio * g_b:
                        continue
                kept_boxes.append(b)
                kept_scores.append(sc)
            boxes_xyxy, scores = kept_boxes, kept_scores

        # Update backgrounds AFTER scoring.
        a_fast = 1.0 - float(np.exp(-dt / self.tau_fast))
        a_slow = 1.0 - float(np.exp(-dt / self.tau_slow))
        a_scale = 1.0 - float(np.exp(-dt / self.tau_scale))
        self._mu_fast += a_fast * (gray_f - self._mu_fast)
        self._mad_fast += a_scale * (np.abs(gray_f - self._mu_fast) - self._mad_fast)
        # Protect slow background from rapidly absorbing active foreground objects.
        slow_gain = np.where(fg_slow, 0.1 * a_slow, a_slow).astype(np.float32)
        self._mu_slow += slow_gain * (gray_f - self._mu_slow)
        self._mad_slow += a_scale * (np.abs(gray_f - self._mu_slow) - self._mad_slow)

        t_mod1 = time.perf_counter_ns()
        t_ids, t_status, t_boxes, t_means, t_covs = _empty_tracks()
        t_end = time.perf_counter_ns()
        self.last_telemetry = {
            'global_shift': global_shift,
            'moving_frac': float(fg_fast.mean()),
            'stopped_frac': float(stopped_mask.mean()),
        }
        out = FrameOutput(
            native_wh=(native_w, native_h),
            time_seconds=float(time_seconds),
            obs_boxes_xyxy=boxes_xyxy,
            obs_scores=scores,
            track_ids=t_ids,
            track_status=t_status,
            track_boxes_xyxy=t_boxes,
            track_means_px=t_means,
            track_covs_px=t_covs,
            preprocess_ms=(t_pre1 - t_pre0) / 1e6,
            model_ms=(t_mod1 - t_pre1) / 1e6,
            emit_ms=(t_end - t_mod1) / 1e6,
            total_ms=(t_end - t_start) / 1e6,
        )
        return out, gray

    def step(self, rgb: np.ndarray, time_seconds: float) -> FrameOutput:
        return self.step_with_gray(rgb, time_seconds)[0]


class DetectorTrackerComposite:
    """Shared causal detector + PersistenceControlTracker wrapper preserving evidence provenance."""

    def __init__(self, detector: Any, tracker: PersistenceControlTracker, name: str | None = None) -> None:
        self.detector = detector
        self.tracker = tracker
        self.name = name or f'{getattr(detector, "name", "det")}_{tracker.mode}'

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


def build_step3_5_candidate(name: str):
    """Single shared candidate factory used identically by accuracy and latency harnesses."""
    if name == 'mog2_320':
        return MotionDetectorModel('mog2', 320)
    if name == 'mog2_640':
        return MotionDetectorModel('mog2', 640)
    if name == 'pyr_mog2_320':
        return PyramidMOG2Detector(320)
    if name == 'pyr_mog2_640':
        return PyramidMOG2Detector(640)
    if name == 'dual_fg_640_nostop':
        return DualForegroundDetector(640, enable_dual_stop=False)
    if name == 'dual_fg_640':
        return DualForegroundDetector(640, enable_dual_stop=True)

    tracker_modes = {
        'cv_iou': 'cv_iou',
        'last_box_hold': 'last_box_hold',
        'ncc': 'ncc_verify',
        'mosse': 'mosse_verify',
    }
    for prefix, det_factory in (
        ('mog2_320_', lambda: MotionDetectorModel('mog2', 320)),
        ('mog2_640_', lambda: MotionDetectorModel('mog2', 640)),
        ('dual_fg_640_', lambda: DualForegroundDetector(640, enable_dual_stop=True)),
    ):
        if name.startswith(prefix):
            suffix = name[len(prefix):]
            if suffix in tracker_modes:
                return DetectorTrackerComposite(det_factory(), PersistenceControlTracker(tracker_modes[suffix]), name=name)
    raise ValueError(f'Unknown Step 3-5 candidate name: {name}')
