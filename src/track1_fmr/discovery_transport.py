"""Blind causal transport nomination and five-arm predictive experiment."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from math import erf, hypot, log2, sqrt
from typing import Any

import numpy as np
from scipy import ndimage

from track1_fmr.discovery_backbone import ROLES
from track1_fmr.discovery_replay import Box, Forecast, Frame, Probe, checked_box_area

_LUMA_WEIGHTS = np.array([77, 150, 29], dtype=np.int64)
_INV_SQRT2 = 1.0 / sqrt(2.0)

DEFAULT_PARAMS: dict[str, Any] = {
    "grid_max_dim": 384,
    "min_clean_frames": 4,
    "bg_alpha": 0.05,
    "motion_thresh": 10.0,
    "bg_thresh": 12.0,
    "min_contrast": 14.0,
    "min_blob_area_grid": 4,
    "max_search_disp_grid": 4,
    "min_ssd_conf": 0.20,
    "min_speed_px": 0.8,
    "patch_along_min": 2,
    "patch_along_max": 12,
    "patch_perp_min": 2,
    "patch_perp_max": 20,
    "max_track_match_dist": 48.0,
    "motion_prob": 0.72,
    "sigma_adv": 18.0,
    "sigma_bg": 16.0,
    "sigma_stay": 14.0,
    "sigma_unknown_bg": 48.0,
    "illum_corr_weight": 0.12,
    "illum_shift_step": 24.0,
    "eps_floor": 1e-3,
    "dirichlet_alpha": 0.5,
    "birth_min_streak": 3,
    "birth_threshold_bits": 1.25,
    "max_probes": 16,
    "max_pixels": 8192,
}


def _bin_from_rgb(rgb: np.ndarray, box: Box) -> int:
    x0, y0, x1, y1 = box
    patch = rgb[y0:y1, x0:x1]
    sums = patch.sum(axis=(0, 1), dtype=np.int64)
    return int(sums @ _LUMA_WEIGHTS) // (16384 * patch.shape[0] * patch.shape[1])


def _native_mean_luma(rgb: np.ndarray, box: Box) -> float:
    x0, y0, x1, y1 = box
    patch = rgb[y0:y1, x0:x1]
    sums = patch.sum(axis=(0, 1), dtype=np.int64)
    return float(int(sums @ _LUMA_WEIGHTS) / (256.0 * patch.shape[0] * patch.shape[1]))


def _gaussian_4bins(mu: float, sigma: float, eps_floor: float) -> np.ndarray:
    """Integrate N(mu, sigma^2) over the 4 equal-width luma bins in [0, 256)."""
    s = max(float(sigma), 1e-3)
    inv = _INV_SQRT2 / s
    c1 = 0.5 * (1.0 + erf((64.0 - mu) * inv))
    c2 = 0.5 * (1.0 + erf((128.0 - mu) * inv))
    c3 = 0.5 * (1.0 + erf((192.0 - mu) * inv))
    raw = np.array([c1, max(0.0, c2 - c1), max(0.0, c3 - c2), max(0.0, 1.0 - c3)], dtype=np.float64)
    raw = np.maximum(0.0, raw)
    total = float(raw.sum())
    if total <= 0.0:
        raw = np.full(4, 0.25, dtype=np.float64)
    else:
        raw /= total
    p = (1.0 - eps_floor) * raw + (eps_floor * 0.25)
    p /= float(p.sum())
    return p


def _normalize_joint(joint: np.ndarray, eps_floor: float) -> tuple[float, ...]:
    arr = np.maximum(0.0, np.asarray(joint, dtype=np.float64).reshape(16))
    s = float(arr.sum())
    if s <= 0.0:
        arr = np.full(16, 1.0 / 16.0, dtype=np.float64)
    else:
        arr /= s
    arr = (1.0 - eps_floor) * arr + (eps_floor / 16.0)
    arr /= float(arr.sum())
    probs = tuple(float(v) for v in arr)
    # Adjust the largest entry cleanly so float sum stays within replay's 1e-9 check.
    diff = 1.0 - sum(probs)
    if diff != 0.0:
        idx = max(range(16), key=probs.__getitem__)
        lst = list(probs)
        lst[idx] = max(1e-12, min(1.0, lst[idx] + diff))
        probs = tuple(lst)
    return probs


def _boxes_overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _clamp_box(x0: int, y0: int, x1: int, y1: int, width: int, height: int) -> Box | None:
    cx0 = max(0, min(width, int(x0)))
    cy0 = max(0, min(height, int(y0)))
    cx1 = max(0, min(width, int(x1)))
    cy1 = max(0, min(height, int(y1)))
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    return (cx0, cy0, cx1, cy1)


def _shift_box(box: Box, dx: int, dy: int, width: int, height: int) -> Box:
    bw = box[2] - box[0]
    bh = box[3] - box[1]
    nx0 = max(0, min(width - bw, box[0] + dx))
    ny0 = max(0, min(height - bh, box[1] + dy))
    return (nx0, ny0, nx0 + bw, ny0 + bh)


def _best_shift_ssd(
    target: np.ndarray,
    prev_roi: np.ndarray,
    ox: int,
    oy: int,
    cx0: int,
    cy0: int,
    radius: int,
    step: int,
    ssd_zero: float,
) -> tuple[int, int, float]:
    """Find shift (dx, dy) minimizing sum-of-squared-differences over a coarse-to-fine grid."""
    ph, pw = target.shape
    hp, wp = prev_roi.shape
    best_dx, best_dy, best_ssd = 0, 0, ssd_zero

    def _eval(dx: int, dy: int) -> float | None:
        sy0, sx0 = oy - dy, ox - dx
        if sy0 < 0 or sy0 + ph > hp or sx0 < 0 or sx0 + pw > wp:
            return None
        diff = target - prev_roi[sy0 : sy0 + ph, sx0 : sx0 + pw]
        return float((diff * diff).sum())

    for dy in range(cy0 - radius, cy0 + radius + 1, step):
        for dx in range(cx0 - radius, cx0 + radius + 1, step):
            if dx == 0 and dy == 0:
                continue
            ssd = _eval(dx, dy)
            if ssd is not None and ssd < best_ssd:
                best_ssd, best_dx, best_dy = ssd, dx, dy
    if step > 1:
        cdx, cdy = best_dx, best_dy
        for dy in range(cdy - 1, cdy + 2):
            for dx in range(cdx - 1, cdx + 2):
                if dx == 0 and dy == 0:
                    continue
                ssd = _eval(dx, dy)
                if ssd is not None and ssd < best_ssd:
                    best_ssd, best_dx, best_dy = ssd, dx, dy
    return best_dx, best_dy, best_ssd


def _rgb_luma_crop(rgb: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    patch = rgb[y0:y1, x0:x1]
    return (
        patch[..., 0].astype(np.float32) * 77.0
        + patch[..., 1].astype(np.float32) * 150.0
        + patch[..., 2].astype(np.float32) * 29.0
    ) * (1.0 / 256.0)


class _CausalSceneTracker:
    """Self-contained causal background, illumination, component, and displacement state."""

    def __init__(self, params: dict[str, Any]) -> None:
        self.cfg = DEFAULT_PARAMS | params
        self.stride: int = 1
        self.native_wh: tuple[int, int] | None = None
        self.grid_wh: tuple[int, int] | None = None
        self.last_index: int = -1
        self.prev_y: np.ndarray | None = None
        self.prev_rgb: np.ndarray | None = None
        self.y_grid: np.ndarray | None = None
        self.bg_mean: np.ndarray | None = None
        self.bg_mad: np.ndarray | None = None
        self.clean_count: np.ndarray | None = None
        self.delta_step: float = 0.0
        self.scene_row_hist: np.ndarray | None = None
        self.next_track_num: int = 1
        self.tracks: dict[int, dict[str, Any]] = {}
        self.last_components: list[dict[str, Any]] = []

    def _grid_luma(self, rgb: np.ndarray) -> np.ndarray:
        small = rgb if self.stride == 1 else rgb[:: self.stride, :: self.stride]
        return (
            small[..., 0].astype(np.float32) * 77.0
            + small[..., 1].astype(np.float32) * 150.0
            + small[..., 2].astype(np.float32) * 29.0
        ) * (1.0 / 256.0)

    def _estimate_component_velocity(
        self,
        gx0: int,
        gy0: int,
        gx1: int,
        gy1: int,
    ) -> tuple[float, float, float]:
        """Estimate displacement (dx_grid, dy_grid) and SSD confidence from y_{t-1} -> y_t."""
        hg, wg = self.y_grid.shape
        pad = 2
        px0, py0 = max(0, gx0 - pad), max(0, gy0 - pad)
        px1, py1 = min(wg, gx1 + pad), min(hg, gy1 + pad)
        target = self.y_grid[py0:py1, px0:px1] - self.delta_step
        d0 = target - self.prev_y[py0:py1, px0:px1]
        ssd_zero = float((d0 * d0).sum())
        if ssd_zero <= 1e-4:
            return 0.0, 0.0, 0.0
        r_max = min(int(self.cfg["max_search_disp_grid"]), max(2, max(wg, hg) // 2))
        step = 2 if r_max > 4 else 1
        best_dx, best_dy, best_ssd = _best_shift_ssd(
            target, self.prev_y, px0, py0, 0, 0, r_max, step, ssd_zero
        )
        if best_dx == 0 and best_dy == 0:
            return 0.0, 0.0, 0.0
        conf = max(0.0, min(1.0, 1.0 - best_ssd / max(ssd_zero, 1e-3)))
        return float(best_dx), float(best_dy), conf

    def _refine_native_velocity(
        self,
        cur_rgb: np.ndarray,
        comp_native: Box,
        vx_init: float,
        vy_init: float,
        ssd_conf_init: float,
    ) -> tuple[float, float, float]:
        """Refine displacement on a bounded native ROI crop for sub-stride precision."""
        if self.stride <= 1 or self.prev_rgb is None or ssd_conf_init >= 0.9:
            return vx_init, vy_init, ssd_conf_init
        h, w = cur_rgb.shape[:2]
        bx0, by0, bx1, by1 = comp_native
        pad = max(2, min(4, self.stride))
        px0, py0 = max(0, bx0 - pad), max(0, by0 - pad)
        px1, py1 = min(w, bx1 + pad), min(h, by1 + pad)
        cw, ch = px1 - px0, py1 - py0
        if cw > 128 or ch > 160 or cw < 3 or ch < 3:
            return vx_init, vy_init, ssd_conf_init
        cx0, cy0 = int(round(vx_init)), int(round(vy_init))
        r_nat = max(3, self.stride)
        sy_min = max(0, min(py0, py0 - (cy0 + r_nat)))
        sy_max = min(h, max(py1, py1 - (cy0 - r_nat)))
        sx_min = max(0, min(px0, px0 - (cx0 + r_nat)))
        sx_max = min(w, max(px1, px1 - (cx0 - r_nat)))
        if sy_max - sy_min < ch or sx_max - sx_min < cw:
            return vx_init, vy_init, ssd_conf_init
        cur_patch = _rgb_luma_crop(cur_rgb, py0, py1, px0, px1) - self.delta_step
        prev_roi_y = _rgb_luma_crop(self.prev_rgb, sy_min, sy_max, sx_min, sx_max)
        ox, oy = px0 - sx_min, py0 - sy_min
        d0 = cur_patch - prev_roi_y[oy : oy + ch, ox : ox + cw]
        ssd_zero = float((d0 * d0).sum())
        if ssd_zero <= 1e-4:
            return vx_init, vy_init, ssd_conf_init
        best_dx, best_dy, best_ssd = _best_shift_ssd(
            cur_patch, prev_roi_y, ox, oy, cx0, cy0, r_nat, 2, ssd_zero
        )
        if best_dx == 0 and best_dy == 0:
            return vx_init, vy_init, ssd_conf_init
        conf = max(ssd_conf_init, max(0.0, min(1.0, 1.0 - best_ssd / max(ssd_zero, 1e-3))))
        return float(best_dx), float(best_dy), conf

    def update(self, frame: Frame, *, extract_components: bool = True, update_background: bool = True) -> list[dict[str, Any]]:
        if frame.index == self.last_index:
            return self.last_components
        h, w = frame.rgb.shape[:2]
        if self.native_wh is None:
            self.native_wh = (w, h)
            gmax = int(self.cfg["grid_max_dim"])
            self.stride = max(1, (max(h, w) + gmax - 1) // gmax) if max(h, w) > gmax else 1
            wg = len(range(0, w, self.stride))
            hg = len(range(0, h, self.stride))
            self.grid_wh = (wg, hg)
            self.scene_row_hist = np.full((8, 4), float(self.cfg["dirichlet_alpha"]), dtype=np.float64)

        y = self._grid_luma(frame.rgb)
        hg, wg = y.shape
        self.y_grid = y

        # Update causal spatial-band luma histogram (8 vertical rows x 4 luma bins).
        bins = np.clip((y * (1.0 / 64.0)).astype(np.int32), 0, 3)
        band_idx = np.clip((np.arange(hg, dtype=np.int32) * 8) // max(1, hg), 0, 7)[:, None]
        flat_hist = np.bincount((band_idx * 4 + bins).ravel(), minlength=32)
        self.scene_row_hist += flat_hist.reshape(8, 4)

        if not update_background:
            self.prev_y = y.copy()
            self.prev_rgb = frame.rgb
            self.last_index = frame.index
            self.last_components = []
            return []

        if frame.index == 0 or self.prev_y is None:
            self.bg_mean = y.copy()
            self.bg_mad = np.full((hg, wg), 4.0, dtype=np.float32)
            self.clean_count = np.zeros((hg, wg), dtype=np.int32)
            self.prev_y = y.copy()
            self.prev_rgb = frame.rgb
            self.delta_step = 0.0
            self.last_index = frame.index
            self.last_components = []
            return []

        raw_step = y - self.prev_y
        self.delta_step = float(np.median(raw_step))
        d_frame = np.abs(raw_step - self.delta_step)
        mad_frame = float(np.median(d_frame))
        m_thresh = max(float(self.cfg["motion_thresh"]), 3.2 * mad_frame)

        # Shift background on global uniform illumination transitions before checking residuals.
        if abs(self.delta_step) >= 2.0 and mad_frame <= 4.0:
            self.bg_mean = np.clip(self.bg_mean + self.delta_step, 0.0, 255.0)

        diff_mask = d_frame > m_thresh
        min_clean = int(self.cfg["min_clean_frames"])
        bg_known = self.clean_count >= min_clean
        fg_thresh = np.maximum(float(self.cfg["bg_thresh"]), 2.8 * self.bg_mad)
        fg_bg_mask = bg_known & (np.abs(y - self.bg_mean) > fg_thresh)

        # Unmask vacated stationary ghosts: pixels matching clean spatial median background
        # where stale bg_mean disagreed, and mark connected still-present body unknown.
        occ_extra = np.zeros((hg, wg), dtype=bool)
        if np.any(fg_bg_mask) and np.any(bg_known) and (np.any(fg_bg_mask & diff_mask) or frame.index % 8 == 0):
            sub_step = 8 if min(hg, wg) >= 96 else (4 if min(hg, wg) >= 48 else 2)
            bg_sub = self.bg_mean[::sub_step, ::sub_step]
            k_med = max(5, min(7, (min(bg_sub.shape) // 2) | 1))
            if k_med % 2 == 0:
                k_med += 1
            med_small = ndimage.median_filter(bg_sub, size=k_med, mode="nearest")
            neighbor_bg = np.repeat(np.repeat(med_small, sub_step, axis=0), sub_step, axis=1)[:hg, :wg]
            nbg_diff = np.abs(self.bg_mean - neighbor_bg) > fg_thresh
            y_match_nbg = np.abs(y - neighbor_bg) <= 0.75 * fg_thresh
            vacated_ghost = fg_bg_mask & nbg_diff & y_match_nbg
            if np.any(vacated_ghost):
                self.bg_mean[vacated_ghost] = neighbor_bg[vacated_ghost]
                self.clean_count[vacated_ghost] = 1
                bg_known[vacated_ghost] = False
                fg_bg_mask[vacated_ghost] = False
                stale_body = bg_known & nbg_diff & (~y_match_nbg)
                if np.any(stale_body):
                    v_dil = ndimage.binary_dilation(vacated_ghost, structure=np.ones((3, 3), dtype=bool))
                    s_lbl, _ = ndimage.label(stale_body, structure=np.ones((3, 3), dtype=int))
                    hit_ids = set(np.unique(s_lbl[v_dil & (s_lbl > 0)])) - {0}
                    if hit_ids:
                        touched = np.isin(s_lbl, list(hit_ids))
                        self.bg_mean[touched] = neighbor_bg[touched]
                        self.clean_count[touched] = 0
                        bg_known[touched] = False
                        occ_extra = touched

        # Any !bg_known pixel diverging from current bg_mean estimate (e.g. unmasked body) stays occupied.
        unknown_fg = (~bg_known) & (np.abs(y - self.bg_mean) > fg_thresh)
        # Current occupied pixels exclude trails that already reverted back to clean/unmasked bg_mean.
        occ_now = np.where(bg_known, fg_bg_mask | (diff_mask & fg_bg_mask), diff_mask | unknown_fg) | occ_extra
        # Mild 1-cell dilation prevents eroding moving object cores during background update.
        occ_padded = ndimage.binary_dilation(occ_now | diff_mask, structure=np.ones((3, 3), dtype=bool))
        clean_mask = ~occ_padded

        # Update background bank strictly on clean pixels.
        first_clean = clean_mask & (self.clean_count == 0)
        if np.any(first_clean):
            self.bg_mean[first_clean] = y[first_clean]
            self.clean_count[first_clean] = 1
        upd_clean = clean_mask & (self.clean_count > 0)
        if np.any(upd_clean):
            alpha = float(self.cfg["bg_alpha"])
            res = np.abs(y - self.bg_mean)
            gain = np.where(upd_clean, alpha, 0.0).astype(np.float32)
            self.bg_mean += gain * (y - self.bg_mean)
            self.bg_mad += gain * (np.maximum(res, 2.0) - self.bg_mad)
            self.clean_count[upd_clean] += 1

        # Pixels that changed cleanly before reaching min_clean_frames stay explicitly unknown.
        cold_changed = diff_mask & (~bg_known)
        if np.any(cold_changed):
            self.clean_count[cold_changed] = 0

        # Exclude recently unmasked vacated background pixels that now agree with bg_mean.
        reverted_to_bg = (~bg_known) & diff_mask & (~unknown_fg) & (np.abs(self.prev_y - self.bg_mean) > fg_thresh)
        active_unknown = (diff_mask & (~reverted_to_bg)) | unknown_fg

        # Extract connected components of current foreground/motion that overlap recent change.
        min_area = int(self.cfg["min_blob_area_grid"])
        if wg * hg <= 4096:
            min_area = min(min_area, 2)
        active_pixels = np.where(bg_known, fg_bg_mask, active_unknown) | occ_extra
        if not extract_components or not np.any(active_pixels) or not np.any(diff_mask):
            self.prev_y = y.copy()
            self.prev_rgb = frame.rgb
            self.last_index = frame.index
            self.last_components = []
            # Age out lost tracks gently.
            self.tracks = {
                tid: tr for tid, tr in self.tracks.items() if frame.index - tr["last_frame"] <= 2
            }
            return []

        labeled, num = ndimage.label(active_pixels, structure=np.ones((3, 3), dtype=int))
        slices = ndimage.find_objects(labeled)
        diff_near = ndimage.binary_dilation(diff_mask, structure=np.ones((3, 3), dtype=bool))
        sx_scale = w / wg
        sy_scale = h / hg
        min_contrast = float(self.cfg["min_contrast"])
        raw_blobs: list[dict[str, Any]] = []
        for lab_idx, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            comp_slice = labeled[sl] == lab_idx
            area_g = int(comp_slice.sum())
            if area_g < min_area or not np.any(comp_slice & diff_near[sl]):
                continue
            gy0, gy1 = sl[0].start, sl[0].stop
            gx0, gx1 = sl[1].start, sl[1].stop
            contrast = float(np.abs(y[gy0:gy1, gx0:gx1] - self.bg_mean[gy0:gy1, gx0:gx1]).mean())
            motion_energy = float(d_frame[gy0:gy1, gx0:gx1].mean())
            if contrast < min_contrast and motion_energy < min_contrast:
                continue
            vx_g, vy_g, ssd_conf = self._estimate_component_velocity(gx0, gy0, gx1, gy1)
            bx0 = max(0, int(round(gx0 * sx_scale)))
            by0 = max(0, int(round(gy0 * sy_scale)))
            bx1 = min(w, max(bx0 + 1, int(round(gx1 * sx_scale))))
            by1 = min(h, max(by0 + 1, int(round(gy1 * sy_scale))))
            cx = 0.5 * (bx0 + bx1)
            cy = 0.5 * (by0 + by1)
            area_bg_known = float(bg_known[gy0:gy1, gx0:gx1].mean())
            raw_blobs.append(
                {
                    "box_nat": (bx0, by0, bx1, by1),
                    "grid_box": (gx0, gy0, gx1, gy1),
                    "cx": cx,
                    "cy": cy,
                    "area_g": area_g,
                    "vx_ssd": vx_g * sx_scale,
                    "vy_ssd": vy_g * sy_scale,
                    "ssd_conf": ssd_conf,
                    "contrast": contrast,
                    "motion_energy": motion_energy,
                    "bg_known_frac": area_bg_known,
                }
            )

        # Greedy nearest-centroid track matching for persistent hypothesis IDs & velocity smoothing.
        max_dist = float(self.cfg["max_track_match_dist"])
        used_tids: set[int] = set()
        candidates_pairs: list[tuple[float, int, int]] = []
        for bi, b in enumerate(raw_blobs):
            for tid, tr in self.tracks.items():
                if frame.index - tr["last_frame"] > 3:
                    continue
                px = tr["cx"] + tr["vx"] * (frame.index - tr["last_frame"])
                py = tr["cy"] + tr["vy"] * (frame.index - tr["last_frame"])
                dist = hypot(b["cx"] - px, b["cy"] - py)
                if dist <= max_dist:
                    candidates_pairs.append((dist, bi, tid))
        candidates_pairs.sort()

        assigned_track: dict[int, int] = {}
        for _, bi, tid in candidates_pairs:
            if bi in assigned_track or tid in used_tids:
                continue
            assigned_track[bi] = tid
            used_tids.add(tid)

        updated_tracks: dict[int, dict[str, Any]] = {}
        for bi, b in enumerate(raw_blobs):
            if bi in assigned_track:
                tid = assigned_track[bi]
                prev_tr = self.tracks[tid]
                dt_frames = max(1, frame.index - prev_tr["last_frame"])
                vx_cen = (b["cx"] - prev_tr["cx"]) / dt_frames
                vy_cen = (b["cy"] - prev_tr["cy"]) / dt_frames
                if b["ssd_conf"] > 0.15:
                    vx = 0.65 * b["vx_ssd"] + 0.35 * vx_cen
                    vy = 0.65 * b["vy_ssd"] + 0.35 * vy_cen
                else:
                    vx = 0.65 * vx_cen + 0.35 * prev_tr["vx"]
                    vy = 0.65 * vy_cen + 0.35 * prev_tr["vy"]
                streak = prev_tr["streak"] + 1
            else:
                tid = self.next_track_num
                self.next_track_num += 1
                vx, vy = b["vx_ssd"], b["vy_ssd"]
                streak = 1
            b["track_id"] = tid
            b["probe_id"] = f"h_{tid:04d}"
            b["vx"], b["vy"], b["ssd_conf"] = self._refine_native_velocity(
                frame.rgb, b["box_nat"], vx, vy, b["ssd_conf"]
            )
            b["streak"] = streak
            updated_tracks[tid] = {
                "cx": b["cx"],
                "cy": b["cy"],
                "vx": b["vx"],
                "vy": b["vy"],
                "last_frame": frame.index,
                "streak": streak,
                "box_nat": b["box_nat"],
            }

        # Retain briefly missing tracks up to 2 frames for re-association.
        for tid, tr in self.tracks.items():
            if tid not in updated_tracks and frame.index - tr["last_frame"] <= 2:
                updated_tracks[tid] = tr
        self.tracks = updated_tracks
        self.prev_y = y.copy()
        self.prev_rgb = frame.rgb
        self.last_index = frame.index
        self.last_components = raw_blobs
        return raw_blobs

    def patch_bg_stats(self, box: Box) -> tuple[bool, float, float]:
        """Return (bg_known, mean_bg_luma, std_bg_luma) from causal pre-arrival grid bank."""
        if self.bg_mean is None or self.clean_count is None or self.native_wh is None:
            return False, 128.0, float(self.cfg["sigma_unknown_bg"])
        w, h = self.native_wh
        hg, wg = self.bg_mean.shape
        x0 = max(0, min(wg - 1, int(box[0] * wg // max(1, w))))
        y0 = max(0, min(hg - 1, int(box[1] * hg // max(1, h))))
        x1 = max(x0 + 1, min(wg, int(np.ceil(box[2] * wg / max(1, w)))))
        y1 = max(y0 + 1, min(hg, int(np.ceil(box[3] * hg / max(1, h)))))
        cc = self.clean_count[y0:y1, x0:x1]
        bg = self.bg_mean[y0:y1, x0:x1]
        mad = self.bg_mad[y0:y1, x0:x1]
        min_clean = int(self.cfg["min_clean_frames"])
        known_mask = cc >= min_clean
        frac = float(np.mean(known_mask))
        if frac < 0.5:
            return False, float(np.mean(bg)), float(self.cfg["sigma_unknown_bg"])
        mu_bg = float(np.mean(bg[known_mask]))
        std_bg = max(float(self.cfg["sigma_bg"]), float(np.mean(mad[known_mask])) * 1.48)
        return True, mu_bg, std_bg

    def scene_row_prior(self, box: Box) -> np.ndarray:
        """Calibrated causal 4-bin scene prior indexed by vertical band."""
        if self.scene_row_hist is None or self.native_wh is None:
            return np.full(4, 0.25, dtype=np.float64)
        _, h = self.native_wh
        cy = 0.5 * (box[1] + box[3])
        band = max(0, min(7, int((cy * 8.0) / max(1, h))))
        counts = self.scene_row_hist[band]
        return counts / float(counts.sum())


def _build_trailing_leading_pair(
    blob: dict[str, Any],
    width: int,
    height: int,
    cfg: dict[str, Any],
    rgb: np.ndarray | None = None,
    scene: _CausalSceneTracker | None = None,
) -> tuple[Box, Box, float] | None:
    """Place disjoint native source (trailing) and destination (leading) rectangles."""
    bx0, by0, bx1, by1 = blob["box_nat"]
    bw, bh = bx1 - bx0, by1 - by0
    vx, vy = float(blob["vx"]), float(blob["vy"])
    speed = hypot(vx, vy)
    if speed < float(cfg["min_speed_px"]) or bw < 2 or bh < 2:
        return None

    along_min = int(cfg["patch_along_min"])
    along_max = int(cfg["patch_along_max"])
    perp_min = int(cfg["patch_perp_min"])
    perp_max = int(cfg["patch_perp_max"])
    if width * height <= 4096:
        along_min = min(along_min, 1)
        perp_min = min(perp_min, 1)

    step_x, step_y = int(round(vx)), int(round(vy))
    candidates: list[tuple[Box, Box, int]] = []
    if abs(vx) >= abs(vy):
        if bw < 3:
            return None
        pw = max(along_min, min(along_max, int(abs(vx)), max(1, bw // 2)))
        ph = max(perp_min, min(perp_max, bh, max(perp_min, int(round(0.65 * bh)))))
        if bw <= pw:
            pw = max(1, bw // 2)
        cy = (by0 + by1) // 2
        y_offsets = (0,) if rgb is None or bh < ph + 4 else (0, -max(2, ph // 2), max(2, ph // 2))
        nudges = (0,) if scene is None or scene.stride <= 1 else (0, -2, 2)
        for dy_off in y_offsets:
            sy0 = max(0, min(height - ph, cy - ph // 2 + dy_off))
            sy1 = sy0 + ph
            dy0 = max(0, min(height - ph, sy0 + step_y))
            dy1 = dy0 + ph
            for ns in nudges:
                for nd in nudges:
                    if vx >= 0:
                        src = _clamp_box(bx0 + ns, sy0, min(bx1, bx0 + ns + pw), sy1, width, height)
                        dst = _clamp_box(bx1 + nd, dy0, bx1 + nd + pw, dy1, width, height)
                    else:
                        src = _clamp_box(max(bx0, bx1 + ns - pw), sy0, bx1 + ns, sy1, width, height)
                        dst = _clamp_box(bx0 + nd - pw, dy0, bx0 + nd, dy1, width, height)
                    if src and dst and not _boxes_overlap(src, dst):
                        candidates.append((src, dst, abs(dy_off) + abs(ns) + abs(nd)))
    else:
        if bh < 3:
            return None
        ph = max(along_min, min(along_max, int(abs(vy)), max(1, bh // 2)))
        pw = max(perp_min, min(perp_max, bw, max(perp_min, int(round(0.65 * bw)))))
        if bh <= ph:
            ph = max(1, bh // 2)
        cx = (bx0 + bx1) // 2
        x_offsets = (0,) if rgb is None or bw < pw + 4 else (0, -max(2, pw // 2), max(2, pw // 2))
        nudges = (0,) if scene is None or scene.stride <= 1 else (0, -2, 2)
        for dx_off in x_offsets:
            sx0 = max(0, min(width - pw, cx - pw // 2 + dx_off))
            sx1 = sx0 + pw
            dx0 = max(0, min(width - pw, sx0 + step_x))
            dx1 = dx0 + pw
            for ns in nudges:
                for nd in nudges:
                    if vy >= 0:
                        src = _clamp_box(sx0, by0 + ns, sx1, min(by1, by0 + ns + ph), width, height)
                        dst = _clamp_box(dx0, by1 + nd, dx1, by1 + nd + ph, width, height)
                    else:
                        src = _clamp_box(sx0, max(by0, by1 + ns - ph), sx1, by1 + ns, width, height)
                        dst = _clamp_box(dx0, by0 + nd - ph, dx1, by0 + nd, width, height)
                    if src and dst and not _boxes_overlap(src, dst):
                        candidates.append((src, dst, abs(dx_off) + abs(ns) + abs(nd)))

    if not candidates:
        return None
    if rgb is None or scene is None:
        src, dst, _ = candidates[0]
        return src, dst, 0.0

    best_item: tuple[float, int, Box, Box] | None = None
    for src, dst, pen in candidates:
        bg_known, mu_bg, _ = scene.patch_bg_stats(src)
        if not bg_known:
            if pen == 0:
                return src, dst, 0.0
            continue
        mu_src = _native_mean_luma(rgb, src)
        mu_dst = _native_mean_luma(rgb, dst)
        adv_box = _shift_box(dst, -step_x, -step_y, width, height)
        mu_adv = _native_mean_luma(rgb, adv_box)
        src_c = abs(mu_src - mu_bg)
        dst_c = abs(mu_adv - mu_dst)
        cross_bin_bonus = 32.0 if (int(mu_src // 64.0) != int(mu_bg // 64.0) and int(mu_adv // 64.0) != int(mu_dst // 64.0)) else 0.0
        edge_score = min(src_c, dst_c) + 0.25 * (src_c + dst_c) + cross_bin_bonus
        if best_item is None or (edge_score, -pen) > (best_item[0], best_item[1]):
            best_item = (edge_score, -pen, src, dst)
    if best_item is None:
        src, dst, _ = candidates[0]
        return src, dst, 0.0
    return best_item[2], best_item[3], best_item[0]


class TransportNominator:
    def __init__(self, params: dict):
        self.params = deepcopy(params)
        self.scene = _CausalSceneTracker(self.params)

    def __call__(self, frame: Frame) -> tuple[Probe, ...]:
        """Select bounded, disjoint causal moving-surface source/destination probe pairs."""
        blobs = self.scene.update(frame)
        if not blobs or self.scene.native_wh is None:
            return ()
        w, h = self.scene.native_wh
        cfg = self.scene.cfg
        min_contrast = float(cfg["min_contrast"])
        min_ssd_conf = float(cfg["min_ssd_conf"])
        candidates: list[tuple[float, float, str, Box, Box]] = []
        for b in blobs:
            if b["contrast"] < min_contrast and b["motion_energy"] < min_contrast:
                continue
            if b["ssd_conf"] < min_ssd_conf and b["streak"] < 2:
                continue
            pair = _build_trailing_leading_pair(b, w, h, cfg, rgb=frame.rgb, scene=self.scene)
            if pair is None:
                continue
            src, dst, edge_score = pair
            score = edge_score + (b["motion_energy"] + 0.5 * b["contrast"]) * (1.0 + b["ssd_conf"])
            candidates.append((score, b["contrast"], b["probe_id"], src, dst))
        # Deterministic priority & tie rule before applying overlap/probe/pixel budgets.
        candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))

        max_probes = int(cfg["max_probes"])
        max_pixels = int(cfg["max_pixels"])
        total_px = 0
        chosen: list[Probe] = []
        used_boxes: list[Box] = []
        for _, _, pid, src, dst in candidates:
            if len(chosen) >= max_probes:
                break
            pair_px = (src[2] - src[0]) * (src[3] - src[1]) + (dst[2] - dst[0]) * (dst[3] - dst[1])
            if total_px + pair_px > max_pixels:
                continue
            if any(_boxes_overlap(src, prev) or _boxes_overlap(dst, prev) for prev in used_boxes):
                continue
            chosen.append(Probe(pid, src, dst))
            used_boxes.extend((src, dst))
            total_px += pair_px
        return tuple(chosen)


class TransportArm:
    def __init__(self, role: str, params: dict):
        if role not in ROLES:
            raise ValueError(f"Unknown transport arm role: {role}")
        self.role = role
        self.params = deepcopy(params)
        self.scene = _CausalSceneTracker(self.params)
        self.prev_forecasts: dict[str, tuple[Probe, np.ndarray, np.ndarray]] = {}
        self.streaks: dict[str, int] = {}
        self.cum_llr_bits: dict[str, float] = {}
        self.declared_births: set[str] = set()

    def _causal_blob_for_probe(
        self, probe: Probe, components: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        best: dict[str, Any] | None = None
        best_score = -1.0
        scx = 0.5 * (probe.source_xyxy[0] + probe.source_xyxy[2])
        scy = 0.5 * (probe.source_xyxy[1] + probe.source_xyxy[3])
        dcx = 0.5 * (probe.destination_xyxy[0] + probe.destination_xyxy[2])
        dcy = 0.5 * (probe.destination_xyxy[1] + probe.destination_xyxy[3])
        for c in components:
            bx0, by0, bx1, by1 = c["box_nat"]
            overlaps_src = _boxes_overlap(probe.source_xyxy, c["box_nat"])
            near_dst = (bx0 - 24 <= dcx <= bx1 + 24) and (by0 - 24 <= dcy <= by1 + 24)
            if not (overlaps_src or near_dst):
                continue
            dist = hypot(scx - c["cx"], scy - c["cy"])
            score = (1000.0 if c.get("probe_id") == probe.probe_id else 0.0) - dist
            if score > best_score:
                best_score = score
                best = c
        return best

    def _spatial_donor_boxes(
        self, probe: Probe, width: int, height: int
    ) -> tuple[Box, Box]:
        """Select deterministic disjoint donor footprints from causal frame history."""
        sw = probe.source_xyxy[2] - probe.source_xyxy[0]
        sh = probe.source_xyxy[3] - probe.source_xyxy[1]
        dw = probe.destination_xyxy[2] - probe.destination_xyxy[0]
        dh = probe.destination_xyxy[3] - probe.destination_xyxy[1]
        h_hash = sum(ord(c) for c in probe.probe_id)
        anchors = (
            (0, 0),
            (max(0, width - max(sw, dw)), max(0, height - max(sh, dh))),
            (0, max(0, height - max(sh, dh))),
            (max(0, width - max(sw, dw)), 0),
        )
        for offset in range(len(anchors)):
            ax, ay = anchors[(h_hash + offset) % len(anchors)]
            d_src = _clamp_box(ax, ay, ax + sw, ay + sh, width, height)
            d_dst = _clamp_box(ax, ay, ax + dw, ay + dh, width, height)
            if d_src and d_dst and not _boxes_overlap(d_src, probe.source_xyxy) and not _boxes_overlap(d_dst, probe.destination_xyxy):
                return d_src, d_dst
        return probe.source_xyxy, probe.destination_xyxy

    def _update_birth_evidence(self, frame: Frame, probes: tuple[Probe, ...]) -> None:
        if not self.prev_forecasts:
            return
        cur_ids = {p.probe_id for p in probes}
        for pid in list(self.prev_forecasts.keys()):
            prev_probe, prev_arm_probs, prev_null_probs = self.prev_forecasts[pid]
            if pid not in cur_ids:
                self.streaks.pop(pid, None)
                self.cum_llr_bits.pop(pid, None)
                continue
            src_bin = _bin_from_rgb(frame.rgb, prev_probe.source_xyxy)
            dst_bin = _bin_from_rgb(frame.rgb, prev_probe.destination_xyxy)
            outcome = 4 * src_bin + dst_bin
            p_arm = max(1e-12, float(prev_arm_probs[outcome]))
            p_null = max(1e-12, float(prev_null_probs[outcome]))
            self.streaks[pid] = self.streaks.get(pid, 0) + 1
            self.cum_llr_bits[pid] = self.cum_llr_bits.get(pid, 0.0) + (log2(p_arm) - log2(p_null))
        self.prev_forecasts.clear()

    def _compute_probe_forecast(
        self,
        frame: Frame,
        idx: int,
        probes: tuple[Probe, ...],
        components: list[dict[str, Any]],
    ) -> tuple[np.ndarray, np.ndarray, Box | None]:
        p = probes[idx]
        w, h = frame.rgb.shape[1], frame.rgb.shape[0]
        cfg = self.scene.cfg
        eps = float(cfg["eps_floor"])

        scene_src = self.scene.scene_row_prior(p.source_xyxy)
        scene_dst = self.scene.scene_row_prior(p.destination_xyxy)
        null_joint = np.outer(scene_src, scene_dst).reshape(16)
        null_joint /= float(null_joint.sum())

        if self.role == "path_only":
            return null_joint, null_joint, None

        comp = self._causal_blob_for_probe(p, components)
        mu_src_now = _native_mean_luma(frame.rgb, p.source_xyxy)
        mu_dst_now = _native_mean_luma(frame.rgb, p.destination_xyxy)

        if comp is not None:
            vx, vy = float(comp["vx"]), float(comp["vy"])
            ssd_conf = float(comp["ssd_conf"])
            birth_cand = comp["box_nat"]
        else:
            dx_c = 0.5 * ((p.destination_xyxy[0] + p.destination_xyxy[2]) - (p.source_xyxy[0] + p.source_xyxy[2]))
            dy_c = 0.5 * ((p.destination_xyxy[1] + p.destination_xyxy[3]) - (p.source_xyxy[1] + p.source_xyxy[3]))
            norm = max(1.0, hypot(dx_c, dy_c))
            vx = (dx_c / norm) * float(p.destination_xyxy[2] - p.destination_xyxy[0])
            vy = (dy_c / norm) * float(p.destination_xyxy[3] - p.destination_xyxy[1])
            ssd_conf = 0.25
            birth_cand = _clamp_box(
                min(p.source_xyxy[0], p.destination_xyxy[0]),
                min(p.source_xyxy[1], p.destination_xyxy[1]),
                max(p.source_xyxy[2], p.destination_xyxy[2]),
                max(p.source_xyxy[3], p.destination_xyxy[3]),
                w,
                h,
            )

        pi_move = float(
            np.clip(
                float(cfg["motion_prob"]) * (0.35 + 0.75 * ssd_conf),
                0.05,
                0.92,
            )
        )

        # Predict arriving patch luminance behind destination in frame t.
        step_x = int(round(vx))
        step_y = int(round(vy))
        if step_x == 0 and step_y == 0:
            step_x = int(np.sign(p.destination_xyxy[0] - p.source_xyxy[0]))
            step_y = int(np.sign(p.destination_xyxy[1] - p.source_xyxy[1]))

        if self.role == "wrong_source":
            if len(probes) >= 2:
                donor = probes[(idx + 1) % len(probes)]
                d_comp = self._causal_blob_for_probe(donor, components)
                if d_comp is not None:
                    d_step_x = int(round(d_comp["vx"]))
                    d_step_y = int(round(d_comp["vy"]))
                else:
                    d_step_x, d_step_y = step_x, step_y
                adv_donor_box = _shift_box(donor.destination_xyxy, -d_step_x, -d_step_y, w, h)
                mu_adv = _native_mean_luma(frame.rgb, adv_donor_box)
                bg_known, mu_bg, std_bg = self.scene.patch_bg_stats(donor.source_xyxy)
            else:
                d_src_box, d_dst_box = self._spatial_donor_boxes(p, w, h)
                mu_adv = _native_mean_luma(frame.rgb, d_dst_box)
                bg_known, mu_bg, std_bg = self.scene.patch_bg_stats(d_src_box)
        else:
            adv_box = _shift_box(p.destination_xyxy, -step_x, -step_y, w, h)
            mu_adv = _native_mean_luma(frame.rgb, adv_box)
            bg_known, mu_bg, std_bg = self.scene.patch_bg_stats(p.source_xyxy)

        sigma_adv = float(cfg["sigma_adv"])
        sigma_stay = float(cfg["sigma_stay"])
        p_adv = _gaussian_4bins(mu_adv, sigma_adv, eps)
        p_stay_dst = _gaussian_4bins(mu_dst_now, sigma_stay, eps)

        if bg_known:
            p_bg = _gaussian_4bins(mu_bg, std_bg, eps)
        else:
            # Explicit unknown-background state: blend wide fallback around scene prior.
            p_bg = 0.7 * scene_src + 0.3 * _gaussian_4bins(mu_src_now, float(cfg["sigma_unknown_bg"]), eps)
            p_bg /= float(p_bg.sum())

        p_stay_src = _gaussian_4bins(mu_src_now, sigma_stay, eps)

        # Shared transport mixture (Z=1 moving together vs Z=0 stalled/global illumination drift).
        move_joint = np.outer(p_bg, p_adv)
        stay_base = np.outer(p_stay_src, p_stay_dst)
        shift_step = float(cfg["illum_shift_step"])
        illum_joint = (
            np.outer(_gaussian_4bins(mu_src_now + shift_step, sigma_stay, eps), _gaussian_4bins(mu_dst_now + shift_step, sigma_stay, eps))
            + np.outer(_gaussian_4bins(mu_src_now - shift_step, sigma_stay, eps), _gaussian_4bins(mu_dst_now - shift_step, sigma_stay, eps))
        ) * 0.5
        w_illum = float(cfg["illum_corr_weight"])
        stall_joint = (1.0 - w_illum) * stay_base + w_illum * illum_joint
        coupled_joint = pi_move * move_joint + (1.0 - pi_move) * stall_joint

        if self.role == "destination_only":
            p_dst_marg = coupled_joint.sum(axis=0)
            joint = np.outer(scene_src, p_dst_marg).reshape(16)
            return joint, null_joint, birth_cand

        if self.role == "independent":
            p_src_marg = coupled_joint.sum(axis=1)
            p_dst_marg = coupled_joint.sum(axis=0)
            joint = np.outer(p_src_marg, p_dst_marg).reshape(16)
            return joint, null_joint, birth_cand

        return coupled_joint.reshape(16), null_joint, birth_cand

    def __call__(self, frame: Frame, probes: tuple[Probe, ...]) -> Mapping[str, Forecast]:
        """Issue normalized 16-bin joint forecasts per probe and optional causal birth now."""
        components = self.scene.update(
            frame,
            extract_components=bool(probes) and self.role != "path_only",
            update_background=self.role != "path_only",
        )
        self._update_birth_evidence(frame, probes)

        cfg = self.scene.cfg
        eps = float(cfg["eps_floor"])
        min_streak = int(cfg["birth_min_streak"])
        birth_thresh = float(cfg["birth_threshold_bits"])
        w, h = frame.rgb.shape[1], frame.rgb.shape[0]

        out: dict[str, Forecast] = {}
        for idx, p in enumerate(probes):
            joint, null_joint, birth_cand = self._compute_probe_forecast(frame, idx, probes, components)
            probs = _normalize_joint(joint, eps)
            null_norm = np.asarray(_normalize_joint(null_joint, eps), dtype=np.float64)
            self.prev_forecasts[p.probe_id] = (p, np.asarray(probs, dtype=np.float64), null_norm)

            birth_xyxy: Box | None = None
            if (
                p.probe_id not in self.declared_births
                and birth_cand is not None
                and self.streaks.get(p.probe_id, 0) >= min_streak
                and self.cum_llr_bits.get(p.probe_id, 0.0) >= birth_thresh
            ):
                checked_box_area(birth_cand, w, h)
                birth_xyxy = birth_cand
                self.declared_births.add(p.probe_id)

            out[p.probe_id] = Forecast(probabilities=probs, cost_bits=0.0, birth_xyxy=birth_xyxy)
        return out


def make_experiment(params: dict):
    """Keep mutable parameters, background history and birth decisions local to each arm."""
    nominate = TransportNominator(deepcopy(params))
    return nominate, {role: TransportArm(role, deepcopy(params)) for role in ROLES}
