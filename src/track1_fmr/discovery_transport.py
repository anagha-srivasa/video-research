"""Blind causal transport nomination and five-arm predictive experiment."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from math import erf, hypot, log2, sqrt
from typing import Any

import cv2
import numpy as np
from scipy import ndimage

from track1_fmr.discovery_backbone import ROLES
from track1_fmr.discovery_replay import Box, Forecast, Frame, Probe, checked_box_area

_LUMA_WEIGHTS = np.array([77, 150, 29], dtype=np.int64)
_INV_SQRT2 = 1.0 / sqrt(2.0)

DEFAULT_PARAMS: dict[str, Any] = {
    "grid_max_dim": 480,
    "min_clean_frames": 4,
    "bg_alpha": 0.05,
    "motion_thresh": 10.0,
    "bg_thresh": 12.0,
    "min_blob_area_grid": 4,
    "max_search_disp_grid": 8,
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


class _CausalSceneTracker:
    """Self-contained causal background, illumination, component, and displacement state."""

    def __init__(self, params: dict[str, Any]) -> None:
        self.cfg = DEFAULT_PARAMS | params
        self.stride: int = 1
        self.native_wh: tuple[int, int] | None = None
        self.grid_wh: tuple[int, int] | None = None
        self.last_index: int = -1
        self.prev_y: np.ndarray | None = None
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
        h, w = rgb.shape[:2]
        if self.stride == 1:
            small = rgb
        else:
            wg, hg = self.grid_wh
            small = cv2.resize(rgb, (wg, hg), interpolation=cv2.INTER_AREA)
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
        px0 = max(0, gx0 - pad)
        py0 = max(0, gy0 - pad)
        px1 = min(wg, gx1 + pad)
        py1 = min(hg, gy1 + pad)
        ph, pw = py1 - py0, px1 - px0
        target = self.y_grid[py0:py1, px0:px1] - self.delta_step
        prev = self.prev_y

        ref0 = prev[py0:py1, px0:px1]
        ssd_zero = float(np.mean((target - ref0) ** 2))
        if ssd_zero <= 1e-6:
            return 0.0, 0.0, 0.0

        r_max = min(int(self.cfg["max_search_disp_grid"]), max(2, max(wg, hg) // 2))
        best_dx, best_dy = 0, 0
        best_ssd = ssd_zero
        # Coarse search (step 2 when radius > 4), then local +/-1 refinement.
        step = 2 if r_max > 4 else 1
        for dy in range(-r_max, r_max + 1, step):
            sy0 = py0 - dy
            sy1 = sy0 + ph
            if sy0 < 0 or sy1 > hg:
                continue
            for dx in range(-r_max, r_max + 1, step):
                if dx == 0 and dy == 0:
                    continue
                sx0 = px0 - dx
                sx1 = sx0 + pw
                if sx0 < 0 or sx1 > wg:
                    continue
                cand = prev[sy0:sy1, sx0:sx1]
                ssd = float(np.mean((target - cand) ** 2))
                if ssd < best_ssd:
                    best_ssd, best_dx, best_dy = ssd, dx, dy
        if step > 1:
            cdx, cdy = best_dx, best_dy
            for dy in range(cdy - 1, cdy + 2):
                sy0 = py0 - dy
                sy1 = sy0 + ph
                if sy0 < 0 or sy1 > hg:
                    continue
                for dx in range(cdx - 1, cdx + 2):
                    if dx == 0 and dy == 0:
                        continue
                    sx0 = px0 - dx
                    sx1 = sx0 + pw
                    if sx0 < 0 or sx1 > wg:
                        continue
                    cand = prev[sy0:sy1, sx0:sx1]
                    ssd = float(np.mean((target - cand) ** 2))
                    if ssd < best_ssd:
                        best_ssd, best_dx, best_dy = ssd, dx, dy
        if best_dx == 0 and best_dy == 0:
            return 0.0, 0.0, 0.0
        conf = max(0.0, min(1.0, 1.0 - best_ssd / max(ssd_zero, 1e-3)))
        return float(best_dx), float(best_dy), conf

    def _refine_native_velocity(
        self,
        prev_rgb_crop_box: Box | None,
        cur_rgb: np.ndarray,
        comp_native: Box,
        vx_init: float,
        vy_init: float,
    ) -> tuple[float, float]:
        """Keep exact grid-scaled velocity; fast sub-stride refinement happens via tracker continuity."""
        del prev_rgb_crop_box, cur_rgb, comp_native
        return vx_init, vy_init

    def update(self, frame: Frame) -> list[dict[str, Any]]:
        if frame.index == self.last_index:
            return self.last_components
        h, w = frame.rgb.shape[:2]
        if self.native_wh is None:
            self.native_wh = (w, h)
            gmax = int(self.cfg["grid_max_dim"])
            self.stride = max(1, (max(h, w) + gmax - 1) // gmax) if max(h, w) > gmax else 1
            wg = max(1, (w + self.stride - 1) // self.stride) if self.stride > 1 else w
            hg = max(1, (h + self.stride - 1) // self.stride) if self.stride > 1 else h
            self.grid_wh = (wg, hg)
            self.scene_row_hist = np.full((8, 4), float(self.cfg["dirichlet_alpha"]), dtype=np.float64)

        y = self._grid_luma(frame.rgb)
        hg, wg = y.shape
        self.y_grid = y

        # Update causal spatial-band luma histogram (8 vertical rows x 4 luma bins).
        bins = np.clip((y // 64.0).astype(np.int32), 0, 3)
        band_idx = np.clip((np.arange(hg, dtype=np.int32) * 8) // max(1, hg), 0, 7)
        for b in range(8):
            rows_b = bins[band_idx == b]
            if rows_b.size:
                self.scene_row_hist[b] += np.bincount(rows_b.ravel(), minlength=4)

        if frame.index == 0 or self.prev_y is None:
            self.bg_mean = y.copy()
            self.bg_mad = np.full((hg, wg), 4.0, dtype=np.float32)
            self.clean_count = np.zeros((hg, wg), dtype=np.int32)
            self.prev_y = y.copy()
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
        if np.any(fg_bg_mask) and np.any(bg_known):
            med_w = max(8, wg // 2)
            med_h = max(8, hg // 2)
            bg_small = cv2.resize(
                np.clip(self.bg_mean, 0.0, 255.0).astype(np.uint8),
                (med_w, med_h),
                interpolation=cv2.INTER_NEAREST,
            )
            k_med = max(5, min(25, (min(med_h, med_w) // 2) | 1))
            if k_med % 2 == 0:
                k_med += 1
            med_small = cv2.medianBlur(bg_small, k_med)
            neighbor_bg = cv2.resize(med_small, (wg, hg), interpolation=cv2.INTER_NEAREST).astype(np.float32)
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

        # Current occupied pixels exclude trails that already reverted back to clean bg_mean.
        occ_now = np.where(bg_known, fg_bg_mask | (diff_mask & fg_bg_mask), diff_mask) | occ_extra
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

        # Extract connected components of current foreground/motion that overlap recent change.
        min_area = int(self.cfg["min_blob_area_grid"])
        if wg * hg <= 4096:
            min_area = min(min_area, 2)
        unknown_fg = (~bg_known) & (np.abs(y - self.bg_mean) > fg_thresh)
        active_pixels = np.where(bg_known, fg_bg_mask, diff_mask | unknown_fg) | occ_extra
        if not np.any(active_pixels) or not np.any(diff_mask):
            self.prev_y = y.copy()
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
            vx_g, vy_g, ssd_conf = self._estimate_component_velocity(gx0, gy0, gx1, gy1)
            bx0 = max(0, int(round(gx0 * sx_scale)))
            by0 = max(0, int(round(gy0 * sy_scale)))
            bx1 = min(w, max(bx0 + 1, int(round(gx1 * sx_scale))))
            by1 = min(h, max(by0 + 1, int(round(gy1 * sy_scale))))
            cx = 0.5 * (bx0 + bx1)
            cy = 0.5 * (by0 + by1)
            area_bg_known = float(np.mean(bg_known[gy0:gy1, gx0:gx1]))
            contrast = float(np.mean(np.abs(y[gy0:gy1, gx0:gx1] - self.bg_mean[gy0:gy1, gx0:gx1])))
            motion_energy = float(np.mean(d_frame[gy0:gy1, gx0:gx1]))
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
            b["vx"], b["vy"] = self._refine_native_velocity(None, frame.rgb, b["box_nat"], vx, vy)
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
    blob: dict[str, Any], width: int, height: int, cfg: dict[str, Any]
) -> tuple[Box, Box] | None:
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

    if abs(vx) >= abs(vy):
        if bw < 3:
            return None
        pw = max(along_min, min(along_max, int(abs(vx)), max(1, bw // 2)))
        ph = max(perp_min, min(perp_max, bh, max(perp_min, int(round(0.75 * bh)))))
        if bw <= pw:
            pw = max(1, bw // 2)
        cy = (by0 + by1) // 2
        sy0 = max(0, min(height - ph, cy - ph // 2))
        sy1 = sy0 + ph
        dy_shift = int(round(vy))
        dy0 = max(0, min(height - ph, sy0 + dy_shift))
        dy1 = dy0 + ph
        if vx >= 0:
            src = _clamp_box(bx0, sy0, bx0 + pw, sy1, width, height)
            dst = _clamp_box(bx1, dy0, bx1 + pw, dy1, width, height)
        else:
            src = _clamp_box(bx1 - pw, sy0, bx1, sy1, width, height)
            dst = _clamp_box(bx0 - pw, dy0, bx0, dy1, width, height)
    else:
        if bh < 3:
            return None
        ph = max(along_min, min(along_max, int(abs(vy)), max(1, bh // 2)))
        pw = max(perp_min, min(perp_max, bw, max(perp_min, int(round(0.75 * bw)))))
        if bh <= ph:
            ph = max(1, bh // 2)
        cx = (bx0 + bx1) // 2
        sx0 = max(0, min(width - pw, cx - pw // 2))
        sx1 = sx0 + pw
        dx_shift = int(round(vx))
        dx0 = max(0, min(width - pw, sx0 + dx_shift))
        dx1 = dx0 + pw
        if vy >= 0:
            src = _clamp_box(sx0, by0, sx1, by0 + ph, width, height)
            dst = _clamp_box(dx0, by1, dx1, by1 + ph, width, height)
        else:
            src = _clamp_box(sx0, by1 - ph, sx1, by1, width, height)
            dst = _clamp_box(dx0, by0 - ph, dx1, by0, width, height)

    if src is None or dst is None or _boxes_overlap(src, dst):
        return None
    return src, dst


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
        candidates: list[tuple[float, float, str, Box, Box]] = []
        for b in blobs:
            pair = _build_trailing_leading_pair(b, w, h, cfg)
            if pair is None:
                continue
            src, dst = pair
            score = (b["motion_energy"] + 0.5 * b["contrast"]) * (1.0 + b["ssd_conf"])
            candidates.append((score, b["contrast"], b["probe_id"], src, dst))
        # Deterministic priority & tie rule before applying overlap/probe/pixel budgets.
        candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))

        chosen: list[Probe] = []
        used_boxes: list[Box] = []
        for _, _, pid, src, dst in candidates:
            if any(_boxes_overlap(src, prev) or _boxes_overlap(dst, prev) for prev in used_boxes):
                continue
            chosen.append(Probe(pid, src, dst))
            used_boxes.extend((src, dst))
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
                float(cfg["motion_prob"]) * (0.7 + 0.35 * ssd_conf),
                0.08,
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
        p_dst_marg = pi_move * p_adv + (1.0 - pi_move) * p_stay_dst

        if self.role == "destination_only":
            joint = np.outer(scene_src, p_dst_marg).reshape(16)
            return joint, null_joint, birth_cand

        if bg_known:
            p_bg = _gaussian_4bins(mu_bg, std_bg, eps)
        else:
            # Explicit unknown-background state: blend wide fallback around scene prior.
            p_bg = 0.7 * scene_src + 0.3 * _gaussian_4bins(mu_src_now, float(cfg["sigma_unknown_bg"]), eps)
            p_bg /= float(p_bg.sum())

        p_stay_src = _gaussian_4bins(mu_src_now, sigma_stay, eps)
        p_src_marg = pi_move * p_bg + (1.0 - pi_move) * p_stay_src

        if self.role == "independent":
            joint = np.outer(p_src_marg, p_dst_marg).reshape(16)
            return joint, null_joint, birth_cand

        # coupled and wrong_source mix shared transport (Z=1) with stalled/nuisance dynamics (Z=0).
        move_joint = np.outer(p_bg, p_adv)
        stay_base = np.outer(p_stay_src, p_stay_dst)
        shift_step = float(cfg["illum_shift_step"])
        illum_joint = (
            np.outer(_gaussian_4bins(mu_src_now + shift_step, sigma_stay, eps), _gaussian_4bins(mu_dst_now + shift_step, sigma_stay, eps))
            + np.outer(_gaussian_4bins(mu_src_now - shift_step, sigma_stay, eps), _gaussian_4bins(mu_dst_now - shift_step, sigma_stay, eps))
        ) * 0.5
        w_illum = float(cfg["illum_corr_weight"])
        stall_joint = (1.0 - w_illum) * stay_base + w_illum * illum_joint
        joint = (pi_move * move_joint + (1.0 - pi_move) * stall_joint).reshape(16)
        return joint, null_joint, birth_cand

    def __call__(self, frame: Frame, probes: tuple[Probe, ...]) -> Mapping[str, Forecast]:
        """Issue normalized 16-bin joint forecasts per probe and optional causal birth now."""
        components = self.scene.update(frame)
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
