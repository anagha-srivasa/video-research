"""Synthetic, causal-prefix, wrong-donor, and birth contract tests for discovery_transport."""

from __future__ import annotations

import numpy as np

from track1_fmr.discovery_backbone import ROLES
from track1_fmr.discovery_births import ReviewedBirth, score_birth_window
from track1_fmr.discovery_replay import replay_clip
from track1_fmr.discovery_transport import make_experiment


def _sample(clip_id: str, idx: int, rgb: np.ndarray, fps: float = 30.0) -> dict:
    return {
        "clip_id": clip_id,
        "display_index": idx,
        "time_seconds": idx / fps,
        "raw_pts": idx,
        "new_clip": idx == 0,
        "rgb": rgb,
    }


def _moving_square_sequence(
    n_frames: int,
    *,
    hw: tuple[int, int] = (80, 160),
    bg_val: int = 224,
    obj_val: int = 24,
    start_x: int = 16,
    y0: int = 32,
    size: int = 16,
    dx_per_frame: int = 4,
    move_start_frame: int = 5,
    extra_step_schedule: tuple[int, ...] | None = None,
) -> list[dict]:
    h, w = hw
    frames = []
    x = start_x
    for i in range(n_frames):
        rgb = np.full((h, w, 3), bg_val, dtype=np.uint8)
        if i >= move_start_frame:
            step = dx_per_frame if extra_step_schedule is None else extra_step_schedule[i - move_start_frame]
            x += step
        rgb[y0 : y0 + size, x : x + size] = obj_val
        frames.append(_sample("synth", i, rgb))
    return frames


def _run_arms(samples: list[dict], params: dict | None = None, *, clip_id: str = "synth"):
    nominate, arms = make_experiment(params or {})
    committed: list[dict] = []
    scored = list(
        replay_clip(
            samples,
            nominate,
            arms,
            clip_id=clip_id,
            expected_frames=len(samples),
            max_probes=16,
            max_pixels=8192,
            on_commit=committed.append,
        )
    )
    totals = {role: 0.0 for role in ROLES}
    n_probes = 0
    for row in scored:
        for p in row["probes"]:
            n_probes += 1
            for role, score in p["arms"].items():
                totals[role] += score["total_bits"]
    return committed, scored, totals, n_probes


def test_synthetic_translation_exact_bins_and_prefix_invariance() -> None:
    # Spatially varying background row: left (x < 96) is 224 (bin 3), right (x >= 96) is 150 (bin 2).
    # Static background at t=0..4, then dark obj=24 (bin 0) moves from x=36..52 across t=5..17 at +4 px/frame.
    h, w = 80, 160
    samples = []
    for i in range(18):
        rgb = np.full((h, w, 3), 224, dtype=np.uint8)
        rgb[:, 96:] = 150
        if i >= 5:
            x = 20 + 4 * (i - 5)
            rgb[32:48, x : x + 16] = 24
        samples.append(_sample("synth", i, rgb))
    committed_a, scored_a, totals_a, n_probes = _run_arms(samples)

    assert n_probes >= 8
    # Hand-computed outcomes: trailing reveals bin 3 (bg=224), leading receives bin 0 (obj=24).
    outcomes = [
        (p["source_bin"], p["destination_bin"])
        for row in scored_a
        for p in row["probes"]
    ]
    assert (3, 0) in outcomes
    assert totals_a["coupled"] < totals_a["path_only"]
    assert totals_a["coupled"] < totals_a["destination_only"]
    assert totals_a["coupled"] < totals_a["wrong_source"]
    assert totals_a["coupled"] < totals_a["independent"]

    # Prefix invariance: mutate unseen suffix frames (t >= 12) and require bit-identical commits before cut.
    mutated = list(samples)
    for k in range(12, 18):
        mutated[k] = _sample("synth", k, np.full((h, w, 3), 120, dtype=np.uint8))
    committed_b, _, _, _ = _run_arms(mutated)
    assert committed_a[:12] == committed_b[:12]


def test_motionless_lighting_transition_and_empty_prefix() -> None:
    # Pure static scene -> zero probes, zero births.
    static = [_sample("still", i, np.full((64, 96, 3), 100, dtype=np.uint8)) for i in range(10)]
    _, scored_s, _, n_s = _run_arms(static, clip_id="still")
    assert len(scored_s) == 9 and n_s == 0

    # Uniform lighting jump (+64 across whole frame at t=5) -> compensated, zero probes.
    lit = []
    for i in range(10):
        val = 80 if i < 5 else 144
        lit.append(_sample("light", i, np.full((64, 96, 3), val, dtype=np.uint8)))
    _, scored_l, _, n_l = _run_arms(lit, clip_id="light")
    assert len(scored_l) == 9 and n_l == 0

    # Short 2-frame empty prefix -> valid replay with 0 probes.
    short = [_sample("short", i, np.full((64, 96, 3), 50, dtype=np.uint8)) for i in range(2)]
    _, scored_sh, _, n_sh = _run_arms(short, clip_id="short")
    assert len(scored_sh) == 1 and n_sh == 0


def test_unknown_background_preserves_explicit_unknown_state() -> None:
    # Object moves from t=0..4 while min_clean_frames=8 -> bg_known remains False on swept path.
    moving = _moving_square_sequence(
        6, start_x=12, y0=24, size=16, dx_per_frame=4, move_start_frame=1
    )
    params = {"min_clean_frames": 8}
    nominate, arms = make_experiment(params)
    rows = list(
        replay_clip(
            moving,
            nominate,
            arms,
            clip_id="synth",
            expected_frames=6,
            max_probes=16,
            max_pixels=8192,
        )
    )
    assert any(r["probes"] for r in rows)
    first_probe = next(p for r in rows for p in r["probes"])
    src_box = first_probe["source_xyxy"]
    bg_known, _, _ = arms["coupled"].scene.patch_bg_stats(src_box)
    assert bg_known is False


def test_two_object_wrong_source_loses_and_competing_births_score_cleanly() -> None:
    # Top strip: bg=220 (bin 3), dark obj=24 (bin 0) moving right +4/frame from t=5.
    # Bottom strip: bg=28 (bin 0), mid-bright obj=160 (bin 2) moving left -4/frame from t=5.
    h, w = 96, 192
    samples = []
    ax, bx = 20, 140
    top_boxes = []
    bot_boxes = []
    for i in range(15):
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[: h // 2, :] = 220
        rgb[h // 2 :, :] = 28
        if i >= 5:
            ax += 4
            bx -= 4
        rgb[16:32, ax : ax + 16] = 24
        rgb[64:80, bx : bx + 16] = 160
        top_boxes.append((ax, 16, ax + 16, 32))
        bot_boxes.append((bx, 64, bx + 16, 80))
        samples.append(_sample("two", i, rgb))

    params = {"birth_min_streak": 3, "birth_threshold_bits": 1.0}
    _, scored, totals, n_probes = _run_arms(samples, params=params, clip_id="two")
    assert n_probes >= 10
    assert totals["coupled"] < totals["wrong_source"]
    assert totals["coupled"] < totals["path_only"]

    births = [
        ReviewedBirth(entry_index=5, visible_boxes=tuple(top_boxes[5:14])),
        ReviewedBirth(entry_index=5, visible_boxes=tuple(bot_boxes[5:14])),
    ]
    birth_scores = score_birth_window(
        scored,
        clip_id="two",
        start=0,
        stop=14,
        native_wh=(w, h),
        fps=30.0,
        births=births,
        roles=ROLES,
        max_delay_frames=8,
        min_iou=0.5,
        exhaustive=True,
    )
    assert birth_scores["coupled"]["hits"] == 2
    assert birth_scores["coupled"]["false_births"] == 0
    assert birth_scores["path_only"]["hits"] == 0


def test_coupled_beats_independent_on_intermittent_motion() -> None:
    # Clean static bg, then alternating move (+4) and stall (0) transitions so Z in {0, 1} couples source & dst.
    schedule = (4, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4)
    samples = _moving_square_sequence(
        5 + len(schedule),
        hw=(80, 160),
        bg_val=224,
        obj_val=24,
        start_x=16,
        y0=32,
        size=16,
        move_start_frame=5,
        extra_step_schedule=schedule,
    )
    _, _, totals, n_probes = _run_arms(samples, params={"motion_prob": 0.65})
    assert n_probes >= 6
    assert totals["coupled"] < totals["independent"]


def test_stride_border_touching_blob_refinement() -> None:
    # Ensure sub-stride native refinement clamps cleanly near all four frame edges when stride > 1.
    h, w = 480, 480
    samples = []
    grad = np.arange(32, dtype=np.uint8)
    patch = np.broadcast_to(grad[None, :, None], (32, 32, 3)).copy()
    patch[::2, :, :] = (patch[::2, :, :].astype(np.int32) // 2).astype(np.uint8)

    x_left, y_top = 1, 1
    x_right, y_bot = w - 33, h - 33
    for i in range(12):
        rgb = np.full((h, w, 3), 224, dtype=np.uint8)
        if i >= 5:
            x_left += 2
            y_top += 2
            x_right -= 2
            y_bot -= 2
        rgb[y_top : y_top + 32, x_left : x_left + 32] = patch
        rgb[y_bot : y_bot + 32, x_right : x_right + 32] = 28
        samples.append(_sample("border_stride", i, rgb))

    _, scored, totals, n_probes = _run_arms(
        samples,
        params={"grid_max_dim": 160},
        clip_id="border_stride",
    )
    assert len(scored) == 11
    assert n_probes >= 1
    assert all(np.isfinite(v) for v in totals.values())
