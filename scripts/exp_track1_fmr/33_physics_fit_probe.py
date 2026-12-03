"""Fit-only, one-frame tests of advection, partial occupancy and background reappearance."""

from dataclasses import dataclass
import json
from math import ceil, floor, hypot
from pathlib import Path

import numpy as np

from pipeline.common import ROOT, digest
from track1_fmr.cctv_data import iter_clip
from track1_fmr.discovery_backbone import FOLDS, RUNS, _training_catalog, _versions
from track1_fmr.discovery_bridge_plan import FIT_CLIPS, PARAMS
from track1_fmr.discovery_replay import _frame
from track1_fmr.discovery_transport import (
    TransportNominator,
    _native_mean_luma,
    _rgb_luma_crop,
)

FRAMES = 120
DEST_METHODS = ("stay", "integer", "forward", "reverse")
STRATA = ("weak_texture", "aligned", "transverse", "narrow")


def luma(rgb, box):
    x0, y0, x1, y1 = box
    return _rgb_luma_crop(rgb, y0, y1, x0, x1).astype(np.float64)


def warp(rgb, box, vx, vy):
    """Sample the donor I_t(x-v); require the entire true interpolation footprint."""
    x0, y0, x1, y1 = box
    dx, dy = -vx, -vy
    ix, iy = floor(dx), floor(dy)
    if (
        x0 + ix < 0
        or y0 + iy < 0
        or x1 + ceil(dx) > rgb.shape[1]
        or y1 + ceil(dy) > rgb.shape[0]
    ):
        return None
    out = np.zeros((y1 - y0, x1 - x0), dtype=np.float64)
    for j, wy in ((iy, 1 - (dy - iy)), (iy + 1, dy - iy)):
        for i, wx in ((ix, 1 - (dx - ix)), (ix + 1, dx - ix)):
            if wx and wy:
                out += (wx * wy) * luma(rgb, (x0 + i, y0 + j, x1 + i, y1 + j))
    return out


def gradient_stratum(patch, vx, vy):
    """Use only anchor appearance and estimated velocity. Classify normal-flow support."""
    if min(patch.shape) < 2:
        return "narrow"
    gx = patch[:-1, 1:] - patch[:-1, :-1]
    gy = patch[1:, :-1] - patch[:-1, :-1]
    total = float(np.mean(gx**2 + gy**2))
    if total < 4:  # RMS contrast below two brightness levels/pixel
        return "weak_texture"
    along = float(np.mean((vx * gx + vy * gy) ** 2)) / hypot(vx, vy) ** 2
    return "aligned" if along >= 0.5 * total else "transverse"


@dataclass
class Observation:
    clip: str
    stratum: str | None
    destination: dict | None
    source: dict | None
    repeated_frame: bool


def read_clip(clip):
    nominate = TransportNominator(PARAMS)
    pending, rows = [], []
    repeated_transitions = 0
    previous = None
    for i, sample in enumerate(iter_clip(clip, stop=FRAMES, with_targets=False)):
        frame = _frame(sample, i, clip["id"], previous)
        repeated = previous is not None and np.array_equal(frame.rgb, previous.rgb)
        repeated_transitions += repeated
        # Score only frozen numeric forecasts from the preceding iteration.
        for probe, stratum, dest_preds, source_preds in pending:
            dest = None
            if dest_preds is not None:
                target = luma(frame.rgb, probe.destination_xyxy)
                x0, y0, x1, y1 = probe.destination_xyxy
                dest = dict(
                    target=float(target.mean()),
                    means={k: float(v.mean()) for k, v in dest_preds.items()},
                    pixel_mae={
                        k: float(np.abs(v - target).mean())
                        for k, v in dest_preds.items()
                    },
                    pixels=target.size,
                    crop_identical=np.array_equal(
                        frame.rgb[y0:y1, x0:x1], previous.rgb[y0:y1, x0:x1]
                    ),
                )
            if source_preds is not None:
                source_preds["target"] = _native_mean_luma(frame.rgb, probe.source_xyxy)
            rows.append(Observation(clip["id"], stratum, dest, source_preds, repeated))
        pending = []
        if i < FRAMES - 1:
            probes = nominate(frame)
            parents = {b["probe_id"]: b for b in nominate.scene.last_components}
            for probe in probes:
                b = parents[probe.probe_id]
                vx, vy = b["vx"], b["vy"]
                box = probe.destination_xyxy
                stay = luma(frame.rgb, box)
                dest_preds = dict(
                    stay=stay,
                    integer=warp(frame.rgb, box, round(vx), round(vy)),
                    forward=warp(frame.rgb, box, vx, vy),
                    reverse=warp(frame.rgb, box, -vx, -vy),
                )
                stratum = gradient_stratum(stay, vx, vy)
                if any(v is None for v in dest_preds.values()):
                    dest_preds = None
                    stratum = None
                known, bg, _ = nominate.scene.patch_bg_stats(probe.source_xyxy)
                src_preds = (
                    dict(
                        stay=_native_mean_luma(frame.rgb, probe.source_xyxy),
                        background=bg,
                    )
                    if known
                    else None
                )
                pending.append((probe, stratum, dest_preds, src_preds))
        previous = frame
    if i + 1 != FRAMES:
        raise ValueError("Incomplete fit prefix")
    return rows, repeated_transitions


def mix_weight(records, method):
    # Fit the change from the stationary forecast. Fit pairs carry equal weight.
    x = np.array([r["means"][method] - r["means"]["stay"] for r in records])
    y = np.array([r["target"] - r["means"]["stay"] for r in records])
    xx = float(x @ x)
    return float(np.clip((x @ y) / xx, 0, 1)) if xx > 0 else 0.0


def summary(rows):
    dst = [r.destination for r in rows if r.destination is not None]
    src = [r.source for r in rows if r.source is not None]
    dst_mae = (
        {
            k: float(np.mean([abs(r["means"][k] - r["target"]) for r in dst]))
            for k in (*DEST_METHODS, "mixture_forward", "mixture_reverse")
        }
        if dst
        else None
    )
    pixel_mae = (
        {k: float(np.mean([r["pixel_mae"][k] for r in dst])) for k in DEST_METHODS}
        if dst
        else None
    )
    src_mae = (
        {
            k: float(np.mean([abs(r[k] - r["target"]) for r in src]))
            for k in ("stay", "background")
        }
        if src
        else None
    )
    return dict(
        nominated=len(rows),
        destination_valid=len(dst),
        border_exclusions=len(rows) - len(dst),
        identical_native_rgb_destination_crops=sum(
            int(r["crop_identical"]) for r in dst
        ),
        destination_pixels=sum(r["pixels"] for r in dst),
        patch_mean_mae=dst_mae,
        mean_of_patch_pixel_mae=pixel_mae,
        source_known=len(src),
        source_unknown=len(rows) - len(src),
        source_patch_mean_mae=src_mae,
    )


def synthetic_controls():
    # A continuous plane with exact RGB integer samples and known subpixel translation.
    y, x = np.mgrid[:32, :32]

    def rgb(a):
        return np.repeat(a.astype(np.uint8)[..., None], 3, axis=2)

    image = rgb(16 + 4 * x + 2 * y)
    box = (8, 8, 13, 13)
    future = luma(rgb(16 + 4 * x + 2 * y - 2), box)
    errors = {}
    for name, u in (
        ("stay", 0),
        ("integer", round(0.5)),
        ("forward", 0.5),
        ("reverse", -0.5),
    ):
        errors[name] = float(np.abs(warp(image, box, u, 0) - future).mean())
    assert errors == {"stay": 2, "integer": 2, "forward": 0, "reverse": 4}
    # A physically static plane plus a global minus-two illumination step
    # produces exactly the same pixels as the translated plane over this patch.
    illumination = luma(image, box) - 2
    assert np.array_equal(illumination, future)
    assert warp(image, (0, 0, 4, 4), 0.5, 0) is None
    assert warp(image, (28, 28, 32, 32), 0, 0) is not None
    return dict(
        known_velocity_px=[0.5, 0],
        patch_mae=errors,
        indistinguishable_static_illumination_step=-2,
        common_border_check=True,
    )


def main():
    controls = synthetic_controls()
    catalog, index = _training_catalog()
    protocol = RUNS / "transport_fold2_heldout_v1/protocol.json"
    plan = json.loads(protocol.read_text())
    fold = plan["development_fold"]
    train_ids = json.loads(FOLDS.read_text())["folds"]["camera_folds"][fold["name"]][
        "train_clips"
    ]
    if not (
        set(FIT_CLIPS) == set(fold["fit_clips"]) <= set(train_ids)
        and len({index[c]["camera"] for c in FIT_CLIPS}) == len(FIT_CLIPS) == 5
        and PARAMS == plan["params"]
        and digest(catalog) == plan["train_sha256"]
        and digest(FOLDS) == fold["roster_sha256"]
        and _versions() == plan["versions"]
    ):
        raise ValueError("Fit selection, catalog or runtime changed")
    for name, expected in plan["sources"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    rows = []
    repeated_counts = {}
    for cid in FIT_CLIPS:
        clip = index[cid]
        for key in ("media", "timeline"):
            if digest(ROOT / clip[key]) != clip[key + "_sha256"]:
                raise ValueError(f"Fit input changed for {cid}")
        observations, repeated_counts[clip["camera"]] = read_clip(clip)
        rows.extend(observations)

    camera_results = {}
    for cid in FIT_CLIPS:
        other = [
            r.destination for r in rows if r.clip != cid and r.destination is not None
        ]
        local = [r for r in rows if r.clip == cid]
        weights = {k: mix_weight(other, k) for k in ("forward", "reverse")}
        for r in local:
            if r.destination:
                means = r.destination["means"]
                for k, a in weights.items():
                    means["mixture_" + k] = means["stay"] + a * (
                        means[k] - means["stay"]
                    )
        camera_results[index[cid]["camera"]] = dict(
            clip=cid, mixed_on_other_fit_cameras=weights, **summary(local)
        )
    print(
        json.dumps(
            dict(
                kind="fit_only_one_frame_photometric_diagnostic",
                protocol_sha256=digest(protocol),
                script_sha256=digest(Path(__file__)),
                frames_per_camera=FRAMES,
                transitions=len(FIT_CLIPS) * (FRAMES - 1),
                synthetic=controls,
                units="Native luma levels (77R+150G+29B)/256; each nominated patch is equally weighted.",
                selection="All nominated pairs. Whole destination patch dropped if any donor footprint leaves image; source scored separately when tracker marks background known.",
                mixture="LOFO pooled least squares for fraction in [0,1] of signed predicted mean-luma change; forward and reverse fitted separately on four other fit cameras.",
                gradient="Patch RMS gradient below 2 levels/pixel is weak. Otherwise aligned if at least half gradient energy is parallel to velocity; patches under two pixels wide or tall are narrow.",
                pooled=summary(rows),
                posthoc_repeated_native_rgb_transitions_by_camera=repeated_counts,
                posthoc_by_identical_full_rgb={
                    str(repeated): summary(
                        [r for r in rows if r.repeated_frame == repeated]
                    )
                    for repeated in (True, False)
                },
                by_camera=camera_results,
                destination_by_gradient={
                    s: summary([r for r in rows if r.stratum == s]) for s in STRATA
                },
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
