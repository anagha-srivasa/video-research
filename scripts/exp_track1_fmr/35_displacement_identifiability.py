"""Synthetic identifiability checks for the transport SSD and stride-sampling kernels."""

from itertools import product
import json

import numpy as np

from track1_fmr.discovery_transport import _CausalSceneTracker, _best_shift_ssd


def displacement_check(reference):
    # Interior patch avoids wrap-around at the right image boundary.
    target = np.roll(reference, 2, axis=1)[17:32, 17:32]

    def residual(dx, dy):
        return float(
            np.square(target - reference[17 - dy : 32 - dy, 17 - dx : 32 - dx]).sum()
        )

    stationary = residual(0, 0)
    dx, dy, best = _best_shift_ssd(target, reference, 17, 17, 0, 0, 4, 1, stationary)
    costs = {shift: residual(*shift) for shift in product(range(-4, 5), repeat=2)}
    optima = [shift for shift, cost in costs.items() if cost == min(costs.values())]
    assert best == min(costs.values()) and (dx, dy) in optima and (2, 0) in optima
    return {
        "estimated_shift_xy": [dx, dy],
        "relative_ssd_improvement_vs_zero": 1 - best / stationary
        if stationary
        else 0.0,
        "number_of_global_ssd_minima": len(optima),
        "truth_is_unique_minimum": len(optima) == 1,
        "selected_ground_truth": (dx, dy) == (2, 0),
    }


def phase_check():
    # Shift a tiny foreground against a constant background at every offset of
    # the sampling lattice. Every scene has identical native area and velocity.
    scene = _CausalSceneTracker({})
    scene.stride = 4
    results = {
        key: {"visible": 0, "nonzero_temporal_residual": 0, "integrated_contrast": []}
        for key in ("stride_pick", "area_mean")
    }
    for x_phase, y_phase in product(range(4), repeat=2):
        previous = np.full((64, 64), 32, dtype=np.uint8)
        x, y = 24 + x_phase, 24 + y_phase
        previous[y : y + 2, x : x + 2] = 192
        current = np.roll(previous, 1, axis=1)
        sensed = []
        for frame in (previous, current):
            rgb = np.repeat(frame[:, :, None], 3, axis=2)
            sensed.append(
                {
                    "stride_pick": scene._grid_luma(rgb),
                    "area_mean": frame.reshape(16, 4, 16, 4).mean(axis=(1, 3)),
                }
            )
        for key, metrics in results.items():
            a, b = (s[key] for s in sensed)
            metrics["visible"] += int(np.any(a > 32))
            metrics["nonzero_temporal_residual"] += int(np.any(a != b))
            # Scale the reduced-grid sum to native pixel units.
            metrics["integrated_contrast"].append(float((a - 32).sum() * 16))
    for metrics in results.values():
        values = metrics.pop("integrated_contrast")
        metrics["native_equivalent_integrated_contrast_range"] = [
            min(values),
            max(values),
        ]
    return {
        "description": "64x64, 2x2 square luma 192 on 32, shift (+1,0), stride 4; exact nonzero contrast in noiseless arithmetic",
        "native_integrated_contrast": 640,
        "lattice_offsets": 16,
        "methods": results,
    }


if __name__ == "__main__":
    y, x = np.mgrid[:48, :48]
    patterns = {
        "vertical_edge": 180.0 * (x >= 24),
        "corner": 180.0 * ((x >= 24) & (y >= 24)),
        "periodic_vertical_bars": 180.0 * ((x // 2) % 2),
        "uniform": np.full(x.shape, 128.0),
    }
    print(
        json.dumps(
            {
                "kind": "deterministic_synthetic_kernel_diagnostic",
                "translation": {
                    "truth_xy": [2, 0],
                    "image_wh": [48, 48],
                    "patch_xyxy": [17, 17, 32, 32],
                    "search_radius": 4,
                    "cases": {
                        name: displacement_check(im) for name, im in patterns.items()
                    },
                },
                "sampling": phase_check(),
            },
            indent=2,
            allow_nan=False,
        )
    )
