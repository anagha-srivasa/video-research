"""Synthetic calibrated held-out test and real uncalibrated image-warp diagnostic."""
import json
from pathlib import Path

import cv2
import numpy as np
from track1_fmr.rigid_patch import project, triangulate, predict_affine, predict_rigid

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / 'reports/track1_fmr'


def pose(yaw, x):
    return np.column_stack((cv2.Rodrigues(np.array([0., yaw, 0.]))[0], [x, 0., 0.]))


def synthetic(kind):
    errors = {'rigid': [], 'affine': []}
    promoted = 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        patch = rng.uniform([-1., -.8, 3.], [1., .8, 5.], (25, 3))
        k = np.array([[300., 0., 160.], [0., 300., 120.], [0., 0., 1.]])
        poses = [pose(0., 0.), pose(.05, 0. if kind == 'pure_rotation' else .45)]
        history = [project(patch, p, k)[0] + rng.normal(0, .15, (25, 2)) for p in poses]
        reconstructed, valid = triangulate(*history, poses, k)
        promoted += int(valid.sum())
        if kind == 'deformation':
            patch[:, 1] += .35 * np.sin(4 * patch[:, 0])
        current = project(patch, pose(.27, -.35), k)[0]
        neighbors = np.arange(1, len(patch))
        visible = current[neighbors] + rng.normal(0, .15, (24, 2))
        good = valid[neighbors]
        estimates = {'affine': predict_affine(history[1][neighbors], visible, history[1][0]),
                     'rigid': predict_rigid(reconstructed[neighbors][good], visible[good], reconstructed[0], k)}
        for key, prediction in estimates.items():
            if prediction is not None:
                errors[key].append(float(np.linalg.norm(prediction-current[0])))
    return dict(trials=100, initialized_points=2500, promoted=promoted,
                methods={key: summarize(value) for key, value in errors.items()})


def summarize(values):
    return dict(predictions=len(values), mean_error_px=float(np.mean(values)) if values else None,
                within_1px=int(np.count_nonzero(np.asarray(values) <= 1.)))


def image_probe():
    results = {}
    for path in sorted((REPORTS/'observation_identity_v4').glob('*.trace.json')):
        errors = {'affine': [], 'projective': []}
        for event in json.loads(path.read_text())['entities']:
            a, b = [np.asarray(event[name], dtype=float)*256 for name in ('old_anchors', 'new_anchors')]
            if len(a) < 6:
                continue
            # Hold out one correspondence per carrier/frame. Fit both to identical neighbors.
            idx = (event['id'] + event['frame']) % len(a)
            keep = np.arange(len(a)) != idx
            affine = predict_affine(a[keep], b[keep], a[idx])
            matrix, _ = cv2.findHomography(a[keep], b[keep], method=0)
            if matrix is None or affine is None:
                continue
            homogeneous = matrix @ np.append(a[idx], 1.)
            if abs(homogeneous[2]) < 1e-10:
                continue
            for key, estimate in [('affine', affine), ('projective', homogeneous[:2]/homogeneous[2])]:
                errors[key].append(float(np.linalg.norm(estimate-b[idx])))
        results[path.name.split('.')[0]] = {key: summarize(v) for key, v in errors.items()}
    return results


if __name__ == '__main__':
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    result = dict(synthetic={k: synthetic(k) for k in ('rigid', 'pure_rotation', 'deformation')},
                  davis=image_probe())
    out = REPORTS/'rigid_patch_probe_v1'
    out.mkdir(exist_ok=True)
    (out/'result.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result['synthetic'], indent=2))
