"""Calibrated, sparse rigid-patch experiment. Poses map patch to camera."""
import cv2
import numpy as np


def project(points, pose, intrinsics):
    camera = np.asarray(points) @ pose[:, :3].T + pose[:, 3]
    pixels = camera @ intrinsics.T
    return pixels[:, :2] / pixels[:, 2:], camera[:, 2]


def triangulate(first, second, poses, intrinsics, min_angle_deg=2., max_error_px=1.):
    """Two-view reconstruction conditional on supplied calibration and poses."""
    first, second = (np.asarray(x, np.float64) for x in (first, second))
    cameras = [intrinsics @ p for p in poses]
    homogeneous = cv2.triangulatePoints(*cameras, first.T, second.T).T
    rays = []
    for uv, pose in zip((first, second), poses):
        ray = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(intrinsics).T @ pose[:, :3]
        rays.append(ray / np.linalg.norm(ray, axis=1, keepdims=True))
    angle = np.degrees(np.arccos(np.clip(np.sum(rays[0]*rays[1], axis=1), -1., 1.)))
    valid = (angle >= min_angle_deg) & (np.abs(homogeneous[:, 3]) > 1e-10)
    points = np.full((len(first), 3), np.nan)
    points[valid] = homogeneous[valid, :3] / homogeneous[valid, 3:]
    for uv, pose in zip((first, second), poses):
        predicted, depth = project(points, pose, intrinsics)
        valid &= (depth > 0) & (np.linalg.norm(predicted-uv, axis=1) <= max_error_px)
    points[~valid] = np.nan
    return points, valid


def predict_rigid(points, pixels, target, intrinsics, tolerance_px=2.):
    """Predict a hidden target from visible neighbors. Reject inconsistent fits."""
    if len(points) < 6 or not np.isfinite(target).all():
        return None
    ok, rotation, translation, indices = cv2.solvePnPRansac(
        points, pixels, intrinsics, None, iterationsCount=100,
        reprojectionError=tolerance_px, flags=cv2.SOLVEPNP_EPNP)
    if not ok or indices is None or len(indices) < max(6, .8 * len(points)):
        return None
    pose = np.column_stack((cv2.Rodrigues(rotation)[0], translation))
    uv, depth = project(np.atleast_2d(target), pose, intrinsics)
    return uv[0] if depth[0] > 0 else None


def predict_affine(first, current, target):
    design = np.column_stack((first, np.ones(len(first))))
    coefficients, _, rank, _ = np.linalg.lstsq(design, current, rcond=None)
    if rank == 3:
        return np.append(target, 1.) @ coefficients
    return None
