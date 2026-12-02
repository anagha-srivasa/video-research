"""Read a CDnet spatial ROI in the coordinate system of the native input."""
import numpy as np


def read_spatial_roi(path, width, height):
    import cv2
    # The traffic bitmap uses one byte per palette index with a two-entry palette.
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Unreadable spatial ROI: {path}")
    roi = image != 0
    source_wh = (roi.shape[1], roi.shape[0])
    if not roi.any():
        raise ValueError(f"Empty spatial ROI: {path}")
    if source_wh != (width, height):
        if not roi.all():
            raise ValueError(f"Nonuniform spatial ROI has the wrong dimensions: {path}")
        roi = np.ones((height, width), dtype=bool)
    return roi, source_wh
