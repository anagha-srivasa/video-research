import importlib.util
from pathlib import Path
import struct

import cv2
import numpy as np
import pytest
from track1_fmr.cdnet import read_spatial_roi

SPEC = importlib.util.spec_from_file_location(
    "change_probe", Path(__file__).resolve().parents[1] / "scripts/exp_track1_fmr/13_cctv_change_probe.py")
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def test_cdnet_shadow_is_background_and_ignore_codes_do_not_score():
    labels = np.array([[255, 255, 0, 50, 85, 170, 255]], np.uint8)
    mask = np.array([[True, False, False, True, True, True, False]])
    roi = np.array([[True, True, True, True, True, True, False]])
    assert probe.confusion(mask, labels, roi, "cdnet").tolist() == [1, 1, 1, 1]


def test_full_support_eight_bit_two_color_bitmap_on_native_canvas(tmp_path):
    path = tmp_path / "ROI.bmp"
    palette = bytes.fromhex("00000000ffffff00")
    pixels = bytes([1]) * (8 * 4)
    header = struct.pack("<2sIHHI", b"BM", 62 + len(pixels), 0, 0, 62)
    info = struct.pack("<IiiHHIIiiII", 40, 8, 4, 1, 8, 0, len(pixels), 0, 0, 2, 2)
    path.write_bytes(header + info + palette + pixels)
    roi, source_wh = read_spatial_roi(path, 6, 4)
    assert source_wh == (8, 4)
    assert roi.shape == (4, 6) and roi.all()
    assert cv2.imwrite(str(path), np.eye(4, 8, dtype=np.uint8) * 255)
    with pytest.raises(ValueError, match="Nonuniform"):
        read_spatial_roi(path, 6, 4)
