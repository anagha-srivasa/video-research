"""Tests for Step 1-5 CCTV experiment modules: folds, burst scorer, persistence verifiers, dual fg, pyramid."""
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from track1_fmr.cctv_bursts import parse_vlm_burst_response, score_predictions_on_bursts
from track1_fmr.cctv_experiment import build_development_folds, paired_camera_bootstrap
from track1_fmr.cctv_models import (
    DetectorTrackerComposite,
    DualForegroundDetector,
    PersistenceControlTracker,
    PyramidMOG2Detector,
    build_step3_5_candidate,
    preprocess_pyramid_gray,
)
from track1_fmr.cctv_runner import MotionDetectorModel


def test_development_folds_and_bootstrap():
    folds = build_development_folds()
    cam_folds = folds['camera_folds']
    assert len(cam_folds) == 4
    seen_cams = []
    seen_clips = []
    for f in cam_folds.values():
        assert len(f['labeled_cameras']) == 3
        assert len(f['unlabeled_cameras']) == 1
        assert not (set(f['held_out_clips']) & set(f['train_clips']))
        seen_cams.extend(f['held_out_cameras'])
        seen_clips.extend(f['held_out_clips'])
    assert len(set(seen_cams)) == 16
    assert len(set(seen_clips)) == 85

    for jf in folds['joint_embargo_folds'].values():
        assert not (set(jf['held_out_clips']) & set(jf['train_clips']))
        assert not (set(jf['held_out_clips']) & set(jf['embargoed_clips']))
        assert not (set(jf['train_clips']) & set(jf['embargoed_clips']))

    a = {'G1': {'known_boxes': 10, 'recall_iou50': 0.3}, 'G2': {'known_boxes': 10, 'recall_iou50': 0.4}}
    b = {'G1': {'known_boxes': 10, 'recall_iou50': 0.2}, 'G2': {'known_boxes': 10, 'recall_iou50': 0.3}}
    boot = paired_camera_bootstrap(a, b, n_resamples=1000, seed=1)
    assert boot['mean_diff'] == pytest.approx(0.1)
    assert boot['ci95_low'] == pytest.approx(0.1)


def test_pyramid_preprocessing_portrait_landscape_and_no_upscale():
    land = np.zeros((1072, 1920, 3), dtype=np.uint8)
    g1, wh1 = preprocess_pyramid_gray(land, max_long_edge=640)
    assert wh1 == (640, 357) and g1.shape == (357, 640)

    port = np.zeros((1920, 1072, 3), dtype=np.uint8)
    g2, wh2 = preprocess_pyramid_gray(port, max_long_edge=640)
    assert wh2 == (357, 640) and g2.shape == (640, 357)

    small = np.zeros((240, 352, 3), dtype=np.uint8)
    g3, wh3 = preprocess_pyramid_gray(small, max_long_edge=640, no_upscale=True)
    assert wh3 == (352, 240) and g3.shape == (240, 352)

    pyr = PyramidMOG2Detector(max_long_edge=640)
    out = pyr.step(port, 0.0)
    assert out.native_wh == (1072, 1920)


def _textured_frame(h=180, w=320, obj_xy=None):
    rng = np.random.default_rng(7)
    bg = rng.integers(30, 50, (h, w, 3), dtype=np.uint8)
    if obj_xy is not None:
        x0, y0 = obj_xy
        # Distinct asymmetric multi-scale target pattern (non-periodic).
        patch = rng.integers(80, 240, (24, 24), dtype=np.uint8)
        patch[4:12, 6:18] = 245
        patch[14:20, 4:10] = 60
        bg[y0:y0 + 24, x0:x0 + 24, 0] = patch
        bg[y0:y0 + 24, x0:x0 + 24, 1] = patch
        bg[y0:y0 + 24, x0:x0 + 24, 2] = 200
    return bg


def test_persistence_verifiers_sustain_stopped_object_and_expire_on_departure():
    # Move textured object for 6 frames, hold stationary for 12 frames (no MOG2 births), then remove object.
    ncc = PersistenceControlTracker(mode='ncc_verify', max_coast_s=5.0, max_unverified_coast_s=0.15)
    mosse = PersistenceControlTracker(mode='mosse_verify', max_coast_s=5.0, max_unverified_coast_s=0.15)
    hold = PersistenceControlTracker(mode='last_box_hold', max_coast_s=5.0)

    for i in range(25):
        t = i / 30.0
        if i < 6:
            xy = (40 + i * 6, 60)
            obs = [[float(xy[0]), float(xy[1]), float(xy[0] + 24), float(xy[1] + 24)]]
        elif i < 18:
            xy = (70, 60)  # Stopped at (70, 60), MOG2 emits nothing.
            obs = []
        else:
            xy = None      # Departed completely!
            obs = []
        rgb = _textured_frame(180, 320, xy)
        gray = rgb[:, :, 1]
        o_ncc = ncc.step_with_gray(obs, t, (320, 180), gray)
        o_mos = mosse.step_with_gray(obs, t, (320, 180), gray)
        o_hld = hold.step_with_gray(obs, t, (320, 180), gray)
        if i == 2:
            assert o_ncc.track_support_source == ['detector']
        if i == 15:
            # While stopped and visible, NCC and MOSSE keep OBSERVED lock, but provenance separates verifier from detector!
            assert o_ncc.track_status == ['OBSERVED']
            assert o_mos.track_status == ['OBSERVED']
            assert o_ncc.track_support_source == ['ncc_verified']
            assert o_mos.track_support_source == ['mosse_verified']
            assert o_hld.track_support_source == ['coast']
        if i == 24:
            # After departure (>0.15s unverified), NCC and MOSSE expire while equal-age hold remains false-alive.
            assert o_ncc.track_ids == []
            assert o_mos.track_ids == []
            assert len(o_hld.track_ids) == 1

    shared_cv = build_step3_5_candidate('mog2_640_cv_iou')
    assert isinstance(shared_cv, DetectorTrackerComposite)
    assert isinstance(shared_cv.tracker, PersistenceControlTracker)
    assert shared_cv.tracker.mode == 'cv_iou'


def test_dual_foreground_detects_stopped_object_and_suppresses_global_shift():
    det = DualForegroundDetector(max_long_edge=320, tau_fast=0.25, tau_slow=10.0)
    bg_only = np.full((180, 320, 3), 40, dtype=np.uint8)
    for i in range(10):
        det.step(bg_only, i / 30.0)
    # Introduce a bright stopped object; fast background adapts within ~1s while slow remembers 40.
    with_obj = bg_only.copy()
    with_obj[60:96, 100:136] = 200
    saw_stopped_detection = False
    for i in range(10, 40):
        out = det.step(with_obj, i / 30.0)
        if i >= 25 and len(out.obs_boxes_xyxy) == 1:
            saw_stopped_detection = True
    assert saw_stopped_detection
    # Sudden global illumination shift across entire frame should be suppressed, not flooded with detections.
    lit = np.full((180, 320, 3), 130, dtype=np.uint8)
    out_lit = det.step(lit, 40 / 30.0)
    assert det.last_telemetry['global_shift'] is True
    assert out_lit.obs_boxes_xyxy == []


def test_vlm_parser_and_burst_scorer_with_ignore_and_exits(tmp_path):
    raw = json.dumps({
        'frames': [
            {
                'sample_idx': 0,
                'objects': [{'track_id': 1, 'kind': 'person', 'bbox': [100, 100, 300, 500], 'occlusion': 'none', 'entry_state': 'initially_present'}],
                'ignore_regions': [[600, 600, 900, 900]],
            },
            {
                'sample_idx': 1,
                'objects': [],
                'ignore_regions': [],
            },
        ]
    })
    parsed = parse_vlm_burst_response(raw, expected_samples=2)
    assert len(parsed) == 2 and parsed[0]['objects'][0]['track_id'] == 1

    # Write mock predictions where track_id 99 matches GT at frame 0, stays alive at frame 1 (false alive!),
    # plus a false positive inside ignore_region at frame 0.
    preds_dir = tmp_path / 'preds'
    preds_dir.mkdir()
    rows = [
        {
            'clip_id': 'c1', 'display_index': 0, 'raw_pts': 0, 'time_seconds': 0.0,
            'native_w': 100, 'native_h': 100, 'coordinate_frame': 'native_pixel_xyxy',
            'obs_boxes_xyxy': [[10.0, 10.0, 30.0, 50.0], [65.0, 65.0, 85.0, 85.0]],
            'obs_scores': [1.0, 1.0],
            'track_ids': [99, 100],
            'track_status': ['OBSERVED', 'OBSERVED'],
            'track_support_source': ['detector', 'detector'],
            'track_boxes_xyxy': [[10.0, 10.0, 30.0, 50.0], [65.0, 65.0, 85.0, 85.0]],
            'track_means_px': [[20.0, 30.0, 0.0, 0.0], [75.0, 75.0, 0.0, 0.0]],
            'track_covs_px': [np.eye(4).reshape(16).tolist(), np.eye(4).reshape(16).tolist()],
            'preprocess_ms': 0.1, 'model_ms': 0.1, 'emit_ms': 0.1, 'total_ms': 0.3,
        },
        {
            'clip_id': 'c1', 'display_index': 60, 'raw_pts': 60, 'time_seconds': 2.0,
            'native_w': 100, 'native_h': 100, 'coordinate_frame': 'native_pixel_xyxy',
            'obs_boxes_xyxy': [], 'obs_scores': [],
            'track_ids': [99], 'track_status': ['PREDICTED'],
            'track_support_source': ['coast'],
            'track_boxes_xyxy': [[10.0, 10.0, 30.0, 50.0]],
            'track_means_px': [[20.0, 30.0, 0.0, 0.0]],
            'track_covs_px': [np.eye(4).reshape(16).tolist()],
            'preprocess_ms': 0.1, 'model_ms': 0.1, 'emit_ms': 0.1, 'total_ms': 0.3,
        },
    ]
    from track1_fmr.cctv_runner import PREDICTION_SCHEMA
    pq.write_table(pa.Table.from_pylist(rows, schema=PREDICTION_SCHEMA), preds_dir / 'c1.parquet')

    manifest = {
        'bursts': [{
            'burst_id': 'b1', 'cohort': 'natural', 'challenge_category': 'natural_random',
            'clip_id': 'c1', 'camera': 'G1', 'native_wh': [100, 100], 'prevalence_weight': 10.0,
            'samples': [{'sample_idx': 0, 'display_index': 0}, {'sample_idx': 1, 'display_index': 60}],
        }]
    }
    res = score_predictions_on_bursts(manifest, {'b1': {'frames': parsed}}, preds_dir, target_mode='tracks_all')
    assert res['all_bursts']['tp'] == 1
    assert res['all_bursts']['ignored_preds'] == 1
    assert res['all_bursts']['fp'] == 1  # False-alive prediction at frame 60
    assert res['all_bursts']['false_alive_after_exit_frames'] == 1

    # Missing only outer `]}` after complete frame list is accepted; mid-object truncation fails closed.
    assert raw.endswith(']}')
    parsed_no_close = parse_vlm_burst_response(raw[:-2], expected_samples=2)
    assert len(parsed_no_close) == 2
    with pytest.raises(Exception):
        parse_vlm_burst_response(raw[:-15], expected_samples=2)
