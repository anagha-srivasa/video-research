"""Contract, causality, coordinate, serial-vs-interleaved, and scorer tests for CCTV baselines."""
import json

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from track1_fmr.cctv_data import CATALOG
from track1_fmr.cctv_runner import (
    BoxTrackerControl,
    BoxTrackerState,
    DorsalPipelineModel,
    MotionDetectorModel,
    native_xyxy_to_norm,
    norm_cov_to_native,
    norm_mean_to_native,
    norm_xyxy_to_native,
    run_blind_stream,
)
from track1_fmr.cctv_scorer import compute_iou_matrix, match_one_to_one, score_predictions


def _make_moving_clip(root, name, width, height, num_frames=8, *, with_labels=True, variant=0):
    media = root / f'{name}.mkv'
    with av.open(str(media), 'w') as out:
        stream = out.add_stream('ffv1', rate=30)
        stream.width, stream.height, stream.pix_fmt = width, height, 'bgr0'
        for i in range(num_frames):
            img = np.full((height, width, 3), 25, dtype=np.uint8)
            # Deterministic moving textured patch for optical flow & MOG2/diff.
            if i < 5 or variant == 0:
                x0 = min(width - 24, 10 + i * 8)
                y0 = min(height - 24, 12 + i * 5)
                patch = np.tile(np.arange(20, dtype=np.uint8) * 10, (20, 1))
                img[y0:y0 + 20, x0:x0 + 20, 0] = patch
                img[y0:y0 + 20, x0:x0 + 20, 1] = 200
                img[y0:y0 + 20, x0:x0 + 20, 2] = patch.T
            else:
                img[:, :, 1] = 210
            frame = av.VideoFrame.from_ndarray(img, format='rgb24')
            for pkt in stream.encode(frame):
                out.mux(pkt)
        for pkt in stream.encode():
            out.mux(pkt)
    with av.open(str(media)) as inp:
        pts = [f.pts for f in inp.decode(video=0)]
    timeline = root / f'{name}.parquet'
    pq.write_table(pa.table({'raw_pts': pts}), timeline)
    positives = None
    pos_count = 0
    pos_frames = 0
    ambig_count = 0
    if with_labels:
        positives = f'{name}.labels.parquet'
        rows = dict(
            display_index=[2, 2, 5],
            track_id=[1, -1, 1],
            xyxy=[
                [26.0, 22.0, 46.0, 42.0],
                [26.0, 22.0, 46.0, 42.0],
                [50.0, 37.0, 70.0, 57.0],
            ],
            identity_valid=[True, False, True],
        )
        pq.write_table(pa.table(rows), root / positives)
        pos_count = 3
        pos_frames = 2
        ambig_count = 1
    return dict(
        id=name,
        dataset='meva',
        split='development',
        camera='G_PORTRAIT' if height > width else 'G_LAND',
        date='2018-03-05',
        frames=num_frames,
        native_wh=[width, height],
        nominal_fps=[30, 1],
        media=media.name,
        timeline=timeline.name,
        positives=positives,
        positive_boxes=pos_count,
        positive_frames=pos_frames,
        identity_ambiguous_positives=ambig_count,
    )


def _synth_frames(wh, num_frames=8, variant=0):
    w, h = wh
    frames = []
    for i in range(num_frames):
        img = np.full((h, w, 3), 20, dtype=np.uint8)
        if i < 5 or variant == 0:
            x0 = min(w - 28, 12 + i * 7)
            y0 = min(h - 28, 14 + i * 6)
            gx = np.linspace(40, 240, 24, dtype=np.uint8)
            img[y0:y0 + 24, x0:x0 + 24, 0] = gx[None, :]
            img[y0:y0 + 24, x0:x0 + 24, 1] = gx[:, None]
            img[y0:y0 + 24, x0:x0 + 24, 2] = 180
        else:
            img[:, :] = 230
        frames.append((img, i / 30.0))
    return frames


def test_coordinate_round_trips_portrait_and_landscape():
    for wh in [(1072, 1920), (1920, 1080), (1920, 1072), (352, 240)]:
        box_norm = np.array([0.125, 0.25, 0.625, 0.75], dtype=np.float64)
        native = norm_xyxy_to_native(box_norm, wh)
        roundtrip = native_xyxy_to_norm(native, wh)
        np.testing.assert_allclose(roundtrip, box_norm, atol=1e-12)

        mean_norm = np.array([0.5, 0.25, 0.1, -0.2], dtype=np.float64)
        mean_px = norm_mean_to_native(mean_norm, wh)
        np.testing.assert_allclose(mean_px, [0.5 * wh[0], 0.25 * wh[1], 0.1 * wh[0], -0.2 * wh[1]])

        cov_norm = np.diag([1e-4, 2e-4, 1e-2, 2e-2])
        cov_px = norm_cov_to_native(cov_norm, wh)
        np.testing.assert_allclose(cov_px, cov_px.T)
        assert np.linalg.eigvalsh(cov_px).min() > 0.0
        assert cov_px[0, 0] == pytest.approx(1e-4 * wh[0] ** 2)
        assert cov_px[1, 1] == pytest.approx(2e-4 * wh[1] ** 2)


def test_reset_determinism_missing_geometry_and_causal_prefix():
    factories = [
        lambda: MotionDetectorModel('frame_diff', 320),
        lambda: MotionDetectorModel('mog2', 640),
        lambda: DorsalPipelineModel(dorsal_grid=160),
        lambda: BoxTrackerControl(MotionDetectorModel('mog2', 320), mode='cv_iou'),
        lambda: BoxTrackerControl(MotionDetectorModel('mog2', 320), mode='stationary'),
    ]
    for wh in [(320, 240), (240, 320)]:
        frames_a = _synth_frames(wh, num_frames=8, variant=0)
        frames_b = _synth_frames(wh, num_frames=8, variant=1)
        blank = [(np.zeros((wh[1], wh[0], 3), dtype=np.uint8), i / 30.0) for i in range(4)]

        for make in factories:
            model = make()
            # Blank frames (no geometry / empty scene) produce valid outputs without crashing.
            for rgb, ts in blank:
                out_blank = model.step(rgb, ts)
                assert out_blank.coordinate_frame == 'native_pixel_xyxy'
                assert out_blank.obs_boxes_xyxy == []
                assert out_blank.track_boxes_xyxy == []

            model.reset()
            run_a1 = [model.step(rgb, ts) for rgb, ts in frames_a]
            model.reset()
            run_a2 = [model.step(rgb, ts) for rgb, ts in frames_a]
            for o1, o2 in zip(run_a1, run_a2):
                assert o1.obs_boxes_xyxy == o2.obs_boxes_xyxy
                assert o1.track_ids == o2.track_ids
                assert o1.track_status == o2.track_status
                assert o1.track_boxes_xyxy == o2.track_boxes_xyxy
                assert o1.track_means_px == o2.track_means_px
                assert o1.track_covs_px == o2.track_covs_px

            # Identical prefix when future frames (indices >= 5) change.
            model.reset()
            run_b = [model.step(rgb, ts) for rgb, ts in frames_b]
            for o1, o2 in zip(run_a1[:5], run_b[:5]):
                assert o1.obs_boxes_xyxy == o2.obs_boxes_xyxy
                assert o1.track_ids == o2.track_ids
                assert o1.track_status == o2.track_status
                assert o1.track_boxes_xyxy == o2.track_boxes_xyxy


def test_serial_vs_interleaved_identical_per_clip_and_scorer(tmp_path):
    clip_a = _make_moving_clip(tmp_path, 'clip_land', 320, 240, num_frames=7, with_labels=True)
    clip_b = _make_moving_clip(tmp_path, 'clip_port', 240, 320, num_frames=7, with_labels=False)
    catalog = tmp_path / CATALOG
    catalog.mkdir(parents=True)
    (catalog / 'train.json').write_text(json.dumps(dict(version=1, split='train', streams=[clip_a, clip_b])))

    factories = {
        'frame_diff_320': lambda: MotionDetectorModel('frame_diff', 320),
        'mog2_320': lambda: MotionDetectorModel('mog2', 320),
        'dorsal_160': lambda: DorsalPipelineModel(dorsal_grid=160),
    }
    shared_controls = {
        'mog2_320_cv_iou': ('mog2_320', 'cv_iou'),
        'mog2_320_stationary': ('mog2_320', 'stationary'),
    }
    serial = run_blind_stream(
        factories, split='train', root=tmp_path, catalog=CATALOG,
        num_workers=0, batch_size=1, shared_tracker_controls=shared_controls,
    )
    interleaved = run_blind_stream(
        factories, split='train', root=tmp_path, catalog=CATALOG,
        num_workers=2, batch_size=2, prefetch_factor=1, shared_tracker_controls=shared_controls,
    )

    compare_fields = (
        'clip_id', 'display_index', 'raw_pts', 'time_seconds', 'native_w', 'native_h',
        'coordinate_frame', 'obs_boxes_xyxy', 'obs_scores', 'track_ids',
        'track_status', 'track_support_source', 'track_boxes_xyxy', 'track_means_px', 'track_covs_px',
    )
    for model_name in list(factories) + list(shared_controls):
        for cid in ('clip_land', 'clip_port'):
            s_rows = serial[model_name][cid]
            i_rows = interleaved[model_name][cid]
            assert len(s_rows) == len(i_rows) == 7
            for r1, r2 in zip(s_rows, i_rows):
                for f in compare_fields:
                    assert r1[f] == r2[f], f'{model_name} {cid} field {f} differed'

    # Verify one-to-one scorer against catalog targets (and check Parquet persistence).
    out_dir = tmp_path / 'preds'
    run_blind_stream(
        factories, split='train', root=tmp_path, catalog=CATALOG,
        num_workers=0, batch_size=1, shared_tracker_controls=shared_controls, out_dir=out_dir,
    )
    res = score_predictions(
        out_dir / 'mog2_320', split='train', root=tmp_path, catalog=CATALOG,
        target_mode='observations', pilot_exposed_clips={'clip_land'},
    )
    assert res['pooled']['frames'] == 14
    assert res['pooled']['known_boxes'] == 3
    assert res['pooled']['identity_valid_strata']['valid_id']['known'] == 2
    assert res['pooled']['identity_valid_strata']['ambiguous_id']['known'] == 1
    assert res['pilot_exposed_clips']['clips'] == 1
    assert res['untouched_clips']['clips'] == 1
    assert res['untouched_cameras_pooled']['clips'] == 1


def test_one_to_one_matching_prevents_duplicate_credit():
    # One huge proposal overlapping two identical target boxes may match at most ONE target.
    preds = np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float64)
    tgts = np.array([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]], dtype=np.float64)
    ious = compute_iou_matrix(preds, tgts)
    matched = match_one_to_one(ious, 0.50)
    assert matched.sum() == 1
    assert (ious.max(axis=0) >= 0.50).sum() == 2


def test_box_tracker_control_matches_shared_observation_stream():
    frames = _synth_frames((320, 240), num_frames=8)
    wrapped = BoxTrackerControl(MotionDetectorModel('mog2', 320), mode='cv_iou')
    det = MotionDetectorModel('mog2', 320)
    trk = BoxTrackerState(mode='cv_iou')
    for rgb, ts in frames:
        o1 = wrapped.step(rgb, ts)
        d = det.step(rgb, ts)
        o2 = trk.step_observations(d.obs_boxes_xyxy, ts, d.native_wh)
        assert o1.track_ids == o2.track_ids
        assert o1.track_status == o2.track_status
        assert o1.track_boxes_xyxy == o2.track_boxes_xyxy
        assert o1.track_means_px == o2.track_means_px
        assert o1.track_covs_px == o2.track_covs_px
