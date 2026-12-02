"""Tests for canonical external readers (CDnet/PP22/CityFlow/WILDTRACK) and Phase A MEVA prep."""
import gzip
import json

import av
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
from torch.utils.data import DataLoader

from track1_fmr.cctv_data import CATALOG, native_batch
from track1_fmr.cctv_external import (
    CDnetFrames,
    CityFlowFrames,
    PersonPathFrames,
    WILDTRACKInstants,
    check_personpath_meva_disjoint,
)
from track1_fmr.cctv_unseen_prep import build_fit_training_tables


def _make_video(path, frames_rgb, fps=25):
    with av.open(str(path), 'w') as out:
        stream = out.add_stream('ffv1', rate=fps)
        stream.height, stream.width = frames_rgb[0].shape[:2]
        stream.pix_fmt = 'bgr0'
        for arr in frames_rgb:
            frame = av.VideoFrame.from_ndarray(arr, format='rgb24')
            for pkt in stream.encode(frame):
                out.mux(pkt)
        for pkt in stream.encode():
            out.mux(pkt)
    with av.open(str(path)) as inp:
        return [int(f.pts) for f in inp.decode(video=0)]


def test_external_loaders_stream_exact_targets_and_isolation(tmp_path):
    cat = tmp_path / CATALOG
    cat.mkdir(parents=True)

    # 1. CDnet2014 synthetic sequence (1 warmup frame + 1 eval frame)
    cd_raw = tmp_path / 'cdnet/raw/base/seq1'
    (cd_raw / 'input').mkdir(parents=True)
    (cd_raw / 'groundtruth').mkdir(parents=True)
    Image.fromarray(np.full((8, 12), 255, dtype=np.uint8)).save(cd_raw / 'ROI.bmp')
    for i in (1, 2):
        Image.fromarray(np.full((8, 12, 3), 20 * i, dtype=np.uint8)).save(cd_raw / f'input/in{i:06d}.jpg')
    gt2 = np.zeros((8, 12), dtype=np.uint8)
    gt2[2:4, 3:6] = 255
    gt2[0, 0] = 170  # ignore pixel
    Image.fromarray(gt2).save(cd_raw / 'groundtruth/gt000001.png')
    Image.fromarray(gt2).save(cd_raw / 'groundtruth/gt000002.png')
    cd_idx = tmp_path / 'cdnet/index/frames.jsonl'
    cd_idx.parent.mkdir(parents=True)
    cd_idx.write_text('\n'.join([
        json.dumps({'frame': 1, 'image': 'input/in000001.jpg', 'gt': 'groundtruth/gt000001.png', 'eligible_pixels': 0}),
        json.dumps({'frame': 2, 'image': 'input/in000002.jpg', 'gt': 'groundtruth/gt000002.png', 'eligible_pixels': 95}),
    ]) + '\n')

    # 2. PersonPath22 clip
    pp_vid = tmp_path / 'pp/vid.mkv'
    pp_vid.parent.mkdir(parents=True)
    pp_pts = _make_video(pp_vid, [np.full((16, 20, 3), 10, dtype=np.uint8), np.full((16, 20, 3), 30, dtype=np.uint8)])
    pp_tl = tmp_path / 'pp/tl.parquet'
    pq.write_table(pa.table({'display_index': [0, 1], 'raw_pts': pp_pts}), pp_tl)
    pp_ref = tmp_path / 'pp/refs.jsonl.gz'
    with gzip.open(pp_ref, 'wt') as f:
        f.write(json.dumps({'frame_idx': 1, 'track_id': 7, 'visible': [{'xywh': [2, 3, 4, 5]}], 'amodal': [{'xywh': [-1, 3, 7, 5]}]}) + '\n')

    # 3. CityFlowV2 test clip with declared=1 vs decoded=2 horizon check
    cf_vid = tmp_path / 'cf/vdo.mkv'
    cf_vid.parent.mkdir(parents=True)
    cf_pts = _make_video(cf_vid, [np.full((16, 20, 3), 50, dtype=np.uint8), np.full((16, 20, 3), 70, dtype=np.uint8)], fps=10)
    cf_tl = tmp_path / 'cf/tl.parquet'
    pq.write_table(pa.table({'display_index': [0, 1], 'raw_pts': cf_pts, 'scenario_seconds': [10.0, 10.1]}), cf_tl)

    # 4. WILDTRACK synchronized 2-view instant
    wt_dir = tmp_path / 'wt'
    (wt_dir / 'imgs').mkdir(parents=True)
    for k in (0, 1):
        Image.fromarray(np.full((8, 12, 3), 15 + k, dtype=np.uint8)).save(wt_dir / f'imgs/c{k}.png')
    (wt_dir / 'inputs.json').write_text(json.dumps({'source_frames': [{'frame_id': 0, 'time_ns': 500000000, 'views': [{'view_id': 0, 'path': 'imgs/c0.png'}, {'view_id': 1, 'path': 'imgs/c1.png'}]}]}))
    (wt_dir / 'calibrations.json').write_text(json.dumps({'cameras': [{'view_id': 0, 'camera': 'C1'}, {'view_id': 1, 'camera': 'C2'}]}))
    (wt_dir / 'references.json').write_text(json.dumps({'rows': [{'frame_id': 0, 'person_id': 4, 'ground_xy_m': [1.2, 3.4], 'boxes_xyxy': {'0': [1, 2, 5, 6], '1': None}}]}))

    (cat / 'external.json').write_text(json.dumps({
        'version': 1,
        'streams': [
            {'dataset': 'cdnet2014', 'id': 'base/seq1', 'split': 'external', 'frames': 2, 'native_wh': [12, 8], 'source_root': 'cdnet/raw/base/seq1', 'index': 'cdnet/index/frames.jsonl', 'roi': 'cdnet/raw/base/seq1/ROI.bmp', 'temporal_roi_inclusive': [2, 2]},
            {'dataset': 'personpath22', 'id': 'pp1', 'split': 'train', 'frames': 2, 'native_wh': [20, 16], 'media': 'pp/vid.mkv', 'timeline': 'pp/tl.parquet', 'references': 'pp/refs.jsonl.gz', 'time_base': [1, 25]},
            {'dataset': 'cityflowv2', 'id': 'test/S06/c041', 'split': 'test', 'camera': 'c041', 'scenario': 'S06', 'frames': 2, 'publisher_frames': 1, 'native_wh': [20, 16], 'media': 'cf/vdo.mkv', 'timeline': 'cf/tl.parquet', 'native_homography': [[1, 0, 0], [0, 1, 0], [0, 0, 1]], 'references': None},
            {'dataset': 'wildtrack', 'id': 'wt_test', 'split': 'external', 'instants': 1, 'native_wh': [12, 8], 'inputs': 'wt/inputs.json', 'calibrations': 'wt/calibrations.json', 'references': 'wt/references.json'},
        ],
    }))

    cd_items = list(CDnetFrames(root=tmp_path))
    assert len(cd_items) == 2
    assert cd_items[0]['targets']['supervision'] == 'unknown'
    assert cd_items[1]['targets']['supervision'] == 'dense_fg_bg'
    assert int(cd_items[1]['targets']['fg_mask'].sum()) == 6 and int(cd_items[1]['targets']['eligible_mask'].sum()) == 95

    pp_batches = list(DataLoader(PersonPathFrames('train', root=tmp_path), batch_size=2, collate_fn=native_batch, num_workers=1))
    pp_rows = [s for b in pp_batches for s in b]
    assert len(pp_rows) == 2 and pp_rows[1]['targets']['visible_boxes_xyxy'].tolist() == [[2.0, 3.0, 6.0, 8.0]]
    assert pp_rows[1]['targets']['visible_crop_bounds'] == [(2, 3, 6, 8)]

    cf_rows = list(CityFlowFrames('test', root=tmp_path))
    assert len(cf_rows) == 1  # Strictly enforces declared publisher_frames=1 horizon!
    assert cf_rows[0]['targets']['supervision'] == 'unknown' and cf_rows[0]['time_seconds'] == 10.0

    wt_rows = list(WILDTRACKInstants(root=tmp_path))
    assert len(wt_rows) == 1 and len(wt_rows[0]['views']) == 2
    assert wt_rows[0]['targets']['ground_xy_m'].tolist() == [[1.2, 3.4]]
    assert wt_rows[0]['targets']['boxes_by_view'][1] == [None]

    assert check_personpath_meva_disjoint(root=tmp_path)['overlap_count'] == 0


def test_fit_training_tables_strictly_exclude_burst_eval_and_track_supervision(tmp_path):
    cat = tmp_path / CATALOG
    cat.mkdir(parents=True)
    # Build two clips: c_fit (in fit_clips) and c_eval (in burst_eval_clips)
    fit_rows = []
    for fidx in range(12):
        # Track 1 present 0..7 (contiguous -> anchors at fidx=1,2), absent 8..11 while frame 8 still has Track 2 (supervised gap!)
        if fidx <= 7:
            fit_rows.append({'display_index': fidx, 'track_id': 1, 'xyxy': [10.0 + fidx, 10.0, 30.0 + fidx, 30.0], 'identity_valid': True})
        if fidx != 9:  # Peer Track 2 missing on frame 9 -> makes fidx=9 unknown supervision
            fit_rows.append({'display_index': fidx, 'track_id': 2, 'xyxy': [80.0, 40.0, 100.0, 70.0], 'identity_valid': True})

    fit_pos = tmp_path / 'fit_pos.parquet'
    eval_pos = tmp_path / 'eval_pos.parquet'
    schema = pa.schema([('display_index', pa.int32()), ('track_id', pa.int64()), ('xyxy', pa.list_(pa.float32(), 4)), ('identity_valid', pa.bool_())])
    pq.write_table(pa.Table.from_pylist(fit_rows, schema=schema), fit_pos)
    pq.write_table(pa.Table.from_pylist([{'display_index': 2, 'track_id': 9, 'xyxy': [1.0, 1.0, 5.0, 5.0], 'identity_valid': True}], schema=schema), eval_pos)

    (cat / 'train.json').write_text(json.dumps({
        'version': 1, 'split': 'train',
        'streams': [
            {'id': 'c_fit', 'dataset': 'meva', 'split': 'development', 'camera': 'G1', 'date': '2018-03-05', 'frames': 12, 'native_wh': [120, 90], 'nominal_fps': [30, 1], 'positive_boxes': len(fit_rows), 'positives': 'fit_pos.parquet'},
            {'id': 'c_eval', 'dataset': 'meva', 'split': 'development', 'camera': 'G1', 'date': '2018-03-05', 'frames': 12, 'native_wh': [120, 90], 'nominal_fps': [30, 1], 'positive_boxes': 1, 'positives': 'eval_pos.parquet'},
        ],
    }))

    # Causal MOG2(640) obs only on frame 1..5 for track 1 (lost detector at frame 6 while GT persists until 7!)
    pred_dir = tmp_path / 'preds'
    (pred_dir / 'mog2_640').mkdir(parents=True)
    from track1_fmr.cctv_runner import PREDICTION_SCHEMA
    mrows = []
    for fidx in range(12):
        obs = [[10.0 + fidx, 10.0, 30.0 + fidx, 30.0]] if 1 <= fidx <= 5 else []
        mrows.append({
            'clip_id': 'c_fit', 'display_index': fidx, 'raw_pts': fidx, 'time_seconds': fidx / 30.0,
            'native_w': 120, 'native_h': 90, 'coordinate_frame': 'native_pixel_xyxy',
            'obs_boxes_xyxy': obs, 'obs_scores': [1.0] * len(obs),
            'track_ids': [], 'track_status': [], 'track_support_source': [],
            'track_boxes_xyxy': [], 'track_means_px': [], 'track_covs_px': [],
            'preprocess_ms': 0.1, 'model_ms': 0.1, 'emit_ms': 0.1, 'total_ms': 0.3,
        })
    pq.write_table(pa.Table.from_pylist(mrows, schema=PREDICTION_SCHEMA), pred_dir / 'mog2_640/c_fit.parquet')

    bman = tmp_path / 'burst_manifest.json'
    bman.write_text(json.dumps({'fit_clips': ['c_fit'], 'burst_eval_clips': ['c_eval'], 'bursts': []}))
    folds = tmp_path / 'folds.json'
    folds.write_text(json.dumps({'folds': {
        'camera_folds': {'cam_fold_0': {'labeled_cameras': ['G1'], 'unlabeled_cameras': []}},
        'date_folds': {'date_2018-03-05': {'held_out_date': '2018-03-05'}},
        'joint_embargo_folds': {'cam0__2018-03-05': {'held_out_date': '2018-03-05', 'held_out_cameras': ['G1']}},
    }}))

    out_dir = tmp_path / 'out'
    summary = build_fit_training_tables(root=tmp_path, catalog=CATALOG, preds_tag_dir=pred_dir, burst_manifest_path=bman, folds_path=folds, out_dir=out_dir)
    anc = pq.read_table(out_dir / 'fit_forecast_anchors.parquet').to_pylist()
    pol = pq.read_table(out_dir / 'fit_policy_episodes.parquet').to_pylist()
    assert all(r['clip_id'] == 'c_fit' for r in anc + pol)
    assert summary['forecast_anchors_common_init_mog640'] >= 2  # frames 1,2 have track 1 matched
    assert any(r['peer_count_valid'] >= 1 for r in anc)
    # Track 1 had MOG2(640) at frame 5, lost detector at frame 6 while GT supervised & still present!
    ep5 = [r for r in pol if r['track_id'] == 1 and r['t_last_obs'] == 5]
    assert len(ep5) == 1 and ep5[0]['gt_present_t1'] and ep5[0]['gt_supervised_t1']
