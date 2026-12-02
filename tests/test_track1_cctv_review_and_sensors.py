"""Unit tests for blinded review pack, prefix-invariant forecast vs upstream masking, and sensor screening."""
from __future__ import annotations

import json
import numpy as np

from track1_fmr.cctv_review_pack import score_human_reviewed_events
from track1_fmr.cctv_sensor_screen import (
    PreArrivalBackgroundBank,
    channel_capacity_bits,
    evaluate_offline_sensor_capacities,
    extract_candidate_sensor_readings,
    mutual_information_bits,
)
from track1_fmr.cctv_models import _hann_2d, _mosse_gaussian_target
from track1_fmr.cctv_unseen_rep import extract_truncated_peers_at_t, extract_upstream_masked_peers


def test_truncated_forecast_prefix_invariance_and_upstream_mask() -> None:
    fr_t = {
        'track_ids': [1, 2, 3],
        'track_means_px': [[100.0, 100.0, 30.0, 0.0], [250.0, 100.0, 30.0, 0.0], [105.0, 102.0, 0.0, 0.0]],
        'track_boxes_xyxy': [[85.0, 85.0, 115.0, 115.0], [235.0, 85.0, 265.0, 115.0], [95.0, 95.0, 115.0, 115.0]],
    }
    xy_t = np.array([100.0, 100.0])
    # Truncated peers MUST depend strictly on fr_t (bit-identical under arbitrary future observations).
    peers_a = extract_truncated_peers_at_t(fr_t, tid_target=1, xy_t=xy_t, mask_r=30.0, dt1=1 / 30, dt5=5 / 30)
    assert len(peers_a) == 1 and peers_a[0]['track_id'] == 2 and not peers_a[0]['observed_at_t5']
    assert np.allclose(peers_a[0]['disp_5'], [5.0, 0.0])

    # Upstream mask removes ANY detections inside target's motion envelope across t+1..t+5.
    obs_by_f = {
        11: [[95.0, 95.0, 115.0, 115.0], [236.0, 85.0, 266.0, 115.0]],
        12: [[237.0, 85.0, 267.0, 115.0]],
        13: [[238.0, 85.0, 268.0, 115.0]],
        14: [[239.0, 85.0, 269.0, 115.0]],
        15: [[240.0, 85.0, 270.0, 115.0]],
    }
    peers_m = extract_upstream_masked_peers(
        obs_by_f, fr_t, tid_target=1, xy_t=xy_t, vel_t=np.array([30.0, 0.0]),
        mask_box_xyxy=np.array([85.0, 85.0, 115.0, 115.0]), mask_r=30.0, t=10, dt1=1 / 30, dt5=5 / 30,
    )
    assert len(peers_m) == 1 and peers_m[0]['track_id'] == 2 and peers_m[0]['observed_at_t5']
    assert abs(peers_m[0]['disp_5'][0] - 5.0) < 0.5


def test_prearrival_bg_reappearance_separates_departed_vs_present_beyond_cost() -> None:
    rng = np.random.default_rng(11)
    bg_img = rng.integers(180, 220, size=(120, 160), dtype=np.uint8)
    obj_img = rng.integers(20, 60, size=(30, 30), dtype=np.uint8)
    bank = PreArrivalBackgroundBank((120, 160), min_clean_frames=4, alpha=0.1)

    # Record clean background at [40:70, 40:70] before object arrives.
    for _ in range(5):
        bank.update(bg_img, np.zeros((0, 4)))
    # While object occupies box, background bank MUST NOT absorb object.
    present_frame = bg_img.copy()
    present_frame[40:70, 40:70] = obj_img
    for _ in range(5):
        bank.update(present_frame, np.array([[40.0, 40.0, 70.0, 70.0]]))

    import cv2
    def _g(im: np.ndarray) -> np.ndarray:
        return np.abs(cv2.Sobel(im.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(im.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3))

    mosse_G = _mosse_gaussian_target(24, sigma=2.0)
    mosse_hann = _hann_2d(24)

    r_pres = extract_candidate_sensor_readings(
        gray=present_frame, grad_mag=_g(present_frame), bg_bank=bank,
        box_grid_xyxy=(40.0, 40.0, 70.0, 70.0), obj_patch=obj_img, obj_grad_mean=18.0,
        mosse_num=None, mosse_den=None, mosse_G=mosse_G, mosse_hann=mosse_hann,
    )
    r_dep = extract_candidate_sensor_readings(
        gray=bg_img, grad_mag=_g(bg_img), bg_bank=bank,
        box_grid_xyxy=(40.0, 40.0, 70.0, 70.0), obj_patch=obj_img, obj_grad_mean=18.0,
        mosse_num=None, mosse_den=None, mosse_G=mosse_G, mosse_hann=mosse_hann,
    )
    assert r_pres['bg_known'] and r_dep['bg_known']
    assert r_pres['S1_bg_reapp'] == 2  # Matches object template strongly.
    assert r_dep['S1_bg_reapp'] == 0   # Reverted cleanly to pre-arrival background!

    cap, _ = channel_capacity_bits([0.05, 0.15, 0.80, 0.0], [0.80, 0.15, 0.05, 0.0])
    assert cap > 0.40
    assert mutual_information_bits(0.5, [0.5, 0.5], [0.5, 0.5]) < 1e-12


def test_offline_sensor_screen_and_right_censored_review_scoring(tmp_path) -> None:
    records = []
    for f in ('f0', 'f1'):
        for i in range(25):
            records.append({
                'cam_fold': f, 'bg_known': True, 'label_present': True, 'runtime_prior': 0.70,
                'S0_mosse': 2, 'S1_bg_reapp': 2 if i < 20 else 1, 'S2_boundary': 2, 'S3_joint_bg_boundary': 3,
                'cost_us': {'S0_mosse': 50.0, 'S1_bg_reapp': 15.0, 'S2_boundary': 12.0, 'S3_joint_bg_boundary': 27.0},
            })
            records.append({
                'cam_fold': f, 'bg_known': True, 'label_present': False, 'runtime_prior': 0.35,
                'S0_mosse': 2 if i < 20 else 0, 'S1_bg_reapp': 0 if i < 20 else 1, 'S2_boundary': 0, 'S3_joint_bg_boundary': 0,
                'cost_us': {'S0_mosse': 50.0, 'S1_bg_reapp': 15.0, 'S2_boundary': 12.0, 'S3_joint_bg_boundary': 27.0},
            })
    scr = evaluate_offline_sensor_capacities(records)
    assert scr['sensors']['S1_bg_reapp']['clears_k04_at_runtime'] is True
    assert scr['sensors']['S1_bg_reapp']['evi_k04_log_loss'] < scr['sensors']['S0_mosse']['evi_k04_log_loss']

    # Verify right-censoring contract ignores unresolved / right-censored departures.
    import pyarrow as pa
    import pyarrow.parquet as pq
    from track1_fmr.cctv_runner import PREDICTION_SCHEMA

    pdir = tmp_path / 'pol'
    pdir.mkdir()
    pq.write_table(pa.Table.from_pylist([
        {
            'clip_id': 'c1', 'display_index': 10, 'raw_pts': 10, 'time_seconds': 0.33,
            'obs_boxes_xyxy': [], 'obs_scores': [], 'track_ids': [1], 'track_status': ['OBSERVED'],
            'track_boxes_xyxy': [[10.0, 10.0, 30.0, 30.0]], 'track_means_px': [[20.0, 20.0, 0.0, 0.0]],
            'track_covs_px': [[1.0] * 16], 'preprocess_ms': 0.0, 'model_ms': 0.0, 'emit_ms': 0.0, 'total_ms': 0.0,
            'track_support_source': ['detector'],
        }
    ], schema=PREDICTION_SCHEMA), pdir / 'c1.parquet')
    pack = {
        'bursts': [{
            'burst_id': 'b1', 'clip_id': 'c1',
            'events': [{'event_id': 'e1', 'samples_present': [{'sample_idx': 0, 'display_index': 10, 'box_xyxy': [10, 10, 30, 30]}, {'sample_idx': 1, 'display_index': 70, 'box_xyxy': [10, 10, 30, 30]}]}],
        }]
    }
    rev = {'human_adjudicated': True, 'events': {'e1': {'labels': {'0': 'visible', '1': 'unresolved'}, 'right_censor_ending': True}}}
    pack_p, rev_p = tmp_path / 'pack.json', tmp_path / 'rev.json'
    pack_p.write_text(json.dumps(pack))
    rev_p.write_text(json.dumps(rev))
    out = score_human_reviewed_events(reviewed_path=rev_p, pack_path=pack_p, policy_preds_by_name={'p0': pdir})
    assert out['eligible_resolved_points'] == 1
    assert out['right_censored_endings'] == 1
    assert out['per_policy']['p0']['present_recall'] == 1.0


def test_vlm_review_scripts_json_extraction_and_flag_parsing() -> None:
    import importlib.util
    from pathlib import Path
    import pytest

    root = Path(__file__).resolve().parents[1]
    spec_dis = importlib.util.spec_from_file_location(
        'blind_disocclusion_review', root / 'scripts/exp_track1_fmr/26b_blind_disocclusion_review.py'
    )
    mod_dis = importlib.util.module_from_spec(spec_dis)
    spec_dis.loader.exec_module(mod_dis)

    fenced = '```json\n{"rows":[{"display_index":1,"state":"visible","reason":"person seen"}]}\n```'
    assert mod_dis.extract_json_rows(fenced)[0]['state'] == 'visible'
    prose = 'Note: evaluated carefully.\n{"rows":[{"display_index":2,"state":"unresolved","reason":"ambiguous"}]} Trailing.'
    assert mod_dis.extract_json_rows(prose)[0]['display_index'] == 2
    with pytest.raises(ValueError, match='No JSON object'):
        mod_dis.extract_json_rows('no json here')

    spec_qa = importlib.util.spec_from_file_location(
        'review_cctv_windows', root / 'scripts/exp_track1_fmr/14_review_cctv_windows.py'
    )
    mod_qa = importlib.util.module_from_spec(spec_qa)
    spec_qa.loader.exec_module(mod_qa)

    assert mod_qa.parse_flags('```json\n{"flags":["blur","low_light"]}\n```') == ['blur', 'low_light']
    assert mod_qa.parse_flags('Result: {"flags":[]} done') == []
    with pytest.raises(ValueError, match='Unknown or duplicate'):
        mod_qa.parse_flags('{"flags":["blur","blur"]}')
    with pytest.raises(ValueError, match='Unknown or duplicate'):
        mod_qa.parse_flags('{"flags":["unknown_flag"]}')
