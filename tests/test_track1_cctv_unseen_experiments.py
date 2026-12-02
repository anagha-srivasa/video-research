"""Unit tests for Phase B (Unseen Representation) and Phase C (EVI Measurement Policy)."""
from __future__ import annotations

import numpy as np

from track1_fmr.cctv_unseen_policy import (
    BayesianPolicyTracker,
    POLICIES,
    binary_log_loss_and_brier,
    compute_bayes_evi,
    fit_fold_policy_config,
)
from track1_fmr.cctv_unseen_rep import (
    evaluate_phase_b_falsification,
    predict_local_affine_displacement,
    predict_shared_displacement,
)


def test_shared_motion_and_local_affine_predictors() -> None:
    target_xy = np.array([100.0, 100.0])
    target_vel = np.array([60.0, 0.0])
    peers = [
        {'xy_t': [130.0, 100.0], 'vel_t': [58.0, 2.0], 'disp_1': [1.9, 0.1], 'disp_5': [10.0, 0.2]},
        {'xy_t': [80.0, 140.0], 'vel_t': [62.0, -1.0], 'disp_1': [2.0, -0.05], 'disp_5': [10.2, -0.1]},
        {'xy_t': [200.0, 200.0], 'vel_t': [-60.0, 0.0], 'disp_1': [-2.0, 0.0], 'disp_5': [-10.0, 0.0]},
    ]
    d_shared = predict_shared_displacement(
        target_vel=target_vel, peers=peers, dt_s=5.0 / 30.0,
        cv_vel_scale=1.0, radius_px=300.0, sigma_vel=20.0, cos_min=0.3, group_weight=0.5, target_xy=target_xy,
    )
    assert abs(d_shared[0] - 10.0) < 0.6 and abs(d_shared[1]) < 0.3

    aff_peers = [
        {'xy_t': [50.0, 50.0], 'vel_t': [10.0, 0.0], 'disp_1': [1.0, 0.0], 'disp_5': [5.0, 1.0]},
        {'xy_t': [150.0, 50.0], 'vel_t': [10.0, 0.0], 'disp_1': [1.0, 0.0], 'disp_5': [9.0, 1.0]},
        {'xy_t': [50.0, 150.0], 'vel_t': [10.0, 0.0], 'disp_1': [1.0, 0.0], 'disp_5': [5.0, 3.0]},
        {'xy_t': [150.0, 150.0], 'vel_t': [10.0, 0.0], 'disp_1': [1.0, 0.0], 'disp_5': [9.0, 3.0]},
    ]
    d_aff = predict_local_affine_displacement(target_xy=target_xy, target_vel=target_vel, peers=aff_peers, dt_s=5.0 / 30.0)
    assert np.allclose(d_aff, np.array([7.0, 2.0]), atol=0.15)


def test_phase_b_falsification_rules() -> None:
    base = {
        'stream_1a': {
            'overall_common_init': {
                'shared_motion_state': {'pooled_disp_err_5_px': 5.0},
                'cv_kalman': {'pooled_disp_err_5_px': 5.2},
                'local_affine_peer': {'pooled_disp_err_5_px': 6.0},
                'shuffled_peer_control': {'pooled_disp_err_5_px': 5.4},
            },
            'paired_camera_bootstrap': {
                'all_common_init': {
                    'shared_vs_cv_kalman': {'mean_diff': -0.2, 'ci95_high': -0.05},
                    'shared_vs_shuffled_peer': {'mean_diff': -0.4, 'ci95_high': -0.10},
                },
            },
        },
    }
    assert evaluate_phase_b_falsification(base)['shared_motion_hypothesis_supported'] is True

    # If CI vs cv crosses zero, hypothesis must NOT pass.
    base['stream_1a']['paired_camera_bootstrap']['all_common_init']['shared_vs_cv_kalman']['ci95_high'] = 0.02
    assert evaluate_phase_b_falsification(base)['shared_motion_hypothesis_supported'] is False


def test_compute_bayes_evi_abstains_without_discrimination_or_excess_cost() -> None:
    # Equal likelihoods -> zero mutual information -> EVI equals -cost <= 0 -> abstain.
    evi_flat, post_flat, _ = compute_bayes_evi(0.5, [0.3, 0.4, 0.3], [0.3, 0.4, 0.3], cost=0.02)
    assert abs(evi_flat + 0.02) < 1e-8 and evi_flat <= 0.0
    assert np.allclose(post_flat, 0.5)

    # Strong discrimination with small cost -> positive EVI at uncertain prior, negative at extreme prior.
    evi_unc, _, _ = compute_bayes_evi(0.5, [0.1, 0.2, 0.7], [0.8, 0.15, 0.05], cost=0.05)
    evi_cert, _, _ = compute_bayes_evi(0.995, [0.1, 0.2, 0.7], [0.8, 0.15, 0.05], cost=0.05)
    assert evi_unc > 0.0
    assert evi_cert < 0.0


def test_bayesian_policy_tracker_velocity_and_budget_parity() -> None:
    rng = np.random.default_rng(7)
    bg = rng.integers(30, 60, size=(240, 320), dtype=np.uint8)
    tmpl = rng.integers(80, 230, size=(24, 24), dtype=np.uint8)

    def _frame_with_two_objs(cx1: float, cy1: float, cx2: float, cy2: float) -> np.ndarray:
        fr = bg.copy()
        for cx, cy in ((cx1, cy1), (cx2, cy2)):
            x0, y0 = int(round(cx)) - 12, int(round(cy)) - 12
            fr[y0:y0 + 24, x0:x0 + 24] = tmpl
        return fr

    outputs = {}
    for pol in POLICIES:
        trk = BayesianPolicyTracker(policy=pol, max_active_patches=1, max_search_pixels=576)
        dt = 1.0 / 30.0
        for step_i in range(4):
            cx1, cx2 = 80.0 + step_i * 3.0, 200.0
            gray = _frame_with_two_objs(cx1, 100.0, cx2, 160.0)
            boxes = [[cx1 - 12, 88.0, cx1 + 12, 112.0], [cx2 - 12, 148.0, cx2 + 12, 172.0]]
            trk.step_with_gray(boxes, (step_i + 1) * dt, (320, 240), gray)

        # Now drop detector observations for 1 frame with K=1 budget.
        gray_gap = _frame_with_two_objs(80.0 + 4 * 3.0, 100.0, 200.0, 160.0)
        out = trk.step_with_gray([], 5 * dt, (320, 240), gray_gap)
        outputs[pol] = (out, trk.last_telemetry)
        assert trk.last_telemetry['patches_checked'] <= 1
        assert trk.last_telemetry['search_pixels_used'] <= 576
        assert len(out.track_support_source) == len(out.track_ids)

    # Verify EVI abstains completely when compute cost dominates info gain.
    high_cost_cfg = {
        'l_present': [0.2, 0.3, 0.5],
        'l_departed': [0.7, 0.2, 0.1],
        'hazard_per_s': 0.5,
        'p_det_confirmed': 0.92,
        'p_exit_thresh': 0.05,
        'cost_kappa': 5.0,
    }
    trk_abstain = BayesianPolicyTracker(policy='evi_foveal', policy_config=high_cost_cfg, max_active_patches=1, max_search_pixels=576)
    for step_i in range(4):
        cx1 = 80.0 + step_i * 3.0
        gray = _frame_with_two_objs(cx1, 100.0, 200.0, 160.0)
        trk_abstain.step_with_gray([[cx1 - 12, 88.0, cx1 + 12, 112.0]], (step_i + 1) / 30.0, (320, 240), gray)
    out_abs = trk_abstain.step_with_gray([], 5.0 / 30.0, (320, 240), _frame_with_two_objs(92.0, 100.0, 200.0, 160.0))
    assert trk_abstain.last_telemetry['patches_checked'] == 0
    assert trk_abstain.last_telemetry['abstained_count'] >= 1
    assert out_abs.track_support_source == ['coast']

    # Verify velocity is NOT wiped to 0 when MOSSE verifies the moving track under EVI.
    out_evi, _ = outputs['evi_foveal']
    for src, mu in zip(out_evi.track_support_source, out_evi.track_means_px):
        if src == 'mosse_verified' and abs(mu[0] - 92.0) < 20.0:
            assert mu[2] > 10.0  # Moving right at ~90 px/s must be preserved, not wiped to 0.0!


def test_fit_fold_policy_config_and_scoring_metrics() -> None:
    samples = (
        [{'y_bin': 2, 'gap_age_s': 0.5, 'label_present': True}] * 20
        + [{'y_bin': 0, 'gap_age_s': 1.5, 'label_present': False}] * 20
    )
    cfg = fit_fold_policy_config(samples)
    assert cfg['l_present'][2] > cfg['l_present'][0]
    assert cfg['l_departed'][0] > cfg['l_departed'][2]

    res = binary_log_loss_and_brier(np.array([0.9, 0.1, 0.8, 0.2]), np.array([1.0, 0.0, 1.0, 0.0]))
    assert res['brier'] < 0.03 and res['log_loss'] < 0.20 and res['ece10'] < 0.20


def test_render_policy_report_end_to_end(tmp_path) -> None:
    from track1_fmr.cctv_unseen_policy import render_policy_report

    pol_stub = {
        'fixed_episode_calibration': {'count': 10, 'n_pos': 5, 'n_neg': 5, 'log_loss': 0.5, 'balanced_log_loss': 0.5, 'brier': 0.2, 'ece10': 0.05},
        'verified_exit_persistence': {'exits_watched': 4, 'mean_false_alive_s': 0.4, 'frac_gt_1s': 0.25},
        'tracking_accuracy': {'cam_macro_iou50': 0.3, 'pooled_iou50': 0.2, 'props_per_frame': 2.0, 'observed_matched50': 10, 'predicted_matched50': 2, 'missed_det_0_to_1s_recall50': 0.15, 'missed_det_1_to_5s_recall50': 0.08},
        'usage': {'frames': 100, 'patches_checked_per_100f': 12.0, 'search_px_per_frame': 69.0, 'abstained_per_100f': 5.0},
    }
    comp_stub = {
        'log_loss_diff': {'cameras': 4, 'mean_diff': -0.05, 'ci95_low': -0.09, 'ci95_high': -0.01},
        'brier_diff': {'cameras': 4, 'mean_diff': -0.01, 'ci95_low': -0.02, 'ci95_high': 0.00},
        'iou50_diff': {'cameras': 4, 'mean_diff': 0.01, 'ci95_low': 0.00, 'ci95_high': 0.02},
    }
    lat_stub = {
        'overall': {'model_p50_ms': 3.0, 'model_p95_ms': 5.0, 'e2e_p50_ms': 10.0, 'e2e_p95_ms': 14.0, 'e2e_p99_ms': 16.0, 'warm_fps': 95.0, 'deadline_miss_rate_30fps': 0.0, 'max_queue_backlog': 0},
        'by_resolution': {'1072x1920': {'e2e_p95_ms': 14.2, 'deadline_miss_rate_30fps': 0.0}},
    }
    burst_stub = {
        'qwen_primary': {'all_bursts': {'precision': 0.25, 'recall': 0.12, 'f1': 0.16, 'idf1_approx': 0.10, 'false_alive_after_exit_frames': 5}},
        'patches_checked_per_100f': 10.0,
    }
    result = {
        'experiment': 'test',
        'fold_calibration': {'cam_fold_0': {'l_present': [0.2, 0.3, 0.5], 'l_departed': [0.7, 0.2, 0.1], 'hazard_per_s': 0.5, 'cost_kappa': 0.08, 'p_exit_thresh': 0.12, 'calib_n_present': 10, 'calib_n_departed': 10}},
        'budgets': {'K=1': {'max_active_patches': 1, 'max_search_pixels': 576, 'policies': {p: pol_stub for p in POLICIES}, 'paired_comparisons': {p: comp_stub for p in POLICIES if p != 'evi_foveal'}}},
        'burst_eval_proxy': {p: burst_stub for p in POLICIES},
        'e2e_latency': {f'{p}_k1': lat_stub for p in POLICIES},
        'phase_c_verdict': {'decision': 'PASS_EVI_POLICY', 'summary': 'ok'},
    }
    md_path, res_path = render_policy_report(result, tmp_path)
    assert md_path.is_file() and res_path.is_file()
    assert 'PASS_EVI_POLICY' in md_path.read_text()
