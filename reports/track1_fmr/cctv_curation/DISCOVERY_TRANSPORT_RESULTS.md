# Discovery Transport Evaluation: `transport_fold2_heldout_v1`

## Protocol & Verification

- **Fold:** `{'fit_clips': ['2018-03-05.10-40-00.10-45-00.hospital.G479', '2018-03-07.17-00-00.17-05-00.bus.G331', '2018-03-07.17-25-01.17-30-01.hospital.G436', '2018-03-11.16-30-00.16-35-00.school.G299', '2018-03-11.17-10-00.17-15-00.school.G639'], 'name': 'cam_fold_2', 'roster_sha256': 'd5355bb7bb1412c077fb3004036b24a25334e29833633f93f556797e3fd09a09'}`
- **Verified transitions / probes:** `2396` transitions, `1270` probes, `121251` scored patch pixels (`pixel_evidence=scored`)
- **Parameters:** `{"motion_prob": 0.2, "sigma_adv": 16.0, "sigma_bg": 16.0, "sigma_stay": 10.0}`
- **Train calibration (`cam_fold_2`):** `120` frames/clip across `5` train-side clips -> best `0.7058` bits/probe across `347` probes

## Five-Arm Held-Out Scoreboard

| Arm | Summed bits | Pooled mean bits/probe | Coupled minus arm (cam-macro, 95% cluster CI) |
| --- | ---: | ---: | ---: |
| `coupled` | `896.291` | `0.70574` | reference |
| `independent` | `925.491` | `0.72873` | `-0.02321` (`[-0.02858, -0.01458]`, n=4) |
| `wrong_source` | `930.262` | `0.73249` | `-0.02858` (`[-0.03553, -0.02173]`, n=4) |
| `destination_only` | `1951.044` | `1.53625` | `-0.80508` (`[-1.09521, -0.44753]`, n=4) |
| `path_only` | `2928.458` | `2.30587` | `-1.59218` (`[-2.20193, -0.95729]`, n=4) |

## Per-Camera Support & Coupled Advantage

| Camera | Supported / Transitions | Probes | `coupled` | `independent` | `wrong_source` | `destination_only` | `path_only` | Coupled births |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `G328` | 359/599 | 608 | 0.8579 | 0.8834 | 0.8807 | 1.7515 | 2.5285 | 8 |
| `G423` | 198/599 | 284 | 0.3938 | 0.4039 | 0.4248 | 1.2029 | 1.8514 | 3 |
| `G476` | 115/599 | 183 | 0.6880 | 0.7158 | 0.7278 | 1.8786 | 3.1380 | 1 |
| `G505` | 152/599 | 195 | 0.7022 | 0.7315 | 0.7229 | 1.0292 | 1.4927 | 1 |

## Frame-`t` to Frame-`(t+1)` Transition Strata

| Stratum | Probes | `coupled` | `independent` | `wrong_source` | `destination_only` | `path_only` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `unchanged_from_t` | 1248 | 0.6904 | 0.7137 | 0.7161 | 1.5276 | 2.2851 |
| `any_bin_changed_from_t` | 22 | 1.5756 | 1.5790 | 1.6619 | 2.0277 | 3.4847 |
| `src_only_changed_from_t` | 11 | 1.5276 | 1.5494 | 1.6631 | 1.8079 | 3.6781 |
| `dst_only_changed_from_t` | 11 | 1.6235 | 1.6087 | 1.6608 | 2.2475 | 3.2913 |
| `both_bins_changed_from_t` | 0 | n/a | n/a | n/a | n/a | n/a |
| `high_contrast_t_ge32` | 199 | 0.5676 | 0.5907 | 0.6130 | 2.1679 | 3.4890 |
| `low_contrast_t_lt32` | 1071 | 0.7314 | 0.7544 | 0.7547 | 1.4189 | 2.0860 |
| `outcome_src_ne_dst` | 459 | 0.8985 | 0.8818 | 0.9330 | 2.0427 | 3.0381 |
| `outcome_src_eq_dst` | 811 | 0.5966 | 0.6421 | 0.6190 | 1.2496 | 1.8915 |

## Non-Exhaustive Positive-Track Overlap Diagnostic

> Non-exhaustive publisher positive-track overlap diagnostic only; cannot certify false births/hr.

| Camera | Annotated tracks | Proposal span IoU>=0.10 | Coupled birth IoU>=0.10 | MOG2 box IoU>=0.10 |
| --- | ---: | ---: | ---: | ---: |
| `G328` | 9 | 2 | 0 | 9 |
| `G423` | 3 | 0 | 0 | 3 |

## Raw Uncontended CPU Latency (`TransportNominator + TransportArm('coupled')`)

| Resolution | Clip | Timed frames | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) | >33.33 ms miss rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1072x1920` | `G639` | 115 | 10.239 | 13.940 | 15.091 | 20.199 | 0.0000 |
| `1920x1072` | `G328` | 115 | 9.312 | 11.894 | 13.701 | 14.858 | 0.0000 |
| `1920x1080` | `G436` | 115 | 10.876 | 14.566 | 15.685 | 15.833 | 0.0000 |
| `352x240` | `G479` | 115 | 3.456 | 6.271 | 9.833 | 10.333 | 0.0000 |
