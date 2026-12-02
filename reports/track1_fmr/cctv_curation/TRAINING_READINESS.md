# Track 1 CCTV Training & Unseen-Evidence Dataset Readiness

## Summary

- **Cross-dataset isolation check (`MEVA × PersonPath22 Core`):** checked `181` PP22 clips against `130` MEVA clips — **`0` overlaps** (`0` cross-split leakage).
- **MEVA `fit_clips` (`53` clips, `19` annotated) training tables (`work/track1_fmr/training_ready_v1/`):**
  - `fit_forecast_anchors.parquet`: **`90,097`** eligible `t -> (t+1, t+5)` forecast anchors (`11,407` `common_init_mog640`, `10,893` `common_init_pyr640`, `83,369` with `>=1` valid peer track; motion split `{'slow': 30761, 'stationary': 39854, 'fast': 19482}`).
  - `fit_policy_episodes.parquet`: **`2,799`** detector-loss episodes (`2,136` GT-supervised at `t+1`, `2,764` GT-supervised within `5s`, `2,306` `MOG2(640)` reacquired within `5s`).
- **Disjoint MEVA `burst_eval_clips` (`32` clips) dense horizon & adjudication pack:**
  - `eval_unseen_horizons.json`: **`32`** consecutive 11-frame windows (`[t-5..t+5]`, `352` SHA-256 verified frames) covering all `16` challenge bursts + `16` natural per-camera bursts.
  - `adjudication_pack.json`: packages all `12` double-review disagreement bursts for blinded point/exit adjudication.

## Streaming Loader & Pyramid Verification Across All 5 Corpora

| Dataset Probe | Indexed Frames / Instants | Sampled | Spawn Workers | Native -> `PyrMOG2(640)` Shapes | Supervision Modes |
|---|---:|---:|---:|---|---|
| `meva:train(blind)` | 755,999 | 6 | 2 | `1920x1072->640x357`, `1920x1080->640x360` | `blind` |
| `meva:validation(blind)` | 198,046 | 6 | 2 | `1920x1072->640x357`, `1920x1080->640x360` | `blind` |
| `cdnet2014:external` | 159,278 | 6 | 2 | `320x240->320x240`, `360x240->360x240` | `unknown` |
| `personpath22:train` | 78,608 | 6 | 2 | `1920x1080->640x360` | `positive_only`, `unknown` |
| `cityflowv2:train` | 34,578 | 6 | 2 | `1920x1080->640x360` | `positive_only`, `unknown` |
| `cityflowv2:test(blind)` | 12,000 | 4 | 2 | `1280x960->640x480` | `unknown` |
| `wildtrack:external` | 400 | 4 | 0 | `1920x1080->640x360` | `synchronized_7view_ground` |

All `validation` (`22` MEVA clips), `locked_test` (`23` MEVA clips), and external benchmarks remain un-tuned and ready for strictly frozen downstream evaluation and sequential Experiments 1–2 in [UNSEEN_EVIDENCE_PLAN.md](UNSEEN_EVIDENCE_PLAN.md).
