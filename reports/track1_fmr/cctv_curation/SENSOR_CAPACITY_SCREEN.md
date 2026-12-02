# Track 1 Offline Multi-Sensor Channel-Capacity Screen (`fit_clips`, `4` Camera-Disjoint Folds)

- **Evaluated transition probe instances:** `309099` (`292900` with valid pre-arrival background `bg_known=True`, `16199` `unknown_bg`).
- **Conditional `S1_bg_reapp` capacity when `bg_known=True` (`n=292900`):** `0.11561 bits`.

## Sensor Channel Capacity, Actual Runtime Prior EVI, & Log-Loss Screen

| Sensor | Fold Max Capacity `max I(p)` (bits) | Mean Max Cap | Runtime Prior `E[I]` (p95) | Cost `k=0.04` Clear % | Median/p95 CPU (us) | Always LogLoss | EVI(`0.04`) LogLoss | Never LogLoss | Advance? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `S0_mosse` | `0.2042/0.1214/0.1917/0.1871` | 0.1761 | 0.1175 (0.1972) | 98.7% | 143.6 / 260.2 | 0.6296 | 0.6298 | 0.6283 | `True` |
| `S1_bg_reapp` | `0.1321/0.1467/0.1395/0.1229` | 0.1353 | 0.0946 (0.1423) | 98.6% | 31.3 / 52.9 | 0.6216 | 0.6221 | 0.6283 | `True` |
| `S2_boundary` | `0.1828/0.1733/0.2057/0.2001` | 0.1905 | 0.1247 (0.1952) | 99.5% | 13.7 / 18.9 | 0.6358 | 0.6359 | 0.6283 | `True` |
| `S3_joint_bg_boundary` | `0.1986/0.2248/0.2168/0.1993` | 0.2099 | 0.1451 (0.2184) | 100.0% | 45.2 / 72.4 | 0.6247 | 0.6247 | 0.6283 | `True` |

## Decision Rule (`DISCOVERY_PERFORMANCE_REVIEW.md` Step 3)

Only channels clearing `cost = 0.04` bits at actual runtime priors cleanly across folds earn live scheduler evaluation (`clears_k04_at_runtime = True`). Channels failing below cost throughout are retired cleanly.
