# Ours and the BN baselines on the source model (episodic)

Written 2026-12-07 13:14:44 (container clock). Status **DONE**.

## 1. Summary

**What ran:** Stage 0 checks, latency, the clean check on the 4 fold models, freeze, and test g1_persistent_s5. **All checks passed.**
**Not in this job (planned for later jobs, each approved separately):** level 3, switch and transient streams, TENT/EATA. They reuse this job's frozen settings, thresholds and delays (`results/frozen_config.json`, hash-checked).

### Clean check on the fold models (each on its 50 unseen clean validation videos)

**Shift-alarm false positives on clean unseen video (Ours, beta [0.5, 1.0]): 1.42% of steps, 5.8 alarm starts per hour** (mean of 4 folds; thresholds from each fold model's own 150 training videos, 99th percentile).

| Model | Row | mAP | Accuracy | Class-balanced accuracy | Predicted / true background % | Alarm on % | Alarm starts / h |
|---|---|---|---|---|---|---|---|
| fold0 | NoAdapt | 55.70 | 79.4 | 40.8 | 83.9 / 69.6 | - | - |
| fold0 | AlwaysOn-EMA | 6.26 | 69.7 | 6.5 | 99.7 / 69.6 | - | - |
| fold0 | AlwaysOn-prior | 24.36 | 70.6 | 11.5 | 98.0 / 69.6 | - | - |
| fold0 | BN-prior N=16 (Schneider et al.) | 55.83 | 79.7 | 41.1 | 83.5 / 69.6 | - | - |
| fold0 | Ours | 55.79 | 79.4 | 40.9 | 83.9 / 69.6 | 0.47 | 2.6 |
| fold1 | NoAdapt | 55.47 | 79.2 | 41.8 | 81.6 / 71.6 | - | - |
| fold1 | AlwaysOn-EMA | 6.12 | 71.6 | 5.5 | 99.7 / 71.6 | - | - |
| fold1 | AlwaysOn-prior | 21.50 | 72.8 | 9.6 | 97.5 / 71.6 | - | - |
| fold1 | BN-prior N=16 (Schneider et al.) | 56.59 | 80.9 | 42.9 | 80.2 / 71.6 | - | - |
| fold1 | Ours | 54.88 | 79.1 | 41.5 | 81.6 / 71.6 | 1.23 | 5.0 |
| fold2 | NoAdapt | 59.11 | 82.1 | 41.5 | 84.9 / 74.7 | - | - |
| fold2 | AlwaysOn-EMA | 4.74 | 74.8 | 5.3 | 99.8 / 74.7 | - | - |
| fold2 | AlwaysOn-prior | 20.25 | 75.4 | 7.8 | 98.7 / 74.7 | - | - |
| fold2 | BN-prior N=16 (Schneider et al.) | 59.64 | 82.5 | 41.2 | 84.9 / 74.7 | - | - |
| fold2 | Ours | 58.77 | 82.1 | 41.0 | 85.1 / 74.7 | 2.16 | 10.6 |
| fold3 | NoAdapt | 49.51 | 78.3 | 34.7 | 87.7 / 70.9 | - | - |
| fold3 | AlwaysOn-EMA | 4.62 | 70.9 | 5.2 | 99.7 / 70.9 | - | - |
| fold3 | AlwaysOn-prior | 16.28 | 71.9 | 8.6 | 98.2 / 70.9 | - | - |
| fold3 | BN-prior N=16 (Schneider et al.) | 48.38 | 78.3 | 34.2 | 87.5 / 70.9 | - | - |
| fold3 | Ours | 48.48 | 77.7 | 33.7 | 88.3 / 70.9 | 1.81 | 5.0 |

Mean over the 4 folds: NoAdapt 54.95; AlwaysOn-EMA 5.43; AlwaysOn-prior 20.60; BN-prior N=16 (Schneider et al.) 55.11; Ours 54.48 mAP.
Rule (fixed in advance): Ours may lose at most 0.5 mAP against NoAdapt on this mean. Result: (0.5, 1.0) kept: mean loss against NoAdapt 0.46 mAP (limit 0.5).

**Next to the stopped run's clean check** (same rule, same models and videos; the stopped run had no BN-prior row; its numbers are shown only for comparison and are not used):

| Row | Previous mean mAP | New mean mAP | Difference |
|---|---|---|---|
| NoAdapt | 54.95 | 54.95 | +0.000 |
| AlwaysOn-EMA | 5.43 | 5.43 | -0.000 |
| AlwaysOn-prior | 20.60 | 20.60 | -0.000 |
| BN-prior N=16 (Schneider et al.) | - | 55.11 | new row |
| Ours | 54.48 | 54.48 | -0.000 |
| Ours: alarm on % of steps | 1.42 | 1.42 | +0.000 |
| Ours: alarm starts per hour | 5.8 | 5.8 | +0.00 |

Previous decision: (0.5, 1.0) kept: mean loss against NoAdapt 0.46 mAP (limit 0.5).

### Main result: persistent streams, level 5, source model, test (212 videos)

| Row | Clean | Mean of 12 corruptions (level 5) | Noise | Blur | Weather / digital | Compression |
|---|---|---|---|---|---|---|
| NoAdapt | 57.33 | **13.61** | 3.15 | 11.91 | 15.31 | 40.60 |
| AlwaysOn-EMA | 5.95 | **3.13** | 2.56 | 2.76 | 3.78 | 4.46 |
| AlwaysOn-prior | 22.46 | **9.80** | 6.57 | 7.48 | 15.45 | 15.71 |
| Ours | 57.36 | **13.62** | 2.52 | 11.11 | 18.33 | 40.41 |
| Ours-no-levels | 57.12 | **12.46** | 2.53 | 9.83 | 13.35 | 40.32 |
| Ours-no-revert | 48.62 | **11.65** | 2.52 | 9.61 | 15.02 | 34.14 |
| BN-prior N=16 (Schneider et al.) | 57.59 | **21.79** | 13.05 | 19.09 | 25.23 | 44.25 |

AlwaysOn-EMA is the same as "Ours without an alarm" (m = 0.05, beta = 1, all layers, no revert). BN-prior N=16 follows the single-sample setting of Schneider et al. (2020): after the 8-step warm-up every step normalises with D = (16 S + F_t) / 17 from mixed moments, F_t = the current frame's own moments; it is not an exact reproduction of their setup.

### Does Ours win? (paired video bootstrap, 1,000 resamples, seed 0; test-video variation only)

| Part | Comparison | Difference (mAP) | 95% interval | Result |
|---|---|---|---|---|
| mean of the corrupted conditions | Ours - NoAdapt | +0.01 | [-0.35, +0.30] | no clear difference |
| mean of the corrupted conditions | Ours - AlwaysOn-EMA | +10.49 | [+9.49, +11.59] | a better |
| mean of the corrupted conditions | Ours - AlwaysOn-prior | +3.82 | [+2.94, +4.63] | a better |
| mean of the corrupted conditions | Ours - BN-prior N=16 (Schneider et al.) | -8.17 | [-9.28, -7.12] | a worse |
| mean of the corrupted conditions | Ours - Ours-no-levels | +1.16 | [+0.98, +1.37] | a better |
| mean of the corrupted conditions | Ours - Ours-no-revert | +1.97 | [+1.41, +2.41] | a better |
| clean | Ours - NoAdapt | +0.03 | [-0.32, +0.41] | no clear difference |
| clean | Ours - AlwaysOn-EMA | +51.40 | [+47.39, +54.55] | a better |
| clean | Ours - AlwaysOn-prior | +34.89 | [+31.23, +37.73] | a better |
| clean | Ours - BN-prior N=16 (Schneider et al.) | -0.24 | [-1.22, +0.97] | no clear difference |
| clean | Ours - Ours-no-levels | +0.23 | [+0.06, +0.40] | a better |
| clean | Ours - Ours-no-revert | +8.74 | [+5.34, +11.83] | a better |

Every loss is shown in the per-condition table below. "Ours - Ours-no-levels" and "Ours - Ours-no-revert" are the ablations for levels and revert; on persistent streams the alarm effect is "Ours - AlwaysOn-EMA". Where the interval includes 0 the benefit is **not shown**.

### Frozen settings

```
{
 "policy": "episodic (every video its own stream)",
 "frozen_beta": [
  0.5,
  1.0
 ],
 "rows": {
  "ema": {
   "layers": "all",
   "m": 0.05,
   "alpha": 0.9,
   "pct": "99",
   "beta": [
    1.0,
    1.0
   ],
   "mode": "always",
   "levels": true,
   "revert": false,
   "delay": 1
  },
  "prior": {
   "layers": "all",
   "m": 0.05,
   "alpha": 0.9,
   "pct": "99",
   "beta": [
    0.5,
    0.5
   ],
   "mode": "always",
   "levels": true,
   "revert": false,
   "delay": 1
  },
  "ours": {
   "layers": "all",
   "m": 0.05,
   "alpha": 0.9,
   "pct": "99",
   "beta": [
    0.5,
    1.0
   ],
   "mode": "alarm",
   "levels": true,
   "revert": true,
   "delay": 1
  },
  "ours_no_levels": {
   "layers": "all",
   "m": 0.05,
   "alpha": 0.9,
   "pct": "99",
   "beta": [
    1.0,
    1.0
   ],
   "mode": "alarm",
   "levels": false,
   "revert": true,
   "delay": 1
  },
  "ours_no_revert": {
   "layers": "all",
   "m": 0.05,
   "alpha": 0.9,
   "pct": "99",
   "beta": [
    0.5,
    1.0
   ],
   "mode": "alarm",
   "levels": true,
   "revert": false,
   "delay": 1
  },
  "bnprior16": {
   "layers": "all",
   "m": 0.05,
   "alpha": 0.9,
   "pct": "99",
   "beta": [
    0.0,
    0.0
   ],
   "mode": "bnprior",
   "levels": true,
   "revert": false,
   "prior_n": 16,
   "delay": 1
  },
  "sens_layers34": {
   "layers": "l34",
   "m": 0.05,
   "alpha": 0.9,
   "pct": "99",
   "beta": [
    0.5,
    1.0
   ],
   "mode": "alarm",
   "levels": true,
   "revert": true,
   "delay": 1
  },
  "sens_m0.01": {
   "layers": "all",
   "m": 0.01,
   "alpha": 0.9,
   "pct": "99",
   "beta": [
    0.5,
    1.0
   ],
   "mode": "alarm",
   "levels": true,
   "revert": true,
   "delay": 1
  },
  "sens_p95": {
   "layers": "all",
   "m": 0.05,
   "alpha": 0.9,
   "pct": "95",
   "beta": [
    0.5,
    1.0
   ],
   "mode": "alarm",
   "levels": true,
   "revert": true,
   "delay": 1
  },
  "sens_alpha0.98": {
   "layers": "all",
   "m": 0.05,
   "alpha": 0.98,
   "pct": "99",
   "beta": [
    0.5,
    1.0
   ],
   "mode": "alarm",
   "levels": true,
   "revert": true,
   "delay": 1
  },
  "sens_beta_other": {
   "layers": "all",
   "m": 0.05,
   "alpha": 0.9,
   "pct": "99",
   "beta": [
    0.25,
    0.5
   ],
   "mode": "alarm",
   "levels": true,
   "revert": true,
   "delay": 1
  }
 }
}
```
Source-model alarm thresholds (clean, all 200 training videos): mild {'95': 1.4015383339234078, '99': 2.9015050255362707}. Delays: {'all': 1, 'l34': 1}. Precision: strict float32 (cudnn.allow_tf32 = False, matmul.allow_tf32 = False, no autocast). Frozen config SHA-256: `45de86b95a9e5b8ee58adc16bcbd24d8756d757f630389c63244d7cb9c3a3c28`.

---

## 2. Full tables

### g1_persistent_s5: Main rows, mAP per condition

| Condition | NoAdapt | AlwaysOn-EMA | AlwaysOn-prior | Ours | Ours-no-levels | Ours-no-revert | BN-prior N=16 (Schneider et al.) |
|---|---|---|---|---|---|---|---|
| clean | 57.33 | 5.95 | 22.46 | 57.36 | 57.12 | 48.62 | 57.59 |
| gaussian_noise_s5 | 2.45 | 2.18 | 5.04 | 2.18 | 2.18 | 2.18 | 7.53 |
| defocus_blur_s5 | 7.17 | 2.21 | 5.42 | 5.07 | 2.34 | 5.18 | 13.34 |
| rain_s5 | 23.86 | 4.19 | 15.14 | 23.56 | 23.26 | 16.79 | 33.48 |
| jpeg_s5 | 27.54 | 3.40 | 11.28 | 27.27 | 27.23 | 22.43 | 34.24 |
| shot_noise_s5 | 5.23 | 3.38 | 10.81 | 3.27 | 3.33 | 3.27 | 24.91 |
| motion_blur_s5 | 9.76 | 2.87 | 7.26 | 9.80 | 9.20 | 8.12 | 17.97 |
| contrast_s5 | 6.76 | 3.37 | 15.76 | 13.11 | 3.44 | 13.25 | 16.99 |
| h265_abr_s5 | 53.65 | 5.51 | 20.13 | 53.55 | 53.42 | 45.85 | 54.25 |
| impulse_noise_s5 | 2.60 | 2.24 | 4.98 | 2.23 | 2.23 | 2.23 | 8.27 |
| zoom_blur_s5 | 18.81 | 3.21 | 9.75 | 18.46 | 17.95 | 15.54 | 25.96 |
| salt_noise_s5 | 2.47 | 2.50 | 5.65 | 2.49 | 2.49 | 2.49 | 8.73 |
| pepper_noise_s5 | 2.98 | 2.51 | 6.36 | 2.44 | 2.43 | 2.44 | 15.80 |
| **mean (no clean)** | **13.61** | **3.13** | **9.80** | **13.62** | **12.46** | **11.65** | **21.79** |

### g1_persistent_s5: Sensitivity rows (analysis only; never used to change Ours), mAP per condition

| Condition | NoAdapt | Ours | Ours, layers 3-4 only | Ours, m = 0.01 | Ours, alarm at the 95th percentile | Ours, alpha = 0.98 | Ours, the other beta pair |
|---|---|---|---|---|---|---|---|
| clean | 57.33 | 57.36 | 57.43 | 57.29 | 55.24 | 57.07 | 57.36 |
| gaussian_noise_s5 | 2.45 | 2.18 | 2.16 | 3.24 | 2.18 | 2.18 | 5.08 |
| defocus_blur_s5 | 7.17 | 5.07 | 6.02 | 6.04 | 2.42 | 5.12 | 10.43 |
| rain_s5 | 23.86 | 23.56 | 23.71 | 24.16 | 15.34 | 23.49 | 24.33 |
| jpeg_s5 | 27.54 | 27.27 | 27.39 | 27.46 | 24.91 | 27.22 | 27.45 |
| shot_noise_s5 | 5.23 | 3.27 | 3.57 | 6.19 | 3.33 | 3.27 | 10.55 |
| motion_blur_s5 | 9.76 | 9.80 | 9.93 | 10.11 | 6.93 | 9.93 | 10.53 |
| contrast_s5 | 6.76 | 13.11 | 9.40 | 16.79 | 3.71 | 13.20 | 25.63 |
| h265_abr_s5 | 53.65 | 53.55 | 53.71 | 53.60 | 51.81 | 53.26 | 53.66 |
| impulse_noise_s5 | 2.60 | 2.23 | 2.16 | 3.19 | 2.23 | 2.23 | 5.02 |
| zoom_blur_s5 | 18.81 | 18.46 | 18.66 | 18.84 | 14.06 | 18.20 | 19.00 |
| salt_noise_s5 | 2.47 | 2.49 | 2.51 | 3.64 | 2.49 | 2.49 | 5.66 |
| pepper_noise_s5 | 2.98 | 2.44 | 2.54 | 3.90 | 2.43 | 2.44 | 6.18 |
| **mean (no clean)** | **13.61** | **13.62** | **13.48** | **14.76** | **10.99** | **13.59** | **16.96** |

### g1_persistent_s5: accuracy / class-balanced accuracy / predicted background % (mean over the corrupted conditions; clean separately)

| Row | Corrupted: accuracy | class-balanced | predicted bg % | Clean: accuracy | class-balanced | predicted bg % |
|---|---|---|---|---|---|---|
| NoAdapt | 67.5 | 10.0 | 92.5 | 79.1 | 44.0 | 80.4 |
| AlwaysOn-EMA | 68.8 | 4.9 | 99.9 | 69.0 | 5.5 | 99.8 |
| AlwaysOn-prior | 69.1 | 5.7 | 99.4 | 70.0 | 9.2 | 98.1 |
| Ours | 69.6 | 9.8 | 96.5 | 79.1 | 43.7 | 80.6 |
| Ours-no-levels | 69.6 | 9.7 | 96.6 | 79.1 | 43.6 | 80.6 |
| Ours-no-revert | 69.5 | 9.2 | 97.0 | 77.3 | 36.7 | 84.0 |
| BN-prior N=16 (Schneider et al.) | 69.6 | 12.5 | 93.1 | 79.1 | 43.9 | 80.0 |
| Ours, layers 3-4 only | 69.5 | 9.8 | 96.4 | 79.1 | 43.8 | 80.6 |
| Ours, m = 0.01 | 69.6 | 10.2 | 96.1 | 79.1 | 43.8 | 80.5 |
| Ours, alarm at the 95th percentile | 69.7 | 8.8 | 97.7 | 78.9 | 41.7 | 81.5 |
| Ours, alpha = 0.98 | 69.6 | 9.8 | 96.5 | 79.0 | 43.4 | 80.7 |
| Ours, the other beta pair | 69.7 | 10.5 | 96.0 | 79.1 | 43.9 | 80.5 |

True background share: 68.9%.

### g1_persistent_s5: shift alarm (99th-percentile thresholds; 95th for the sensitivity row)

| Condition | AUROC vs clean | Steps none / mild / strong % | Alarm on % (p95) | Starts per hour | First alarm after the warm-up, median steps (videos never on) |
|---|---|---|---|---|---|
| clean | - | 98.0 / 1.8 / 0.2 | 8.1 | 7.3 | 3 (148) |
| gaussian_noise_s5 | 1.000 | 0.3 / 0.0 / 99.7 | 99.7 | 16.6 | 3 (0) |
| defocus_blur_s5 | 0.985 | 8.4 / 90.5 / 1.1 | 99.7 | 18.0 | 3 (6) |
| rain_s5 | 0.940 | 94.1 / 5.9 / 0.0 | 84.8 | 12.5 | 3 (124) |
| jpeg_s5 | 0.850 | 98.4 / 1.5 / 0.1 | 20.7 | 6.3 | 3 (156) |
| shot_noise_s5 | 1.000 | 0.3 / 1.2 / 98.4 | 99.7 | 16.6 | 3 (0) |
| motion_blur_s5 | 0.943 | 91.4 / 8.2 / 0.3 | 86.3 | 17.8 | 8 (102) |
| contrast_s5 | 0.990 | 4.9 / 89.7 / 5.5 | 99.7 | 19.8 | 3 (1) |
| h265_abr_s5 | 0.535 | 98.0 / 1.8 / 0.2 | 8.9 | 7.4 | 3 (147) |
| impulse_noise_s5 | 1.000 | 0.3 / 0.0 / 99.7 | 99.7 | 16.6 | 3 (0) |
| zoom_blur_s5 | 0.867 | 95.2 / 4.5 / 0.3 | 41.2 | 12.9 | 15 (129) |
| salt_noise_s5 | 1.000 | 0.3 / 0.0 / 99.6 | 99.7 | 16.6 | 3 (0) |
| pepper_noise_s5 | 1.000 | 0.3 / 0.8 / 98.9 | 99.7 | 16.6 | 3 (0) |

On clean persistent video, "Alarm on" and "Starts per hour" are the shift-alarm false positives on test.

### g1_persistent_s5: update counts (sum over conditions)

| Row | Counts |
|---|---|
| AlwaysOn-EMA | bn_adapt_commits 2,362,555, bn_revert_commits 0, bn_updates_started 2,365,311, bn_blocked_by_pending 0, bn_cancelled 0, steps_with_pending_update 0 |
| AlwaysOn-prior | bn_adapt_commits 2,362,555, bn_revert_commits 0, bn_updates_started 2,365,311, bn_blocked_by_pending 0, bn_cancelled 0, steps_with_pending_update 0 |
| Ours | bn_adapt_commits 1,289,802, bn_revert_commits 51,974, bn_updates_started 1,343,468, bn_blocked_by_pending 0, bn_cancelled 0, steps_with_pending_update 0 |
| Ours-no-levels | bn_adapt_commits 1,289,802, bn_revert_commits 51,741, bn_updates_started 1,343,235, bn_blocked_by_pending 0, bn_cancelled 0, steps_with_pending_update 0 |
| Ours-no-revert | bn_adapt_commits 1,289,802, bn_revert_commits 0, bn_updates_started 1,291,415, bn_blocked_by_pending 0, bn_cancelled 0, steps_with_pending_update 0 |
| BN-prior N=16 (Schneider et al.) | bn_adapt_commits 0, bn_revert_commits 0, bn_updates_started 0, bn_blocked_by_pending 0, bn_cancelled 0, steps_with_pending_update 0 |
| Ours, layers 3-4 only | bn_adapt_commits 1,289,802, bn_revert_commits 47,417, bn_updates_started 1,338,905, bn_blocked_by_pending 0, bn_cancelled 0, steps_with_pending_update 0 |
| Ours, m = 0.01 | bn_adapt_commits 1,289,802, bn_revert_commits 47,257, bn_updates_started 1,338,747, bn_blocked_by_pending 0, bn_cancelled 0, steps_with_pending_update 0 |
| Ours, alarm at the 95th percentile | bn_adapt_commits 1,722,201, bn_revert_commits 104,381, bn_updates_started 1,828,891, bn_blocked_by_pending 0, bn_cancelled 0, steps_with_pending_update 0 |
| Ours, alpha = 0.98 | bn_adapt_commits 1,289,802, bn_revert_commits 173,224, bn_updates_started 1,464,815, bn_blocked_by_pending 0, bn_cancelled 0, steps_with_pending_update 0 |
| Ours, the other beta pair | bn_adapt_commits 1,289,802, bn_revert_commits 51,746, bn_updates_started 1,343,240, bn_blocked_by_pending 0, bn_cancelled 0, steps_with_pending_update 0 |

## 3. Latency (batch 1)

GPU load before / after: 10578 MiB, 0 % / 10578 MiB, 0 %. one preprocessed frame to the GPU, source stem+layer1 pass, adapted backbone, head, alarm, BN update; video decoding and preprocessing are NOT included.

| Measured | p50 ms | p95 ms | p99 ms | worst ms | steps over 250 ms | delay |
|---|---|---|---|---|---|---|
| NoAdapt: prediction | 5.9 | 6.4 | 7.1 | 13.6 | 0 of 1000 | - |
| Ours (all layers): prediction incl. the source stem+layer1 pass | 13.9 | 15.2 | 16.0 | 18.4 | 0 of 1000 | - |
| Ours (all layers): prediction + alarm + BN update | 15.0 | 16.5 | 17.2 | 19.7 | 0 of 1000 | 1 |
| Ours (l34 layers): prediction incl. the source stem+layer1 pass | 10.0 | 11.1 | 11.9 | 14.5 | 0 of 1000 | - |
| Ours (l34 layers): prediction + alarm + BN update | 11.1 | 12.3 | 13.3 | 16.0 | 0 of 1000 | 1 |

Frozen delays: {'all': 1, 'l34': 1}. none when the delay is 1 (an update from step t is used from t+1).

## 4. Checks

| Check | Result | Detail |
|---|---|---|
| 1 hashes, fold membership, step counts | passed | {"model_sha256": {"source": {"backbone.pt": "63fe2b988aade17e6aa2f3c0a2bda51af6fdcc7ced4dfa0140eeb142a7e35c2b", "head.pt": "9962d34b2012c12b68cda9fa31de9f59dd4abe01acc0f136b13ab36de68d7584", "norm.npz": "139dd43fa9e6978251f22f4d04cbe1faff1a7e6c1991dd95fda413149259640f"}, "fold0": {"backbone.pt": "e7 |
| 2 NoAdapt from saved features reproduces noadapt_source.json | passed | {"max_abs_diff": 0.0007152949223865335, "clean": 57.34622879775154} |
| 3 live frames vs saved features (fp16 rule 1, strict float32 rule 2) | passed | {"fails": [], "limits": {"fp16_vs_saved (rule 1, unchanged)": "abs <= 2e-3 + (2e-3 + 2^-11) x /saved/ at every element", "strict_fp32_vs_saved (rule 2, current)": "feature cosine >= 0.999 at every step; statistics relative difference /live - saved/ / max(/saved/, 0.01): 99th percentile <= 1% per cas |
| 4 unit tests (on the GPU) | passed | {"failed": [], "n": 25} |
| 5 batched vs batch-1 (strict float32, all row types, packed runner) | passed | {"max_prob_diff": 1.0728836059570312e-06, "alarm_on_steps": {"ours": 105, "ours_no_levels": 105, "ours_no_revert": 105, "sens_layers34": 105, "sens_m0.01": 105, "sens_p95": 105, "sens_alpha0.98": 105, "sens_beta_other": 105}, "note": "compared in float32"} |
| 6 smoke test (test-path code; no time projection, there is no time limit) | passed | {"peak_gpu_gib": 3.6219234466552734, "report_rows": 12} |
| 7 changes do not change results (packed vs unpacked, order / lane assignment, new row) | passed | {"videos": ["video_test_0000062", "video_test_0000698", "video_test_0001433", "video_test_0000846"], "cell": ["gaussian_noise_s5", "persistent"], "rows": ["noadapt", "ema", "prior", "ours", "ours_no_levels", "ours_no_revert", "bnprior16", "sens_layers34", "sens_m0.01", "sens_p95", "sens_alpha0.98",  |

## 5. Design, hashes, time, disk, rerun

- Design choices: `experiments/ours_tta2/results/DESIGN.md`.
- Wall time 9.20 h; disk used by `out/` 29.0 GB; code hash `823bdd6c7bb082619b159e7dc97d5156ce5612cb6f243156fa0adb273fb02aa0`.
- GPUs used (unit -> GPU): clean_fold0: GPU 6; clean_fold1: GPU 6; clean_fold2: GPU 6; clean_fold3: GPU 6; g1_persistent_s5__clean: GPU 6; g1_persistent_s5__contrast_s5: GPU 6; g1_persistent_s5__defocus_blur_s5: GPU 6; g1_persistent_s5__gaussian_noise_s5: GPU 6; g1_persistent_s5__h265_abr_s5: GPU 6; g1_persistent_s5__impulse_noise_s5: GPU 6; g1_persistent_s5__jpeg_s5: GPU 6; g1_persistent_s5__motion_blur_s5: GPU 6; g1_persistent_s5__pepper_noise_s5: GPU 6; g1_persistent_s5__rain_s5: GPU 6; g1_persistent_s5__salt_noise_s5: GPU 6; g1_persistent_s5__shot_noise_s5: GPU 6; g1_persistent_s5__zoom_blur_s5: GPU 6.
- Model SHA-256 (checked at the start and before each test group):
  - source: backbone.pt `63fe2b988aade17e…`, head.pt `9962d34b2012c12b…`, norm.npz `139dd43fa9e69782…`
  - fold0: backbone.pt `e744de875d39f8a9…`, head.pt `ef083334d47bf97c…`, norm.npz `6e10efb4f8f2e968…`
  - fold1: backbone.pt `b850102963ac8cfa…`, head.pt `7a8ee9316ad26a7d…`, norm.npz `ac987ac1a10091bb…`
  - fold2: backbone.pt `ee49cec179a59775…`, head.pt `44995176f1582440…`, norm.npz `f4a22cfbf2477124…`
  - fold3: backbone.pt `4ef7d1da35133ca4…`, head.pt `398716b410071164…`, norm.npz `6d3e8d2e4028b4a1…`
- Rerun / later groups: `experiments/ours_tta2/code/launch.sh <groups>` (for example `g2_persistent_s3`); finished units are skipped and the frozen config is reused unchanged.

**Safe to commit:** `experiments/ours_tta2/code/` and the small files in `experiments/ours_tta2/results/`. Never commit `experiments/ours_tta2/out/`.
