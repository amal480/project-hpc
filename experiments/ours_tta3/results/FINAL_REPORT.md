# Version 2: alarm + BN-prior-style mixing (ours_tta3)

Written 2026-12-09 17:58:18 (container clock). Status **DONE**: test stage run after a failed clean check, by the user's decision (section 0).

Design and every open choice: `experiments/ours_tta3/results/DESIGN.md`. Frozen config SHA-256: `33ee06da000011e528d73184dabc714b2b4fe7777d969b0562f087cbd78c7b93`; code `4c4a3051b800`. Nothing was chosen on test videos or corrupted data; V2 is the main method whatever the results.

## 0. Decision to continue after a failed clean check (the user's)

The clean-check gate stopped the frozen run (exit 3): forced-on running average N=8 lost 3.63 mAP (limit 2.0). Decision (user's, made after the clean-validation checks, before any test result): run the test stage with ALL 6 rows. Keep V2-average but label it everywhere as "failed the forced-on clean check (running average N=8: -3.63 mAP)". No setting changes; V2 stays the main method.

Recorded 2026-12-09 09:36:47. The test stage below was run by `experiments/ours_tta3/continue/driver_continue.py` (SHA-256 `58bb68883244`), which calls the frozen `driver4.test_stage` unchanged; frozen config and code hash verified unchanged. The stopped report is kept as `results/FINAL_REPORT_STOPPED.md`.
Every place this report names V2-average carries the label of its failed check.

## 1. Unit tests (GPU)

| Test | Result | Detail |
|---|---|---|
| alarm: bias-corrected average (group-1 AlarmScore) | pass |  |
| alarm: up after 4 steps, down after 8 steps below 0.8x, warm-up ignored (group-1 AlarmLevel) | pass |  |
| schedule: the level after step t-1 decides step t; source for t < 8; V2 none/mild/strong = source/16/8 | pass |  |
| engine: mixed moments, N/(N+1) source weight, floor 1e-5, frame target; N=0 is the source exactly | pass | max relative error 5.9e-08 |
| engine: mixed moments, N/(N+1) source weight, floor 1e-5, average target; N=0 is the source exactly | pass | max relative error 6.0e-08 |
| BN-prior N=16 equals group 1's BN-prior row (group-1 engine) | pass | max feature difference 0.0e+00 |
| V2 with the alarm forced off == NoAdapt exactly (bitwise equal to a source-statistics lane; vs the source pass within float tolerance) | pass | bitwise True; vs the source pass 3.1e-07 |
| V2-no-levels with the alarm forced on from step 8 == BN-prior N=16 exactly | pass | max difference 0.0e+00 |
| V2 with the alarm forced mild from step 8 == BN-prior N=16 exactly | pass | max difference 0.0e+00 |
| Boost row with the alarm never strong == BN-prior N=16 exactly | pass | max difference 0.0e+00 |
| Boost row and V2 with the alarm forced strong from step 8 == current frame N=8 exactly | pass | max difference 0.0e+00 |
| causality (forced none/mild/strong pattern): outputs at steps < 20 unchanged when frames from step 20 on change | pass | before 0.0e+00, other videos 0.0e+00, after 2.9e-01 |
| causality (live alarm): outputs at steps < 20 unchanged when frames from step 20 on change | pass | before 0.0e+00, other videos 0.0e+00, after 1.9e-01 |
| episodic reset: a video after another video in the same lane == the video alone | pass | 0.0e+00 |
| batched lanes (2 slots, 9 rows, 3 videos) == single-lane runs (forced pattern) | pass | 7.5e-07 |
| batched lanes (2 slots, 9 rows, 3 videos) == single-lane runs (live alarm) | pass | 7.7e-07 |
| weights, affine values and buffers unchanged | pass |  |

## 2. Clean checks (4 fold models, each on its 50 unseen clean validation videos; mean of 4)

Result: **FAILED**.

| Row | Mean mAP | Loss vs NoAdapt | Limit | Pass | fold0 | fold1 | fold2 | fold3 |
|---|---|---|---|---|---|---|---|---|
| NoAdapt | 54.95 | - | - | - | 55.70 | 55.47 | 59.11 | 49.51 |
| (a) BN-prior N=16 | 55.11 | -0.16 | 0.5 | yes | 55.83 | 56.59 | 59.64 | 48.38 |
| (a) V2 (main) | 54.89 | +0.05 | 0.5 | yes | 55.63 | 55.33 | 59.21 | 49.41 |
| (a) V2-average [failed the forced-on clean check (running average N=8: -3.63 mAP)] | 54.90 | +0.05 | 0.5 | yes | 55.68 | 55.29 | 59.19 | 49.43 |
| (a) V2-no-levels | 54.92 | +0.03 | 0.5 | yes | 55.63 | 55.39 | 59.22 | 49.44 |
| (a) BN-prior + alarm boost | 55.09 | -0.15 | 0.5 | yes | 55.83 | 56.55 | 59.64 | 48.36 |
| (b) forced on: current frame, N=16 | 55.11 | -0.16 | 2.0 | yes | 55.83 | 56.59 | 59.64 | 48.38 |
| (b) forced on: current frame, N=8 | 53.05 | +1.89 | 2.0 | yes | 54.40 | 54.45 | 58.22 | 45.13 |
| (b) forced on: running average, N=16 | 54.15 | +0.79 | 2.0 | yes | 55.40 | 55.70 | 57.57 | 47.93 |
| (b) forced on: running average, N=8 | 51.32 | +3.63 | 2.0 | **NO** | 53.76 | 52.49 | 54.12 | 44.91 |

Alarm on clean unseen video (99th percentile, mean of 4 folds, after the warm-up): on 1.42% of steps (mild 1.08%, strong 0.33%), 5.8 starts per hour.

## 3. Test: 212 test videos, persistent streams, clean + 12 corruptions at level 5

### mAP

| Condition | NoAdapt | BN-prior N=16 | V2 (main) | V2-average [failed the forced-on clean check (running average N=8: -3.63 mAP)] | V2-no-levels | BN-prior + alarm boost |
|---|---|---|---|---|---|---|
| clean | 57.33 | 57.59 | 57.38 | 57.37 | 57.38 | 57.59 |
| gaussian_noise_s5 | 2.45 | 7.53 | 8.81 | 9.70 | 7.43 | 8.98 |
| defocus_blur_s5 | 7.17 | 13.34 | 12.26 | 12.42 | 12.25 | 13.36 |
| rain_s5 | 23.86 | 33.48 | 24.73 | 24.75 | 24.74 | 33.48 |
| jpeg_s5 | 27.54 | 34.24 | 27.46 | 27.54 | 27.48 | 34.23 |
| shot_noise_s5 | 5.23 | 24.91 | 27.50 | 28.96 | 24.52 | 28.07 |
| motion_blur_s5 | 9.76 | 17.97 | 10.11 | 10.29 | 10.12 | 18.00 |
| contrast_s5 | 6.76 | 16.99 | 16.08 | 15.89 | 15.99 | 17.07 |
| h265_abr_s5 | 53.65 | 54.25 | 53.72 | 53.70 | 53.72 | 54.25 |
| impulse_noise_s5 | 2.60 | 8.27 | 9.58 | 10.67 | 8.18 | 9.74 |
| zoom_blur_s5 | 18.81 | 25.96 | 19.13 | 19.20 | 19.14 | 25.95 |
| salt_noise_s5 | 2.47 | 8.73 | 11.04 | 11.97 | 8.74 | 11.14 |
| pepper_noise_s5 | 2.98 | 15.80 | 17.16 | 17.99 | 15.40 | 17.66 |
| **mean of 12** | **13.61** | **21.79** | **19.80** | **20.25** | **18.97** | **22.66** |

### Recovered % = (row - NoAdapt) / (NoAdapt clean - NoAdapt) x 100

| Condition | NoAdapt | BN-prior N=16 | V2 (main) | V2-average [failed the forced-on clean check (running average N=8: -3.63 mAP)] | V2-no-levels | BN-prior + alarm boost |
|---|---|---|---|---|---|---|
| clean | - | - | - | - | - | - |
| gaussian_noise_s5 | 0.0 | 9.2 | 11.6 | 13.2 | 9.1 | 11.9 |
| defocus_blur_s5 | 0.0 | 12.3 | 10.1 | 10.5 | 10.1 | 12.4 |
| rain_s5 | 0.0 | 28.7 | 2.6 | 2.6 | 2.6 | 28.7 |
| jpeg_s5 | 0.0 | 22.5 | -0.3 | -0.0 | -0.2 | 22.5 |
| shot_noise_s5 | 0.0 | 37.8 | 42.7 | 45.5 | 37.0 | 43.8 |
| motion_blur_s5 | 0.0 | 17.3 | 0.7 | 1.1 | 0.8 | 17.3 |
| contrast_s5 | 0.0 | 20.2 | 18.4 | 18.0 | 18.2 | 20.4 |
| h265_abr_s5 | 0.0 | 16.4 | 1.9 | 1.2 | 1.9 | 16.4 |
| impulse_noise_s5 | 0.0 | 10.4 | 12.8 | 14.8 | 10.2 | 13.1 |
| zoom_blur_s5 | 0.0 | 18.5 | 0.8 | 1.0 | 0.9 | 18.5 |
| salt_noise_s5 | 0.0 | 11.4 | 15.6 | 17.3 | 11.4 | 15.8 |
| pepper_noise_s5 | 0.0 | 23.6 | 26.1 | 27.6 | 22.8 | 27.0 |
| **mean of 12** | **0.0** | **19.0** | **11.9** | **12.7** | **10.4** | **20.7** |

### Accuracy %

| Condition | NoAdapt | BN-prior N=16 | V2 (main) | V2-average [failed the forced-on clean check (running average N=8: -3.63 mAP)] | V2-no-levels | BN-prior + alarm boost |
|---|---|---|---|---|---|---|
| clean | 79.1 | 79.1 | 79.1 | 79.1 | 79.1 | 79.1 |
| gaussian_noise_s5 | 68.6 | 68.1 | 68.0 | 68.3 | 68.1 | 68.0 |
| defocus_blur_s5 | 63.8 | 68.3 | 67.8 | 67.9 | 67.8 | 68.4 |
| rain_s5 | 68.2 | 70.3 | 68.5 | 68.5 | 68.5 | 70.3 |
| jpeg_s5 | 70.1 | 70.4 | 70.2 | 70.2 | 70.2 | 70.4 |
| shot_noise_s5 | 56.4 | 68.7 | 69.1 | 70.5 | 68.6 | 69.1 |
| motion_blur_s5 | 68.1 | 68.7 | 68.2 | 68.2 | 68.2 | 68.7 |
| contrast_s5 | 68.2 | 69.5 | 69.4 | 69.3 | 69.4 | 69.5 |
| h265_abr_s5 | 77.4 | 77.6 | 77.4 | 77.4 | 77.4 | 77.6 |
| impulse_noise_s5 | 68.7 | 68.2 | 67.8 | 68.3 | 68.1 | 67.8 |
| zoom_blur_s5 | 69.3 | 70.1 | 69.3 | 69.3 | 69.3 | 70.1 |
| salt_noise_s5 | 68.1 | 67.2 | 67.8 | 68.3 | 67.2 | 67.9 |
| pepper_noise_s5 | 63.7 | 67.8 | 67.8 | 68.7 | 67.7 | 67.8 |
| **mean of 12** | **67.5** | **69.6** | **69.3** | **69.6** | **69.2** | **69.6** |

### Class-balanced accuracy %

| Condition | NoAdapt | BN-prior N=16 | V2 (main) | V2-average [failed the forced-on clean check (running average N=8: -3.63 mAP)] | V2-no-levels | BN-prior + alarm boost |
|---|---|---|---|---|---|---|
| clean | 44.0 | 43.9 | 44.0 | 44.0 | 44.0 | 43.9 |
| gaussian_noise_s5 | 4.7 | 5.2 | 6.2 | 6.2 | 5.1 | 6.3 |
| defocus_blur_s5 | 6.2 | 6.3 | 6.2 | 6.3 | 6.2 | 6.3 |
| rain_s5 | 12.4 | 18.2 | 12.5 | 12.5 | 12.5 | 18.2 |
| jpeg_s5 | 17.8 | 23.8 | 17.9 | 17.9 | 17.9 | 23.8 |
| shot_noise_s5 | 6.3 | 12.4 | 14.8 | 14.3 | 12.2 | 15.0 |
| motion_blur_s5 | 5.8 | 6.1 | 5.8 | 5.9 | 5.8 | 6.1 |
| contrast_s5 | 5.5 | 7.5 | 7.7 | 7.3 | 7.3 | 7.8 |
| h265_abr_s5 | 38.6 | 39.1 | 38.7 | 38.7 | 38.7 | 39.1 |
| impulse_noise_s5 | 4.7 | 5.8 | 7.0 | 6.8 | 5.7 | 7.1 |
| zoom_blur_s5 | 8.6 | 11.4 | 8.7 | 8.6 | 8.7 | 11.4 |
| salt_noise_s5 | 4.7 | 5.8 | 7.7 | 7.3 | 5.7 | 7.8 |
| pepper_noise_s5 | 4.7 | 8.5 | 10.2 | 9.5 | 8.4 | 10.3 |
| **mean of 12** | **10.0** | **12.5** | **11.9** | **11.8** | **11.2** | **13.3** |

### Predicted background % (true background 68.9%)

| Condition | NoAdapt | BN-prior N=16 | V2 (main) | V2-average [failed the forced-on clean check (running average N=8: -3.63 mAP)] | V2-no-levels | BN-prior + alarm boost |
|---|---|---|---|---|---|---|
| clean | 80.4 | 80.0 | 80.4 | 80.4 | 80.4 | 80.0 |
| gaussian_noise_s5 | 99.5 | 98.1 | 96.7 | 97.3 | 98.1 | 96.6 |
| defocus_blur_s5 | 91.1 | 97.3 | 96.4 | 96.6 | 96.4 | 97.3 |
| rain_s5 | 90.4 | 87.0 | 90.6 | 90.7 | 90.6 | 87.0 |
| jpeg_s5 | 90.0 | 83.6 | 90.0 | 90.0 | 90.0 | 83.6 |
| shot_noise_s5 | 74.4 | 90.1 | 89.3 | 92.2 | 90.1 | 89.3 |
| motion_blur_s5 | 97.5 | 98.1 | 97.5 | 97.5 | 97.5 | 98.1 |
| contrast_s5 | 97.3 | 97.6 | 97.5 | 97.6 | 97.6 | 97.5 |
| h265_abr_s5 | 83.2 | 82.4 | 83.2 | 83.2 | 83.2 | 82.4 |
| impulse_noise_s5 | 99.7 | 97.7 | 95.5 | 96.6 | 97.7 | 95.4 |
| zoom_blur_s5 | 97.9 | 96.5 | 97.8 | 97.8 | 97.8 | 96.5 |
| salt_noise_s5 | 98.8 | 95.3 | 94.9 | 96.1 | 95.2 | 94.8 |
| pepper_noise_s5 | 90.3 | 94.0 | 92.4 | 94.7 | 94.0 | 92.3 |
| **mean of 12** | **92.5** | **93.1** | **93.5** | **94.2** | **94.0** | **92.6** |

Mean recovered % = mean of the 12 per-condition values.

### Alarm (99th-percentile thresholds; steps after the warm-up)

| Condition | On % | None % | Mild % | Strong % | Starts per hour | Alarm levels identical to group 1 % |
|---|---|---|---|---|---|---|
| clean | 2.0 | 98.0 | 1.8 | 0.2 | 7.3 | 100.00 |
| gaussian_noise_s5 | 99.7 | 0.3 | 0.0 | 99.7 | 16.6 | 100.00 |
| defocus_blur_s5 | 91.6 | 8.4 | 90.5 | 1.1 | 18.0 | 100.00 |
| rain_s5 | 5.9 | 94.1 | 5.9 | 0.0 | 12.5 | 100.00 |
| jpeg_s5 | 1.6 | 98.4 | 1.5 | 0.1 | 6.3 | 100.00 |
| shot_noise_s5 | 99.7 | 0.3 | 1.2 | 98.4 | 16.6 | 100.00 |
| motion_blur_s5 | 8.6 | 91.4 | 8.2 | 0.3 | 17.8 | 100.00 |
| contrast_s5 | 95.1 | 4.9 | 89.7 | 5.5 | 19.8 | 100.00 |
| h265_abr_s5 | 2.0 | 98.0 | 1.8 | 0.2 | 7.4 | 100.00 |
| impulse_noise_s5 | 99.7 | 0.3 | 0.0 | 99.7 | 16.6 | 100.00 |
| zoom_blur_s5 | 4.8 | 95.2 | 4.5 | 0.3 | 12.9 | 100.00 |
| salt_noise_s5 | 99.7 | 0.3 | 0.0 | 99.6 | 16.6 | 100.00 |
| pepper_noise_s5 | 99.7 | 0.3 | 0.8 | 98.9 | 16.6 | 100.00 |

### Paired video bootstrap (1,000 resamples, seed 0; 95% intervals over test videos)

| Part | Comparison | Difference (mAP) | 95% interval | Result |
|---|---|---|---|---|
| mean of the 12 corruptions | V2 (main) - NoAdapt | +6.19 | [+5.24, +7.12] | a better |
| mean of the 12 corruptions | V2 (main) - BN-prior N=16 | -1.99 | [-2.36, -1.56] | a worse |
| mean of the 12 corruptions | BN-prior + alarm boost - BN-prior N=16 | +0.87 | [+0.66, +1.14] | a better |
| mean of the 12 corruptions | V2 (main) - V2-average [failed the forced-on clean check (running average N=8: -3.63 mAP)] | -0.46 | [-0.67, -0.15] | a worse |
| mean of the 12 corruptions | V2 (main) - V2-no-levels | +0.82 | [+0.61, +1.09] | a better |
| clean | V2 (main) - NoAdapt | +0.05 | [-0.04, +0.14] | no clear difference |
| clean | V2 (main) - BN-prior N=16 | -0.22 | [-1.08, +0.96] | no clear difference |
| clean | BN-prior + alarm boost - BN-prior N=16 | +0.00 | [-0.01, +0.01] | no clear difference |
| clean | V2 (main) - V2-average [failed the forced-on clean check (running average N=8: -3.63 mAP)] | +0.01 | [-0.04, +0.07] | no clear difference |
| clean | V2 (main) - V2-no-levels | -0.00 | [-0.01, +0.01] | no clear difference |

Where the interval includes 0 the difference is not shown.

## 4. Latency (batch 1, per step)

| Row | p50 ms | p95 ms | p99 ms | worst ms |
|---|---|---|---|---|
| V2 (alarm + mixing at N=8 on every step: worst case) | 27.2 | 29.8 | 31.6 | 34.5 |
| BN-prior N=16 (no alarm) | 26.4 | 28.3 | 30.1 | 42.8 |
| NoAdapt (source network) | 6.2 | 7.0 | 8.9 | 12.5 |

Includes: batch 1: one preprocessed frame to the GPU, (V2: source stem+layer1 pass and alarm), backbone with mixed statistics, head; video decoding and preprocessing NOT included. GPU load before / after: 76539 MiB, 0 % / 76539 MiB, 27 %.

## 5. Consistency with group 1 (diagnostic only, never used for a choice)

Same models, frames and alarm code as group 1, so the alarm levels, NoAdapt and BN-prior N=16 should repeat group 1.

| Condition | Alarm levels identical % | NoAdapt max probability difference | BN-prior N=16 max probability difference |
|---|---|---|---|
| clean | 100.000 | 0.0e+00 | 4.9e-04 |
| gaussian_noise_s5 | 100.000 | 0.0e+00 | 4.9e-04 |
| defocus_blur_s5 | 100.000 | 0.0e+00 | 4.9e-04 |
| rain_s5 | 100.000 | 0.0e+00 | 4.9e-04 |
| jpeg_s5 | 100.000 | 0.0e+00 | 4.9e-04 |
| shot_noise_s5 | 100.000 | 0.0e+00 | 4.9e-04 |
| motion_blur_s5 | 100.000 | 0.0e+00 | 4.9e-04 |
| contrast_s5 | 100.000 | 0.0e+00 | 4.9e-04 |
| h265_abr_s5 | 100.000 | 0.0e+00 | 4.9e-04 |
| impulse_noise_s5 | 100.000 | 0.0e+00 | 4.9e-04 |
| zoom_blur_s5 | 100.000 | 0.0e+00 | 4.9e-04 |
| salt_noise_s5 | 100.000 | 0.0e+00 | 4.9e-04 |
| pepper_noise_s5 | 100.000 | 0.0e+00 | 4.9e-04 |

## 6. Run

- Wall time 13.02 h; GPU 1.
- Probabilities are stored in float16 (as group 1).
- Safe to commit: `experiments/ours_tta3/code/` and the small files in `experiments/ours_tta3/results/`; never `out/`.
