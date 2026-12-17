# ours_tta7: test run of Smooth-ML (confirmation run)

Written 2026-12-14 12:40:02 (container clock, UTC). Status **DONE**.

Design: `experiments/ours_tta7/results/DESIGN.md`. Frozen config SHA-256 `2c5cf4f745b566835d571fb0e5e3119e8453a88bc6a504d4acd838dbb5b77c76`; code `811b8e3bd34a`. Smooth-ML was chosen in ours_tta6 on held-out corruptions and validation videos; it is our method whatever this test result is. Nothing was tuned, changed or re-run because of a test result.

Source model, 212 test videos, persistent streams, clean + 12 corruptions at level 5. NoAdapt, BN-prior N=16 and Boost are ours_tta3's test outputs, reused behind a bitwise guard (this job's live NoAdapt and layer-1 alarm equal ours_tta3's).

## 1. Source model multi-layer alarm reference (stage 1; clean validation videos only)

200 videos, 167,037 steps. p99: layer1 2.9015, layer2 2.2487, layer3 1.3719; mild 1.1394, strong 2.2787. Layer-1 p99 vs group 1's source threshold 2.901505: relative difference 3.3e-09 (limit 1e-6) -> pass. The same code reproduces ours_tta5's fold0 reference bitwise: True. File SHA-256 `31e8a88ad1aed1ad4ba4c45a94806acc79513a29e5bd91d7c7c263b04fdfe979`.

## 2. Unit tests and smoke test

| Test | Result | Detail |
|---|---|---|
| this job's runner call == ours_tta5's runner call, bitwise: Smooth-ML, all rows, NoAdapt, alarm (bad synthetic videos) | pass | probabilities equal; alarm equal; Smooth-ML N over steps >= 8: min 8.00, max 16.00 |
| this job's runner call == ours_tta5's runner call, bitwise: Smooth-ML, all rows, NoAdapt, alarm (clean synthetic videos) | pass | probabilities equal; alarm equal; Smooth-ML N over steps >= 8: min 16.00, max 16.00 |
| run configuration: rows = ours_tta5's 5 rows; runner default slots for 212 test videos = 48 (240 lanes) | pass | rows ['bnprior16', 'bnprior_boost', 'boost_ml', 'smooth', 'smooth_ml']; slots 48 |

Smoke test (2 shortest validation videos, clean, whole path; outputs deleted): unit 6 s, report written: True. Time estimate 4.5 h on 2 GPUs (8.3 h on one; limit 24 h): per condition max(GPU estimate, ours_tta3's measured unit time, which bounds frame preparation); per shard the sum; total = slower shard + 0.3 h (analysis).

## 3. Test results (212 videos, persistent, level 5)

### mAP

| Condition | NoAdapt | BN-prior N=16 | Boost | Smooth-ML |
|---|---|---|---|---|
| clean | 57.33 | 57.59 | 57.59 | 57.59 |
| gaussian_noise_s5 | 2.45 | 7.53 | 8.98 | 8.92 |
| defocus_blur_s5 | 7.17 | 13.34 | 13.36 | 13.73 |
| rain_s5 | 23.86 | 33.48 | 33.48 | 33.50 |
| jpeg_s5 | 27.54 | 34.24 | 34.23 | 34.21 |
| shot_noise_s5 | 5.23 | 24.91 | 28.07 | 27.99 |
| motion_blur_s5 | 9.76 | 17.97 | 18.00 | 18.10 |
| contrast_s5 | 6.76 | 16.99 | 17.07 | 18.11 |
| h265_abr_s5 | 53.65 | 54.25 | 54.25 | 54.25 |
| impulse_noise_s5 | 2.60 | 8.27 | 9.74 | 9.73 |
| zoom_blur_s5 | 18.81 | 25.96 | 25.95 | 25.98 |
| salt_noise_s5 | 2.47 | 8.73 | 11.14 | 11.11 |
| pepper_noise_s5 | 2.98 | 15.80 | 17.66 | 17.65 |
| **mean of 12** | **13.61** | **21.79** | **22.66** | **22.77** |

### Gap recovered % = (row - NoAdapt) / (NoAdapt clean - NoAdapt) x 100

| Condition | BN-prior N=16 | Boost | Smooth-ML |
|---|---|---|---|
| gaussian_noise_s5 | 9.2 | 11.9 | 11.8 |
| defocus_blur_s5 | 12.3 | 12.4 | 13.1 |
| rain_s5 | 28.7 | 28.7 | 28.8 |
| jpeg_s5 | 22.5 | 22.5 | 22.4 |
| shot_noise_s5 | 37.8 | 43.8 | 43.7 |
| motion_blur_s5 | 17.3 | 17.3 | 17.5 |
| contrast_s5 | 20.2 | 20.4 | 22.4 |
| h265_abr_s5 | 16.4 | 16.4 | 16.4 |
| impulse_noise_s5 | 10.4 | 13.1 | 13.0 |
| zoom_blur_s5 | 18.5 | 18.5 | 18.6 |
| salt_noise_s5 | 11.4 | 15.8 | 15.7 |
| pepper_noise_s5 | 23.6 | 27.0 | 27.0 |
| **mean of 12** | **19.0** | **20.7** | **20.9** |

### Accuracy %

| Condition | NoAdapt | BN-prior N=16 | Boost | Smooth-ML |
|---|---|---|---|---|
| clean | 79.11 | 79.10 | 79.10 | 79.10 |
| gaussian_noise_s5 | 68.57 | 68.14 | 68.05 | 68.05 |
| defocus_blur_s5 | 63.84 | 68.35 | 68.36 | 68.51 |
| rain_s5 | 68.18 | 70.26 | 70.26 | 70.27 |
| jpeg_s5 | 70.15 | 70.37 | 70.37 | 70.37 |
| shot_noise_s5 | 56.43 | 68.66 | 69.14 | 69.14 |
| motion_blur_s5 | 68.09 | 68.74 | 68.74 | 68.74 |
| contrast_s5 | 68.16 | 69.47 | 69.52 | 69.58 |
| h265_abr_s5 | 77.39 | 77.60 | 77.60 | 77.60 |
| impulse_noise_s5 | 68.65 | 68.16 | 67.79 | 67.79 |
| zoom_blur_s5 | 69.28 | 70.05 | 70.05 | 70.05 |
| salt_noise_s5 | 68.09 | 67.21 | 67.86 | 67.87 |
| pepper_noise_s5 | 63.73 | 67.78 | 67.80 | 67.80 |
| **mean of 12** | **67.55** | **69.56** | **69.63** | **69.65** |

### Class-balanced accuracy %

| Condition | NoAdapt | BN-prior N=16 | Boost | Smooth-ML |
|---|---|---|---|---|
| clean | 43.96 | 43.92 | 43.92 | 43.92 |
| gaussian_noise_s5 | 4.74 | 5.18 | 6.34 | 6.34 |
| defocus_blur_s5 | 6.16 | 6.33 | 6.34 | 6.42 |
| rain_s5 | 12.37 | 18.21 | 18.21 | 18.21 |
| jpeg_s5 | 17.82 | 23.77 | 23.77 | 23.75 |
| shot_noise_s5 | 6.35 | 12.43 | 14.97 | 14.95 |
| motion_blur_s5 | 5.76 | 6.11 | 6.11 | 6.10 |
| contrast_s5 | 5.50 | 7.47 | 7.78 | 7.83 |
| h265_abr_s5 | 38.59 | 39.12 | 39.12 | 39.12 |
| impulse_noise_s5 | 4.75 | 5.81 | 7.14 | 7.16 |
| zoom_blur_s5 | 8.57 | 11.42 | 11.42 | 11.44 |
| salt_noise_s5 | 4.73 | 5.80 | 7.80 | 7.83 |
| pepper_noise_s5 | 4.71 | 8.46 | 10.32 | 10.32 |
| **mean of 12** | **10.00** | **12.51** | **13.28** | **13.29** |

### Predicted background %

| Condition | NoAdapt | BN-prior N=16 | Boost | Smooth-ML |
|---|---|---|---|---|
| clean | 80.39 | 80.03 | 80.04 | 80.04 |
| gaussian_noise_s5 | 99.53 | 98.15 | 96.58 | 96.58 |
| defocus_blur_s5 | 91.14 | 97.26 | 97.26 | 97.43 |
| rain_s5 | 90.41 | 87.03 | 87.04 | 87.05 |
| jpeg_s5 | 90.02 | 83.59 | 83.59 | 83.60 |
| shot_noise_s5 | 74.38 | 90.10 | 89.28 | 89.30 |
| motion_blur_s5 | 97.51 | 98.09 | 98.09 | 98.11 |
| contrast_s5 | 97.26 | 97.61 | 97.49 | 97.52 |
| h265_abr_s5 | 83.23 | 82.39 | 82.39 | 82.40 |
| impulse_noise_s5 | 99.68 | 97.67 | 95.36 | 95.35 |
| zoom_blur_s5 | 97.85 | 96.53 | 96.53 | 96.52 |
| salt_noise_s5 | 98.78 | 95.26 | 94.81 | 94.82 |
| pepper_noise_s5 | 90.29 | 94.03 | 92.30 | 92.31 |
| **mean of 12** | **92.51** | **93.14** | **92.56** | **92.58** |

## 4. Paired video bootstrap (1,000 resamples, seed 0; 95% intervals over test videos)

| Part | Comparison | Difference (mAP) | 95% CI | Verdict |
|---|---|---|---|---|
| mean of the 12 corruptions | Smooth-ML - Boost | +0.11 | [+0.07, +0.16] | a better |
| mean of the 12 corruptions | Smooth-ML - BN-prior N=16 | +0.99 | [+0.76, +1.25] | a better |
| mean of the 12 corruptions | Smooth-ML - NoAdapt | +9.17 | [+7.92, +10.30] | a better |
| gaussian_noise_s5 | Smooth-ML - Boost | -0.05 | [-0.10, +0.02] | no clear difference |
| gaussian_noise_s5 | Smooth-ML - BN-prior N=16 | +1.40 | [+0.86, +2.12] | a better |
| gaussian_noise_s5 | Smooth-ML - NoAdapt | +6.47 | [+4.82, +8.46] | a better |
| defocus_blur_s5 | Smooth-ML - Boost | +0.37 | [+0.12, +0.59] | a better |
| defocus_blur_s5 | Smooth-ML - BN-prior N=16 | +0.39 | [+0.18, +0.61] | a better |
| defocus_blur_s5 | Smooth-ML - NoAdapt | +6.56 | [+4.48, +8.41] | a better |
| rain_s5 | Smooth-ML - Boost | +0.02 | [-0.00, +0.05] | no clear difference |
| rain_s5 | Smooth-ML - BN-prior N=16 | +0.02 | [-0.00, +0.05] | no clear difference |
| rain_s5 | Smooth-ML - NoAdapt | +9.64 | [+7.91, +11.26] | a better |
| jpeg_s5 | Smooth-ML - Boost | -0.02 | [-0.04, -0.00] | a worse |
| jpeg_s5 | Smooth-ML - BN-prior N=16 | -0.03 | [-0.05, -0.01] | a worse |
| jpeg_s5 | Smooth-ML - NoAdapt | +6.67 | [+5.05, +8.53] | a better |
| shot_noise_s5 | Smooth-ML - Boost | -0.09 | [-0.19, +0.00] | no clear difference |
| shot_noise_s5 | Smooth-ML - BN-prior N=16 | +3.08 | [+1.99, +4.35] | a better |
| shot_noise_s5 | Smooth-ML - NoAdapt | +22.76 | [+19.82, +25.70] | a better |
| motion_blur_s5 | Smooth-ML - Boost | +0.10 | [+0.02, +0.18] | a better |
| motion_blur_s5 | Smooth-ML - BN-prior N=16 | +0.13 | [+0.05, +0.21] | a better |
| motion_blur_s5 | Smooth-ML - NoAdapt | +8.35 | [+6.32, +10.26] | a better |
| contrast_s5 | Smooth-ML - Boost | +1.04 | [+0.67, +1.41] | a better |
| contrast_s5 | Smooth-ML - BN-prior N=16 | +1.13 | [+0.76, +1.56] | a better |
| contrast_s5 | Smooth-ML - NoAdapt | +11.35 | [+9.14, +13.51] | a better |
| h265_abr_s5 | Smooth-ML - Boost | -0.00 | [-0.02, +0.01] | no clear difference |
| h265_abr_s5 | Smooth-ML - BN-prior N=16 | -0.00 | [-0.01, +0.01] | no clear difference |
| h265_abr_s5 | Smooth-ML - NoAdapt | +0.60 | [-0.56, +1.56] | no clear difference |
| impulse_noise_s5 | Smooth-ML - Boost | -0.01 | [-0.10, +0.09] | no clear difference |
| impulse_noise_s5 | Smooth-ML - BN-prior N=16 | +1.46 | [+1.02, +2.09] | a better |
| impulse_noise_s5 | Smooth-ML - NoAdapt | +7.13 | [+5.31, +9.12] | a better |
| zoom_blur_s5 | Smooth-ML - Boost | +0.03 | [-0.00, +0.06] | no clear difference |
| zoom_blur_s5 | Smooth-ML - BN-prior N=16 | +0.02 | [-0.01, +0.05] | no clear difference |
| zoom_blur_s5 | Smooth-ML - NoAdapt | +7.17 | [+5.32, +8.91] | a better |
| salt_noise_s5 | Smooth-ML - Boost | -0.03 | [-0.08, +0.03] | no clear difference |
| salt_noise_s5 | Smooth-ML - BN-prior N=16 | +2.38 | [+1.65, +3.12] | a better |
| salt_noise_s5 | Smooth-ML - NoAdapt | +8.64 | [+6.63, +10.96] | a better |
| pepper_noise_s5 | Smooth-ML - Boost | -0.01 | [-0.08, +0.07] | no clear difference |
| pepper_noise_s5 | Smooth-ML - BN-prior N=16 | +1.85 | [+1.07, +2.83] | a better |
| pepper_noise_s5 | Smooth-ML - NoAdapt | +14.67 | [+12.27, +17.43] | a better |
| clean | Smooth-ML - Boost | -0.00 | [-0.02, +0.01] | no clear difference |
| clean | Smooth-ML - BN-prior N=16 | -0.00 | [-0.02, +0.01] | no clear difference |
| clean | Smooth-ML - NoAdapt | +0.26 | [-0.95, +1.12] | no clear difference |

## 5. Alarm coverage of Smooth-ML (steps after the warm-up)

'mild' = 8 < N < 16, 'strong' = N = 8. Boost's layer-1 alarm levels (ours_tta3) for comparison.

| Condition | Mean N | 8 < N < 16 % | N = 8 % | N = 16 % | Boost mild % | Boost strong % |
|---|---|---|---|---|---|---|
| clean | 15.95 | 1.6 | 0.1 | 98.3 | 1.84 | 0.19 |
| gaussian_noise_s5 | 8.01 | 0.0 | 99.9 | 0.1 | 0.00 | 99.65 |
| defocus_blur_s5 | 14.19 | 95.3 | 0.3 | 4.4 | 90.51 | 1.06 |
| rain_s5 | 15.90 | 6.6 | 0.0 | 93.4 | 5.85 | 0.03 |
| jpeg_s5 | 15.92 | 5.2 | 0.1 | 94.7 | 1.46 | 0.14 |
| shot_noise_s5 | 8.08 | 1.9 | 98.0 | 0.1 | 1.22 | 98.43 |
| motion_blur_s5 | 15.75 | 22.6 | 0.1 | 77.3 | 8.24 | 0.32 |
| contrast_s5 | 14.55 | 66.8 | 0.7 | 32.4 | 89.65 | 5.45 |
| h265_abr_s5 | 15.95 | 1.7 | 0.1 | 98.2 | 1.76 | 0.20 |
| impulse_noise_s5 | 8.01 | 0.0 | 99.9 | 0.1 | 0.00 | 99.65 |
| zoom_blur_s5 | 15.84 | 9.0 | 0.2 | 90.9 | 4.55 | 0.28 |
| salt_noise_s5 | 8.01 | 0.0 | 99.9 | 0.1 | 0.01 | 99.64 |
| pepper_noise_s5 | 8.06 | 1.4 | 98.4 | 0.1 | 0.75 | 98.90 |

## 6. Reuse guard and consistency

| Condition | NoAdapt bitwise | Layer-1 level bitwise | Layer-1 score bitwise | Reused mAPs = ours_tta3's analysis | Unit minutes | GPU |
|---|---|---|---|---|---|---|
| clean | True | True | True | True | 26.0 | 6 |
| gaussian_noise_s5 | True | True | True | True | 27.8 | 6 |
| defocus_blur_s5 | True | True | True | True | 26.3 | 7 |
| rain_s5 | True | True | True | True | 42.9 | 6 |
| jpeg_s5 | True | True | True | True | 25.5 | 7 |
| shot_noise_s5 | True | True | True | True | 37.6 | 6 |
| motion_blur_s5 | True | True | True | True | 25.9 | 7 |
| contrast_s5 | True | True | True | True | 25.8 | 6 |
| h265_abr_s5 | True | True | True | True | 32.0 | 6 |
| impulse_noise_s5 | True | True | True | True | 33.9 | 7 |
| zoom_blur_s5 | True | True | True | True | 44.6 | 7 |
| salt_noise_s5 | True | True | True | True | 25.8 | 6 |
| pepper_noise_s5 | True | True | True | True | 25.5 | 7 |

## 7. Latency (quoted from ours_tta6, not re-measured; batch 1, fold0 model, shared GPU)

| Row | p50 ms | p95 ms |
|---|---|---|
| NoAdapt | 6.5 | 10.6 |
| BN-prior N=16 | 26.0 | 29.6 |
| Boost | 28.2 | 31.7 |
| Smooth-ML | 29.6 | 30.5 |

Report and stop. Commit only `experiments/ours_tta7/code/`, `experiments/ours_tta7/results/` and `experiments/HISTORY.md`.
