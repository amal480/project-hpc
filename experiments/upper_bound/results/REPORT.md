# upper_bound: reference models trained with labels (NOT test-time adaptation)

Written 2026-12-18 16:31:51 (container clock, UTC). Status **DONE**.

Design: `experiments/upper_bound/results/DESIGN.md`. Frozen config SHA-256 `561dedbb22061b8074da9fc7426937c8304f25545e69c32d6b9c617979b512a9`; code `fe8b2145d498`.

**A and B use labels. They are references, not TTA methods, and are never presented as ours.** Nothing in our method is chosen, tuned or changed because of their numbers. A = **oracle (knows the corruption types)**: trained on clean + the 11 per-frame test corruption types at level 5 (validation videos only; H.265 not trained, still evaluated). B = held-out augmentation: clean + the 4 ours_tta6 development corruptions. Both start from the source model and use its recipe unchanged.

## 1. Checks, smoke tests, training

### Model A: A: oracle (knows the corruption types)

| Test | Result | Detail |
|---|---|---|
| clean-only pipeline gives the source recipe's windows exactly (plan and frames of 6 windows) | pass | 48 plan entries compared |
| with corruptions the windows (video, start, length, crop, flip) are still the source recipe's | pass | share {'clean': 71, 'gaussian_noise_s5': 69, 'shot_noise_s5': 70, 'impulse_noise_s5': 55, 'salt_noise_s5': 72, 'pepper_noise_s5': 61, 'defocus_blur_s5': 67, 'motion_blur_s5': 73, 'zoom_blur_s5': 58, 'rain_s5': 69, 'contrast_s5': 66, 'jpeg_s5': 69} |
| corrupted training frames == corruptions.apply / devcorr.apply (same frame, same seed; differ from clean) | pass | gaussian_noise_s5 equal; shot_noise_s5 equal; impulse_noise_s5 equal; salt_noise_s5 equal; pepper_noise_s5 equal; defocus_blur_s5 equal; motion_blur_s5 equal; zoom_blur_s5 equal; rain_s5 equal; contrast_s5 equal; jpeg_s5 equal |
| BN recalibration mix: each condition gets an equal share (counts differ by at most 1) | pass | 12 conditions, shares [277, 277, 277, 277, 277, 277, 277, 277, 277, 277, 276, 276] |

Smoke test (4 videos, 30 iterations; scoring on the 2 shortest validation videos; outputs deleted): phase J 3.91 s data wait + 0.76 s GPU per iteration; evaluation 0.90 ms per frame. Time estimate 4.9 h (limit 24 h): training (decode + BN mix + 2x2 BN passes + 1,500 x (data + GPU) per iteration) + sanity (2 models, 200 videos) + evaluation of the slower shard (per condition max(3 models x 212 videos x GPU time per frame, half of ours_tta7's unit time as a frame-preparation bound with 16 workers)) + 0.5 h.

Training: 115 min (200 videos; BN mix share {'clean': 13920, 'gaussian_noise_s5': 13920, 'shot_noise_s5': 13920, 'impulse_noise_s5': 13920, 'salt_noise_s5': 13920, 'pepper_noise_s5': 13920, 'defocus_blur_s5': 13920, 'motion_blur_s5': 13920, 'zoom_blur_s5': 13920, 'rain_s5': 13919, 'contrast_s5': 13919, 'jpeg_s5': 13919}; window share {'clean': 2010, 'gaussian_noise_s5': 2000, 'shot_noise_s5': 1961, 'impulse_noise_s5': 2085, 'salt_noise_s5': 1981, 'pepper_noise_s5': 2005, 'defocus_blur_s5': 2019, 'motion_blur_s5': 1971, 'zoom_blur_s5': 2017, 'rain_s5': 1985, 'contrast_s5': 2016, 'jpeg_s5': 1950}). Phase J 3.60 s data + 0.64 s GPU per iteration. Loss, last 100 iterations: all windows 0.1741; clean windows 0.16 (source run: 0.0999, all clean). By condition: clean 0.16, gaussian_noise_s5 0.20, shot_noise_s5 0.16, impulse_noise_s5 0.18, salt_noise_s5 0.18, pepper_noise_s5 0.17, defocus_blur_s5 0.20, motion_blur_s5 0.16, zoom_blur_s5 0.17, rain_s5 0.14, contrast_s5 0.20, jpeg_s5 0.16. Frozen parts unchanged: {'stem_layer12_weights_vs_source': 0.0, 'stem_layer12_bn_stats_vs_recalibrated': 0.0}.

Loss curve (mean of 100 iterations): 100: 0.791, 200: 0.448, 300: 0.393, 400: 0.358, 500: 0.303, 600: 0.292, 700: 0.261, 800: 0.241, 900: 0.233, 1000: 0.213, 1100: 0.194, 1200: 0.189, 1300: 0.179, 1400: 0.181, 1500: 0.174

Clean validation sanity check (the training videos; not a held-out score): source 97.38, A 95.42; drop 1.96 (limit 5.0): pass.

### Model B: B: held-out augmentation

| Test | Result | Detail |
|---|---|---|
| clean-only pipeline gives the source recipe's windows exactly (plan and frames of 6 windows) | pass | 48 plan entries compared |
| with corruptions the windows (video, start, length, crop, flip) are still the source recipe's | pass | share {'clean': 160, 'speckle_noise_s5': 162, 'gaussian_blur_s5': 167, 'spatter_s5': 145, 'saturate_s5': 166} |
| corrupted training frames == corruptions.apply / devcorr.apply (same frame, same seed; differ from clean) | pass | speckle_noise_s5 equal; gaussian_blur_s5 equal; spatter_s5 equal; saturate_s5 equal |
| BN recalibration mix: each condition gets an equal share (counts differ by at most 1) | pass | 5 conditions, shares [665, 665, 664, 664, 664] |

Smoke test (4 videos, 30 iterations; scoring on the 2 shortest validation videos; outputs deleted): phase J 0.93 s data wait + 0.72 s GPU per iteration; evaluation 0.90 ms per frame. Time estimate 3.5 h (limit 24 h): training (decode + BN mix + 2x2 BN passes + 1,500 x (data + GPU) per iteration) + sanity (2 models, 200 videos) + evaluation of the slower shard (per condition max(3 models x 212 videos x GPU time per frame, half of ours_tta7's unit time as a frame-preparation bound with 16 workers)) + 0.5 h.

Training: 50 min (200 videos; BN mix share {'clean': 33408, 'speckle_noise_s5': 33408, 'gaussian_blur_s5': 33407, 'spatter_s5': 33407, 'saturate_s5': 33407}; window share {'clean': 4821, 'speckle_noise_s5': 4807, 'gaussian_blur_s5': 4863, 'spatter_s5': 4787, 'saturate_s5': 4722}). Phase J 1.14 s data + 0.55 s GPU per iteration. Loss, last 100 iterations: all windows 0.1565; clean windows 0.13 (source run: 0.0999, all clean). By condition: clean 0.13, speckle_noise_s5 0.17, gaussian_blur_s5 0.17, spatter_s5 0.19, saturate_s5 0.15. Frozen parts unchanged: {'stem_layer12_weights_vs_source': 0.0, 'stem_layer12_bn_stats_vs_recalibrated': 0.0}.

Loss curve (mean of 100 iterations): 100: 0.704, 200: 0.413, 300: 0.374, 400: 0.325, 500: 0.299, 600: 0.265, 700: 0.248, 800: 0.216, 900: 0.201, 1000: 0.184, 1100: 0.170, 1200: 0.171, 1300: 0.165, 1400: 0.167, 1500: 0.160

Clean validation sanity check (the training videos; not a held-out score): source 97.38, B 96.18; drop 1.21 (limit 5.0): pass.

## 2. Test results (212 test videos, persistent, level 5; NoAdapt rows for the source model, A and B)

BN-prior, Boost (ours_tta3) and Smooth-ML (ours_tta7) are read from their saved test outputs, not re-run.

### mAP

| Condition | NoAdapt (source model) | BN-prior N=16 | Boost | Smooth-ML | A: oracle (knows the corruption types) | B: held-out augmentation |
|---|---|---|---|---|---|---|
| clean | 57.33 | 57.59 | 57.59 | 57.59 | 55.58 | 56.07 |
| gaussian_noise_s5 | 2.45 | 7.53 | 8.98 | 8.92 | 45.25 | 40.05 |
| defocus_blur_s5 | 7.17 | 13.34 | 13.36 | 13.73 | 43.53 | 43.63 |
| rain_s5 | 23.86 | 33.48 | 33.48 | 33.50 | 53.00 | 27.06 |
| jpeg_s5 | 27.54 | 34.24 | 34.23 | 34.21 | 51.00 | 43.24 |
| shot_noise_s5 | 5.23 | 24.91 | 28.07 | 27.99 | 52.30 | 50.99 |
| motion_blur_s5 | 9.76 | 17.97 | 18.00 | 18.10 | 48.57 | 28.99 |
| contrast_s5 | 6.76 | 16.99 | 17.07 | 18.11 | 50.93 | 10.40 |
| h265_abr_s5 | 53.65 | 54.25 | 54.25 | 54.25 | 53.98 | 54.49 |
| impulse_noise_s5 | 2.60 | 8.27 | 9.74 | 9.73 | 47.21 | 41.13 |
| zoom_blur_s5 | 18.81 | 25.96 | 25.95 | 25.98 | 49.54 | 38.69 |
| salt_noise_s5 | 2.47 | 8.73 | 11.14 | 11.11 | 45.93 | 36.81 |
| pepper_noise_s5 | 2.98 | 15.80 | 17.66 | 17.65 | 49.96 | 47.98 |
| **mean of 12** | **13.61** | **21.79** | **22.66** | **22.77** | **49.27** | **38.62** |

### Gap recovered % = (row - NoAdapt) / (clean NoAdapt - NoAdapt) x 100 (clean NoAdapt = the source model's clean test mAP)

| Condition | BN-prior N=16 | Boost | Smooth-ML | A: oracle (knows the corruption types) | B: held-out augmentation |
|---|---|---|---|---|---|
| gaussian_noise_s5 | 9.2 | 11.9 | 11.8 | 78.0 | 68.5 |
| defocus_blur_s5 | 12.3 | 12.4 | 13.1 | 72.5 | 72.7 |
| rain_s5 | 28.7 | 28.7 | 28.8 | 87.1 | 9.6 |
| jpeg_s5 | 22.5 | 22.5 | 22.4 | 78.7 | 52.7 |
| shot_noise_s5 | 37.8 | 43.8 | 43.7 | 90.3 | 87.8 |
| motion_blur_s5 | 17.3 | 17.3 | 17.5 | 81.6 | 40.4 |
| contrast_s5 | 20.2 | 20.4 | 22.4 | 87.3 | 7.2 |
| h265_abr_s5 | 16.4 | 16.4 | 16.4 | 8.9 | 22.7 |
| impulse_noise_s5 | 10.4 | 13.1 | 13.0 | 81.5 | 70.4 |
| zoom_blur_s5 | 18.5 | 18.5 | 18.6 | 79.8 | 51.6 |
| salt_noise_s5 | 11.4 | 15.8 | 15.7 | 79.2 | 62.6 |
| pepper_noise_s5 | 23.6 | 27.0 | 27.0 | 86.4 | 82.8 |
| **mean of 12** | **19.0** | **20.7** | **20.9** | **76.0** | **52.4** |

### Accuracy %

| Condition | NoAdapt (source model) | BN-prior N=16 | Boost | Smooth-ML | A: oracle (knows the corruption types) | B: held-out augmentation |
|---|---|---|---|---|---|---|
| clean | 79.11 | 79.10 | 79.10 | 79.10 | 77.86 | 78.75 |
| gaussian_noise_s5 | 68.57 | 68.14 | 68.05 | 68.05 | 75.26 | 73.85 |
| defocus_blur_s5 | 63.84 | 68.35 | 68.36 | 68.51 | 73.68 | 74.47 |
| rain_s5 | 68.18 | 70.26 | 70.26 | 70.27 | 77.11 | 69.00 |
| jpeg_s5 | 70.15 | 70.37 | 70.37 | 70.37 | 76.27 | 73.92 |
| shot_noise_s5 | 56.43 | 68.66 | 69.14 | 69.14 | 76.36 | 77.27 |
| motion_blur_s5 | 68.09 | 68.74 | 68.74 | 68.74 | 75.01 | 68.70 |
| contrast_s5 | 68.16 | 69.47 | 69.52 | 69.58 | 76.80 | 68.90 |
| h265_abr_s5 | 77.39 | 77.60 | 77.60 | 77.60 | 76.92 | 77.67 |
| impulse_noise_s5 | 68.65 | 68.16 | 67.79 | 67.79 | 75.29 | 73.98 |
| zoom_blur_s5 | 69.28 | 70.05 | 70.05 | 70.05 | 75.48 | 72.60 |
| salt_noise_s5 | 68.09 | 67.21 | 67.86 | 67.87 | 74.84 | 72.48 |
| pepper_noise_s5 | 63.73 | 67.78 | 67.80 | 67.80 | 76.05 | 76.67 |
| **mean of 12** | **67.55** | **69.56** | **69.63** | **69.65** | **75.76** | **73.29** |

### Class-balanced accuracy %

| Condition | NoAdapt (source model) | BN-prior N=16 | Boost | Smooth-ML | A: oracle (knows the corruption types) | B: held-out augmentation |
|---|---|---|---|---|---|---|
| clean | 43.96 | 43.92 | 43.92 | 43.92 | 40.62 | 42.16 |
| gaussian_noise_s5 | 4.74 | 5.18 | 6.34 | 6.34 | 32.60 | 26.47 |
| defocus_blur_s5 | 6.16 | 6.33 | 6.34 | 6.42 | 31.05 | 32.15 |
| rain_s5 | 12.37 | 18.21 | 18.21 | 18.21 | 40.67 | 13.35 |
| jpeg_s5 | 17.82 | 23.77 | 23.77 | 23.75 | 36.99 | 29.49 |
| shot_noise_s5 | 6.35 | 12.43 | 14.97 | 14.95 | 37.77 | 39.45 |
| motion_blur_s5 | 5.76 | 6.11 | 6.11 | 6.10 | 34.93 | 15.27 |
| contrast_s5 | 5.50 | 7.47 | 7.78 | 7.83 | 38.73 | 6.09 |
| h265_abr_s5 | 38.59 | 39.12 | 39.12 | 39.12 | 39.36 | 40.20 |
| impulse_noise_s5 | 4.75 | 5.81 | 7.14 | 7.16 | 33.60 | 26.46 |
| zoom_blur_s5 | 8.57 | 11.42 | 11.42 | 11.44 | 35.72 | 21.84 |
| salt_noise_s5 | 4.73 | 5.80 | 7.80 | 7.83 | 33.40 | 20.70 |
| pepper_noise_s5 | 4.71 | 8.46 | 10.32 | 10.32 | 36.47 | 35.99 |
| **mean of 12** | **10.00** | **12.51** | **13.28** | **13.29** | **35.94** | **25.62** |

### Predicted background %

| Condition | NoAdapt (source model) | BN-prior N=16 | Boost | Smooth-ML | A: oracle (knows the corruption types) | B: held-out augmentation |
|---|---|---|---|---|---|---|
| clean | 80.39 | 80.03 | 80.04 | 80.04 | 82.12 | 81.05 |
| gaussian_noise_s5 | 99.53 | 98.15 | 96.58 | 96.58 | 84.96 | 87.76 |
| defocus_blur_s5 | 91.14 | 97.26 | 97.26 | 97.43 | 85.61 | 84.73 |
| rain_s5 | 90.41 | 87.03 | 87.04 | 87.05 | 81.38 | 92.45 |
| jpeg_s5 | 90.02 | 83.59 | 83.59 | 83.60 | 83.25 | 86.15 |
| shot_noise_s5 | 74.38 | 90.10 | 89.28 | 89.30 | 83.29 | 81.24 |
| motion_blur_s5 | 97.51 | 98.09 | 98.09 | 98.11 | 84.25 | 91.44 |
| contrast_s5 | 97.26 | 97.61 | 97.49 | 97.52 | 82.72 | 98.70 |
| h265_abr_s5 | 83.23 | 82.39 | 82.39 | 82.40 | 82.96 | 82.04 |
| impulse_noise_s5 | 99.68 | 97.67 | 95.36 | 95.35 | 84.96 | 87.67 |
| zoom_blur_s5 | 97.85 | 96.53 | 96.53 | 96.52 | 83.45 | 92.33 |
| salt_noise_s5 | 98.78 | 95.26 | 94.81 | 94.82 | 84.93 | 91.12 |
| pepper_noise_s5 | 90.29 | 94.03 | 92.30 | 92.31 | 83.71 | 83.15 |
| **mean of 12** | **92.51** | **93.14** | **92.56** | **92.58** | **83.79** | **88.23** |

## 3. Paired video bootstrap (1,000 resamples, seed 0; 95% intervals over test videos)

| Part | Comparison | Difference (mAP) | 95% CI | Verdict |
|---|---|---|---|---|
| mean of the 12 corruptions | A: oracle (knows the corruption types) - Smooth-ML | +26.49 | [+23.37, +28.64] | a better |
| mean of the 12 corruptions | B: held-out augmentation - Smooth-ML | +15.85 | [+13.58, +17.53] | a better |
| mean of the 12 corruptions | B: held-out augmentation - NoAdapt (source model) | +25.01 | [+22.66, +26.96] | a better |
| gaussian_noise_s5 | A: oracle (knows the corruption types) - Smooth-ML | +36.33 | [+31.97, +39.52] | a better |
| gaussian_noise_s5 | B: held-out augmentation - Smooth-ML | +31.12 | [+27.26, +34.37] | a better |
| gaussian_noise_s5 | B: held-out augmentation - NoAdapt (source model) | +37.59 | [+33.92, +41.30] | a better |
| defocus_blur_s5 | A: oracle (knows the corruption types) - Smooth-ML | +29.80 | [+25.83, +32.75] | a better |
| defocus_blur_s5 | B: held-out augmentation - Smooth-ML | +29.90 | [+25.85, +32.79] | a better |
| defocus_blur_s5 | B: held-out augmentation - NoAdapt (source model) | +36.46 | [+32.02, +39.30] | a better |
| rain_s5 | A: oracle (knows the corruption types) - Smooth-ML | +19.50 | [+16.22, +22.67] | a better |
| rain_s5 | B: held-out augmentation - Smooth-ML | -6.44 | [-8.70, -4.40] | a worse |
| rain_s5 | B: held-out augmentation - NoAdapt (source model) | +3.20 | [+1.17, +5.00] | a better |
| jpeg_s5 | A: oracle (knows the corruption types) - Smooth-ML | +16.79 | [+13.37, +19.45] | a better |
| jpeg_s5 | B: held-out augmentation - Smooth-ML | +9.03 | [+5.93, +11.68] | a better |
| jpeg_s5 | B: held-out augmentation - NoAdapt (source model) | +15.70 | [+12.68, +18.29] | a better |
| shot_noise_s5 | A: oracle (knows the corruption types) - Smooth-ML | +24.31 | [+20.34, +27.30] | a better |
| shot_noise_s5 | B: held-out augmentation - Smooth-ML | +23.01 | [+19.36, +25.88] | a better |
| shot_noise_s5 | B: held-out augmentation - NoAdapt (source model) | +45.77 | [+41.71, +48.85] | a better |
| motion_blur_s5 | A: oracle (knows the corruption types) - Smooth-ML | +30.47 | [+26.74, +33.06] | a better |
| motion_blur_s5 | B: held-out augmentation - Smooth-ML | +10.89 | [+8.11, +13.40] | a better |
| motion_blur_s5 | B: held-out augmentation - NoAdapt (source model) | +19.24 | [+15.97, +21.82] | a better |
| contrast_s5 | A: oracle (knows the corruption types) - Smooth-ML | +32.81 | [+28.65, +36.05] | a better |
| contrast_s5 | B: held-out augmentation - Smooth-ML | -7.71 | [-9.83, -5.41] | a worse |
| contrast_s5 | B: held-out augmentation - NoAdapt (source model) | +3.64 | [+1.84, +5.50] | a better |
| h265_abr_s5 | A: oracle (knows the corruption types) - Smooth-ML | -0.27 | [-2.35, +1.75] | no clear difference |
| h265_abr_s5 | B: held-out augmentation - Smooth-ML | +0.23 | [-1.83, +2.48] | no clear difference |
| h265_abr_s5 | B: held-out augmentation - NoAdapt (source model) | +0.84 | [-1.10, +2.74] | no clear difference |
| impulse_noise_s5 | A: oracle (knows the corruption types) - Smooth-ML | +37.48 | [+33.09, +40.74] | a better |
| impulse_noise_s5 | B: held-out augmentation - Smooth-ML | +31.40 | [+27.30, +34.71] | a better |
| impulse_noise_s5 | B: held-out augmentation - NoAdapt (source model) | +38.53 | [+34.59, +42.07] | a better |
| zoom_blur_s5 | A: oracle (knows the corruption types) - Smooth-ML | +23.55 | [+19.72, +26.37] | a better |
| zoom_blur_s5 | B: held-out augmentation - Smooth-ML | +12.71 | [+9.85, +15.07] | a better |
| zoom_blur_s5 | B: held-out augmentation - NoAdapt (source model) | +19.87 | [+16.61, +22.45] | a better |
| salt_noise_s5 | A: oracle (knows the corruption types) - Smooth-ML | +34.82 | [+30.60, +37.88] | a better |
| salt_noise_s5 | B: held-out augmentation - Smooth-ML | +25.70 | [+21.54, +28.92] | a better |
| salt_noise_s5 | B: held-out augmentation - NoAdapt (source model) | +34.34 | [+30.41, +37.95] | a better |
| pepper_noise_s5 | A: oracle (knows the corruption types) - Smooth-ML | +32.31 | [+27.81, +35.21] | a better |
| pepper_noise_s5 | B: held-out augmentation - Smooth-ML | +30.33 | [+26.64, +33.57] | a better |
| pepper_noise_s5 | B: held-out augmentation - NoAdapt (source model) | +45.00 | [+41.27, +48.64] | a better |
| clean | A: oracle (knows the corruption types) - Smooth-ML | -2.01 | [-3.84, -0.03] | a worse |
| clean | B: held-out augmentation - Smooth-ML | -1.52 | [-3.32, +0.48] | no clear difference |
| clean | B: held-out augmentation - NoAdapt (source model) | -1.26 | [-2.83, +0.37] | no clear difference |

## 4. Guard and consistency

| Condition | Source row = ours_tta3 NoAdapt (bitwise) | Saved results reproduced (NoAdapt, BN-prior, Boost, Smooth-ML mAP) | Minutes | GPU |
|---|---|---|---|---|
| clean | True | True | 8.5 | 7 |
| gaussian_noise_s5 | True | True | 8.6 | 7 |
| defocus_blur_s5 | True | True | 8.9 | 5 |
| rain_s5 | True | True | 8.7 | 7 |
| jpeg_s5 | True | True | 8.5 | 5 |
| shot_noise_s5 | True | True | 9.0 | 7 |
| motion_blur_s5 | True | True | 9.1 | 5 |
| contrast_s5 | True | True | 8.6 | 7 |
| h265_abr_s5 | True | True | 15.4 | 7 |
| impulse_noise_s5 | True | True | 8.7 | 5 |
| zoom_blur_s5 | True | True | 26.4 | 5 |
| salt_noise_s5 | True | True | 8.6 | 7 |
| pepper_noise_s5 | True | True | 8.8 | 5 |

Report and stop. Commit only `experiments/upper_bound/code/`, `experiments/upper_bound/results/` and `experiments/HISTORY.md`.
