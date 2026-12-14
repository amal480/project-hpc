# ours_tta6: held-out corruption development (Boost vs Boost-ML, Smooth, Smooth-ML)

Written 2026-12-14 07:16:22 (container clock, UTC). Status **DONE**.

Design: `experiments/ours_tta6/results/DESIGN.md`. Frozen config SHA-256 `1b6a075352ba19e9204fedb98abac2df855cbf8fd8c5ba784923ff13e742f781`; code `589a38178c06`. GPU 6. Validation videos only (each fold model on its 50 unseen validation videos); 4 development corruptions at level 5, none of them a test corruption; no test video, no test corruption.

Corruptions: `speckle_noise_s5` Hendrycks make_imagenet_c.py:270-274 (ImageNet-C), parameter 0.6; `gaussian_blur_s5` Hendrycks make_imagenet_c.py:289-293 (ImageNet-C), parameter 6; `spatter_s5` Hendrycks make_imagenet_c.py:434-486 (ImageNet-C; level 5 = 'mud' branch), parameter [0.67, 0.4, 1, 0.65, 1.5, 1]; `saturate_s5` Hendrycks make_imagenet_c.py:508-516 (ImageNet-C) = Yi create_mini_ssv2_c.py:123-133, parameter [20, 0.2].

Example frames (middle step of the shortest fold0 unseen video): `results/examples/*.png`.

## 1. Checks

| Check | Result | Detail |
|---|---|---|
| dev_not_in_test | pass | dev ['speckle_noise', 'gaussian_blur', 'spatter', 'saturate']; test ['gaussian_noise', 'shot_noise', 'impulse_noise', 'salt_noise', 'pepper_noise', 'defocus_blur', 'motion_blur', 'zoom_blur', 'rain', 'contrast', 'jpeg', 'h265_abr'] |
| frames_valid_speckle_noise_s5 | pass | video_validation_0000949: dtype uint8, shape (80, 224, 224, 3) (clean (80, 224, 224, 3)), pixels changed 99.4%, mean abs diff 44.9 |
| frames_identical_twice_speckle_noise_s5 | pass | video_validation_0000949, 80 frames |
| frames_valid_gaussian_blur_s5 | pass | video_validation_0000949: dtype uint8, shape (80, 224, 224, 3) (clean (80, 224, 224, 3)), pixels changed 98.4%, mean abs diff 15.6 |
| frames_identical_twice_gaussian_blur_s5 | pass | video_validation_0000949, 80 frames |
| frames_valid_spatter_s5 | pass | video_validation_0000949: dtype uint8, shape (80, 224, 224, 3) (clean (80, 224, 224, 3)), pixels changed 19.7%, mean abs diff 13.0 |
| frames_identical_twice_spatter_s5 | pass | video_validation_0000949, 80 frames |
| frames_valid_saturate_s5 | pass | video_validation_0000949: dtype uint8, shape (80, 224, 224, 3) (clean (80, 224, 224, 3)), pixels changed 99.0%, mean abs diff 40.6 |
| frames_identical_twice_saturate_s5 | pass | video_validation_0000949, 80 frames |
| same_video_twice_identical | pass | video_validation_0000949 spatter_s5: probabilities of all 6 rows identical; alarm identical |
| noadapt_clean_equals_ours_tta5 | pass | fold0: NoAdapt bitwise equal; other rows max diff 1.2e-07; fold1: NoAdapt bitwise equal; other rows max diff 1.9e-06; fold2: NoAdapt bitwise equal; other rows max diff 1.5e-05; fold3: NoAdapt bitwise equal; other rows max diff 1.2e-04 |
| bootstrap_map_equals_sklearn | pass | 72.022028 vs 72.022027 |

## 2. Smoke test and time estimate

fold0, videos video_validation_0000949, video_validation_0000950, every development corruption. Estimate **8.4 h** (sum over the 16 units of max(GPU, frame preparation) x 1.2 + 0.5 h (analysis, latency); GPU 6.6 h, frame preparation 0.4 h with 8 workers, pessimistic sum 8.9 h; limit 12 h). GPU step with 240 lanes 321.4 ms; source pass 1.61 ms per frame.

| Corruption | Frame preparation s per step (1 worker) | Smoke wall time s |
|---|---|---|
| speckle_noise_s5 | 0.028 | 11 |
| gaussian_blur_s5 | 0.014 | 6 |
| spatter_s5 | 0.015 | 6 |
| saturate_s5 | 0.020 | 6 |

## 3. Results (mean of the 4 fold models; each fold's metric on its 50 unseen videos)

### mAP

| Row | speckle_noise_s5 | gaussian_blur_s5 | spatter_s5 | saturate_s5 | **mean of 4** |
|---|---|---|---|---|---|
| NoAdapt | 3.78 | 5.36 | 5.71 | 32.55 | **11.85** |
| BN-prior N=16 | 11.81 | 9.28 | 16.09 | 36.87 | **18.51** |
| Boost | 13.86 | 9.02 | 18.86 | 36.84 | **19.65** |
| Boost-ML | 13.86 | 9.10 | 18.99 | 36.84 | **19.70** |
| Smooth | 13.84 | 9.64 | 19.01 | 36.82 | **19.83** |
| Smooth-ML | 13.84 | 10.20 | 19.12 | 36.86 | **20.01** |

### Accuracy %

| Row | speckle_noise_s5 | gaussian_blur_s5 | spatter_s5 | saturate_s5 | **mean of 4** |
|---|---|---|---|---|---|
| NoAdapt | 70.48 | 70.59 | 71.69 | 73.98 | **71.69** |
| BN-prior N=16 | 70.20 | 71.31 | 72.22 | 74.64 | **72.09** |
| Boost | 68.53 | 71.32 | 72.43 | 74.64 | **71.73** |
| Boost-ML | 68.52 | 71.28 | 72.44 | 74.64 | **71.72** |
| Smooth | 68.51 | 71.36 | 72.43 | 74.64 | **71.74** |
| Smooth-ML | 68.51 | 71.32 | 72.43 | 74.64 | **71.73** |

### Class-balanced accuracy %

| Row | speckle_noise_s5 | gaussian_blur_s5 | spatter_s5 | saturate_s5 | **mean of 4** |
|---|---|---|---|---|---|
| NoAdapt | 5.05 | 4.77 | 5.11 | 15.10 | **7.51** |
| BN-prior N=16 | 7.50 | 5.10 | 8.00 | 18.06 | **9.66** |
| Boost | 8.80 | 5.09 | 9.32 | 18.06 | **10.32** |
| Boost-ML | 8.80 | 5.14 | 9.43 | 18.07 | **10.36** |
| Smooth | 8.81 | 5.18 | 9.39 | 18.03 | **10.35** |
| Smooth-ML | 8.81 | 5.25 | 9.42 | 18.05 | **10.38** |

### Predicted background %

| Row | speckle_noise_s5 | gaussian_blur_s5 | spatter_s5 | saturate_s5 | **mean of 4** |
|---|---|---|---|---|---|
| NoAdapt | 98.06 | 98.40 | 99.76 | 94.84 | **97.77** |
| BN-prior N=16 | 92.73 | 99.06 | 98.26 | 92.23 | **95.57** |
| Boost | 88.04 | 99.06 | 97.11 | 92.23 | **94.11** |
| Boost-ML | 88.07 | 98.86 | 97.05 | 92.22 | **94.05** |
| Smooth | 88.03 | 99.00 | 97.00 | 92.21 | **94.06** |
| Smooth-ML | 88.03 | 98.82 | 96.98 | 92.22 | **94.01** |

### Recovery: row - NoAdapt (mAP points)

| Row | speckle_noise_s5 | gaussian_blur_s5 | spatter_s5 | saturate_s5 | mean of 4 |
|---|---|---|---|---|---|
| BN-prior N=16 | +8.02 | +3.91 | +10.38 | +4.32 | +6.66 |
| Boost | +10.08 | +3.66 | +13.15 | +4.30 | +7.79 |
| Boost-ML | +10.08 | +3.74 | +13.28 | +4.30 | +7.85 |
| Smooth | +10.06 | +4.28 | +13.30 | +4.28 | +7.98 |
| Smooth-ML | +10.06 | +4.84 | +13.41 | +4.31 | +8.15 |

### NoAdapt drop below clean (clean = ours_tta5 NoAdapt, same models and videos, mean 54.95); flag if < 3 mAP

| Corruption | NoAdapt | Drop | Flag |
|---|---|---|---|
| speckle_noise_s5 | 3.78 | 51.16 | - |
| gaussian_blur_s5 | 5.36 | 49.58 | - |
| spatter_s5 | 5.71 | 49.23 | - |
| saturate_s5 | 32.55 | 22.40 | - |

## 4. Selection rule

Score = mAP averaged over the 4 development corruptions and the 4 folds. Gain vs Boost with a paired bootstrap over the 200 (fold, video) pairs (10,000 draws, seed 0, same draws for every row; draws with an empty fold: 0). A row replaces Boost only if the 95% CI lower bound of its gain is > 0.

| Row | Score | Gain vs Boost | 95% CI | CI lower bound > 0 |
|---|---|---|---|---|
| Boost | 19.65 | - | - | - |
| Boost-ML | 19.70 | +0.05 | [-0.11, +0.16] | no |
| Smooth | 19.83 | +0.18 | [+0.06, +0.31] | yes |
| Smooth-ML | 20.01 | +0.36 | [+0.14, +0.52] | yes |

**Outcome of the rule: Smooth-ML replaces Boost (95% CI lower bound of the gain > 0; qualified: Smooth, Smooth-ML; largest mean gain wins).**

## 5. Alarm coverage (steps after the warm-up, mean of 4 folds)

Boost / Boost-ML: share of steps at level mild / strong. Smooth rows: 'mild' = 8 < N < 16, 'strong' = N = 8, and mean N.

| Corruption | Boost mild % | Boost strong % | Boost-ML mild % | Boost-ML strong % | Smooth mean N | Smooth-ML mean N | Smooth mild / strong % | Smooth-ML mild / strong % |
|---|---|---|---|---|---|---|---|---|
| speckle_noise_s5 | 0.1 | 99.6 | 0.2 | 99.4 | 8.01 | 8.02 | 0.3 / 99.6 | 0.5 / 99.4 |
| gaussian_blur_s5 | 96.0 | 3.6 | 79.2 | 20.4 | 13.04 | 10.63 | 98.3 / 1.2 | 92.4 / 7.5 |
| spatter_s5 | 13.4 | 85.8 | 15.9 | 83.7 | 8.72 | 8.78 | 19.1 / 79.8 | 25.0 / 74.6 |
| saturate_s5 | 24.5 | 0.8 | 13.3 | 0.5 | 15.67 | 15.83 | 16.4 / 0.6 | 8.5 / 0.4 |

## 6. Per fold

### speckle_noise_s5

| Row | fold0 mAP | fold1 mAP | fold2 mAP | fold3 mAP | fold0 acc / cb-acc / bg % | fold1 acc / cb-acc / bg % | fold2 acc / cb-acc / bg % | fold3 acc / cb-acc / bg % |
|---|---|---|---|---|---|---|---|---|
| NoAdapt | 2.59 | 4.36 | 5.66 | 2.52 | 68.9 / 4.7 / 99.1 | 69.9 / 5.7 / 96.5 | 72.3 / 5.0 / 96.8 | 70.9 / 4.8 / 99.8 |
| BN-prior N=16 | 14.80 | 9.06 | 14.14 | 9.23 | 69.7 / 5.6 / 98.4 | 68.4 / 7.4 / 86.8 | 73.5 / 9.0 / 92.7 | 69.2 / 8.0 / 93.0 |
| Boost | 17.48 | 11.97 | 16.47 | 9.52 | 70.0 / 6.7 / 96.6 | 69.1 / 9.2 / 86.0 | 73.8 / 10.8 / 91.2 | 61.2 / 8.5 / 78.3 |
| Boost-ML | 17.47 | 11.97 | 16.52 | 9.49 | 70.0 / 6.7 / 96.6 | 69.1 / 9.2 / 86.0 | 73.8 / 10.8 / 91.2 | 61.2 / 8.5 / 78.5 |
| Smooth | 17.55 | 11.97 | 16.34 | 9.51 | 70.0 / 6.8 / 96.5 | 69.1 / 9.2 / 86.0 | 73.8 / 10.8 / 91.2 | 61.2 / 8.5 / 78.3 |
| Smooth-ML | 17.55 | 11.97 | 16.34 | 9.51 | 70.0 / 6.8 / 96.5 | 69.1 / 9.2 / 86.0 | 73.8 / 10.8 / 91.2 | 61.2 / 8.5 / 78.3 |

| Alarm | fold0 | fold1 | fold2 | fold3 |
|---|---|---|---|---|
| Boost mild_pct | 0.05 | 0.04 | 0.03 | 0.11 |
| Boost strong_pct | 99.56 | 99.65 | 99.59 | 99.51 |
| Boost-ML mild_pct | 0.05 | 0.12 | 0.11 | 0.69 |
| Boost-ML strong_pct | 99.56 | 99.57 | 99.50 | 98.93 |
| Smooth mean_N | 8.01 | 8.01 | 8.01 | 8.02 |
| Smooth-ML mean_N | 8.01 | 8.01 | 8.01 | 8.04 |

### gaussian_blur_s5

| Row | fold0 mAP | fold1 mAP | fold2 mAP | fold3 mAP | fold0 acc / cb-acc / bg % | fold1 acc / cb-acc / bg % | fold2 acc / cb-acc / bg % | fold3 acc / cb-acc / bg % |
|---|---|---|---|---|---|---|---|---|
| NoAdapt | 5.06 | 4.95 | 5.28 | 6.16 | 69.5 / 4.8 / 99.7 | 69.6 / 4.7 / 97.0 | 73.8 / 4.7 / 98.9 | 69.5 / 4.9 / 98.0 |
| BN-prior N=16 | 10.33 | 11.07 | 8.00 | 7.72 | 69.1 / 5.1 / 98.6 | 71.1 / 5.3 / 98.8 | 74.4 / 4.8 / 99.6 | 70.6 / 5.2 / 99.3 |
| Boost | 10.15 | 10.97 | 7.49 | 7.47 | 69.1 / 5.1 / 98.6 | 71.2 / 5.3 / 98.8 | 74.4 / 4.7 / 99.6 | 70.6 / 5.2 / 99.3 |
| Boost-ML | 10.28 | 11.13 | 7.93 | 7.07 | 69.1 / 5.1 / 98.5 | 71.2 / 5.4 / 98.9 | 74.4 / 4.8 / 99.6 | 70.4 / 5.3 / 98.4 |
| Smooth | 11.29 | 12.10 | 7.70 | 7.47 | 69.1 / 5.2 / 98.4 | 71.3 / 5.5 / 98.9 | 74.4 / 4.7 / 99.7 | 70.6 / 5.2 / 99.0 |
| Smooth-ML | 11.87 | 13.01 | 8.32 | 7.60 | 69.1 / 5.2 / 98.3 | 71.4 / 5.7 / 98.8 | 74.4 / 4.8 / 99.6 | 70.4 / 5.4 / 98.5 |

| Alarm | fold0 | fold1 | fold2 | fold3 |
|---|---|---|---|---|
| Boost mild_pct | 99.00 | 97.20 | 92.33 | 95.50 |
| Boost strong_pct | 0.54 | 2.49 | 7.28 | 4.13 |
| Boost-ML mild_pct | 90.88 | 88.17 | 78.32 | 59.44 |
| Boost-ML strong_pct | 8.73 | 11.52 | 21.29 | 40.18 |
| Smooth mean_N | 13.99 | 13.11 | 12.33 | 12.70 |
| Smooth-ML mean_N | 11.14 | 10.91 | 10.54 | 9.93 |

### spatter_s5

| Row | fold0 mAP | fold1 mAP | fold2 mAP | fold3 mAP | fold0 acc / cb-acc / bg % | fold1 acc / cb-acc / bg % | fold2 acc / cb-acc / bg % | fold3 acc / cb-acc / bg % |
|---|---|---|---|---|---|---|---|---|
| NoAdapt | 6.32 | 4.12 | 6.25 | 6.17 | 69.5 / 4.9 / 99.8 | 71.6 / 4.8 / 100.0 | 74.6 / 5.6 / 99.6 | 71.1 / 5.2 / 99.7 |
| BN-prior N=16 | 19.41 | 13.79 | 17.00 | 14.17 | 69.8 / 6.8 / 98.7 | 72.3 / 6.3 / 99.1 | 75.2 / 10.3 / 97.1 | 71.6 / 8.7 / 98.1 |
| Boost | 21.61 | 17.57 | 19.94 | 16.33 | 70.4 / 8.1 / 97.9 | 72.1 / 7.1 / 98.0 | 75.8 / 12.1 / 96.2 | 71.4 / 9.9 / 96.3 |
| Boost-ML | 21.84 | 17.76 | 20.06 | 16.30 | 70.3 / 8.4 / 97.8 | 72.2 / 7.3 / 98.0 | 75.8 / 12.1 / 96.2 | 71.4 / 9.9 / 96.3 |
| Smooth | 21.89 | 17.72 | 20.14 | 16.29 | 70.4 / 8.2 / 97.7 | 72.2 / 7.3 / 98.0 | 75.8 / 12.1 / 96.1 | 71.4 / 9.9 / 96.2 |
| Smooth-ML | 22.06 | 17.80 | 20.21 | 16.43 | 70.4 / 8.3 / 97.6 | 72.2 / 7.3 / 98.0 | 75.8 / 12.2 / 96.1 | 71.4 / 10.0 / 96.2 |

| Alarm | fold0 | fold1 | fold2 | fold3 |
|---|---|---|---|---|
| Boost mild_pct | 16.93 | 9.80 | 8.04 | 18.96 |
| Boost strong_pct | 82.64 | 89.89 | 91.52 | 79.16 |
| Boost-ML mild_pct | 23.31 | 12.79 | 9.41 | 18.27 |
| Boost-ML strong_pct | 76.29 | 86.90 | 90.21 | 81.28 |
| Smooth mean_N | 8.80 | 8.50 | 8.43 | 9.14 |
| Smooth-ML mean_N | 8.99 | 8.60 | 8.48 | 9.04 |

### saturate_s5

| Row | fold0 mAP | fold1 mAP | fold2 mAP | fold3 mAP | fold0 acc / cb-acc / bg % | fold1 acc / cb-acc / bg % | fold2 acc / cb-acc / bg % | fold3 acc / cb-acc / bg % |
|---|---|---|---|---|---|---|---|---|
| NoAdapt | 38.86 | 34.28 | 31.60 | 25.45 | 72.6 / 20.3 / 93.7 | 74.0 / 14.2 / 93.5 | 76.4 / 13.1 / 95.8 | 73.0 / 12.9 / 96.5 |
| BN-prior N=16 | 42.65 | 38.96 | 37.10 | 28.75 | 73.9 / 22.8 / 92.2 | 73.8 / 18.4 / 87.4 | 77.6 / 16.9 / 94.6 | 73.2 / 14.2 / 94.7 |
| Boost | 42.65 | 38.89 | 37.09 | 28.75 | 73.9 / 22.8 / 92.2 | 73.8 / 18.4 / 87.4 | 77.6 / 16.9 / 94.6 | 73.2 / 14.1 / 94.7 |
| Boost-ML | 42.65 | 38.91 | 37.05 | 28.76 | 73.9 / 22.8 / 92.2 | 73.8 / 18.4 / 87.4 | 77.6 / 16.9 / 94.6 | 73.2 / 14.2 / 94.7 |
| Smooth | 42.67 | 38.87 | 37.13 | 28.62 | 73.9 / 22.8 / 92.2 | 73.8 / 18.3 / 87.4 | 77.6 / 16.8 / 94.6 | 73.2 / 14.1 / 94.7 |
| Smooth-ML | 42.66 | 38.92 | 37.15 | 28.71 | 73.9 / 22.8 / 92.2 | 73.8 / 18.4 / 87.4 | 77.6 / 16.8 / 94.6 | 73.2 / 14.2 / 94.7 |

| Alarm | fold0 | fold1 | fold2 | fold3 |
|---|---|---|---|---|
| Boost mild_pct | 17.93 | 25.96 | 37.79 | 16.39 |
| Boost strong_pct | 0.24 | 0.92 | 1.60 | 0.37 |
| Boost-ML mild_pct | 8.01 | 13.16 | 20.65 | 11.26 |
| Boost-ML strong_pct | 0.19 | 0.89 | 0.59 | 0.26 |
| Smooth mean_N | 15.88 | 15.66 | 15.37 | 15.79 |
| Smooth-ML mean_N | 15.95 | 15.82 | 15.67 | 15.89 |


## 7. Latency (batch 1, ms per step)

batch 1: one preprocessed frame to the GPU, the alarm input (source stem+layer1, or stem+layers 1-3 for the ML rows) and the alarm update on the CPU, the backbone with mixed statistics (NoAdapt: the source network), the GRU head; video decoding, preprocessing and corruption NOT included. The GPU is shared with other users. Model fold0, spatter_s5 frames of video_validation_0000484; 1,000 steps after 100 warm-up steps. GPU load before: 4244 MiB, 22 %; after: 4288 MiB, 0 %.

| Row | p50 | p95 | p99 | max |
|---|---|---|---|---|
| NoAdapt | 6.5 | 10.6 | 12.2 | 129.4 |
| BN-prior N=16 | 26.0 | 29.6 | 30.3 | 41.5 |
| Boost | 28.2 | 31.7 | 40.2 | 58.5 |
| Boost-ML | 34.2 | 36.8 | 47.4 | 146.4 |
| Smooth | 30.0 | 32.2 | 34.0 | 36.0 |
| Smooth-ML | 29.6 | 30.5 | 44.6 | 61.7 |

Report and stop: no test-video runs. Safe to commit: `experiments/ours_tta6/code/`, `reference_src/` and `results/`; never `out/`.
