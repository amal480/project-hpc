# No-adaptation results of the source model

**Every test number is a reference only; no choice is made from it.** Ambiguous steps ignored. Old numbers are copied from `experiments/source_model/results/noadapt_b.json` (not recomputed): frozen K400 + GRU (new split, mean of 3 heads) and the old (b) joint head (seed 0).

## Test, 212 videos

| Condition | mAP | Accuracy | Class-balanced accuracy | Predicted / true background % | old K400 mAP | old (b) mAP |
|---|---|---|---|---|---|---|
| clean | 57.35 | 79.1 | 44.0 | 80.4 / 68.9 | 52.55 | 53.84 |
| gaussian_noise_s3 | 4.52 | 58.6 | 5.6 | 80.0 / 68.9 | 9.55 | 8.80 |
| gaussian_noise_s5 | 2.46 | 68.6 | 4.7 | 99.5 / 68.9 | 2.26 | 2.06 |
| shot_noise_s3 | 15.82 | 60.1 | 9.5 | 76.5 / 68.9 | 24.55 | 23.04 |
| shot_noise_s5 | 5.23 | 56.4 | 6.3 | 74.4 / 68.9 | 11.05 | 9.82 |
| impulse_noise_s3 | 4.15 | 59.9 | 5.4 | 82.4 / 68.9 | 9.24 | 7.58 |
| impulse_noise_s5 | 2.60 | 68.7 | 4.7 | 99.7 / 68.9 | 2.19 | 2.48 |
| salt_noise_s3 | 5.46 | 61.4 | 5.2 | 85.6 / 68.9 | 9.66 | 9.19 |
| salt_noise_s5 | 2.47 | 68.1 | 4.7 | 98.8 / 68.9 | 3.44 | 3.41 |
| pepper_noise_s3 | 7.93 | 57.8 | 6.9 | 74.9 / 68.9 | 14.56 | 12.94 |
| pepper_noise_s5 | 2.98 | 63.7 | 4.7 | 90.3 / 68.9 | 3.90 | 3.82 |
| defocus_blur_s3 | 23.49 | 69.0 | 10.0 | 95.6 / 68.9 | 34.40 | 28.68 |
| defocus_blur_s5 | 7.17 | 63.8 | 6.2 | 91.1 / 68.9 | 16.99 | 11.58 |
| motion_blur_s3 | 24.82 | 69.3 | 11.0 | 94.8 / 68.9 | 34.87 | 28.22 |
| motion_blur_s5 | 9.76 | 68.1 | 5.8 | 97.5 / 68.9 | 17.21 | 12.62 |
| zoom_blur_s3 | 29.86 | 70.6 | 14.5 | 94.5 / 68.9 | 34.11 | 28.95 |
| zoom_blur_s5 | 18.81 | 69.3 | 8.6 | 97.8 / 68.9 | 22.70 | 18.51 |
| rain_s3 | 35.90 | 73.2 | 19.5 | 89.5 / 68.9 | 36.99 | 37.45 |
| rain_s5 | 23.87 | 68.2 | 12.4 | 90.4 / 68.9 | 23.48 | 25.21 |
| contrast_s3 | 38.35 | 71.7 | 17.1 | 92.1 / 68.9 | 42.88 | 41.61 |
| contrast_s5 | 6.76 | 68.2 | 5.5 | 97.3 / 68.9 | 17.09 | 11.25 |
| jpeg_s3 | 48.92 | 74.8 | 37.4 | 80.9 / 68.9 | 43.93 | 47.46 |
| jpeg_s5 | 27.55 | 70.2 | 17.8 | 90.0 / 68.9 | 22.59 | 27.05 |
| h265_abr_s3 | 56.28 | 78.6 | 42.0 | 81.7 / 68.9 | 52.39 | 53.48 |
| h265_abr_s5 | 53.69 | 77.4 | 38.6 | 83.2 / 68.9 | 50.70 | 51.09 |
| **mean of 12, level 3** | **24.63** | 67.1 | 15.4 | 85.7 / 68.9 | 28.93 | 27.28 |
| **mean of 12, level 5** | **13.61** | 67.5 | 10.0 | 92.5 / 68.9 | 16.14 | 14.91 |

## Clean validation

| Model | Videos | mAP | Accuracy | Class-balanced accuracy | Predicted / true background % |
|---|---|---|---|---|---|
| fold0 model (lr 1e-4), its 50 unseen videos | 50 | 55.72 | 79.4 | 40.9 | 83.9 / 69.6 |
| fold1 model (lr 1e-4), its 50 unseen videos | 50 | 55.48 | 79.2 | 41.8 | 81.5 / 71.6 |
| fold2 model (lr 1e-4), its 50 unseen videos | 50 | 59.13 | 82.2 | 41.6 | 84.9 / 74.7 |
| fold3 model (lr 1e-4), its 50 unseen videos | 50 | 49.52 | 78.3 | 34.8 | 87.7 / 70.9 |
| source model, all 200 (its training data; reference only) | 200 | 97.38 | 96.4 | 90.0 | 72.2 / 71.7 |
