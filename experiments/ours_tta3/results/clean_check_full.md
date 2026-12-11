# Clean check: full table (4 fold models x 50 unseen clean validation videos)

Adapted % = share of all steps (warm-up included) that used N > 0, from the run's own step counters. Alarm on % (after the 8-step warm-up) is the same for every row of a fold, since the alarm uses the source pass.

Margin = limit - loss (positive = passed by that much; negative = failed by that much). Limits: (a) 0.5 mAP, (b) 2.0 mAP.

## Summary (mean of 4 folds)

| Setting | Check | mAP | Loss | Limit | Margin | Pass | Acc % | CB acc % | Pred bg % | Adapted % |
|---|---|---|---|---|---|---|---|---|---|---|
| NoAdapt | - | 54.95 | - | - | - | - | 79.76 | 39.72 | 84.54 | 0.00 |
| BN-prior N=16 | (a) | 55.11 | -0.16 | 0.5 | +0.66 | yes | 80.36 | 39.86 | 84.00 | 99.03 |
| V2 (main) | (a) | 54.89 | +0.05 | 0.5 | +0.45 | yes | 79.77 | 39.70 | 84.56 | 1.40 |
| V2-average | (a) | 54.90 | +0.05 | 0.5 | +0.45 | yes | 79.76 | 39.74 | 84.55 | 1.40 |
| V2-no-levels | (a) | 54.92 | +0.03 | 0.5 | +0.47 | yes | 79.77 | 39.71 | 84.55 | 1.40 |
| BN-prior + alarm boost | (a) | 55.09 | -0.15 | 0.5 | +0.65 | yes | 80.36 | 39.84 | 84.01 | 99.03 |
| forced: current frame N=16 | (b) | 55.11 | -0.16 | 2.0 | +2.16 | yes | 80.36 | 39.86 | 84.00 | 99.03 |
| forced: current frame N=8 | (b) | 53.05 | +1.89 | 2.0 | +0.11 | yes | 79.54 | 36.14 | 85.28 | 99.03 |
| forced: running average N=16 | (b) | 54.15 | +0.79 | 2.0 | +1.21 | yes | 80.00 | 37.76 | 85.87 | 99.03 |
| forced: running average N=8 | (b) | 51.32 | +3.63 | 2.0 | -1.63 | **NO** | 79.16 | 33.41 | 87.93 | 99.03 |

True background share: 71.69% (mean of folds).

## mAP per fold

| Setting | fold0 | fold1 | fold2 | fold3 | mean |
|---|---|---|---|---|---|
| NoAdapt | 55.70 | 55.47 | 59.11 | 49.51 | 54.95 |
| BN-prior N=16 | 55.83 | 56.59 | 59.64 | 48.38 | 55.11 |
| V2 (main) | 55.63 | 55.33 | 59.21 | 49.41 | 54.89 |
| V2-average | 55.68 | 55.29 | 59.19 | 49.43 | 54.90 |
| V2-no-levels | 55.63 | 55.39 | 59.22 | 49.44 | 54.92 |
| BN-prior + alarm boost | 55.83 | 56.55 | 59.64 | 48.36 | 55.09 |
| forced: current frame N=16 | 55.83 | 56.59 | 59.64 | 48.38 | 55.11 |
| forced: current frame N=8 | 54.40 | 54.45 | 58.22 | 45.13 | 53.05 |
| forced: running average N=16 | 55.40 | 55.70 | 57.57 | 47.93 | 54.15 |
| forced: running average N=8 | 53.76 | 52.49 | 54.12 | 44.91 | 51.32 |

## Accuracy % per fold

| Setting | fold0 | fold1 | fold2 | fold3 | mean |
|---|---|---|---|---|---|
| NoAdapt | 79.39 | 79.17 | 82.15 | 78.32 | 79.76 |
| BN-prior N=16 | 79.69 | 80.95 | 82.46 | 78.35 | 80.36 |
| V2 (main) | 79.40 | 79.18 | 82.20 | 78.32 | 79.77 |
| V2-average | 79.40 | 79.18 | 82.18 | 78.29 | 79.76 |
| V2-no-levels | 79.40 | 79.18 | 82.20 | 78.31 | 79.77 |
| BN-prior + alarm boost | 79.69 | 80.95 | 82.45 | 78.34 | 80.36 |
| forced: current frame N=16 | 79.69 | 80.95 | 82.46 | 78.35 | 80.36 |
| forced: current frame N=8 | 79.26 | 80.59 | 81.58 | 76.74 | 79.54 |
| forced: running average N=16 | 79.49 | 80.78 | 81.81 | 77.92 | 80.00 |
| forced: running average N=8 | 78.80 | 80.03 | 80.97 | 76.85 | 79.16 |

## Class-balanced accuracy % per fold

| Setting | fold0 | fold1 | fold2 | fold3 | mean |
|---|---|---|---|---|---|
| NoAdapt | 40.83 | 41.78 | 41.52 | 34.74 | 39.72 |
| BN-prior N=16 | 41.12 | 42.91 | 41.19 | 34.22 | 39.86 |
| V2 (main) | 40.87 | 41.75 | 41.48 | 34.70 | 39.70 |
| V2-average | 40.90 | 41.75 | 41.61 | 34.69 | 39.74 |
| V2-no-levels | 40.87 | 41.75 | 41.49 | 34.71 | 39.71 |
| BN-prior + alarm boost | 41.12 | 42.91 | 41.15 | 34.16 | 39.84 |
| forced: current frame N=16 | 41.12 | 42.91 | 41.19 | 34.22 | 39.86 |
| forced: current frame N=8 | 39.23 | 40.57 | 35.31 | 29.45 | 36.14 |
| forced: running average N=16 | 40.05 | 39.85 | 38.07 | 33.07 | 37.76 |
| forced: running average N=8 | 36.76 | 35.46 | 32.25 | 29.16 | 33.41 |

## Predicted background % per fold

| Setting | fold0 | fold1 | fold2 | fold3 | mean |
|---|---|---|---|---|---|
| NoAdapt | 83.95 | 81.55 | 84.94 | 87.73 | 84.54 |
| BN-prior N=16 | 83.46 | 80.17 | 84.92 | 87.47 | 84.00 |
| V2 (main) | 83.94 | 81.58 | 84.97 | 87.75 | 84.56 |
| V2-average | 83.94 | 81.57 | 84.93 | 87.76 | 84.55 |
| V2-no-levels | 83.94 | 81.58 | 84.96 | 87.73 | 84.55 |
| BN-prior + alarm boost | 83.46 | 80.18 | 84.92 | 87.48 | 84.01 |
| forced: current frame N=16 | 83.46 | 80.17 | 84.92 | 87.47 | 84.00 |
| forced: current frame N=8 | 84.00 | 81.03 | 86.83 | 89.26 | 85.28 |
| forced: running average N=16 | 85.01 | 83.19 | 86.60 | 88.66 | 85.87 |
| forced: running average N=8 | 86.59 | 85.59 | 89.10 | 90.45 | 87.93 |

## Adapted % per fold

| Setting | fold0 | fold1 | fold2 | fold3 | mean |
|---|---|---|---|---|---|
| NoAdapt | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| BN-prior N=16 | 98.96 | 99.18 | 98.98 | 99.01 | 99.03 |
| V2 (main) | 0.46 | 1.22 | 2.12 | 1.78 | 1.40 |
| V2-average | 0.46 | 1.22 | 2.12 | 1.78 | 1.40 |
| V2-no-levels | 0.46 | 1.22 | 2.12 | 1.78 | 1.40 |
| BN-prior + alarm boost | 98.96 | 99.18 | 98.98 | 99.01 | 99.03 |
| forced: current frame N=16 | 98.96 | 99.18 | 98.98 | 99.01 | 99.03 |
| forced: current frame N=8 | 98.96 | 99.18 | 98.98 | 99.01 | 99.03 |
| forced: running average N=16 | 98.96 | 99.18 | 98.98 | 99.01 | 99.03 |
| forced: running average N=8 | 98.96 | 99.18 | 98.98 | 99.01 | 99.03 |

## Alarm on clean unseen video per fold (after warm-up)

| Fold | On % | Mild % | Strong % | Starts per hour |
|---|---|---|---|---|
| fold0 | 0.47 | 0.40 | 0.08 | 2.6 |
| fold1 | 1.23 | 0.81 | 0.42 | 5.0 |
| fold2 | 2.16 | 1.59 | 0.56 | 10.6 |
| fold3 | 1.81 | 1.54 | 0.27 | 5.0 |
| mean | 1.42 | 1.08 | 0.33 | 5.8 |
