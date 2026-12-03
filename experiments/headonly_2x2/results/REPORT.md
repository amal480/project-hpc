# Head-only 2x2 test (explanation only; nothing is chosen from it)

Frozen features, head trained on each fold's 150 training videos, scored on its 50 unseen videos (out-of-fold). Seed 0, last epoch/iteration in every case. mAP is the main measure.

## Mean over the 4 folds

| Features | Recipe | mAP (mean ± std) | per fold | Accuracy | Class-balanced accuracy | Predicted / true background % |
|---|---|---|---|---|---|---|
| K400 BN statistics, features from raw video (existing `data/features`) | old recipe (`train_eval.py`: constant lr, 25x100 iterations, GRUHead), last epoch | 49.56 ± 3.70 | 53.1, 50.3, 51.4, 43.4 | 78.9 | 36.6 | 85.0 / 71.7 |
| K400 BN statistics, features from raw video (existing `data/features`) | new recipe (phase H: warm-up + cosine, 2,500 iterations, extra dropout), last iteration | 46.50 ± 3.68 | 48.7, 44.5, 51.1, 41.6 | 78.9 | 38.2 | 83.0 / 71.7 |
| K400 BN statistics, features from the frame cache (extra row) | old recipe (`train_eval.py`: constant lr, 25x100 iterations, GRUHead), last epoch | 50.44 ± 3.06 | 53.5, 50.3, 52.4, 45.6 | 78.7 | 36.7 | 84.2 / 71.7 |
| K400 BN statistics, features from the frame cache (extra row) | new recipe (phase H: warm-up + cosine, 2,500 iterations, extra dropout), last iteration | 46.59 ± 3.53 | 49.6, 44.9, 50.2, 41.6 | 78.8 | 38.3 | 82.8 / 71.7 |
| recalibrated BN statistics (fold's `backbone_recalibrated.pt`), features from the frame cache | old recipe (`train_eval.py`: constant lr, 25x100 iterations, GRUHead), last epoch | 50.38 ± 3.18 | 53.0, 49.8, 53.3, 45.4 | 78.5 | 37.8 | 84.0 / 71.7 |
| recalibrated BN statistics (fold's `backbone_recalibrated.pt`), features from the frame cache | new recipe (phase H: warm-up + cosine, 2,500 iterations, extra dropout), last iteration | 46.60 ± 3.25 | 48.4, 46.3, 50.2, 41.5 | 78.6 | 39.1 | 82.6 / 71.7 |

For reference (joint training job, same folds): phase H only 46.80 (should match recalibrated + new recipe), joint L = 1e-4 55.09. The old frozen-K400 53.0 was the best epoch chosen on the old 20 held-out videos, a different and optimistic setting.

## How to read it

- Recipe effect: compare old vs new within the same features.
- BN-recalibration effect: compare K400 (frame cache) vs recalibrated within the same recipe (same frames).
- Raw video vs frame cache: compare the two K400 rows.

