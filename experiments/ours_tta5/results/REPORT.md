# ours_tta5: clean check of Boost-ML, Smooth, Smooth-ML

Written 2026-12-11 07:46:50 (container clock, UTC). Status **DONE**.

Design: `experiments/ours_tta5/results/DESIGN.md`. Frozen config SHA-256 `30d2a1b0e5f4c2e3335ca6476d304dbeec72813db3468a6f39ded2e911950c76`; code `f4455fd3d55e`. Validation videos only; no test video, no corrupted data.

## 1. Unit tests (GPU)

| Test | Result | Detail |
|---|---|---|
| source pass with layer2/3 alarm inputs: NoAdapt features and layer1 alarm input bitwise equal to Backbone.source | pass | layer sizes [512, 1024, 2048] |
| forced high score from step 0: Boost-ML switches to N=8 at step 12 (N=16 at steps 8-11, source before) | pass | first N=8 at step 12 |
| forced high score from step 0: Smooth switches to N=8 at step 9 (N=16 at step 8, source before) | pass | first N=8 at step 9 |
| forced score halfway between mild and strong: Smooth uses N=12 | pass | N = 12.0 |
| infinite thresholds: Smooth N = 16 after warm-up, no NaN | pass |  |
| alarm thresholds infinite: Boost-ML, Smooth, Smooth-ML (and Boost) == BN-prior N=16 exactly, no NaN anywhere | pass | max difference boost_ml 0.0e+00, smooth 0.0e+00, smooth_ml 0.0e+00, bnprior_boost 0.0e+00 |
| runner, forced high scores: steps at N=8 / N=16 per video as expected (Boost-ML from step 12, Smooth from step 9) | pass | {'boost_ml': (12, 59), 'smooth': (3, 68), 'smooth_ml': (3, 68)} |
| runner, forced halfway scores: Smooth and Smooth-ML at N=12 from step 9 | pass | {'smooth': 68, 'smooth_ml': 68} |
| NoAdapt, BN-prior N=16 and Boost == ours_tta3's runner (same lanes) bitwise | pass | 0.0e+00 / 0.0e+00 / 0.0e+00 |
| causality (live alarm): outputs at steps < 20 and of other videos unchanged when frames from step 20 on change | pass | before 0.0e+00, other videos 0.0e+00, after 1.1e-01 |
| causality (live alarm, low thresholds): outputs at steps < 20 and of other videos unchanged when frames from step 20 on change | pass | before 0.0e+00, other videos 0.0e+00, after 1.1e-01 |
| episodic reset: a video after another video in the same lane == the video alone (mixed forced scores) | pass | 0.0e+00 |
| batched lanes (2 slots, 5 rows, 3 videos) == single-lane runs (mixed forced scores) | pass | 9.5e-07 |
| weights, affine values and buffers unchanged | pass |  |

## 2. Multi-layer alarm reference (live, fold models, 150 clean training videos each)

| Fold | Steps | p99 layer1 | p99 layer2 | p99 layer3 | Combined mild | Strong | layer1 p99 - group-1 threshold |
|---|---|---|---|---|---|---|---|
| fold0 | 128451 | 2.995 | 2.353 | 1.508 | 1.140 | 2.280 | +5.6e-09 |
| fold1 | 118172 | 2.789 | 2.242 | 1.343 | 1.161 | 2.323 | -3.9e-09 |
| fold2 | 127718 | 2.764 | 2.208 | 1.418 | 1.166 | 2.333 | -1.9e-08 |
| fold3 | 126770 | 2.890 | 2.157 | 1.383 | 1.131 | 2.263 | +2.0e-09 |
| laptop fold0 | 128451 | 2.995 | 2.353 | 1.508 | 1.140 | - | - |

## 3. Clean check (each fold model on its 50 unseen clean validation videos; pass: loss <= 0.5 mAP vs NoAdapt, mean of 4)

| Row | Mean mAP | Loss | Pass | Acc % | Class-bal acc % | Pred bg % | fold0 mAP | fold1 mAP | fold2 mAP | fold3 mAP |
|---|---|---|---|---|---|---|---|---|---|---|
| NoAdapt | 54.95 | - | - | 79.76 | 39.72 | 84.54 | 55.70 | 55.47 | 59.11 | 49.51 |
| BN-prior N=16 | 55.11 | -0.16 | yes | 80.36 | 39.86 | 84.00 | 55.83 | 56.59 | 59.64 | 48.38 |
| Boost (BN-prior + alarm boost) | 55.09 | -0.15 | yes | 80.36 | 39.84 | 84.01 | 55.83 | 56.55 | 59.64 | 48.36 |
| Boost-ML | 55.10 | -0.15 | yes | 80.36 | 39.85 | 84.01 | 55.83 | 56.55 | 59.64 | 48.38 |
| Smooth | 55.10 | -0.16 | yes | 80.36 | 39.85 | 84.01 | 55.82 | 56.56 | 59.69 | 48.33 |
| Smooth-ML | 55.11 | -0.16 | yes | 80.36 | 39.85 | 84.01 | 55.82 | 56.56 | 59.70 | 48.34 |

### Accuracy % per fold

| Row | fold0 | fold1 | fold2 | fold3 | mean |
|---|---|---|---|---|---|
| NoAdapt | 79.39 | 79.17 | 82.15 | 78.32 | 79.76 |
| BN-prior N=16 | 79.69 | 80.95 | 82.46 | 78.35 | 80.36 |
| Boost (BN-prior + alarm boost) | 79.69 | 80.95 | 82.45 | 78.34 | 80.36 |
| Boost-ML | 79.69 | 80.95 | 82.45 | 78.35 | 80.36 |
| Smooth | 79.69 | 80.95 | 82.46 | 78.34 | 80.36 |
| Smooth-ML | 79.69 | 80.95 | 82.47 | 78.34 | 80.36 |

### Class-balanced accuracy % per fold

| Row | fold0 | fold1 | fold2 | fold3 | mean |
|---|---|---|---|---|---|
| NoAdapt | 40.83 | 41.78 | 41.52 | 34.74 | 39.72 |
| BN-prior N=16 | 41.12 | 42.91 | 41.19 | 34.22 | 39.86 |
| Boost (BN-prior + alarm boost) | 41.12 | 42.91 | 41.15 | 34.16 | 39.84 |
| Boost-ML | 41.12 | 42.90 | 41.15 | 34.22 | 39.85 |
| Smooth | 41.12 | 42.90 | 41.18 | 34.18 | 39.85 |
| Smooth-ML | 41.12 | 42.90 | 41.19 | 34.18 | 39.85 |

### Predicted background % per fold

| Row | fold0 | fold1 | fold2 | fold3 | mean |
|---|---|---|---|---|---|
| NoAdapt | 83.95 | 81.55 | 84.94 | 87.73 | 84.54 |
| BN-prior N=16 | 83.46 | 80.17 | 84.92 | 87.47 | 84.00 |
| Boost (BN-prior + alarm boost) | 83.46 | 80.18 | 84.92 | 87.48 | 84.01 |
| Boost-ML | 83.46 | 80.18 | 84.92 | 87.47 | 84.01 |
| Smooth | 83.46 | 80.17 | 84.92 | 87.48 | 84.01 |
| Smooth-ML | 83.46 | 80.18 | 84.92 | 87.47 | 84.01 |

### Alarm (steps after the warm-up)

Levels rows: share of steps at level mild / strong; starts = level goes from none to mild or strong. Smooth rows: 'mild' = 8 < N < 16, 'strong' = N = 8; starts = N goes below 16.

| Row | Fold | None % | Mild % | Strong % | Starts per hour | Mean N |
|---|---|---|---|---|---|---|
| Boost (BN-prior + alarm boost) | fold0 | 99.53 | 0.40 | 0.08 | 2.6 | - |
| Boost (BN-prior + alarm boost) | fold1 | 98.77 | 0.81 | 0.42 | 5.0 | - |
| Boost (BN-prior + alarm boost) | fold2 | 97.84 | 1.59 | 0.56 | 10.6 | - |
| Boost (BN-prior + alarm boost) | fold3 | 98.19 | 1.54 | 0.27 | 5.0 | - |
| Boost (BN-prior + alarm boost) | mean | 98.58 | 1.08 | 0.33 | 5.8 | - |
| Boost-ML | fold0 | 99.40 | 0.55 | 0.05 | 3.0 | - |
| Boost-ML | fold1 | 98.69 | 1.01 | 0.30 | 5.9 | - |
| Boost-ML | fold2 | 98.08 | 1.63 | 0.29 | 10.3 | - |
| Boost-ML | fold3 | 98.00 | 1.74 | 0.26 | 6.8 | - |
| Boost-ML | mean | 98.54 | 1.23 | 0.22 | 6.5 | - |
| Smooth | fold0 | 99.63 | 0.32 | 0.04 | 2.6 | 15.99 |
| Smooth | fold1 | 98.88 | 0.77 | 0.35 | 5.9 | 15.96 |
| Smooth | fold2 | 98.11 | 1.45 | 0.44 | 11.4 | 15.93 |
| Smooth | fold3 | 98.86 | 0.91 | 0.23 | 7.9 | 15.96 |
| Smooth | mean | 98.87 | 0.86 | 0.27 | 6.9 | 15.96 |
| Smooth-ML | fold0 | 99.58 | 0.38 | 0.03 | 3.7 | 15.99 |
| Smooth-ML | fold1 | 99.04 | 0.70 | 0.27 | 6.5 | 15.96 |
| Smooth-ML | fold2 | 98.50 | 1.32 | 0.18 | 11.4 | 15.94 |
| Smooth-ML | fold3 | 98.57 | 1.20 | 0.23 | 7.9 | 15.96 |
| Smooth-ML | mean | 98.92 | 0.90 | 0.18 | 7.4 | 15.96 |

### Comparison with ours_tta3's clean-check units (same fold models and videos)

| Fold | NoAdapt bitwise equal | Layer1 alarm levels identical | BN-prior max prob. diff | BN-prior mAP here / ours_tta3 | Boost max prob. diff | Boost mAP here / ours_tta3 |
|---|---|---|---|---|---|---|
| fold0 | True | True | 0.0e+00 | 55.83 / 55.83 | 0.0e+00 | 55.83 / 55.83 |
| fold1 | True | True | 0.0e+00 | 56.59 / 56.59 | 0.0e+00 | 56.55 / 56.55 |
| fold2 | True | True | 0.0e+00 | 59.64 / 59.64 | 0.0e+00 | 59.64 / 59.64 |
| fold3 | True | True | 0.0e+00 | 48.38 / 48.38 | 0.0e+00 | 48.36 / 48.36 |

Report and stop: no test-video runs. Safe to commit: `experiments/ours_tta5/code/` and `results/`; never `out/`.
