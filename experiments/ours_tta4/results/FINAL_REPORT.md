# Redesign #2: layer4 at source (A, B) and causal ViTTA (C) (ours_tta4)

Written 2026-12-11 04:02:03 (container clock, UTC). Status **DONE (C dropped at the clean check)**.

Design and every open choice: `experiments/ours_tta4/results/DESIGN.md`. Frozen config SHA-256: `c64848ee36269a182213a257b7881232e34f388ba7aa29583f18ecfe10e88866`; code `fffeafbbacf6`. Nothing was chosen on test videos or corrupted data; no setting was changed after freezing.

**Dropped rows (failed a check; not run on the test set):** C: ViTTA-causal (normal clean check).

## 1. Unit tests (GPU)

| Test | Result | Detail |
|---|---|---|
| A/B engine with layer4 not frozen == version-2 engine (BN-prior / boost mixing) bitwise | pass |  |
| A/B engine: every layer4 BN of an l4src lane uses the source statistics exactly (N = 16 and 8 lanes); lanes without the flag unchanged | pass | layer4 mixed-vs-source mean difference 7.2e-02 |
| A/B engine: stem and layers 1-3 identical to BN-prior N=16 (only layer4 differs) | pass |  |
| A with layer4 not frozen == BN-prior N=16 row exactly | pass | max difference 0.0e+00 |
| B with layer4 not frozen == BN-prior + alarm boost row exactly (mixed none/mild/strong alarm) | pass | max difference 0.0e+00 |
| B with the alarm never strong == A exactly | pass | max difference 0.0e+00 |
| B with the alarm forced strong from step 8 == forced-on B strong setting exactly | pass | max difference 0.0e+00 |
| A differs from BN-prior N=16 (layer4 frozen has an effect) | pass | 1.9e-01 |
| C gradients (vmapped, first adapted step) == plain autograd gradients | pass | max difference 4.2e-07 (largest gradient 4.1e+00) |
| C optimizer update == torch.optim.SGD (same gradients, per-lane masking, 6 steps) | pass | max difference 0.0e+00 (weights moved 1.8e-03) |
| C engine == independent reference (deep copy + hooks + torch.optim.SGD(lr 5e-5, momentum 0.9, wd 5e-4)), 38 adapted steps (float tolerance: features 1e-4 relative, weights 1e-3 of their movement) | pass | feature rel. diff 4.1e-05; weights vs reference 1.9e-06; weights moved 3.8e-03; features moved 2.8e+00 |
| C reset: weights = source bitwise, momentum buffer zero, running estimates cleared | pass |  |
| C with learning rate 0: weights bitwise unchanged after every step (engine) | pass |  |
| C with learning rate 0 == NoAdapt (probabilities; same weights, a vmapped kernel) | pass | features 5.0e-06; probabilities 3.6e-07 |
| causality (A/B rows, mixed alarm): outputs at steps < 20 and of other videos unchanged when frames from step 20 on change | pass | before 0.0e+00, other videos 0.0e+00, after 1.1e-01 |
| causality (A/B rows, live alarm): outputs at steps < 20 and of other videos unchanged when frames from step 20 on change | pass | before 0.0e+00, other videos 0.0e+00, after 1.1e-01 |
| causality (C): outputs at steps < 20 and of other videos unchanged when frames from step 20 on change | pass | before 0.0e+00, other videos 0.0e+00, after 1.1e-01 |
| episodic reset (A/B rows): a video after another video in the same lane == the video alone | pass | 0.0e+00 |
| episodic reset (C): a video after another video in the same lane == the video alone | pass | 0.0e+00 |
| batched lanes (2 slots, 3 videos) == single-lane runs (A/B rows, mixed alarm) | pass | 1.3e-06 |
| batched lanes (2 slots, 3 videos) == single-lane runs (C) | pass | 5.4e-07 |
| source network weights, affine values and buffers unchanged (C adapts private copies) | pass |  |

## 2. ViTTA source statistics (row C)

File `out/vitta_source_stats.npz` (SHA-256 `3c5f7972d1be1401…`), 29 BN layers (layer3 + layer4, downsample BNs included), BN outputs, per-frame mean / biased variance over H x W averaged over frames.

| Model | Training videos | Frames |
|---|---|---|
| source | 200 | 167037 |
| fold0 | 150 | 128451 |
| fold1 | 150 | 118172 |
| fold2 | 150 | 127718 |
| fold3 | 150 | 126770 |

## 3. Clean checks (4 fold models, each on its 50 unseen clean validation videos; mean of 4)

| Row | Check | Mean mAP | Loss vs NoAdapt | Limit | Margin | Pass | Acc % | Class-bal acc % | Pred bg % | fold0 | fold1 | fold2 | fold3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NoAdapt | - | 54.95 | - | - | - | - | 79.76 | 39.72 | 84.54 | 55.70 | 55.47 | 59.11 | 49.51 |
| A: BN-prior-L4src | normal | 54.96 | -0.01 | 0.5 | +0.51 | yes | 80.02 | 39.98 | 84.27 | 55.73 | 55.74 | 58.88 | 49.48 |
| B: Boost-L4src | normal | 54.95 | -0.00 | 0.5 | +0.50 | yes | 80.03 | 39.98 | 84.27 | 55.73 | 55.70 | 58.90 | 49.46 |
| forced on: B strong (current frame N=8, layer4 source) | forced | 53.84 | +1.11 | 2.0 | +0.89 | yes | 79.88 | 38.52 | 84.74 | 55.30 | 54.23 | 57.51 | 48.31 |
| C: ViTTA-causal | normal | 47.99 | +6.95 | 0.5 | -6.45 | **NO** | 77.47 | 31.41 | 89.69 | 49.80 | 48.77 | 50.36 | 43.04 |

C latency check: p99 214.8 ms per step (limit 250 ms): pass.
Alarm on clean unseen video (mean of 4 folds, after warm-up): on 1.42% (mild 1.08%, strong 0.33%).

## 4. Latency (batch 1, one lane, per step)

| Row | p50 ms | p95 ms | p99 ms | worst ms |
|---|---|---|---|---|
| A: BN-prior-L4src (N=16, layer4 source) | 83.6 | 94.5 | 100.8 | 110.8 |
| B: Boost-L4src (alarm + N=8 on every step: worst case) | 90.9 | 108.6 | 121.9 | 132.1 |
| C: ViTTA-causal (forward + backward + SGD + forward, every step) | 173.9 | 206.0 | 214.8 | 432.5 |
| BN-prior N=16 (reference) | 38.5 | 45.2 | 49.5 | 54.6 |
| NoAdapt (source network) | 18.5 | 22.2 | 23.7 | 27.9 |

On `video_validation_0000666` (clean validation frames). Includes: batch 1 (one lane): one preprocessed frame to the GPU, (B: source stem+layer1 pass and alarm), backbone (C: adaptation step then prediction), head; decoding and preprocessing NOT included. GPU 7; load before / after: 51317 MiB, 99 % / 46187 MiB, 100 % (shared GPU: other users' jobs affect these times).

## 5. Test: 212 test videos, persistent, clean + 12 corruptions at level 5

### mAP

| Condition | NoAdapt | BN-prior N=16 | BN-prior + alarm boost | A: BN-prior-L4src | B: Boost-L4src |
|---|---|---|---|---|---|
| clean | 57.33 | 57.59 | 57.59 | 57.69 | 57.69 |
| gaussian_noise_s5 | 2.45 | 7.53 | 8.98 | 6.65 | 8.09 |
| defocus_blur_s5 | 7.17 | 13.34 | 13.36 | 13.03 | 13.03 |
| rain_s5 | 23.86 | 33.48 | 33.48 | 31.10 | 31.10 |
| jpeg_s5 | 27.54 | 34.24 | 34.23 | 34.20 | 34.19 |
| shot_noise_s5 | 5.23 | 24.91 | 28.07 | 23.07 | 26.55 |
| motion_blur_s5 | 9.76 | 17.97 | 18.00 | 17.42 | 17.41 |
| contrast_s5 | 6.76 | 16.99 | 17.07 | 13.54 | 13.80 |
| h265_abr_s5 | 53.65 | 54.25 | 54.25 | 54.17 | 54.16 |
| impulse_noise_s5 | 2.60 | 8.27 | 9.74 | 7.24 | 8.35 |
| zoom_blur_s5 | 18.81 | 25.96 | 25.95 | 24.86 | 24.84 |
| salt_noise_s5 | 2.47 | 8.73 | 11.14 | 7.59 | 10.02 |
| pepper_noise_s5 | 2.98 | 15.80 | 17.66 | 14.36 | 16.16 |
| **mean of 12** | **13.61** | **21.79** | **22.66** | **20.60** | **21.47** |

### Recovered % = (row - NoAdapt) / (NoAdapt clean - NoAdapt) x 100

| Condition | NoAdapt | BN-prior N=16 | BN-prior + alarm boost | A: BN-prior-L4src | B: Boost-L4src |
|---|---|---|---|---|---|
| clean | - | - | - | - | - |
| gaussian_noise_s5 | 0.0 | 9.2 | 11.9 | 7.6 | 10.3 |
| defocus_blur_s5 | 0.0 | 12.3 | 12.4 | 11.7 | 11.7 |
| rain_s5 | 0.0 | 28.7 | 28.7 | 21.6 | 21.6 |
| jpeg_s5 | 0.0 | 22.5 | 22.5 | 22.4 | 22.3 |
| shot_noise_s5 | 0.0 | 37.8 | 43.8 | 34.2 | 40.9 |
| motion_blur_s5 | 0.0 | 17.3 | 17.3 | 16.1 | 16.1 |
| contrast_s5 | 0.0 | 20.2 | 20.4 | 13.4 | 13.9 |
| h265_abr_s5 | 0.0 | 16.4 | 16.4 | 14.0 | 13.8 |
| impulse_noise_s5 | 0.0 | 10.4 | 13.1 | 8.5 | 10.5 |
| zoom_blur_s5 | 0.0 | 18.5 | 18.5 | 15.7 | 15.7 |
| salt_noise_s5 | 0.0 | 11.4 | 15.8 | 9.3 | 13.8 |
| pepper_noise_s5 | 0.0 | 23.6 | 27.0 | 20.9 | 24.3 |
| **mean of 12** | **0.0** | **19.0** | **20.7** | **16.3** | **17.9** |

### Accuracy %

| Condition | NoAdapt | BN-prior N=16 | BN-prior + alarm boost | A: BN-prior-L4src | B: Boost-L4src |
|---|---|---|---|---|---|
| clean | 79.1 | 79.1 | 79.1 | 79.2 | 79.2 |
| gaussian_noise_s5 | 68.6 | 68.1 | 68.0 | 67.5 | 67.1 |
| defocus_blur_s5 | 63.8 | 68.3 | 68.4 | 67.9 | 67.9 |
| rain_s5 | 68.2 | 70.3 | 70.3 | 70.4 | 70.4 |
| jpeg_s5 | 70.1 | 70.4 | 70.4 | 71.1 | 71.1 |
| shot_noise_s5 | 56.4 | 68.7 | 69.1 | 68.1 | 68.9 |
| motion_blur_s5 | 68.1 | 68.7 | 68.7 | 68.7 | 68.7 |
| contrast_s5 | 68.2 | 69.5 | 69.5 | 69.0 | 69.1 |
| h265_abr_s5 | 77.4 | 77.6 | 77.6 | 77.7 | 77.7 |
| impulse_noise_s5 | 68.7 | 68.2 | 67.8 | 67.6 | 66.8 |
| zoom_blur_s5 | 69.3 | 70.1 | 70.1 | 69.9 | 69.9 |
| salt_noise_s5 | 68.1 | 67.2 | 67.9 | 66.1 | 66.5 |
| pepper_noise_s5 | 63.7 | 67.8 | 67.8 | 67.3 | 67.4 |
| **mean of 12** | **67.5** | **69.6** | **69.6** | **69.3** | **69.3** |

### Class-balanced accuracy %

| Condition | NoAdapt | BN-prior N=16 | BN-prior + alarm boost | A: BN-prior-L4src | B: Boost-L4src |
|---|---|---|---|---|---|
| clean | 44.0 | 43.9 | 43.9 | 44.0 | 44.0 |
| gaussian_noise_s5 | 4.7 | 5.2 | 6.3 | 5.1 | 5.8 |
| defocus_blur_s5 | 6.2 | 6.3 | 6.3 | 7.3 | 7.3 |
| rain_s5 | 12.4 | 18.2 | 18.2 | 16.8 | 16.8 |
| jpeg_s5 | 17.8 | 23.8 | 23.8 | 24.3 | 24.3 |
| shot_noise_s5 | 6.3 | 12.4 | 15.0 | 11.7 | 14.4 |
| motion_blur_s5 | 5.8 | 6.1 | 6.1 | 6.8 | 6.8 |
| contrast_s5 | 5.5 | 7.5 | 7.8 | 6.7 | 7.1 |
| h265_abr_s5 | 38.6 | 39.1 | 39.1 | 39.3 | 39.3 |
| impulse_noise_s5 | 4.7 | 5.8 | 7.1 | 5.6 | 6.3 |
| zoom_blur_s5 | 8.6 | 11.4 | 11.4 | 11.3 | 11.3 |
| salt_noise_s5 | 4.7 | 5.8 | 7.8 | 5.4 | 6.7 |
| pepper_noise_s5 | 4.7 | 8.5 | 10.3 | 8.0 | 9.1 |
| **mean of 12** | **10.0** | **12.5** | **13.3** | **12.4** | **12.9** |

### Predicted background % (true background 68.9%)

| Condition | NoAdapt | BN-prior N=16 | BN-prior + alarm boost | A: BN-prior-L4src | B: Boost-L4src |
|---|---|---|---|---|---|
| clean | 80.4 | 80.0 | 80.0 | 80.4 | 80.4 |
| gaussian_noise_s5 | 99.5 | 98.1 | 96.6 | 97.1 | 95.5 |
| defocus_blur_s5 | 91.1 | 97.3 | 97.3 | 95.6 | 95.6 |
| rain_s5 | 90.4 | 87.0 | 87.0 | 89.1 | 89.1 |
| jpeg_s5 | 90.0 | 83.6 | 83.6 | 84.9 | 84.9 |
| shot_noise_s5 | 74.4 | 90.1 | 89.3 | 89.8 | 89.0 |
| motion_blur_s5 | 97.5 | 98.1 | 98.1 | 97.5 | 97.5 |
| contrast_s5 | 97.3 | 97.6 | 97.5 | 97.3 | 97.3 |
| h265_abr_s5 | 83.2 | 82.4 | 82.4 | 82.6 | 82.6 |
| impulse_noise_s5 | 99.7 | 97.7 | 95.4 | 96.8 | 94.4 |
| zoom_blur_s5 | 97.9 | 96.5 | 96.5 | 96.5 | 96.5 |
| salt_noise_s5 | 98.8 | 95.3 | 94.8 | 93.9 | 93.3 |
| pepper_noise_s5 | 90.3 | 94.0 | 92.3 | 93.7 | 92.6 |
| **mean of 12** | **92.5** | **93.1** | **92.6** | **92.9** | **92.4** |

Mean recovered % = mean of the 12 per-condition values.

### Alarm shares for B (99th-percentile thresholds, steps after the warm-up; identical to version 2)

| Condition | On % | None % | Mild % | Strong % | Starts per hour |
|---|---|---|---|---|---|
| clean | 2.0 | 98.0 | 1.8 | 0.2 | 7.3 |
| gaussian_noise_s5 | 99.7 | 0.3 | 0.0 | 99.7 | 16.6 |
| defocus_blur_s5 | 91.6 | 8.4 | 90.5 | 1.1 | 18.0 |
| rain_s5 | 5.9 | 94.1 | 5.9 | 0.0 | 12.5 |
| jpeg_s5 | 1.6 | 98.4 | 1.5 | 0.1 | 6.3 |
| shot_noise_s5 | 99.7 | 0.3 | 1.2 | 98.4 | 16.6 |
| motion_blur_s5 | 8.6 | 91.4 | 8.2 | 0.3 | 17.8 |
| contrast_s5 | 95.1 | 4.9 | 89.7 | 5.5 | 19.8 |
| h265_abr_s5 | 2.0 | 98.0 | 1.8 | 0.2 | 7.4 |
| impulse_noise_s5 | 99.7 | 0.3 | 0.0 | 99.7 | 16.6 |
| zoom_blur_s5 | 4.8 | 95.2 | 4.5 | 0.3 | 12.9 |
| salt_noise_s5 | 99.7 | 0.3 | 0.0 | 99.6 | 16.6 |
| pepper_noise_s5 | 99.7 | 0.3 | 0.8 | 98.9 | 16.6 |

### Paired video bootstrap (1,000 resamples, seed 0; 95% intervals over the 212 test videos)

| Part | Comparison | Difference (mAP) | 95% interval | Result |
|---|---|---|---|---|
| mean of the 12 corruptions | A: BN-prior-L4src - BN-prior N=16 | -1.19 | [-1.52, -0.88] | a worse |
| mean of the 12 corruptions | B: Boost-L4src - BN-prior N=16 | -0.31 | [-0.62, -0.02] | a worse |
| mean of the 12 corruptions | B: Boost-L4src - BN-prior + alarm boost | -1.19 | [-1.61, -0.83] | a worse |
| clean | A: BN-prior-L4src - BN-prior N=16 | +0.10 | [-0.50, +0.85] | no clear difference |
| clean | B: Boost-L4src - BN-prior N=16 | +0.10 | [-0.50, +0.85] | no clear difference |
| clean | B: Boost-L4src - BN-prior + alarm boost | +0.10 | [-0.50, +0.85] | no clear difference |

## 6. Comparison rows reused from version 2

NoAdapt, BN-prior N=16 and BN-prior + alarm boost are version 2's saved outputs (ours_tta3, frozen code `4c4a3051b800`), read unchanged; file hashes in `results/comparison_rows.json`. Check per test unit: this job's live NoAdapt probabilities and alarm levels bitwise equal to version 2's.

| Condition | NoAdapt bitwise equal | Alarm levels identical |
|---|---|---|
| clean | True | True |
| gaussian_noise_s5 | True | True |
| defocus_blur_s5 | True | True |
| rain_s5 | True | True |
| jpeg_s5 | True | True |
| shot_noise_s5 | True | True |
| motion_blur_s5 | True | True |
| contrast_s5 | True | True |
| h265_abr_s5 | True | True |
| impulse_noise_s5 | True | True |
| zoom_blur_s5 | True | True |
| salt_noise_s5 | True | True |
| pepper_noise_s5 | True | True |

## 7. Row C: time estimate and run

Not yet.

## 8. Run

- Wall time since the job started: 23.05 h.
- Probabilities stored in float16 (as versions 1 and 2).
- Safe to commit: `experiments/ours_tta4/code/` and the small files in `experiments/ours_tta4/results/`; never `out/`.
