# Version 2: alarm + BN-prior-style mixing (ours_tta3)

Written 2026-12-09 06:07:18 (container clock). Status **STOPPED**: clean check failed: forced_average8 lost 3.63 > 2.0.

Design and every open choice: `experiments/ours_tta3/results/DESIGN.md`. Frozen config SHA-256: `33ee06da000011e528d73184dabc714b2b4fe7777d969b0562f087cbd78c7b93`; code `4c4a3051b800`. Nothing was chosen on test videos or corrupted data; V2 is the main method whatever the results.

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
| (a) V2-average | 54.90 | +0.05 | 0.5 | yes | 55.68 | 55.29 | 59.19 | 49.43 |
| (a) V2-no-levels | 54.92 | +0.03 | 0.5 | yes | 55.63 | 55.39 | 59.22 | 49.44 |
| (a) BN-prior + alarm boost | 55.09 | -0.15 | 0.5 | yes | 55.83 | 56.55 | 59.64 | 48.36 |
| (b) forced on: current frame, N=16 | 55.11 | -0.16 | 2.0 | yes | 55.83 | 56.59 | 59.64 | 48.38 |
| (b) forced on: current frame, N=8 | 53.05 | +1.89 | 2.0 | yes | 54.40 | 54.45 | 58.22 | 45.13 |
| (b) forced on: running average, N=16 | 54.15 | +0.79 | 2.0 | yes | 55.40 | 55.70 | 57.57 | 47.93 |
| (b) forced on: running average, N=8 | 51.32 | +3.63 | 2.0 | **NO** | 53.76 | 52.49 | 54.12 | 44.91 |

Alarm on clean unseen video (99th percentile, mean of 4 folds, after the warm-up): on 1.42% of steps (mild 1.08%, strong 0.33%), 5.8 starts per hour.

## 3. Test: 212 test videos, persistent streams, clean + 12 corruptions at level 5

Not run (a test or check failed; no setting was changed).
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

## 6. Run

- Wall time 1.17 h; GPU 1.
- Probabilities are stored in float16 (as group 1).
- Safe to commit: `experiments/ours_tta3/code/` and the small files in `experiments/ours_tta3/results/`; never `out/`.
