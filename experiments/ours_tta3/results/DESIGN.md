# Version 2 (ours_tta3): design and open choices

Written 2026-12-09, before any check or test run (only CPU unit tests on small synthetic videos ran before it).
Settings, rows and pass rules are fixed in `results/frozen_config.json` (SHA-256 in `frozen_config.json.sha256`),
written by `driver4.py --freeze`; the driver refuses to run if the code, a model file or the alarm reference changed
afterwards. Nothing here was chosen on test videos or corrupted data.

## Why

Group 1 (`experiments/ours_tta2/results/FINAL_REPORT.md`, per-condition table in `results/group1_per_condition.md`):
Ours = NoAdapt on the corruptions (13.62 vs 13.61 mAP), BN-prior N=16 = 21.79. The alarm worked; the adaptation after
it (running average of one video's frames at 50-100 % weight) was too strong. Version 2 keeps the alarm and replaces the
adaptation with BN-prior-style mixing (Schneider et al., NeurIPS 2020).

## Rows (fixed by the job text)

| Row | N at alarm level none / mild / strong | Target statistics |
|---|---|---|
| NoAdapt | source network | - |
| BN-prior N=16 | 16 / 16 / 16 (always on from step 8) | current frame |
| **V2 (main method)** | source / 16 / 8 | current frame |
| V2-average | source / 16 / 8 | running average of frame moments |
| V2-no-levels | source / 16 / 16 | current frame |
| BN-prior + alarm boost | 16 / 16 / 8 | current frame |

Clean check (b) adds four forced-on settings (on at every step from step 8): current frame N=16, current frame N=8,
running average N=16, running average N=8.

Mixing (every row, per BN channel): D1 = (N S1 + X1)/(N+1), D2 = (N S2 + X2)/(N+1), variance = max(D2 - D1^2, 1e-5),
S = source moments, X = target moments. N = "source" means the source statistics exactly.

## Open choices (decided here, before any run)

1. **Alarm: reused, not recomputed.** Group 1's alarm reference and thresholds (`ours_tta2/out/v3/alarm_reference_live.npz`,
   computed live in strict float32 from each model's clean training videos) are reused unchanged; the frozen config
   holds the file's SHA-256 and the driver checks it, plus equality with group 1's frozen thresholds. The alarm code
   (AlarmScore, AlarmLevel) is imported unchanged from `ours_tta2/code/c2.py`. Only the 99th-percentile level is used
   (mild = p99, strong = 2 x mild).
2. **Delay 1 step, as group 1:** the alarm level after step t-1 decides the statistics of step t (level before step 0 =
   none). So turning the alarm off returns to the source at the next step. Steps 0-7 (warm-up) always use the source
   (the level cannot change before step 8 anyway).
3. **"Alarm on from step 8" in the unit tests** means the level used at every step t >= 8 is on (the level series is on
   from index 7).
4. **Target "current frame":** first and second moments over H x W of the BN input of the current frame, in the network
   as run at that step (earlier layers already use the step's mixed statistics), float32 moments, float64 mixing. This
   is exactly group 1's BN-prior row (unit test: identical features to group 1's engine).
5. **Running average (V2-average and the two forced-average settings):** T = source moments at the start of every video;
   at every step t >= 8, whatever the alarm, T <- 0.95 T + 0.05 F_t at each BN layer **before** it is used at that step
   (so T includes the current frame, and V2-average differs from V2 only in the memory). F_t is the frame's BN-input
   moments in the network as run (source statistics while the alarm is off). T is used only while the alarm is on
   (forced settings: always from step 8).
6. **Boost row:** N = 8 while the (delayed) level is strong, else 16; on from step 8.
7. **All BN layers** (stem and layers 1-4, including downsample BNs); BN weights, biases and every other parameter are
   never changed.
8. **"Exactly" in the unit tests:** two rows that must be equal are each run alone in a single lane (same computation),
   and must be bitwise equal. "V2 with the alarm forced off == NoAdapt" is checked bitwise against a lane that always
   uses source statistics, and against the source-pass NoAdapt within float tolerance (a different kernel/batch layout:
   differences ~1e-7). Lanes at different positions of one batch can differ by ~3e-7 (CPU kernel blocking), so the
   "batched lanes == single lane" test uses a tolerance (1e-4 CPU, 1e-3 GPU, as group 1).
9. **Clean checks:** each row's mean mAP over the 4 folds against NoAdapt's mean (= the mean of the per-fold losses).
   (a) the 5 adapted rows: loss <= 0.5; (b) the 4 forced settings: loss <= 2.0. Any failure (or a failed unit test, or
   the per-unit NoAdapt guard) stops the job before the test stage; no setting is changed.
10. **Episodic:** every video is its own stream (statistics, running average, alarm and GRU state start fresh).
11. **Runner:** packed lanes as group 1's runner3 (240 lanes per forward: 48 videos x 5 rows in the test, 26 x 9 in the
    clean check), strict float32 (TF32 off, no autocast), probabilities stored in float16, GRU head run step by step.
12. **Per-unit guard (group 1):** live NoAdapt mAP within 0.1 of NoAdapt from the saved features, else stop.
13. **Recovered %** = (row mAP - NoAdapt mAP) / (NoAdapt clean mAP - NoAdapt mAP) x 100 per corrupted condition (test
    set NoAdapt clean); the mean is the mean of the 12 per-condition values.
14. **Bootstrap:** paired over the 212 test videos, 1,000 resamples, seed 0 (group 1's code): mean of the 12 corruptions,
    and clean separately. Pairs: V2 - NoAdapt, V2 - BN-prior, boost - BN-prior, V2 - V2-average, V2 - V2-no-levels.
15. **Latency:** batch 1 on the job's GPU, 1,000 steps after 100 warm-up steps, on the longest test video
    (gaussian_noise_s5 frames): V2 measured in its worst case (alarm pass + mixing at N=8 every step), BN-prior N=16,
    and NoAdapt for reference. Decoding/preprocessing not included.
16. **Condition order:** group 1's (clean, gaussian_noise, defocus_blur, rain, jpeg, shot_noise, motion_blur, contrast,
    h265_abr, impulse_noise, zoom_blur, salt_noise, pepper_noise; level 5).
17. **Diagnostic only:** after each test unit, its alarm levels, NoAdapt and BN-prior N=16 probabilities are compared
    with group 1's saved outputs (`results/group1_consistency.json`); reported, never used for a decision.
18. **Smoke test** before the long stages: the test path (units, analysis, bootstrap, report) on the 2 shortest test
    videos (clean, gaussian_noise_s5); outputs deleted, nothing chosen from them.
19. **Hardware:** GPU 1 only (user, 2026-12-09), 8 frame-decoding workers; container `tve25csai03_ours_tta3`.

## Files

`code/c3.py` (rows, paths, schedule), `code/engine3.py` (mixing), `code/runner4.py` (packed runner),
`code/tests3.py` (unit tests), `code/driver4.py` (stages), `code/report3.py` (analysis, FINAL_REPORT.md),
`code/run4.sh` (container entry), `code/g1_table.py` (group-1 table, step 0b). Reused unchanged from
`experiments/ours_tta2/code`: models, frames, alarm, labels, metrics, bootstrap, Backbone; they are part of the code hash.
