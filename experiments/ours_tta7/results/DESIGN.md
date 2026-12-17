# ours_tta7: test run of Smooth-ML (design)

Written 2026-12-14, before any test unit. Settings are in `results/frozen_config.json` (SHA-256 in `frozen_config.json.sha256`).

## Purpose

This is a confirmation run, not a choice. ours_tta6 chose Smooth-ML on held-out corruptions and validation videos only
(+0.36 mAP over Boost, 95% CI [+0.14, +0.52]). Smooth-ML is our method whatever its test score. Nothing is tuned, changed
or re-run because of a test result.

## Row (ours_tta5's Smooth-ML, unchanged)

- **Schedule:** N_t = 16 − 8 · clip((r − mild) / (strong − mild), 0, 1).
  - r = max over layers 1–3 of d_l / p99_l.
  - The score after step t−1 is used once t−1 ≥ 8. N = 16 at step 8. Source statistics before step 8.
- **Mixing:** BN-prior mixing of the current frame's moments in all BN layers (ours_tta3's engine3).
- **Code reused unchanged:** `c5.ROWS["smooth_ml"]`, `alarm5` and `runner6`. The driver checks that the row equals ours_tta5's
  frozen row.

## Stage 1: the source model's multi-layer alarm reference

- **Formulas:** ours_tta5's `alarm5.compute_reference`.
  - That function is written for the 4 fold models: 150 training videos each, with ours_tta5's output path.
  - So `ref7.reference_from_g` repeats its loop for the source model with the source model's own training videos (all 200
    validation videos, clean frames).
  - Every formula is copied unchanged: per-layer mu and var (var floored at 1% of its median), p99 over steps t ≥ 8,
    mild = p99 of r, strong = 2 × mild.
- **Proof that the copy is exact:** the same code recomputes fold0's reference from fold0's 150 training videos. It must equal
  ours_tta5's saved fold0 reference bitwise, or the job stops.
- **Check:** the source layer-1 p99 must equal group 1's layer-1 threshold for the source model (2.9015…) within a relative
  difference of 1e-6, or the job stops.
- **Data:** no test video and no corrupted data. The reference file's SHA-256 is recorded and frozen.

## Test units

- **Data:** the source model on all 212 test videos; 13 conditions (clean and the 12 corruptions at level 5); persistent
  streams; the same frames and frame-preparation code as ours_tta3.
- **Runner call:** ours_tta5's runner call is used exactly: `runner6.run_unit` with ours_tta5's 5 rows (BN-prior N=16,
  Boost, Boost-ML, Smooth, Smooth-ML) and the runner's default slots (48 for 212 videos, 240 lanes), as `driver6.run`.
  - **Why the 5-row call:** a pre-freeze unit test showed that Smooth-ML run alone (1 row, 48 lanes) is not bitwise equal to
    ours_tta5's runner. It differs by up to 2e-6 in probability; NoAdapt and the alarm are equal. The GPU picks other
    convolution kernels for another batch size. The 5-row call is bitwise equal by construction, and a unit test checks it.
  - **Reported:** only Smooth-ML is reported as a new row. Boost-ML and Smooth are computed only to keep the lane layout;
    they are never analysed or reported.
- **Reused rows:** NoAdapt, BN-prior N=16 and Boost come from ours_tta3's units (`g1v2_persistent_s5__<condition>`), as
  specified. The SHA-256 of each reused file is frozen.
  - BN-prior and Boost are also recomputed live here. Their live-vs-saved difference is recorded (information only; not part
    of the guard).
- **Guard, per unit:** this job's live NoAdapt probabilities and layer-1 alarm (score d and level) must be bitwise equal to
  ours_tta3's saved ones, for the same videos and step counts.
  - Otherwise the job stops, because reuse would be invalid.
  - The saved-feature NoAdapt guard of earlier runs (0.1 mAP) also stays on.
- **Slots:** the runner's default: 48 slots × 5 rows = 240 lanes, the same as ours_tta3 and ours_tta5. Lanes never share
  statistics, but packing does change the batch size, so results agree with another packing only to about 1e-6. The job
  therefore keeps ours_tta5's exact call.
- **Precision:** strict float32 with TF32 off.
- **Resuming:** finished units (DONE.json, hash-checked) are kept, and a crash is retried twice.

## Unit tests and smoke test (before any test unit)

- **Unit tests:** on group 1's synthetic videos with the real source model.
  - This job's runner call must be bitwise equal to ours_tta5's runner call: Smooth-ML, every row, NoAdapt and the alarm,
    on noisy and clean synthetic videos.
  - The run configuration must be ours_tta5's 5 rows with 48 slots for 212 videos.
  - Recorded as information: Smooth-ML alone (48 lanes) against the 5-row runner (max differences).
- **Smoke test:** the whole path (unit, analysis, report) on the 2 shortest validation videos, clean only.
  - The reused rows do not exist for validation videos, so in the smoke analysis they are stand-ins (copies of NoAdapt), only
    to run the code.
  - Its outputs are deleted, and nothing is chosen from it.
- **Time estimate:** per condition, the larger of two numbers, summed per shard; the total is the slower shard plus 0.3 h.
  - (a) The GPU time: step time measured at 240 lanes × the 48-slot plan's length, plus the source pass per frame.
  - (b) ours_tta3's measured unit time. It used the same frames, frame-preparation code and lane count, so it is the
    expected time.
  - If the estimate is above 24 h, the job stops before any test unit.

## GPUs

GPUs 6 and 7 (the user's decision):

| Shard | GPU | Conditions | Also runs |
|---|---|---|---|
| a | 6 | clean, gaussian_noise, rain, shot_noise, contrast, h265_abr, salt_noise | the unit tests and the smoke test |
| b | 7 | defocus_blur, jpeg, motion_blur, impulse_noise, zoom_blur, pepper_noise | – |

The two slowest corruptions in ours_tta3 (h265 and zoom blur) are on different shards. The shard that finishes last does the
analysis and the report.

## Analysis (ours_tta3's report3 procedure)

- **Scoring:** `score` (scikit-learn AP; ambiguous steps ignored) for NoAdapt, BN-prior, Boost and Smooth-ML on every
  condition.
- **Gap recovered:** (row − NoAdapt) / (NoAdapt clean − NoAdapt), the mean of the 12 corruptions.
- **Paired video bootstrap:** report3's construction.
  - W = one row of ones, then `RandomState(0).multinomial(212, uniform, 1000)`.
  - mAP via `boot_map`; 95% interval from the 2.5 and 97.5 percentiles.
  - Comparisons: Smooth-ML − Boost and Smooth-ML − BN-prior (Smooth-ML − NoAdapt is added for clean). Each is reported for the
    mean of 12, for each corruption, and for clean.
  - `report3.analyse` itself cannot be called, because it requires ours_tta3's six rows in one unit. Its steps are repeated
    with the same functions, seed and percentiles.
- **Consistency:** the reused rows' mAPs must equal ours_tta3's own saved analysis (`test_g1v2_persistent_s5.json`).
- **Other metrics:** accuracy, class-balanced accuracy and predicted-background %, per condition and the mean.
- **Alarm coverage of Smooth-ML:** mean N, % of steps with 8 < N < 16, % with N = 8; Boost's layer-1 levels for comparison.
- **Latency:** quoted from ours_tta6, not re-measured.

## Open choices (made here, before any test unit)

1. **Stage 1** uses a copy of alarm5's reference loop for the source model. It is proven exact by reproducing ours_tta5's
   fold0 reference bitwise.
2. **ours_tta5's exact runner call:** 5 rows, default 48 slots, 240 lanes. This is needed for bitwise equality with
   ours_tta5's runner. Boost-ML and Smooth are computed but never analysed or reported.
3. **Two GPUs, with the condition split above.** Results do not depend on the GPU: the same A100 model, and the bitwise
   guard covers the shared parts.
4. **The bootstrap is report3's procedure repeated on the merged rows,** because report3.analyse needs all six ours_tta3 rows.
5. **Smoke-test stand-ins** for the reused rows (validation videos have no ours_tta3 outputs); smoke only.
