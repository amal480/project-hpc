# Project history: what was done, in order, and what came out

Test-time adaptation (TTA) that runs online, in real time and with little compute. THUMOS'14 online action
detection is the application. Dates are from git and the report headers. Each experiment's own report has
the details.

## 0. Setup (2026-11-26 to 11-27)

| # | Step | Outcome |
|---|---|---|
| 0.1 | `laptop_baseline/`: old laptop code and results, brought over | Kept as a reference only. |
| 0.2 | DGX environment fixed: image `nvcr.io/nvidia/pytorch:25.04-py3` plus a venv | Every later result uses this setup. |
| 0.3 | `features/`: SPEC feature extraction (clean video plus corruptions at levels 3 and 5) and checks 1–5 | Checks passed. The heads from check 3 became the first source heads. |
| 0.4 | `head_tta/`: head-level TTA baselines on stored features (NoAdapt, LAME, TENT, EATA, EATA-C) | Put on hold until a source model was chosen. EATA bug found: its redundancy threshold was 0.5, but the paper uses 0.05. |

## 1. Source model (2026-11-30 to 12-03)

| # | Step | Outcome |
|---|---|---|
| 1.1 | `source_model/`: frozen K400, (a) BN-recalibrated, and (b) layer3–4 fine-tuned backbones, each with a GRU head; split of 20 held-out videos | Held-out mAP: frozen 53.0, (a) 55.2, (b) 55.0 (fresh GRU). The pre-registered rule picked (a); the project lead overrode it and chose (b). |
| 1.2 | `joint_source/`: joint backbone and head training with 4-fold cross-validation (150 training / 50 unseen videos per fold) | Out-of-fold mAP: phase H only 46.80, joint with L = 1e-5 54.02, joint with L = 1e-4 **55.09**, so the recipe is joint with L = 1e-4. Final models score 58.10 ± 0.57 on clean test (reference only). |
| 1.3 | `headonly_2x2/`: features × head recipe, to explain the scores (nothing chosen from it) | The old recipe beats the new one by about 3–4 mAP. BN recalibration has almost no effect (50.4 vs 50.4). |
| 1.4 | `extract_new/`: the final source model plus the 4 fold models, all 25 test conditions and clean validation | NoAdapt on test: **57.35 clean, 24.63 mean at level 3, 13.61 mean at level 5**. All checks passed. |

## 2. Our TTA method, versions 1 to 4 (2026-12-04 to 12-11)

The same rules apply to every version:
- nothing is chosen on test videos or corrupted data;
- the settings are frozen (with a SHA hash) before any run;
- the clean check uses the 4 fold models, each on its 50 unseen clean validation videos, and a row passes if it loses at most 0.5 mAP against NoAdapt (NoAdapt mean = 54.95);
- the test set is 212 videos as persistent streams, clean plus 12 corruptions at level 5; the main number is the mean of the 12 corruptions.

| # | Experiment | What was tested | Clean check | Test result (mean of 12, level 5) |
|---|---|---|---|---|
| 2.1 | `ours_tta/` | First implementation of version 1: a shift alarm that turns episodic BN adaptation on and off, with revert | The run stopped at check 3 because the live-vs-saved tolerance was applied to TF32 against fp16. The code moved to ours_tta2. | — |
| 2.2 | `ours_tta2/` (12-07) | Version 1 ("Ours"), its ablations, AlwaysOn baselines, and BN-prior N=16 (Schneider et al.) | Ours 54.48 (−0.46, pass); BN-prior 55.11; AlwaysOn-EMA 5.43 and AlwaysOn-prior 20.60 (collapse). Alarm on for 1.42% of steps, 5.8 starts per hour. | NoAdapt 13.61, **Ours 13.62** (no clear gain), BN-prior **21.79**. Ours is 8.17 below BN-prior. |
| 2.3 | `ours_tta3/` (12-09) | Version 2: the alarm plus BN-prior-style mixing. Rows: V2, V2-average, V2-no-levels, and BN-prior + alarm boost | All normal rows passed. The forced-on running average with N=8 lost 3.63 (limit 2.0) and stopped the gate. **The user decided to run all 6 rows anyway**, with that row labelled as failed. | V2 19.80, V2-average 20.25, V2-no-levels 18.97, BN-prior 21.79, **Boost 22.66** (Boost beats BN-prior by +0.87 [+0.66, +1.14]). V2 is 1.99 below BN-prior. |
| 2.4 | `ours_tta4/` (12-10 to 12-11) | Redesign 2: (A) BN-prior with layer4 kept at source statistics, (B) Boost with layer4 at source, and (C) a causal ViTTA (SGD on BN-statistics alignment) | A and B passed. **C failed: 47.99 vs 54.95, so it was dropped** and not run on test. | A 20.60, B 21.47, both below BN-prior (−1.19 and −0.31) and below Boost (B −1.19). Keeping layer4 at source hurts. |
| 2.5 | `ours_tta5/` (12-11) | Alarm variants on top of Boost: Boost-ML (a multi-layer alarm over layers 1–3) and Smooth / Smooth-ML (N slides from 16 to 8 as the alarm rises). **Clean check only.** | All passed. BN-prior 55.11, Boost 55.09, Boost-ML 55.10, Smooth 55.10, Smooth-ML 55.11. ML alarm references for all folds; fold 0 matches the laptop exactly (p99 2.995 / 2.353 / 1.508, mild 1.140). The ML alarm cuts strong steps from 0.33% to 0.22%. | Not run, as specified. |
| 2.6 | `ours_tta6/` (12-14) | Development selection on held-out corruptions: speckle, Gaussian blur, spatter and saturate at level 5 (ImageNet-C, none of them in the test set). Validation videos only, 4 fold models × 50 unseen videos. Run on GPUs 6 and 7. Rule frozen first: a row replaces Boost only if its 95% bootstrap CI lower bound is > 0. | Same 6 rows as ours_tta5 (all passed there). 12 of 12 checks passed. | Dev mean mAP: NoAdapt 11.85, BN-prior 18.51, Boost 19.65, Boost-ML 19.70 (+0.05, CI [−0.11, +0.16]), Smooth 19.83 (+0.18, CI [+0.06, +0.31]), **Smooth-ML 20.01 (+0.36, CI [+0.14, +0.52])**. **Rule outcome: Smooth-ML replaces Boost.** The gain comes mostly from Gaussian blur. Latency p50 about 30 ms. No test run. |
| 2.7 | `ours_tta7/` (12-14) | Confirmation run of Smooth-ML on the test set: source model, 212 videos, clean plus 12 corruptions at level 5, GPUs 6 and 7. NoAdapt, BN-prior and Boost reused from ours_tta3 behind a bitwise guard. | Not repeated (passed in ours_tta5). The source model's multi-layer alarm reference was computed on clean validation videos; all its checks passed. The guard passed on all 13 conditions. | **Smooth-ML 22.77**, Boost 22.66, BN-prior 21.79, NoAdapt 13.61. Smooth-ML − Boost **+0.11 [+0.07, +0.16]**; Smooth-ML − BN-prior +0.99 [+0.76, +1.25]. The gain over Boost comes almost only from contrast (+1.04) and defocus blur (+0.37). Clean 57.59, same as Boost. |
| 2.8 | `upper_bound/` (12-18) **[reference, uses labels; not a TTA method]** | Two reference models trained with labels from the source model (source recipe, 200 validation videos, GPUs 7 and 5). A = oracle (knows the corruption types): clean + the 11 per-frame test types. B = held-out augmentation: clean + the 4 ours_tta6 dev types. Test evaluation as NoAdapt. | Clean validation sanity passed (drops 1.96 and 1.21, limit 5). Source row bitwise equal to ours_tta3 on all 13 conditions. | Mean of 12: **A 49.27 (76.0% of the gap)**, **B 38.62 (52.4%)**, against Smooth-ML 22.77 (20.9%) and NoAdapt 13.61. A − Smooth-ML +26.49 [+23.37, +28.64]. Clean: A 55.58 and B 56.07, against 57.33. B fails on rain (27.1) and contrast (10.4). Nothing in our method is chosen from these numbers. |

## 3. Where it stands (2026-12-19)

- **Our method:** Smooth-ML, chosen in ours_tta6 on held-out corruptions, then confirmed on test in ours_tta7.
- **Best test-time adaptation row on test:** Smooth-ML, at 22.77 mean on level 5 (20.9% of the clean–corrupted gap). Boost has
  22.66, BN-prior N=16 has 21.79 and NoAdapt has 13.61.
- **Size of the gain over Boost:** +0.11 mAP, 95% CI [+0.07, +0.16]. It is consistent but small.
- **How much is recoverable (upper_bound; references that use labels, not TTA methods):**
  - Training with labels on the test corruption types recovers 76% of the gap (49.27).
  - Training on 4 other corruptions recovers 52% (38.62).
  - So the network can recover far more than the roughly 21% that statistics-only adaptation reaches. Most of the
    remaining gap is open to methods that change more than BN statistics.
- **What did not work:**
  - switching adaptation on and off with the alarm alone (v1);
  - alarm-gated mixing that uses the source when the alarm is off (V2);
  - keeping layer4 at source (A, B);
  - gradient-based causal ViTTA, which failed the clean check.
- **Next step:** none started.
