# upper_bound: reference models trained with labels (design)

Written 2026-12-18, before any run. Settings are in `results/frozen_config.json` (SHA-256 in `frozen_config.json.sha256`).
The driver refuses to run if the code or the source model changes.

## What this is

**A and B are reference models trained with labels. They are not test-time adaptation methods and are never presented as
ours.** Nothing in our method is chosen, tuned or changed because of their numbers. The question is how much of the
clean–corrupted gap this network can recover at all.

| Row | Trained on (labelled THUMOS'14 validation videos only) | Label |
|---|---|---|
| A | clean + the 11 per-frame test corruption types at level 5 (gaussian/shot/impulse/salt/pepper noise, defocus/motion/zoom blur, rain, contrast, jpeg) | **oracle (knows the corruption types)** |
| B | clean + the 4 ours_tta6 development corruptions at level 5 (speckle noise, Gaussian blur, spatter, saturate) | held-out augmentation |

- A uses the test corruption *types*, never test videos.
- H.265 is not in A's training, because it needs whole-video re-encoding. It is still evaluated.

## Training recipe (identical for A and B; the source recipe unchanged except for the corrupted frames)

- **Start:** the source model `joint_source/out/runs/final_s0` (backbone, head, `norm.npz`), not K400.
  - There is no phase H.
  - `norm.npz` (the head's feature normalisation) is kept unchanged.
- **Data:** all 200 validation videos, through the source recipe's JPEG-q95 frame cache (`data/frames_last/validation`).
- **Order:**
  1. BN recalibration of all layers on the training mix (`js.exact_bn`).
  2. `js.phase_j` unchanged: layer3–4 (BN in training mode) and the head; AdamW with head lr 1e-4 and weight decay 0.05,
     layer3–4 lr L = 1e-4 and weight decay 1e-4; 10% warm-up then cosine; J_ITERS 1500, J_BATCH 16, WIN 128, WARM 32,
     seed 0; bf16 autocast as the source recipe.
  3. The final BN pass on layer3–4 over the same mix (`js.exact_bn`, seed 1).
- **Checkpoint:** the final one. There is no early stopping and no tuning.
- **Precision:** training uses the source recipe's precision: PyTorch defaults (cuDNN TF32 allowed), with bf16 autocast in
  phase J. Evaluation is strict float32 with TF32 off.
- **Windows:** `js.make_plan` is unchanged, so the windows (videos, starts, crops, flips) are exactly the source run's.
  - Each window gets one condition, drawn uniformly from {clean} ∪ the model's corruptions with its own generator
    (`RandomState(seed + 3000)`), and kept for the whole window (persistent).
  - A unit test checks that the windows are unchanged.
- **Corruption:** on every frame of the window after the 224 crop (the same stage as the test corruptions), with the test
  code and seed scheme:
  - `corruptions.apply(x, video, cond, frame)` for A, and `devcorr.apply` for B;
  - frame = the 24 fps index of cache step t, 6t + 5;
  - level 5 only.
  - These are validation videos, so the frames differ from the test frames.
- **Loss logging:** the training loss is unchanged. Per-window losses are also recorded (by condition), so the clean-window
  loss can be compared with the source run's 0.0999 (last 100 iterations, all clean).
- **Workers:** 16 data workers per GPU (the user's choice).

## Open choices (decided here)

1. **BN recalibration share.** "Equal share" of clean and the model's corruptions:
   - Every training frame is used once with one condition. The frames are shuffled with `RandomState(seed + 4000)`, and
     condition = position mod (K + 1), so the shares differ by at most one frame.
   - Running every frame under every condition would take about 5 h per recalibration for A.
   - The same mixed frames are used for the final layer3–4 pass.
2. **Training frames come from the JPEG-q95 frame cache,** as in the source recipe, so the recipe stays identical. The test
   frames come from raw video, so the training corruptions sit on slightly different pixels than test-style frames. This is
   the source recipe's existing difference too.
3. **Corruption follows the crop and the flip,** on the final 224 × 224 window frame. For the random corruptions, the per-frame
   seed is the test scheme's, so a frame drawn in two windows under the same condition is corrupted identically.
4. **No phase H, and the source model's head normalisation is kept.** The spec says to start from the source model and run
   phase J unchanged.
5. **Frozen-part check, as in `js.run`:** the stem and layer1–2 weights must equal the source model's, and their BN
   statistics must equal the start-of-run recalibration.

## Checks before the test stage

- **Unit tests (CPU; already run before freezing, all pass):**
  - with clean only, the pipeline gives the source recipe's windows exactly (plan and frames);
  - with corruptions, the windows are unchanged;
  - corrupted training frames equal `corruptions.apply` / `devcorr.apply` on the same frame and seed, and differ from clean;
  - the BN mix shares are equal (within one frame).
- **Smoke test, per model:** 30 iterations on 4 videos, plus scoring of the source model and the smoke model on the 2
  shortest validation videos (evaluation path). The outputs are deleted, and nothing is chosen from them.
- **Clean validation sanity check:** the source model and the trained model on all 200 clean validation videos, through the
  evaluation path. These are the training videos, so this is not a fair held-out score. If the model's mAP falls more
  than 5 points below the source model's, stop and report.
- **Time estimate:** training, the sanity check, and the slower evaluation shard. If it is above 24 h, stop before training.

## Test stage (reference only)

- **Rows:** the source model, A and B, as NoAdapt only.
- **Data:** 212 test videos, clean + the 12 test corruptions at level 5, persistent streams.
- **Frame path:** ours_tta2's `frames.make` (unchanged; 16 workers instead of its cap of 8).
- **NoAdapt code:** the ours_tta7 runner's, unchanged in effect: `alarm5.source_ml` on chunks of 256 frames, `runner6.run_head`
  on the whole video, float16 probabilities, strict float32.
- **Guard:** the source row must be bitwise equal to ours_tta3's NoAdapt for every condition (their SHA-256 hashes are frozen),
  otherwise stop.
- **Split:**

  | Shard | GPU | Trains | Evaluates |
  |---|---|---|---|
  | a | 7 | A | clean, gaussian_noise, rain, shot_noise, contrast, h265, salt_noise |
  | b | 5 | B | defocus_blur, jpeg, motion_blur, impulse_noise, zoom_blur, pepper_noise |

  Each shard evaluates the source model, A and B on its conditions after both models pass their sanity checks. The shard
  that finishes last does the analysis.
- **Test labels:** `js.ALLOW_TEST` stays False until the test stage. Scoring uses ours_tta2's `score` / `labels`, as in
  ours_tta3 and ours_tta7.
- **Compared rows:** BN-prior and Boost (ours_tta3) and Smooth-ML (ours_tta7) are read from their saved test outputs, not re-run.
  Their mAPs must reproduce the saved results (consistency check).
- **Metrics:** mAP, accuracy, class-balanced accuracy and predicted-background % per condition and as the mean of 12.
- **Gap recovered:** (row − NoAdapt) / (clean NoAdapt − NoAdapt), with the source model's clean test mAP as clean NoAdapt.
- **Paired video bootstrap (ours_tta3's procedure):** 1,000 resamples, seed 0. Comparisons: A − Smooth-ML and B − Smooth-ML,
  plus B − NoAdapt to see whether B helps at all. Each is reported for the mean of 12, for each corruption, and for clean.
