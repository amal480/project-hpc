# ours_tta6: held-out corruption development (design)

Written 2026-12-14, before any run. Settings are in `results/frozen_config.json` (SHA-256 in `frozen_config.json.sha256`).
The driver refuses to run if the code, a model, an alarm reference or the rows change after freezing.

## Goal

Choose between Boost (BN-prior + alarm boost, from ours_tta3) and the three ours_tta5 rows (Boost-ML, Smooth, Smooth-ML),
using corruptions that are not in the test set, applied to validation videos only. No test video and no test
corruption is used. After the report the job stops.

## Data

- **Models and videos:** the 4 fold models. Each runs only on its 50 unseen validation videos (`fold_membership.json`), as in
  the ours_tta5 clean check.
- **Development corruptions:** speckle noise, Gaussian blur, spatter and saturate, at level 5 only.
  - Checked: none of them is among the 12 test corruptions (gaussian/shot/impulse/salt/pepper noise, defocus/motion/zoom
    blur, rain, contrast, jpeg, h265_abr). The driver checks this again, and `devcorr.apply` refuses a test corruption.
- **Implementation:** the ImageNet-C reference functions (Hendrycks & Dietterich), copied from
  `reference_src/hendrycks_make_imagenet_c.py` (hendrycks/robustness, `ImageNet-C/create_c/make_imagenet_c.py`, sha256
  `3868a670…`).
  - The 12 test corruptions are ImageNet-C functions too (through the copies in Schiappa et al. / Yi et al.), so the same
    library is used.
  - Changes, as in `features/corruptions.py`: the global `np.random` calls are replaced by a per-frame `RandomState`, and
    skimage's removed `multichannel=True` is written as `channel_axis=-1`.
- **Level-5 parameters:**

  | Corruption | Parameter |
  |---|---|
  | speckle noise | scale 0.6 |
  | Gaussian blur | sigma 6 |
  | spatter | (0.67, 0.4, 1, 0.65, 1.5, 1), the "mud" branch |
  | saturate | (20, 0.2), identical to Yi's copy |

- **Pipeline:** identical to the test corruptions.
  1. ffmpeg decode on the exact 24 fps grid.
  2. Resize(256) and CenterCrop(224).
  3. Corrupt the last frame of each 6-frame step, with the seed `corruptions.frame_seed(video, name, 5, frame)`: a fixed
     base seed per (video, corruption, level) and a stream per frame index.
  4. Convert to uint8 by truncation.
  - Every step of every video is corrupted (persistent stream).
  - Frames are made on the fly by at most 8 workers. They are written temporarily to `out/frames/` (at most 30 GB at
    once) and deleted after each video, as in the earlier runs.

## Rows (frozen from ours_tta5, unchanged)

- **The 6 rows:** NoAdapt, BN-prior N=16, Boost, Boost-ML, Smooth and Smooth-ML.
- **Code:** `c5.ROWS`, `alarm5` and `runner6` are imported unchanged from `experiments/ours_tta5/code`.
- **Alarm references and thresholds:**
  - the layer1 alarm reference of group 1 / ours_tta3;
  - the multi-layer reference of ours_tta5 (`ours_tta5/out/alarm_reference_ml.npz`).

  Both were computed on clean training videos. They are not recomputed or adjusted; their SHA-256 hashes are frozen.
- **Processing:** strict float32 with TF32 off; episodic, so every video starts from the source statistics.

## Selection rule (fixed before any run)

1. **Score per row:** each fold's mAP on its 50 videos for each development corruption, then the mean over the 4 folds and
   the 4 corruptions.
2. **Gain vs Boost:** score(row) − score(Boost).
3. **Bootstrap:** a paired bootstrap over videos.
   - Resample the 200 (fold, video) pairs with replacement: 10,000 draws, `numpy.random.RandomState(0).multinomial`.
   - The same draws are used for every row and every corruption.
   - In each draw, each fold's mAP is recomputed on its resampled videos (repeats weighted), then the mean score as in step 1.
4. **Interval:** the 95% percentile interval of the gain.
5. **Decision:** a new row (Boost-ML, Smooth or Smooth-ML) replaces Boost only if the lower bound of its 95% CI for the gain
   over Boost is above 0.
   - If more than one qualifies, the one with the largest mean gain (the gain on the actual videos) wins.
   - Otherwise Boost stays.
   - No other criteria; the outcome is reported exactly.

## Checks before the full run

- The development corruptions are not test corruptions.
- On the shortest fold0 unseen video, corrupted frames are:
  - valid uint8 with the same shape as clean;
  - different from clean;
  - identical when made twice.
- One example PNG per corruption (and clean) is saved in `results/examples/`.
- The same video run twice (spatter, all 6 rows, frames made again in between) gives identical probabilities and alarm
  outputs.
- NoAdapt on clean equals ours_tta5's NoAdapt bitwise: the 2 shortest unseen videos of each fold model. The other rows'
  largest difference is also reported.
- The bootstrap mAP with unit weights equals the scikit-learn mAP (within 1e-4).
- **Smoke test:** fold0, the 2 shortest unseen videos, each corruption. The total time is estimated as the sum over the 16
  units of max(GPU time, frame-preparation time with 8 workers) × 1.2, plus 0.5 h.
  - GPU time comes from the measured step time at 240 lanes and the measured source pass, with the actual slot plans.
  - If the estimate is above 12 h, the job stops and reports the estimate.

## Report

- **Results:** per development corruption and the mean: mAP, accuracy, class-balanced accuracy and predicted-background %
  for all 6 rows (mean of the 4 folds; per fold in REPORT.md).
- **Recovery:** row − NoAdapt per corruption.
- **Selection:** the gain vs Boost with its 95% CI, and the rule's outcome.
- **Alarm coverage per corruption:**
  - mild and strong shares for Boost and Boost-ML;
  - mean N (and the shares with 8 < N < 16 and with N = 8) for Smooth and Smooth-ML.
- **Latency:** p50/p95 per row.
  - Measured with batch 1 on the fold0 model, 1,000 steps of spatter frames from a validation video, with the alarm
    computation included.
  - Decoding and corruption are not included.
- **Flag:** a corruption on which NoAdapt drops less than 3 mAP below clean is flagged but not dropped. Clean is ours_tta5's
  NoAdapt, with the same models and videos.

## Open choices (made here, before any run)

1. **Speckle noise follows the ImageNet-C original (0.6 at level 5), not Schiappa's milder copy (0.35).**
   - The spec asks for the same library's functions.
   - Gaussian blur and spatter exist only in ImageNet-C.
   - So all four come from one source.
2. **Random corruptions (speckle, spatter) draw a new pattern every frame,** from the per-frame seed, as the random test
   corruptions do (noise, rain).
3. **The saved-feature NoAdapt guard of earlier runs is replaced by the clean NoAdapt equality check.** Saved features exist
   only for clean video.
4. **Units run one (fold model, corruption) pair at a time.** There are 16 units, ordered corruption-major.

## Amendment 1 (2026-12-14): two GPUs

- **When:** written after the first launch's checks (12 of 12 passed) and its smoke test (8.6 h estimate). The first
  development unit was stopped after about 10 minutes, and no development result existed.
- **Change:** the user decided to use GPUs 6 and 7.
  - Shard a (GPU 6) runs the checks, the smoke test, and the fold0 and fold1 units.
  - Shard b (GPU 7) waits for shard a's checks and smoke test, then runs the fold2 and fold3 units.
  - Each shard has its own temporary frame folder.
  - The shard that finishes last does the analysis, the latency measurement and the report.
- **Unchanged:** no setting, row, threshold, corruption or rule. The unit outputs do not depend on which GPU runs them.
- **Why the checks rerun:** the code hash changed, so the checks and the smoke test run again under the new hash.
- **Records:** the first freeze is kept as `results/frozen_config_v1.json` (SHA-256 `e7e3548f…`) and its log as
  `out/logs/run_v1.log`.
