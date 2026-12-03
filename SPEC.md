# Feature extraction spec

Fixed for the whole project. Change only by editing this file, and re-extract if anything below changes.
Scope: test-time adaptation (TTA) for online action detection, following the video action
recognition TTA setup of ViTTA (Lin et al., CVPR 2023).

## 1. Data

| Item | Choice |
|---|---|
| Dataset | THUMOS'14, 20 action classes + background |
| Validation split | 200 annotated validation videos: train the GRU head (clean), tune TTA hyper-parameters (corrupted) |
| Test split | 212 of 213 annotated test videos (`video_test_0001292` unavailable; it has only Ambiguous labels) |
| Location on DGX | `~/tta/data/videos/{validation,test}/*.mp4`, annotations in `~/tta/data/annotations/` |

## 2. Frame grid

| Item | Choice | Source |
|---|---|---|
| Frame rate | Resample every video to exactly **24 fps** with ffmpeg (`-vf fps=24`), not `cv2.VideoCapture`, so the grid does not depend on the OpenCV version | LSTR, MiniROAD, TLS-RWKV, MAT |
| Chunk | **6 frames = 0.25 s = one decision step** (4 Hz) | same |
| Steps per video | `T = floor(number of 24 fps frames / 6)`; an incomplete last chunk is dropped |  |
| Frames used per step | **both**: `centre` = index 3 of 6 (+0.125 s, as in LSTR) and `last` = index 5 of 6 (freshest). Both are inside the step, so both are causal. | LSTR (centre) |

## 3. Backbone

| Item | Choice |
|---|---|
| Model | MMAction2 TSN ResNet-50, Kinetics-400, RGB (`tsn_r50_320p_1x1x3_100e_kinetics400_rgb_20200702-cc665e2a.pth`, at `~/tta/data/weights/tsn_r50_k400.pth`), frozen, eval mode |
| Input | RGB only (no optical flow: it dominates latency and breaks the 250 ms deadline) |
| Preprocessing | MMAction2 test pipeline: resize short side to 256, centre crop 224, ImageNet mean/std |
| Source model (2026-11-30) | Being redefined by `~/tta/train.md`: (a) K400 backbone with BN statistics recalibrated on clean THUMOS, or (b) (a) with layer3–4 fine-tuned on clean THUMOS, chosen by its pre-registered rule. All features in §6 and results in §8 so far use the frozen K400 backbone above. Held-out split: `~/tta/splits/heldout20.txt` (all 20 classes) from now on; results with the old `RandomState(0)` split are labelled "K400, old split". |

## 4. Corruptions

| Item | Choice | Source |
|---|---|---|
| Types (12) | Gaussian noise, shot noise, impulse noise, salt noise, pepper noise, defocus blur, motion blur, zoom blur, rain, contrast, JPEG, H.265 ABR | ViTTA (CVPR 2023); same list in Zeng et al. (TCSVT 2025) |
| Severity | **Both levels 3 and 5, both in the main results table.** Level 5 is the standard, for comparison with ViTTA and EATA-C; level 3 is the realistic setting. (Decided 2026-11-27, after check 4.) | ViTTA; EATA-C |
| Implementation | Parameters copied from the two codebases ViTTA cites (table below). ViTTA itself publishes only the corrupted videos (level 5), not code or parameters. | ViTTA §4.1.2 |
| Where applied | **Every frame.** Per-frame corruptions are applied **after** resize (short side 256) and centre crop (224), as in Yi et al. (`create_mini_kinetics_c.py`: `Resize(256)`, `CenterCrop(224)`, then the corruption). H.265 is applied by re-encoding the **original video file** with ffmpeg, before frame extraction, as in Yi et al. | Yi et al. code |
| Randomness | Fixed seed per (video, corruption, severity), e.g. `crc32(f"{video}|{corruption}|{severity}")`, so every run and machine gives identical corrupted frames | ImageNet-C ships fixed files |
| Splits | **Test:** all 12 types at levels 3 and 5 (final results). **Validation:** only the 7 tuning types at levels 3 and 5 (hyper-parameter tuning). Hyper-parameters are tuned on validation only, never on test. |  |
| Use of the 12 | Tuning and ablations use a 7-type subset, one per family: **Gaussian noise, defocus blur, motion blur, rain, contrast, JPEG, H.265 ABR** (validation videos). **Final tables report all 12** on test, plus their mean. | ViTTA; Zeng et al. (TCSVT 2025) report all 12 |
| Public data | No public corrupted THUMOS'14 exists for this setting: ViTTA and Yi et al. release only UCF101 / Kinetics / SSv2; THUMOS14-C (Zeng et al., CVPR 2024) releases code only and corrupts 1/5/10% of frames, not every frame. We generate our own with the same parameters, as each of those papers did for its datasets. | checked 2026-11-26 |

### Evaluation protocol (fixed 2026-11-27)

- **One set of hyper-parameters for both levels.** TTA hyper-parameters are tuned once on validation
  (the 7 tuning types, levels 3 and 5 pooled), and the same values are used for both test levels.
  No per-level tuning.
- **Nothing excluded.** Tables report all 12 corruptions and the mean of 12, at both levels. Per-family
  means (noise: Gaussian, shot, impulse, salt, pepper; blur: defocus, motion, zoom; weather + digital:
  rain, contrast; compression: JPEG, H.265 ABR) may be added alongside, not instead.

### Corruption parameters (levels 3 and 5)

Sources: **Yi** = `Newbeeyoung/Video-Corruption-Robustness/create_mini_ssv2_c.py` (Yi et al., NeurIPS 2021);
**Schiappa** = `Maddy12/ActionRecognitionRobustnessEval/core/video_perturb.py` (Schiappa et al., CVPR 2023).
Schiappa's per-frame values are the ImageNet-C values.

| Corruption | Source | Formula | Level 3 | Level 5 |
|---|---|---|---|---|
| Gaussian noise | Schiappa | `clip(x + N(0, c))`, x in [0,1] | c = 0.18 | c = 0.38 |
| Shot noise | Schiappa | `clip(Poisson(x*c)/c)` | c = 50 | c = 15 |
| Impulse noise | Schiappa | `skimage.util.random_noise(x, mode='s&p', amount=c)` | c = 0.09 | c = 0.27 |
| Salt noise | **not in either codebase**; same amounts as impulse with `mode='salt'` (our choice, state it in the paper) | | c = 0.09 | c = 0.27 |
| Pepper noise | **not in either codebase**; same amounts as impulse with `mode='pepper'` (our choice) | | c = 0.09 | c = 0.27 |
| Defocus blur | Schiappa | disk kernel (radius, alias blur), `cv2.filter2D` per channel | (6, 0.5) | (10, 0.5) |
| Motion blur | Schiappa (ImageNet-C, ImageMagick/Wand) | `motion_blur(radius, sigma, angle ~ U(-45, 45))` per frame | (15, 8) | (20, 15) |
| Zoom blur | Schiappa | mean of zoomed copies, factors | `arange(1, 1.21, 0.02)` | `arange(1, 1.31, 0.03)` |
| Rain | Yi | lines: count = area // n, length L, slant ~ U(-10, 10) per frame, 3x3 blur, darken d | n = 770, L = 60, d = 0.7 | n = 400, L = 80, d = 0.5 |
| Contrast | Yi | `clip((x - mean)*c + mean)` | c = 0.3 | c = 0.1 |
| JPEG | Schiappa | PIL JPEG quality | q = 15 | q = 7 |
| H.265 ABR | Yi | ffmpeg `libx265`, `-b:v = -maxrate = -bufsize = original bitrate / c` | c = 8 | c = 32 |

Notes:
- Shot noise differs between the two codebases: Yi uses `[60, 25, 12, 5, 3]` (ImageNet-C), Schiappa a milder
  `[250, 100, 50, 30, 15]` (`core/video_perturb.py:465-471`). We use **Schiappa's**: ViTTA's source-only
  results (shot noise keeps 75-81% of clean accuracy, far milder than Gaussian noise) match Schiappa's values,
  not Yi's. Changed 2026-11-27; the first extraction used Yi's values (level 3: 9.2 mAP, level 5: 2.2 mAP,
  about as harsh as Gaussian noise). Those features were deleted on 2026-11-30 to free space (their check 4
  results are kept under "superseded" in `experiments/features/results/check_map_*.json`).
- Motion blur differs too: Yi's `motion_blur` is a temporal average of +/-c neighbouring frames
  (c = 7 at level 3, 11 at level 5); Schiappa's is ImageNet-C camera-shake blur per frame. ViTTA describes it as
  camera shake, so we use Schiappa's. ImageMagick (Wand) is not in the Docker image and cannot be installed
  without root; use a numpy re-implementation of the ImageNet-C motion-blur kernel and verify it on a few frames
  against Wand output (e.g. on the laptop).
- All random draws (noise, rain lines and slant, motion-blur angle) use the fixed seed below.
- For reference, the old laptop features used Gaussian std 0.18 and JPEG 15 (= level 3) and defocus radius 4 (= level 2).
- **Calibration against ViTTA's released UCF101-C (level 5), 2026-11-27.** The method was first validated on
  two corruptions whose parameters are known (Gaussian noise 0.38, impulse noise 0.27), and both were recovered.
  - Shot noise: ViTTA matches Schiappa's c = 15 exactly; Yi's c = 3 is far too strong.
  - Salt / pepper noise: ViTTA's recipe could not be recovered. Ours are about 20% (salt) and about 35%
    (pepper) weaker than ViTTA's. This is our choice; state it in the paper.
  - Pipeline: ViTTA corrupts at native resolution before resizing and re-encodes with OpenCV `mp4v`. We follow
    Yi et al. instead (corrupt after resize + crop, no re-encode).

Conditions per video: test `clean` + 12 types x 2 levels = **25**; validation `clean` + 7 types x 2 levels = **15**.
Condition names: `clean`, `<type>_s3`, `<type>_s5` (e.g. `gaussian_noise_s5`, `h265_abr_s3`).

## 5. What is saved per step

| Output | Frames | Shape per video | Purpose |
|---|---|---|---|
| `feat_last` | last | `[T, 2048]` float16 | Detector input (main) |
| `feat_centre` | centre | `[T, 2048]` float16 | Detector input (LSTR-standard comparison) |
| `stats_last` | last | `[T, 1536]` float16: per-channel spatial mean and std after layer1 (256 + 256) and layer2 (512 + 512) | Shift alarm (early layers detect corruption; final feature does not) |

Statistics come from the **same forward pass** as `feat_last`, as a real-time system would compute them.
Late-layer statistics are not saved: adaptation inside the backbone (ViTTA, BN-adapt, TENT, EATA) must
run the backbone live on the video anyway, so it does not use stored features.

## 6. Output layout and size

```
~/tta/data/features/
  feat_last/<condition>/<video>.npy
  feat_centre/<condition>/<video>.npy
  stats_last/<condition>/<video>.npy
  meta.json        # this spec's version, image digest, package versions, corruption parameters, seeds
```

Steps: 167,028 (validation) + 183,629 (test). Step-conditions: 167,028 x 15 + 183,629 x 25 = 7,096,145.
**Measured (2026-12-03):** 167,037 validation and 183,643 test steps (the counts above were an estimate made before extraction).
Estimated size (float16): `feat_last` 7,096,145 x 2048 x 2 B = **29 GB**, `feat_centre` **29 GB**,
`stats_last` 7,096,145 x 1536 x 2 B = **22 GB**, total **about 80 GB**. Check `df -h ~` and get approval before starting.

## 7. Environment

- Docker image `nvcr.io/nvidia/pytorch:25.04-py3` only (see `~/tta/CLAUDE.md`), venv `~/tta/.venv`.
- ffmpeg (and any extra packages, e.g. for the Yi et al. corruptions) installed in the venv or a
  user-level static binary, pinned in `requirements.txt`.
- One GPU, chosen with `nvidia-smi`; DataLoader `num_workers` 8 or fewer.
- The run is resumable: finished `<video>.npy` files are skipped.

## 8. Checks before using the features

1. **Step counts:** for every test video, `T` matches `lengths.json` from the old laptop features
   (small differences can come from the ffmpeg resampling; list any mismatches).
2. **Same backbone output:** on 3 clean test videos, cosine similarity between new and old
   `feat_last` is close to 1.0 (old features: `data/features/resnet50_k400_24fps_last/clean`).
3. **Clean mAP:** train the GRU head (3 seeds) on new clean validation `feat_last` and evaluate on clean
   test. Expect about **51.8** (old last-frame result) and about **50.2** for `feat_centre`.
4. **Corrupted mAP:** no-adaptation mAP for each corruption at levels 3 and 5. If level 5 is near 0 for
   most types, use level 3 as the main setting.
5. **Determinism:** re-run one corrupted video; the output must be bit-identical.

### Results of checks 3 and 4 (2026-11-27, final, with Schiappa shot noise) — K400, old split

**K400, old split:** frozen K400 backbone, held-out split `splits/old_heldout20_randomstate0.txt` (covers 15 of
20 classes). Superseded as the reference by the new-split K400 numbers of `train.md` Step 0
(`experiments/source_model/results/`).

GRU head trained on clean validation features (`experiments/features/check_map.py`, which reuses
`common/train_eval.py`, an unchanged copy of the laptop `train_eval.py`), mean of 3 seeds, 212 test videos,
no adaptation. Full numbers: `experiments/features/results/check_map_{feat_last,feat_centre}.json`.

**Check 3 (clean mAP):** `feat_last` **51.6 ± 1.7** (old 51.8), `feat_centre` **51.5 ± 0.9** (old 50.2). Pass.

**Check 4 (corrupted mAP, no adaptation):**

| Corruption | `feat_last` L3 | `feat_last` L5 | `feat_centre` L3 | `feat_centre` L5 |
|---|---|---|---|---|
| Gaussian noise | 9.7 | 2.3 | 11.4 | 2.6 |
| Shot noise | 24.2 | 11.1 | 27.1 | 13.1 |
| Impulse noise | 9.2 | 2.1 | 10.1 | 2.3 |
| Salt noise | 10.1 | 3.4 | 10.8 | 3.1 |
| Pepper noise | 14.6 | 4.1 | 16.1 | 4.3 |
| Defocus blur | 33.9 | 17.4 | 34.4 | 18.3 |
| Motion blur | 33.9 | 18.1 | 34.1 | 18.2 |
| Zoom blur | 33.5 | 22.9 | 34.8 | 24.9 |
| Rain | 36.9 | 24.4 | 38.6 | 26.7 |
| Contrast | 43.1 | 17.5 | 44.0 | 19.1 |
| JPEG | 42.7 | 21.8 | 42.9 | 22.6 |
| H.265 ABR | 51.3 | 49.8 | 51.5 | 49.8 |
| **Mean of 12** | **28.6** | **16.2** | **29.6** | **17.1** |

Level 5 is not near 0 for most types (only the noise family is below 5 mAP), so both levels are kept (section 4).
Motion blur is still to be verified against Wand (see `~/tta/CLAUDE.md`); if it changes, these two rows will change.
