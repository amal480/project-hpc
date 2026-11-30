# Plan: train the THUMOS source model (two-stage)

**For:** the Claude Code session on the DGX. **Date:** 2026-11-30 (revised the same day after review).

Experiment folder: `~/tta/experiments/source_model/` (code, `RESULTS.md`, `results/`, `logs/`; checkpoints in
`out/`, git-ignored). Shared inputs stay in `~/tta/data/`, the split files in `~/tta/splits/` (used by every
experiment). Feature extraction code is in `~/tta/experiments/features/`.

## Why this is needed

All current features come from the TSN ResNet-50 **K400 backbone, frozen**, with only the GRU head trained on THUMOS.
Test-time adaptation papers (ViTTA and others) start from a source model trained on the target dataset. With a frozen
K400 backbone, backbone BN adaptation would "adapt" even on clean THUMOS, because K400 statistics are already a shift.
So we build a THUMOS source model first, then re-run every experiment on it.

**One run, two checkpoints:**

| Checkpoint | What it is | Made in |
|---|---|---|
| **(a)** | K400 backbone with BN running statistics recalibrated on clean THUMOS, plus a GRU trained on its features | Stage 1 |
| **(b)** | (a) fine-tuned end to end: layer3–4 and the GRU, at a low learning rate | Stage 2 (warm-start from (a)) |

The choice between (a) and (b) follows the rule in **Decision rule** below. It was fixed before any results existed.

## Rules (shared server, as in your CLAUDE.md)

- Work only under `/raid/Colleges/cet/CS/mtech/tve25csai03`. Don't read or change other users' folders.
- Install only into our own venv or container. No `sudo`, no system changes, no `find /` or other machine-wide scans.
- Check `nvidia-smi` and use one free GPU (`--gpus '"device=N"'` or `CUDA_VISIBLE_DEVICES`). Never kill or renice other users' processes.
- **Ask me before:** any run longer than about 1 h, or using more than one GPU.
- **Disk:** about 10 GB in total is approved for this plan (frame cache 4.3 GB measured, `features_a` and `features_b` 2.5 GB each, checkpoints about 0.6 GB; raised from 9 GB on 2026-11-30).
  `/raid` had 4.4 TB free on 2026-11-30. Ask again if the total looks like going over 10 GB.
- Use the same Docker image and conventions as the feature extraction (`--user $(id -u):$(id -g) -e HOME=/workspace`, container names `tve25csai03_*`).
- Never commit `data/`, `out/`, `.venv/`, `experiments/features/reference_src/`, `*.npy`, `*.pt`, `*.zip` or anything with a password to the (private) repo github.com/amal480/project-hpc. Code and small JSON or Markdown results only.
- **The 212 test videos are never used for any choice** (epoch, learning rate, split, checkpoint (a) vs (b)). We report test mAP, but every decision uses the held-out set.
- **No corrupted data anywhere in this plan.** Training, held-out selection and every check use clean video only. Don't change `experiments/features/corruptions.py`.
- Follow `~/tta/SPEC.md` for the frame grid and preprocessing (24 fps via ffmpeg `-vf fps=24`, `T = floor(frames / 6)`, frame index 5 = last, short side 256, centre crop 224, ImageNet mean/std).
- **Training script:** heads are trained with `experiments/features/check_map.py`. It reuses `train_head` and
  `evaluate` from `common/train_eval.py` (same loss, hyper-parameters and seeds as SPEC check 3), with these options:
  - `--split-file`: the held-out list;
  - `--feat`: the features folder;
  - `--clean-only`: evaluate clean test only;
  - `--name`: the output name.

  It saves `mu`/`sd` with the heads. `common/train_eval.py` stays unchanged (its `main()` only knows the old laptop
  folders and conditions, so it is not run directly).

**Order:** Step 0 (split), Step 1 (frame cache, which feeds both stages), 2.1 (BN recalibration from the cache),
2.2, 2.3, then Step 3.

## Step 0: new held-out split

The current split (`RandomState(0)` in `train_eval.py`) holds out 20 videos that cover only **15 of 20 classes**. It
misses BasketballDunk, CliffDiving, Diving, LongJump and VolleyballSpiking. Replace it.

1. For each of the 200 validation videos, list the action classes it contains (from the annotations, ignoring Ambiguous).
2. Sort the 20 classes by **(number of videos containing the class, class name)**, fewest first.
3. Go through the classes in that order with one `rng = np.random.RandomState(0)`. For each class, take the
   candidates: videos that contain it and aren't picked yet, sorted by name. Pick `candidates[rng.randint(len(candidates))]`.
   This gives 20 held-out videos covering all 20 classes. The other 180 are the training set.
4. Save the result to `~/tta/splits/heldout20.txt` (one video name per line), and the 180 to
   `~/tta/splits/train180.txt`. Also save the old split as `~/tta/splits/old_heldout20_randomstate0.txt`, so old results
   stay reproducible from a file.
5. Every script reads the split from these files (`--split-file`; the training set is the other 180 validation videos,
   checked against `train180.txt`). The split is never re-derived in code. `check_map.py` and
   `experiments/head_tta/htta_data.py` read the split file.
6. **New K400 reference:** run `check_map.py --split-file splits/heldout20.txt --clean-only` on the existing
   frozen-K400 `feat_last` features (`data/features`), 3 seeds. Report held-out and clean test mAP. This replaces the
   old 51.6 (SPEC check 3, old split) as the frozen-K400 number.
7. **Old results** made with the old split (SPEC checks 3–4, the check-3 heads, head-TTA unit tests and Fisher
   matrices) are marked **"K400, old split"**. SPEC gets a note, and its new hash is recorded in `meta.json`.

**Report:** the 20 held-out names with their classes, the class coverage check, and the new K400 numbers.

## Step 1: frame cache (feeds both stages)

Stage 1 (BN recalibration with frames shuffled across videos) and stage 2 (gradients through the backbone) both need
frames, not features. Decoding videos on the fly is too slow, so we cache them once.

- **Which frames:** the 200 validation videos only, one frame per step: frame index 5 of each 6-frame chunk on the 24 fps grid (the same frame as `feat_last`). About 167k frames.
- **Format:** JPEG quality 95, at native resolution (THUMOS is mostly 320×180). No resizing or cropping in the cache. Store one file per video (for example a `.npz` or pickle holding the list of JPEG bytes, with T entries), not 167k small files.
- **Where:** `~/tta/data/frames_last/validation/<video>.npz`. Expected size: about 2.5–4 GB (to be measured).
- **Ask me first.** Then do 10 videos, report the real size and time, and estimate the total before doing the rest.
- **Check:** for 2 held-out videos, run the frozen K400 backbone on cached frames (centre crop) and compare with the
  existing features. Report the mean cosine similarity for `feat_last`, which must be above 0.99, and for `stats_last`.
  If `feat_last` is below 0.99, the JPEG step or the frame index is wrong: stop and tell me. Use the old K400 backbone
  here on purpose: the existing features were made with it, so any difference can only come from the cache.
- Test videos are not cached. They're only used through the normal extraction script.

## Step 2: stage 1, checkpoint (a)

### 2.1 Recalibrate BN statistics

- Start from the K400 backbone (`backbone.*` weights only, as now).
- Run every cached frame (frame index 5 only) of the **180 training videos** through the backbone once:
  - clean, centre crop, no augmentation;
  - no gradients;
  - BN layers in train mode with `momentum=None`, after `reset_running_stats()`, so the running statistics become the plain average over all batches;
  - everything else in eval mode.
- **Shuffle frames across videos**, with batches of 256. Batches from a single video would underestimate the variance.
- Do not touch the 20 held-out videos or the test videos here.
- Save the backbone as `experiments/source_model/out/ckpt_a_backbone.pt`.
- **Report:** how much the BN means and variances moved from the K400 values, per stage (mean absolute relative change for stem, layer1, layer2, layer3 and layer4).

### 2.2 Re-extract clean features with backbone (a)

- Use the normal extraction script (`experiments/features/extract.py`, SPEC.md), with an added option to load
  `ckpt_a_backbone.pt`. `meta.json` records the checkpoint's path and sha256, so features from different backbones
  can't be mixed up. Clean only.
  - All 200 validation videos and all 212 test videos.
  - Save `feat_last` and `stats_last`, as now.
- Output: `~/tta/data/features_a/{feat_last,stats_last}/clean/<video>.npy` (the layout `extract.py` writes) plus
  `meta.json`. Don't overwrite the K400 features. About 2.5 GB: (167,037 + 183,643) steps × (2048 + 1536) × 2 bytes.
- **Don't extract corrupted conditions yet.**

### 2.3 Train the GRU head

- Run `check_map.py --split-file splits/heldout20.txt --feat data/features_a --clean-only --name a`, with the
  `train_eval.py` training unchanged otherwise:
  - Adam lr 1e-3, weight decay 1e-4, 25 epochs × 100 iterations, batch 32, clips of 128 steps, loss ignores the first 32 steps;
  - best epoch on held-out mAP;
  - 3 seeds.
- Save the heads as `experiments/source_model/out/ckpt_a_head_s{0,1,2}.pt`, plus the feature mean and std used for
  normalisation (`ckpt_a_norm.npz`: `mu`, `sd`).
- **Report:** held-out and clean test mAP (mean ± std, per seed), next to the new K400 numbers from Step 0.

## Step 3: stage 2, checkpoint (b)

### What trains and what stays frozen

| Part | Setting | Why |
|---|---|---|
| Stem, layer1, layer2 | Frozen, eval mode, run under `no_grad` | Keeps the layer1/2 statistics (the shift alarm in Phase C) the same as in (a); saves memory |
| layer3, layer4 conv weights | Trainable, lr 1e-5 | Adapts the high-level features to THUMOS |
| BN in layer3–4 | Affine (weight, bias) trainable at lr 1e-5; **running statistics frozen** at the (a) values (eval mode) | Running statistics stay the clean-THUMOS ones that BN TTA starts from |
| GRU head | Warm-start from `ckpt_a_head_s0.pt`, lr 1e-4 | Already trained, so it only needs to follow the backbone |
| Feature normalisation `mu`, `sd` | Fixed at the stage-1 values (`ckpt_a_norm.npz`) | Same head input pipeline as (a) |

### Training

- **Optimiser and loss:** Adam with weight decay 1e-4 and two parameter groups (lrs above), gradient clipping 1.0. Loss, label handling and Ambiguous masking exactly as in `train_eval.py` (`load_segments`, `step_labels`).
- **Data:** frames from the cache, 180 training videos only (`splits/train180.txt`), sampled as clips of consecutive steps (like `train_eval.py`).
- **Augmentation:** one random crop (224 from the short-side-256 resize) and one random horizontal flip **per clip**, applied the same way to every frame of the clip. **Nothing else.** No colour jitter, blur, noise or JPEG augmentation: they overlap the test corruptions and would make the clean model partly robust before TTA.
- **Memory:** 32 clips × 128 steps is about 4k frames per batch, too many with backbone gradients. Start with:
  - 8 clips × 96 steps (stage 1 used 128-step clips; the 96 is recorded in `ckpt_b_config.json`);
  - the first 32 steps of each clip are GRU warm-up: their frames go through the backbone under `no_grad`, and the loss ignores them;
  - the last 64 steps get backbone gradients, so about 512 frames with gradients per iteration;
  - mixed precision (bf16 or fp16 autocast).

  If this doesn't fit, use gradient checkpointing on layer3–4 or fewer clips. Tell me what you used.
- **Schedule:**
  - constant lr, at most 10 epochs of 100 iterations each;
  - after each epoch, evaluate held-out mAP (the full 20 videos, centre crop, streaming with the GRU state carried across the video, as in `evaluate`);
  - keep the best epoch.
- **Seeds:** 1 seed first (seed 0, warm-started from head seed 0). If one run takes under about 2 h, ask me about seeds 1 and 2 (warm-started from head seeds 1 and 2).

### Smoke test first, then stop

Run 2 epochs of 20 iterations, plus one held-out evaluation, and report:
- peak GPU memory;
- time per iteration and the estimated time per full epoch (data loading vs GPU);
- that the frozen parts really don't change: max absolute difference in stem–layer2 weights and in all BN running statistics before and after, which should be 0;
- the loss going down.

**Wait for my approval before the full run.**

### After the full run

- Save `experiments/source_model/out/ckpt_b_backbone.pt` and `ckpt_b_head_s0.pt`, plus the config and log
  (`ckpt_b_config.json`: every setting above, including the 96-step clips, the seed, the best epoch, and the git
  commit of the code).
- Re-extract clean features with backbone (b) into `~/tta/data/features_b/{feat_last,stats_last}/clean/` (200 validation + 212 test), about 2.5 GB.
- Evaluate the jointly trained head (b) on those features: held-out and clean test mAP. **Sanity check only.**
- Train a fresh GRU on the (b) features: `check_map.py --split-file splits/heldout20.txt --feat data/features_b
  --clean-only --name b` (25 epochs, best epoch on held-out, 3 seeds; heads `ckpt_b_head_fresh_s{0,1,2}.pt` +
  `ckpt_b_norm.npz`). It should be close to the joint head. If it's much lower, the joint head relies on something
  the saved features don't capture (for example train/eval mode differences), so tell me.

## Decision rule: (a) or (b) (fixed 2026-11-30, before any results)

- Compare **(a) BN recalibrated + GRU** with **(b) features + fresh GRU**. Both use `check_map.py`, 25 epochs, best
  epoch on held-out, 3 seeds, the same split file.
- Choose **(b)** only if its **mean held-out mAP is at least 1.0 above (a)**. Otherwise use **(a)**.
- Test mAP is reported but never used for the choice.
- Whichever wins, **its 3 `check_map.py` heads become the source heads** (with its `mu`/`sd`). The joint (b) head is
  only the sanity check above.
- **Outcome (2026-11-30):** the rule gave (a); the project lead overrode it and chose **(b)** (held-out tied,
  standard TTA setup, identical BN statistics). Reasons and references in `experiments/source_model/RESULTS.md`.
- Known limitation: the held-out mAP of the best epoch is slightly optimistic for both models (the epoch is chosen
  on the same 20 videos). The 1.0 margin is there partly for that.

## Step 4: report and stop

Give me one table:

| Model | Held-out mAP (mean ± std) | Clean test mAP (mean ± std) | Seeds |
|---|---|---|---|
| Frozen K400 + GRU (new split) | | | 3 |
| (a) BN recalibrated + GRU | | | 3 |
| (b) fine-tuned layer3–4 + GRU (joint head, sanity check) | | | 1 (or 3) |
| (b) features + fresh GRU | | | 3 |

Also report:
- training time per stage and peak memory;
- the BN-change table from 2.1;
- the JPEG-cache cosine check (`feat_last` and `stats_last`);
- the decision-rule outcome;
- anything unexpected.

Write it to `experiments/source_model/RESULTS.md`.

**Then stop.** Only after the source model is chosen:
- re-extract all 25 test and 15 validation conditions with the chosen backbone, using the existing `experiments/features/corruptions.py` unchanged (same parameters, same per-frame seeds, same order: resize, crop, then corrupt; H.265 on the source file). Only the backbone weights change. This is about 75 GB and about 4.4 h, so ask first;
- compute new no-adapt numbers;
- Phase A smoke test, then the full run;
- Phase B.

## Files this plan creates

```
~/tta/splits/heldout20.txt, train180.txt, old_heldout20_randomstate0.txt
~/tta/data/frames_last/validation/<video>.npz                        # JPEG cache, ~2.5–4 GB (measured in Step 1)
~/tta/data/features_a/{feat_last,stats_last}/clean/, meta.json       # ~2.5 GB
~/tta/data/features_b/{feat_last,stats_last}/clean/, meta.json       # ~2.5 GB
~/tta/experiments/source_model/out/ckpt_a_*.pt, ckpt_b_*.pt, *_norm.npz   # ~0.4 GB (2 backbones ~95 MB each + heads)
~/tta/experiments/source_model/{results/, logs/, RESULTS.md, ckpt_b_config.json}
```

Total about 8–9.5 GB (within the approved 9 GB, or slightly over; ask if over 10 GB).
