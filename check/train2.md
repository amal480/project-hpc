# Task: retrain the source model in one joint run, with 4-fold cross-validation, unattended

Use the data check you just reported for paths, code and timings. I want to disconnect as soon as the job is running. Do only short setup outside the container; every check that can take long runs inside it.

## 1. Rules
- Stay inside /raid/Colleges/cet/CS/mtech/tve25csai03. Install only inside the container. No sudo or system changes. Don't touch other users' files, processes or GPUs. No machine-wide load.
- Write everything new under `experiments/joint_source/` (`code/`, `splits/`, `out/` for checkpoints and logs, `results/`). Never overwrite or delete existing files, checkpoints or features.
- **The 212 test videos are never used for any choice.** They are read only in the final stage (section 7), after every setting is fixed. Labels are used only for training and scoring, never for adaptation.
- One GPU, at most 8 CPU data workers. Don't stop or change any other job, including leftovers from the old Phase C run.
- Don't commit or push. At the end, list the files that are safe to commit (code, splits, configs, small results; never data, features, checkpoints, `out/`, `*.npy`, `*.npz`, `*.pt`, `*.zip` or passwords). Never open or print hpc/pass.txt.

## 2. Setup and launch (outside the container, keep it short)
1. Pick a GPU with no other processes and low memory use in `nvidia-smi`. If none is free, don't start: reply `NOT STARTED - NO FREE GPU` with the snapshot.
2. Write the code (sections 3–7) and a launcher. Reuse `train_eval.py` pieces (GRUHead layout, `load_segments`, `step_labels`, Ambiguous masking, loss, streaming `evaluate`, mAP function) and the SPEC preprocessing. Don't change existing files; copy what you need into `code/`.
3. Start a detached container `tve25csai03_joint_source` (add a suffix if taken): same image as the (b) training, `--gpus '"device=N"'`, `--user $(id -u):$(id -g) -e HOME=/workspace`, home mounted at /workspace, `--shm-size 16g`, no restart policy. It runs everything below in order and appends to `out/run.log`.
4. Wait until `run.log` shows the smoke test started, then reply. **First line exactly:** `SAFE TO CLOSE - RUNNING` (or `NOT STARTED - <reason>`), then the container name, GPU, and where to read progress.

## 3. Folds (inside the container, first)
- Split the 200 validation videos into **4 folds of 50**, class-stratified (balance how many videos of each class each fold gets; seed 0). Save `splits/fold{0..3}.txt` and a table of class counts per fold.
- Check: folds are disjoint, cover all 200, and every class appears in each run's 150 training videos. A failed check stops the job.

## 4. Model and training recipe (fixed, don't tune anything else)
- **Backbone:** the same K400 TSN ResNet-50 weights as the existing features. **Stem and layer1–2 frozen**, BN in eval mode with K400 statistics. **Layer3–4 trainable** in the joint phase.
- **Head:** same layout as now (Linear 2048→512, LayerNorm, ReLU, GRU hidden 1024, Linear → 21), plus **dropout 0.2** before the GRU and before the classifier. Feature normalisation: mean/std of K400 clean `feat_last` over that run's training videos, computed once and kept fixed (save it).
- **Loss and labels:** exactly as `train_eval.py` (per-step loss, overlapping actions and Ambiguous handled the same way). Windows of 128 steps; the first 32 steps are GRU warm-up and the loss ignores them.
- **Phase H (head only):** on saved K400 clean `feat_last` of the training videos (no backbone pass). Adam, lr 1e-3, weight decay 1e-4, batch 32 windows, **2,500 iterations**, 5% linear warm-up then cosine decay to 0, gradient clipping 1.0. Keep the last iteration.
- **Phase J (joint):** starts from Phase H's head; frames from `data/frames_last`. One random 224 crop (from short side 256) and one random flip per window, the same for all its frames; nothing else. The first 32 steps of each window run under `no_grad`; the other 96 get gradients. Layer3–4 BN in train mode (affine trainable). AdamW: head lr 1e-4, weight decay 0.05; layer3–4 lr **L** (below), weight decay 1e-4. Batch 16 windows, **1,500 iterations**, 10% linear warm-up then cosine decay to 0, clipping 1.0, bf16 autocast allowed. If memory doesn't fit, use gradient checkpointing on layer3–4, then gradient accumulation keeping 16 windows per update; record what you used. Save a resumable checkpoint every 250 iterations. Keep the last iteration.
- **Final BN pass:** after Phase J, freeze all weights, reset layer3–4 BN running statistics and recompute them as an exact average (momentum None) over all frames of that run's training videos from the frame cache, centre crop, no augmentation. Score the model both before and after this pass. **The model kept is the one after the pass** (its BN statistics are the clean source statistics for TTA). Report the difference.
- **Seeds:** cross-validation runs use seed 0. Final runs use seeds 0, 1, 2.

## 5. Smoke test and time check (inside the container, before cross-validation)
- Fold 0, L = 1e-4: Phase H for 100 iterations, Phase J for 30 iterations, the BN pass on 2 videos, and scoring 2 held-out videos. Report seconds per iteration (data loading vs GPU), peak GPU memory and the projected total time for sections 6–7.
- Checks (a failure stops the job, no retries): stem and layer1–2 weights and BN statistics are bit-identical to K400 after the smoke run; held-out videos never appear in a training batch; no test-video path is opened.
- If the projected total is over **18 hours**, stop after writing the estimate to `results/STATUS.md` and don't start cross-validation.

## 6. Cross-validation (8 runs)
- For L in {1e-5, 1e-4} and each fold k: train on the other 3 folds (150 videos) with the full recipe, then score fold k (50 unseen videos): extract features with the trained backbone from the frame cache (centre crop, eval mode) and run the head streaming over each whole video (GRU state carried).
- Also score the **Phase H head alone** (frozen K400) on fold k. That is the no-fine-tuning reference on the same folds.
- Metrics per run: per-step mAP (same function as `check_map.py`), per-step accuracy (top-1 including background), class-balanced accuracy, and background share of predictions vs labels, ignoring Ambiguous steps.
- **Choice rule (fixed now):** pick the L with the higher mean out-of-fold mAP over the 4 folds. If the two means are within 0.3 mAP, pick 1e-5. Write the choice and all numbers to `results/cv_results.json` and `results/STATUS.md` before starting section 7.
- Keep all 8 fold models (backbone, head, normalisation, config); the ones with the chosen L will be used later to tune TTA on their unseen folds.

## 7. Final model (3 runs) and clean test
- With the chosen L, train on **all 200** validation videos, seeds 0, 1, 2 (Phase H, Phase J, BN pass). **Seed 0 is the source model** (fixed now).
- Only now read test videos: extract **clean** test features for each seed from the **raw videos** with the exact SPEC pipeline (24 fps, last frame of each 6-frame chunk, short side 256, centre crop 224, ImageNet mean/std), not the frame cache. Before that, check the pipeline: with the K400 weights, the new extractor must reproduce the existing clean K400 `feat_last` on 2 test videos (cosine ≥ 0.999 at every step); otherwise stop.
- Also extract clean features of all 200 validation videos from the raw videos for seed 0 (for later checks).
- Report clean test mAP and the accuracy metrics for each seed, mean ± std. **Test scores are a reference only; don't change anything based on them.**

## 8. Errors and stopping
- Ordinary crashes (out of memory, data loader error): retry the same run up to twice from its last checkpoint; note each retry. Failed checks are never retried.
- A controlled stop still writes what finished and the reason to `results/STATUS.md` and a PARTIAL report.
- Don't start any other job when this one finishes.

## 9. Final report: `results/REPORT.md` (DONE or PARTIAL)
1. One-paragraph summary.
2. Cross-validation table: per fold and mean ± std, for Phase H only (frozen K400) and joint with L = 1e-5 and 1e-4 (before and after the BN pass): mAP, accuracy, class-balanced accuracy, background share. The chosen L and why.
3. Final model: clean test per seed and mean ± std, next to frozen K400 (52.5 ± 0.6) and old (b) (joint seed 0: 53.8), marked as reference only.
4. Run times, GPU memory, retries, anything changed from this prompt and why.
5. File paths: splits, fold models, final checkpoints, configs, normalisation files, features, logs; and the list of files safe to commit.

Keep `results/STATUS.md` updated after each stage (time, stage, last result) so progress can be checked any time.
