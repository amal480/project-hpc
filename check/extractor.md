# Task: fix the new source model as the baseline, extract corrupted test features, extract clean features for the alarm, and pack everything for download. Unattended.

The joint training job is done (experiments/joint_source/results/REPORT.md). Its seed-0 model is now **the source model**: `experiments/joint_source/out/runs/final_s0/` (backbone, head, normalisation). It is fixed and must never be changed again. I want to disconnect as soon as the job is running. I will lose server access later, so everything needed must end up in one download folder.

**Protocol decision (new):** no TTA setting will be chosen on any corrupted data. So corrupted **validation** conditions are **not** needed. Only clean validation video is used, for the alarm and for clean checks.

## 1. Rules
- Stay inside /raid/Colleges/cet/CS/mtech/tve25csai03. Install only inside the container. No sudo or system changes. Don't touch other users' files, processes or GPUs. No machine-wide load.
- Write everything new under `experiments/extract_new/` (`code/`, `out/`, `results/`) and the download folder `download/` inside it. Never overwrite or delete existing files, checkpoints or features. Never modify anything under `experiments/joint_source/out/`.
- Test videos are used only to extract features and compute **no-adaptation** scores. No choice of any kind is made from them. Labels are used only for scoring.
- Use the GPU and CPU workers as needed, on one GPU with no other users' processes. Don't stop or change any other job.
- Don't commit or push. At the end, list the files safe to commit (code, configs, small results; never data, features, checkpoints, `out/`, `download/`, `*.npy`, `*.npz`, `*.pt`, `*.tar`, `*.zip` or passwords). Never open or print hpc/pass.txt.

## 2. Setup and launch (outside the container, keep it short)
1. Pick a free GPU. If none is free, reply `NOT STARTED - NO FREE GPU` with the snapshot.
2. Write the code and a launcher. Reuse, unchanged: the SPEC preprocessing (24 fps, last frame of each 6-frame chunk, short side 256, centre crop 224, ImageNet mean/std), `extract/corruptions.py` (same parameters, same per-frame seeds, same order: resize, crop, then corrupt; H.265 applied to the source file), and the scoring code from `experiments/joint_source/code/` (streaming head with GRU state carried, mAP function, Ambiguous ignored). Copy what you need into `code/`.
3. Start a detached container `tve25csai03_extract_new` (suffix if taken): same image as the joint training, `--gpus '"device=N"'`, `--user $(id -u):$(id -g) -e HOME=/workspace`, home at /workspace, `--shm-size 16g`, no restart policy. It runs sections 3–8 in order and appends to `out/run.log`.
4. Wait until `run.log` shows section 3 started, then reply. **First line exactly:** `SAFE TO CLOSE - RUNNING` (or `NOT STARTED - <reason>`), then the container name, GPU and where to read progress.

## 3. Fix the baseline (first, inside the container)
- Write `results/BASELINE.md`: path and SHA-256 of every file of the source model (backbone, head, normalisation, config), of the 4 fold models with learning rate 1e-4 (`out/runs/cv_*`), and of the K400 weights file. Copy the source model's clean test mAP and accuracy numbers from the joint training report.
- Before and after the job, re-hash the source model files; if anything changed, stop.

## 4. Checks before the full run (a failure stops the job, no retries)
1. **Corruption pipeline unchanged:** with the **K400** weights, extract 2 test videos under `gaussian_noise` level 5, motion blur level 5 and H.265 level 5. They must reproduce the existing K400 corrupted `feat_last` (cosine ≥ 0.999 at every step, same step counts).
2. **Source model pipeline:** with the source model, extract 2 clean test videos. They must match the clean test features already made by the joint training job (cosine ≥ 0.999 at every step).
3. **Layer1/2 statistics:** confirm the order of the 1,536 values in `stats_last` (layer1 mean, layer1 std, layer2 mean, layer2 std, as in SPEC §5), and that the source model's statistics differ from the K400 ones (its BN statistics were recomputed).
4. **Time check:** measure seconds per video for one clean and one corrupted condition, and project the total time for sections 5–7. If over **16 hours**, write the estimate to `results/STATUS.md` and stop.

## 5. Test extraction with the source model (25 conditions)
- Conditions: clean + the 12 test corruptions at levels 3 and 5, all 212 test videos.
- Save per condition and video: `feat_last` `[T, 2048]` float16 and `stats_last` `[T, 1536]` float16 (same forward pass), as in SPEC §5–6, under `out/features_source/{feat_last,stats_last}/<condition>/<video>.npy`. No `feat_centre`.
- Write `meta.json` (code hash, corruption parameters, seeds, image, package versions, source model SHA-256) and `lengths.json`. Check: every (condition, video) file exists and its row count equals the clean T (183,629 test steps in total per condition).
- Decode each video once per condition where possible; resume by skipping finished files.

## 6. Clean validation extraction for the alarm and clean checks (5 models, 200 videos)
- Clean only, all 200 validation videos from the **raw videos**, SPEC pipeline. Decode each video once and run all 5 models on it: the source model and the 4 fold models (learning rate 1e-4).
- Save `feat_last` and `stats_last` per model under `out/features_val_clean/<model>/{feat_last,stats_last}/<video>.npy`.
- Each fold model's alarm thresholds will later come from its own 150 training videos; its 50 unseen videos are used for clean checks (false alarms, clean mAP). Write `results/fold_membership.json`: for each fold model, which videos it trained on and which it never saw.
- Check: the source model's clean validation `feat_last` matches the features already made by the joint training job (cosine ≥ 0.999).

## 7. No-adaptation table
- Score the source model (no adaptation) on all 25 test conditions from the saved features: per-step mAP, top-1 accuracy, class-balanced accuracy, predicted vs true background share (Ambiguous ignored).
- Also score each fold model on its 50 unseen **clean** validation videos (same metrics), and the source model on clean validation (training data, for reference only).
- Write `results/noadapt_source.json` and `results/NOADAPT.md`: one row per condition, mean over the 12 corruptions per level, and next to it the old frozen K400 and old (b) no-adapt numbers **only if they already exist in earlier results files** (give the file you took them from; don't compute new ones). Mark every test number as reference only.

## 8. Download folder
Make `experiments/extract_new/download/` with:
- `models/`: the source model files, the 4 fold models (lr 1e-4), seed 1 and 2 copies of the final model, all with their normalisation and config files.
- `features/`: one uncompressed `.tar` per condition for the test features (feat_last + stats_last), and one `.tar` per model for the clean validation features. Also the clean test features made by the joint training job (one `.tar`).
- `code/`: a copy of the joint training code, this job's code, `extract/corruptions.py`, the extraction script, `train_eval.py`, `check_map.py`, `SPEC.md`, and the folds/splits files.
- `results/`: BASELINE.md, NOADAPT.md, all JSON results, fold_membership.json, the joint training REPORT.md, cv_results.json, test_clean.json, meta.json, lengths.json.
- `MANIFEST.md`: every file with size, SHA-256 and a one-line plain description; total size.
- `DOWNLOAD.md`: how to download the folder from a Windows laptop (scp and rsync commands with a placeholder for the user name/host; no passwords), and how to verify the checksums on Windows (PowerShell `Get-FileHash`).
- Check free space first; if the folder would take more than 60 GB extra, write hard links instead of copies where possible and say so.

## 9. Errors and stopping
- Ordinary crashes: retry up to twice, resuming from finished files; note each retry. Failed checks are never retried.
- A controlled stop still writes what finished and the reason to `results/STATUS.md` and a PARTIAL report.
- Don't start any other job when this one finishes.

## 10. Final report: `results/REPORT.md` (DONE or PARTIAL)
1. One-paragraph summary.
2. Results of the checks in section 4 and the source model hashes before and after.
3. The no-adaptation table (section 7), test numbers marked as reference only.
4. Run times, disk use, retries, anything changed from this prompt and why.
5. The download folder: total size, number of files, where MANIFEST.md and DOWNLOAD.md are; the list of files safe to commit.

Keep `results/STATUS.md` updated after each stage (time, stage, last result) so progress can be checked any time.
