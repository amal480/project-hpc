# Task: run our TTA method (and the BN baselines) on the new source model, unattended

Implement our method and the forward-only BN baselines on the new source model, check them, and start one detached job that runs **checks → latency → clean check → freeze → test → report** by itself. I'll disconnect after you print SAFE TO CLOSE (section 9). TENT and EATA are **not** in this job; they come in a later job that reuses this runner, so write it so more rows can be added.

Don't stop for questions. If something isn't specified, choose the simplest causal option **before seeing any adapted score**, and record it in `results/DESIGN.md`. The numbers below are our design choices, not published values; never describe them as published settings.

## 1. Limits and server rules
- One GPU: the idle GPU with the most free memory at launch (record which and why). If it runs out of memory, move to the next best idle GPU. Up to **24 h** of job time.
- CPU workers as needed (16 is fine); drop to 12 or 8 if the machine's load gets close to full. At most **200 GB** of new files.
- Stay inside /raid/Colleges/cet/CS/mtech/tve25csai03. Install only inside the container. No sudo or system changes. Don't touch other users' files, processes or GPUs. No machine-wide load.
- Container: `docker run -d`, `--user $(id -u):$(id -g) -e HOME=/workspace`, home at /workspace, `--shm-size 16g`, same image as the extraction job, name `tve25csai03_ours_tta2` (add a suffix if taken).
- Write everything new under `experiments/ours_tta2/` (`code/`, `out/`, `results/`). Never overwrite or delete existing files. The old `experiments/ours_tta/` code was written for the old model and never run; you may reuse ideas or code from it, but check everything.
- Don't commit or push. At the end, list the files safe to commit (never data, features, checkpoints, `out/`, `*.npy`, `*.npz`, `*.pt`, `*.tar`, `*.zip` or passwords). Never open or print hpc/pass.txt.

## 2. Fixed model, data and protocol
- **Source model:** `experiments/joint_source/out/runs/final_s0/` (backbone, head, normalisation). Check its SHA-256 against `experiments/extract_new/results/BASELINE.md` at the start and before each test group; stop if it differs. It never changes.
- **Fold models (lr 1e-4):** `experiments/joint_source/out/runs/cv_*`, with `experiments/extract_new/results/fold_membership.json` (which 150 videos each trained on, which 50 it never saw). Same hash check.
- **Saved features:** `experiments/extract_new/out/features_source/` (test, 25 conditions) and `out/features_val_clean/<model>/` (clean validation, 5 models), `feat_last` + `stats_last` (layer1 mean, layer1 std, layer2 mean, layer2 std).
- **Frames:** backbone adaptation must run on live frames. Use the exact decode, corruption, seed and preprocessing code that made `features_source` (`experiments/features/extract.py`, `corruptions.py`, and `experiments/extract_new/code/`), including H.265 on the source file. One frame per 0.25 s step (last of each 6-frame chunk).
- **No setting is chosen on any corrupted data** (test or validation). Settings are fixed in this prompt; the only data-driven steps are the alarm thresholds (clean training videos) and the clean check in section 5 (clean unseen videos). **The 212 test videos are never used for any choice.** Labels are never used for adaptation.
- **Causality:** the prediction at step t uses frame t but only statistics built from steps before t. Update after predicting.
- **Each video is its own stream (episodic):** BN state, alarm and GRU memory reset at the start of every video. (Carrying state across videos is a later job.)

## 3. Our method (forward only, no gradients)

**Alarm input g_t:** the source model's layer1 per-channel mean and std (512 values) for the current frame, from `stats_last` order. Adaptation must never change g_t: since all BN layers are adapted, take g_t from a separate source pass through stem + layer1 (in batched runs the NoAdapt row can supply it, but **count that extra pass in latency**).

**Alarm score:** keep an average `mu_hat` of g_t with rate rho = 0.05, started at zero with bias correction (divide by `1-(1-rho)^n`). `d_t = mean_j (mu_hat_j - mu_s_j)^2 / var_s_j`, where `mu_s`, `var_s` are the mean and variance of g over the model's clean training steps (floor `var_s` at 1% of its median).
- **Thresholds per model, from its own clean training videos:** run the same causal alarm over them (skip each video's first 8 steps). Mild = 99th percentile of those d_t; strong = 2 × mild. Source model: all 200 validation videos. Fold model k: its 150 training videos.
- Levels none / mild / strong. Go up only after 4 steps in a row at or above the new threshold. Go down only after 8 steps in a row below 0.8 × the current level's threshold, to the level matching the current d_t.

**BN update, every BN layer of the backbone, per channel:** source moments S = (mean, mean² + var) from the model's BN running statistics; running test moments T start at S.
1. Predict step t with the statistics in use.
2. From the same forward pass, compute spatial first and second moments of each BN layer's **input**.
3. Update the alarm.
4. **Alarm on:** `T <- (1-m)T + m*T_frame` with m = 0.05; use `D = (1-beta)S + beta*T` for later steps; beta = 0.5 (mild) or 1.0 (strong).
5. **Alarm off:** `T <- alpha*T + (1-alpha)S` with alpha = 0.9, keeping the last beta until T is back at S; once the relative difference is below 1e-4, set T and D exactly to S.
6. Variance from mixed moments (second moment − mean², floor 1e-5). BN always in evaluation form using D. Conv weights and BN affine values never change. The head never changes.
- During each video's first 8 steps, `mu_hat` updates but the alarm level and statistics don't change.

**Deadline (250 ms per step, predictions never wait):** measure batch-1 latency of prediction, alarm and update (100 warm-up + 1,000 measured steps, CUDA-synchronised). `delay = max(1, ceil(p99(prediction + alarm + update) / 250 ms))`; an update from step t is used from step t + delay; one pending update at most; a revert follows the same rule; when the alarm turns off, cancel any pending adaptation. Save the delays before the test and use them in every run. Report p50/p95/p99/worst, missed deadlines and late updates; say whether decoding is included.

## 4. Rows (every row sees the same frames, each has its own BN state)

| Row | Definition |
|---|---|
| NoAdapt | source model |
| AlwaysOn-EMA | BN update on every step after the 8-step warm-up, m = 0.05, beta = 1, no alarm, no revert |
| AlwaysOn-prior | same, fixed beta = 0.5 (mix with source statistics) |
| **Ours** | section 3, settings as frozen in section 5 |
| Ours-no-levels | alarm on/off only, beta = 1.0 whenever on |
| Ours-no-revert | as Ours, but T/D stay unchanged while the alarm is off |
| Sensitivity (analysis only) | Ours with one change each: layers 3–4 only; m = 0.01; alarm at the 95th percentile; alpha = 0.98; the other beta pair (whichever of (0.5, 1.0) / (0.25, 0.5) was not frozen) |

Don't call any row a reproduction of DUA or BN-adapt; they aren't exact copies. Sensitivity rows are reported separately and **never** used to change Ours.

**Efficient evaluation:** decode and corrupt each condition once and feed all rows (rows as a batch dimension, statistics never shared). Videos may run in parallel if the batched-vs-batch-1 test passes. Temporary frame caches are allowed if they exactly preserve the pipeline; delete them when done.

## 5. Clean check and freeze (clean video only, before any test video is adapted)
- For each fold model, run NoAdapt, AlwaysOn-EMA, AlwaysOn-prior and Ours with beta (0.5, 1.0) on its **50 unseen clean** validation videos (fold model's own thresholds). Report per fold and mean: mAP, accuracy, class-balanced accuracy, background share, share of steps with the alarm on, alarm starts per hour.
- **Rule (fixed now):** if Ours loses more than **0.5 mAP** versus NoAdapt (mean over the 4 folds), switch to beta (0.25, 0.5), rerun the clean check, and keep that. If that also loses more than 0.5, keep (0.25, 0.5) and report "clean guard failed". Nothing else is chosen.
- **Freeze:** write all settings, thresholds for the source model, delays and model/code hashes to `results/frozen_config.json` with its SHA-256. Test code refuses to run if the hash is missing or different. After the first adapted test result nothing changes. A negative result is still a result; run the test anyway.

## 6. Test streams and order (source model, 212 test videos)
- **Persistent:** one condition for the whole video.
- **Switch:** clean for steps `0..T//2-1`, then corrupted.
- **Transient:** corrupted for steps `T//3..(2T)//3-1`, clean before and after.
- Build switch/transient from matching steps of the full clean and full corrupted video (same decode, same seeds); check step counts match.

Order (estimate each group's time first; skip a group that won't finish with 1 h left for the report; never choose by score):
1. Persistent: clean + 12 corruptions at level 5
2. Persistent: 12 at level 3
3. Transient: 12 at level 5
4. Switch: 12 at level 5
5. Transient, then switch: 12 at level 3

Save per-step probabilities for all rows (float16) under `out/`.

## 7. Metrics and report
Use the existing metric code (per-step mAP over the 20 actions, Ambiguous ignored). For each row, condition and stream:
- mAP (per-class AP in JSON), accuracy, class-balanced accuracy, predicted vs true background share.
- **Switch/transient:** the same metrics separately for each clean/corrupted part, and in bins of 0–19, 20–39, 40–79 and 80+ steps after each change. For the last clean part of transient streams, compare with NoAdapt on the same steps.
- **Alarm:** AUROC per corruption and level (clean vs corrupted d_t); share of steps at each level; false alarms on clean video (share of steps, starts per hour); delay after a corruption starts; time to turn off after it ends; cases that never turn on/off.
- **Recovery:** steps after a corruption ends until the BN difference from source is below 5% of its value at the end of the corruption (RMS over channels of (D_mean − S_mean)/source std).
- **Uncertainty:** 95% intervals from 1,000 paired video bootstrap resamples (fixed seed) for Ours − NoAdapt, Ours − AlwaysOn-EMA and Ours − AlwaysOn-prior, per completed group.
- Latency results from section 3.

`results/FINAL_REPORT.md` starts with a one-page plain-language summary: what finished or was skipped, whether all checks passed, the main level-3 and level-5 persistent table (all rows, clean alongside), the main switch and transient results, whether Ours beats NoAdapt and both AlwaysOn rows **with every loss shown**, whether the alarm, levels and revert helped (say "not shown" if the evidence doesn't show it), the frozen settings and the clean-check result. Then full tables, design choices, differences from this prompt, hashes, time, disk, and how to rerun. Don't call something a cause unless an ablation tested it; don't claim "first" or "state of the art". Also save `results/final_results.json`.

## 8. Checks, resuming and stopping
**Stage 0 (before anything else; save to `results/checks.json`; a failure stops the job):**
1. Hashes of the source and fold models; fold membership (150/50, no overlap); step counts against `lengths.json`.
2. **NoAdapt from saved features** reproduces `experiments/extract_new/results/noadapt_source.json` (clean 57.4 and every condition within 0.1 mAP) — a pipeline check only.
3. **Live frames vs saved features (NoAdapt):** 2 test videos on clean, gaussian_noise s5, motion_blur s5, h265_abr s5, and 2 validation videos clean for the source model and one fold model: cosine ≥ 0.999 at every step, and live layer1/2 statistics match `stats_last` within float16 precision plus a small tolerance set in advance.
4. **Unit tests:** future frames don't change earlier outputs; frame t doesn't change the statistics used for step t; with adaptation off, outputs equal the source model; only BN statistics change; a full revert restores the source exactly; moments/variances are correct; the alarm is unaffected by adaptation; episodic reset works; delays and cancelled updates work; switch/transient boundaries are correct; stop-and-resume gives the same result.
5. **Batched vs batch-1:** on 2 videos, for every row type, the largest per-step probability difference ≤ 1e-3 (use float32 if AMP fails, for all rows).
6. **Smoke test** of every stage on 2 videos in a separate smoke folder, with a dummy frozen config that can't unlock the test. Save time, GPU-memory and disk estimates. If the projected total is over 24 h, plan which test groups will be skipped (section 6 order) and write it to STATUS.md before starting.

**During the run:** for every condition, live NoAdapt must match saved-feature NoAdapt within 0.1 mAP on the same videos before accepting that condition's adapted results.

**Resuming:** write results to a temp file then rename; completion markers include config and code hashes; a lock prevents two jobs. Retry ordinary crashes or out-of-memory up to 2 times (smaller batch, same results). Never retry failed checks.

**Stop and write a PARTIAL report if:** a required file is missing, a Stage 0 or during-run check fails, NaN/Inf, label leakage, a causality error, a hash mismatch, or a time/disk limit is reached. Low mAP, background collapse, a failed clean guard or many false alarms are **results to report, not reasons to stop**. After launch the code stays fixed; if a bug is found after the test starts, stop and report it.

**Progress:** timestamped `out/run.log`; `results/STATUS.md` updated after every work unit and at least every 10 minutes (stage, finished/total, time used, estimated time left, disk use, last error, state RUNNING / STOPPED / DONE).

## 9. Launch
1. Check the files and existing code; write `DESIGN.md`.
2. Write the code and tests; run the CPU-only tests now.
3. Start the detached container; its driver runs Stage 0 → latency → clean check → freeze → test → report by itself.
4. Wait until Stage 0 has passed and the first clean-check unit is saved, then reply. **First line exactly:** `SAFE TO CLOSE - RUNNING` (or `NOT STARTED - <reason>`). Below it: container name, GPU, log/status/report paths, checks passed, measured time and disk estimates, and read-only commands to check progress. If the job stops before you reply, don't print SAFE TO CLOSE.
