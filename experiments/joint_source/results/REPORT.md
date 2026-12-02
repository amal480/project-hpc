# Joint source training with 4-fold cross-validation: DONE

Written 2026-12-02 09:29:45 (container clock). 

## 1. Summary

Phase H only (recalibrated K400 + GRU) scored 46.80 mean out-of-fold mAP; joint training L = 1e-05: 54.02, L = 0.0001: 55.09. Chosen L = 0.0001. **Final recipe: joint**.
Clean test mAP of the final models (reference only): 58.1 ± 0.6 over 3 seeds.

## 2. Cross-validation (out-of-fold, 50 unseen videos per fold)

| Model | Fold | mAP | Accuracy | Class-balanced accuracy | Predicted / true background % |
|---|---|---|---|---|---|
| Phase H only (recalibrated K400) | 0 | 49.14 | 77.6 | 40.1 | 82.7 / 69.6 |
| Joint L=1e-05, before BN pass | 0 | 55.97 | 78.6 | 39.7 | 83.7 / 69.6 |
| Joint L=1e-05, after BN pass (kept) | 0 | 54.95 | 78.2 | 39.2 | 84.1 / 69.6 |
| Phase H only (recalibrated K400) | 1 | 46.52 | 80.2 | 41.2 | 80.8 / 71.6 |
| Joint L=1e-05, before BN pass | 1 | 54.57 | 80.9 | 42.9 | 80.5 / 71.6 |
| Joint L=1e-05, after BN pass (kept) | 1 | 55.12 | 80.9 | 46.9 | 79.5 / 71.6 |
| Phase H only (recalibrated K400) | 2 | 49.30 | 80.7 | 39.5 | 83.5 / 74.7 |
| Joint L=1e-05, before BN pass | 2 | 56.49 | 81.4 | 40.7 | 83.4 / 74.7 |
| Joint L=1e-05, after BN pass (kept) | 2 | 55.74 | 81.3 | 40.5 | 83.8 / 74.7 |
| Phase H only (recalibrated K400) | 3 | 42.22 | 76.9 | 36.3 | 84.2 / 70.9 |
| Joint L=1e-05, before BN pass | 3 | 49.95 | 78.3 | 37.6 | 85.5 / 70.9 |
| Joint L=1e-05, after BN pass (kept) | 3 | 50.28 | 78.4 | 38.9 | 84.7 / 70.9 |
| Joint L=0.0001, before BN pass | 0 | 56.34 | 79.7 | 41.2 | 83.8 / 69.6 |
| Joint L=0.0001, after BN pass (kept) | 0 | 55.82 | 79.5 | 40.9 | 84.0 / 69.6 |
| Joint L=0.0001, before BN pass | 1 | 55.50 | 79.6 | 40.1 | 83.0 / 71.6 |
| Joint L=0.0001, after BN pass (kept) | 1 | 55.69 | 79.5 | 41.9 | 82.0 / 71.6 |
| Joint L=0.0001, before BN pass | 2 | 59.22 | 82.5 | 42.0 | 84.2 / 74.7 |
| Joint L=0.0001, after BN pass (kept) | 2 | 58.91 | 82.2 | 41.6 | 84.8 / 74.7 |
| Joint L=0.0001, before BN pass | 3 | 49.86 | 78.2 | 34.2 | 88.3 / 70.9 |
| Joint L=0.0001, after BN pass (kept) | 3 | 49.95 | 78.3 | 35.3 | 87.8 / 70.9 |

- Phase H only: mAP 46.80 ± 2.86, accuracy 78.8, class-balanced 39.3, predicted background 82.8% (4 folds)
- before BN pass, L = 1e-05: mAP 54.25 ± 2.58, accuracy 79.8, class-balanced 40.2, predicted background 83.3% (4 folds)
- before BN pass, L = 0.0001: mAP 55.23 ± 3.39, accuracy 80.0, class-balanced 39.4, predicted background 84.8% (4 folds)
- after BN pass, L = 1e-05: mAP 54.02 ± 2.18, accuracy 79.7, class-balanced 41.4, predicted background 83.1% (4 folds)
- after BN pass, L = 0.0001: mAP 55.09 ± 3.24, accuracy 79.9, class-balanced 39.9, predicted background 84.6% (4 folds)

Choice rule (fixed before any run): higher mean out-of-fold mAP (within 0.3 -> 1e-5); joint only if >= 0.3 above phase H's mean. Result: L = 0.0001, recipe joint.

## 3. Final models, clean test (reference only; nothing was changed because of these numbers)

| Seed | mAP | Accuracy | Class-balanced accuracy | Predicted / true background % |
|---|---|---|---|---|
| 0 | 57.35 | 79.1 | 44.0 | 80.4 / 68.9 |
| 1 | 58.73 | 79.6 | 44.2 | 79.6 / 68.9 |
| 2 | 58.21 | 80.0 | 45.1 | 78.9 / 68.9 |
| mean ± std | 58.10 ± 0.57 | 79.6 | 44.4 | |

For reference: frozen K400 + GRU 52.5 ± 0.6; old (b) joint head, seed 0: 53.8. The extraction check against the existing K400 features gave minimum cosine 1.00000.


## 4. Time, memory, workers, retries and changes from the prompt

- Job time: 4.51 h. Crashes retried by run.sh: 0.
- GPU: 5 (most free memory among idle GPUs at launch (4.1 GB used, 0% utilisation; GPU 6 used less memory but was 100% busy)); data workers: [{'time': '2026-12-02 04:58:57', 'workers': 16, 'load': 188.82421875}].
- Smoke test: Phase H 0.039 s/it; Phase J 0.08 s data wait + 0.68 s GPU per iteration; peak 19.0 GiB; projected total 11.0 h (limit 18.0 h). No gradient checkpointing or accumulation was needed.
- Per cross-validation run (min): cv_L1e-05_fold0: 20, cv_L1e-05_fold1: 20, cv_L1e-05_fold2: 26, cv_L1e-05_fold3: 20, cv_L0.0001_fold0: 20, cv_L0.0001_fold1: 20, cv_L0.0001_fold2: 25, cv_L0.0001_fold3: 23
- Changes from the prompt (answers of 2026-12-02): every run first recomputes the BN statistics of all layers on its own training videos (frame cache, centre crop; exact sums, two passes); Phase H trains on features of that recalibrated backbone, so the feature normalisation is the mean/std of those features (not of the old K400 `feat_last`); the 'Phase H only' reference is the recalibrated K400 backbone + Phase H head; stem and layer1-2 BN statistics differ from K400 (expected; `stats_last` changes).
- Cross-validation scores use the frame cache (JPEG q95); test scores use raw video through `extract.py` (unchanged).
- Extra dropout before the classifier is applied in `forward()`, so the head checkpoints keep the GRUHead keys.
- Accuracy = top-1 is one of the step's labels; class-balanced accuracy = mean recall over the 21 classes (background included), Ambiguous steps excluded.

## 5. Files

- Splits: `experiments/joint_source/splits/fold{0..3}.txt`, `fold_class_counts.md`
- Runs: `experiments/joint_source/out/runs/<run>/` (`backbone.pt`, `head.pt`, `head_H.pt`, `norm.npz`, `backbone_recalibrated.pt`, `config.json`, `DONE.json`); the source model is `final_s0`.
- Clean features: `experiments/joint_source/out/features_final_s{0,1,2}/` (test; seed 0 also validation).
- Results: `experiments/joint_source/results/` (`STATUS.md`, `REPORT.md`, `cv_results.json`, `smoke.json`, `test_clean.json`, `job_info.json`). Log: `experiments/joint_source/out/run.log`.
- Safe to commit: `experiments/joint_source/code/`, `splits/`, `results/` and `check/train2.md`. Never commit `experiments/joint_source/out/`.
