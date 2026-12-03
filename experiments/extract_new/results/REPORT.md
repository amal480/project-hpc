# Source-model extraction job: DONE

Written 2026-12-03 08:24:43 (container clock).

## 1. Summary

The source model (`experiments/joint_source/out/runs/final_s0`, fixed in BASELINE.md) was used to extract all 25 test conditions (212 videos) and clean validation for itself and the 4 fold models. Without adaptation it scores 57.35 mAP on clean test, 24.63 on the mean of the 12 corruptions at level 3 and 13.61 at level 5 (old frozen K400: 28.93 / 16.14; old (b): 27.28 / 14.91). All test numbers are reference only.

## 2. Checks and hashes

- **1_corruption_pipeline:** passed: `{"min_cosine": 0.9999998807907104, "steps": 1209}`
- **2_source_pipeline:** passed: `{"min_cosine": 0.9999998807907104, "steps": 403}`
- **3_stats_order:** passed: `{"order": "layer1 mean (0:256), layer1 std (256:512), layer2 mean (512:1024), layer2 std (1024:1536)", "order_confirmed_in_spec_and_code": true, "dims": [1536], "max_abs_diff_source_vs_k400": 0.250732421875}`
- **4_time:** passed: `{"cpu_s_per_step_corrupted": 0.043975737055463426, "cpu_s_per_step_clean": 0.016940395245992262, "sec_per_video_corrupted": 38.093567358851274, "sec_per_video_clean": 14.674457566791306, "workers": 16, "projected_hours": 4.741141906349041, "limit_hours": 16.0}`
- **6_source_validation_vs_joint:** passed: `{"min_cosine": 0.9999998807907104, "videos": 200, "minutes": 4.428743429978689, "workers": 16, "load": 179.92333984375}`
- Source model files unchanged before/after: yes. Hashes: `results/BASELINE.md`.

## 3. No-adaptation table

See `results/NOADAPT.md` (reference only for every test number).

## 4. Time, disk, retries, changes

- Job time: 3.66 h. Disk used by `out/` and `download/`: 84.7 GB. Crashes retried: 0.
- Changes agreed before launch: step counts checked against the measured 183,643 (test) / 167,037 (validation) and each video's clean T (SPEC.md got a one-line note; its new hash is in BASELINE.md); paths `experiments/features/{corruptions,extract,check_map}.py`; test extraction uses `extract.py` unchanged; clean validation uses a small extractor built from `extract.py`'s own functions (decode once, 5 models); tars and models are copies, not links.

## 5. Download folder

`experiments/extract_new/download/`: 118 files, 45.8 GB. See `MANIFEST.md` (sizes, SHA-256, descriptions) and `DOWNLOAD.md` (scp / rsync from Windows, checksum check).

Safe to commit: `experiments/extract_new/code/` and the small files in `experiments/extract_new/results/`, plus `check/extractor.md` and the `SPEC.md` note. Never commit `out/`, `download/`, `*.npy`, `*.npz`, `*.pt`, `*.tar`.

Source model SHA-256 (backbone.pt): `63fe2b988aade17e6aa2f3c0a2bda51af6fdcc7ced4dfa0140eeb142a7e35c2b`.
