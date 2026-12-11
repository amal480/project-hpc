# ours_tta5: clean check of Boost-ML, Smooth, Smooth-ML (design and open choices)

Written 2026-12-11, before any run on data. Only CPU unit tests on small synthetic videos ran before it. Settings are
fixed in `results/frozen_config.json` (SHA-256 in `frozen_config.json.sha256`), written by `driver6.py --freeze`. The
driver refuses to run if the code, a fold-model file or the layer1 alarm reference changed afterwards.

This job uses validation videos only: no test video and no corrupted data. It reports and stops.

## Data check (done before writing this)

All present:
- the 4 fold models (`backbone.pt`, `head.pt`, `norm.npz`; hashes checked against `baseline.json` at start);
- `fold_membership.json` (150 trained_on and 50 unseen per fold, all among the 200 validation videos);
- the 200 validation videos (frames decoded live by `frames.py`, as in earlier clean checks);
- the saved clean validation features for the NoAdapt guard;
- the group-1 alarm reference;
- ours_tta3's clean-check units, for the NoAdapt comparison.

## Rows (fixed by the job text)

Every row mixes as ours_tta3's BN-prior: current-frame moments of the BN input, all BN layers, N/(N+1) source weight,
variance floor 1e-5 (engine3, unchanged). Mixing starts at step 8.

| Row | N per step |
|---|---|
| NoAdapt | source network |
| BN-prior N=16 | 16 (ours_tta3) |
| Boost | 16, or 8 while the layer1 alarm level is strong (ours_tta3) |
| **Boost-ML** | 16, or 8 while the multi-layer alarm level is strong |
| **Smooth** | 16 − 8·clip((d − mild)/(strong − mild), 0, 1), with the layer1 score d and ours_tta3's layer1 thresholds |
| **Smooth-ML** | as Smooth, with the combined score r and the Boost-ML thresholds |

## Open choices (decided here, before any run)

1. **Layer1 alarm (Boost, Smooth):** ours_tta3 / group 1 unchanged: same reference file (SHA-256 checked) and thresholds,
   mild = p99, strong = 2 × mild.
2. **Multi-layer alarm input:** the outputs of layer1, layer2 and layer3 of the unadapted network, taken from the NoAdapt
   pass, which computes these layers anyway.
   - Per channel: the mean, and the spatial std with torch's default unbiased estimate, exactly as the layer1 alarm
     (`Backbone.g_of`). That gives 512, 1024 and 2048 values.
   - Computed in float32 and converted to float64 for the score, as the layer1 alarm.
   - The NoAdapt features from this pass are bitwise equal to `Backbone.source` (unit test).
3. **Multi-layer reference:** computed live per fold model, from a strict-float32 source pass (source statistics, no
   adaptation) over its 150 clean training videos.
   - mu_s and var_s come from the sums over all training steps (population variance), with var_s floored at 1% of its
     median.
   - The layer1 part is recomputed with the same procedure as group 1's reference; its p99 is reported against group 1's
     threshold as a cross-check.
4. **Score:** d_l,t is group 1's AlarmScore (rho 0.05, bias-corrected running average, reset per video).
   - p99_l is the 99th percentile over training steps with t ≥ 8.
   - r_t = max_l d_l,t / p99_l. Mild is the 99th percentile of r over the same steps; strong is 2 × mild.
5. **Boost-ML levels:** ours_tta3's AlarmLevel on r_t (up after 4 steps, down after 8 steps below 0.8×, counting from
   step 8). N = 8 while the level is strong, else 16. The level after step t−1 decides step t.
6. **Smooth timing:** the score after step t−1 is used only once it comes from a post-warm-up step (t−1 ≥ 8).
   - So step 8 uses N = 16, and N can first drop at step 9 (job unit test: "Smooth at step 9").
   - Steps 0–7 use the source statistics. Smooth has no levels or counters.
7. **No NaN with infinite thresholds:** clip((s − mild)/(strong − mild), 0, 1) is computed as 0 if s ≤ mild, 1 if
   s ≥ strong, and the ratio otherwise. Infinite thresholds therefore give N = 16 (never NaN). The runner refuses
   non-finite N.
8. **"Exactly" in the unit tests:** rows that must be equal are each run alone in one lane and compared bitwise.
   - "NoAdapt == ours_tta3 NoAdapt" is tested on synthetic videos against ours_tta3's runner, bitwise, together with
     BN-prior and Boost.
   - In the real clean check, each fold unit's NoAdapt must be bitwise equal to ours_tta3's clean-check unit, or the job
     stops. BN-prior and Boost are compared there too (the lane layout differs, so the maximum difference is reported).
   - "Batched == single" uses a tolerance of 1e-4 on CPU and 1e-3 on GPU.
9. **Clean check:** each fold model runs on its 50 unseen clean validation videos, with all 6 rows in one unit (packed
   lanes as ours_tta3, strict float32).
   - Per fold and mean: mAP, accuracy, class-balanced accuracy, predicted-background %.
   - Pass: mean loss ≤ 0.5 mAP vs NoAdapt.
   - The per-unit NoAdapt guard (live vs saved features within 0.1 mAP) stops the job if it fails.
10. **Alarm shares (steps t ≥ 8):**
    - Boost and Boost-ML: shares at mild and strong; a start is the level going from none to mild or strong.
    - Smooth rows: "mild" = 8 < N < 16 and "strong" = N = 8, plus the mean N; a start is N dropping below 16.
11. **Runner fix:** runner6 copies each video's step counters before zeroing them. On CPU, `.cpu().numpy()` returned a
    view, so ours_tta3's runner4 lost the counters in CPU tests only; GPU runs were unaffected.
12. **Hardware:** GPU 4, the user's choice on 2026-12-11; it is shared with another user's job. Container
    `tve25csai03_ours_tta5`, 8 frame-decoding workers.

## Laptop cross-check (job text)

fold0, 150 training videos, 128,451 steps: p99 layer1 2.995, layer2 2.353, layer3 1.508; combined mild 1.140. The report
gives all 4 folds next to these values.

## Files

| File | What |
|---|---|
| `code/c5.py` | rows, paths |
| `code/alarm5.py` | multi-layer alarm, reference, schedules |
| `code/runner6.py` | runner4 plus the multi-layer alarm and schedules |
| `code/tests5.py` | unit tests |
| `code/driver6.py` | stages and report |
| `code/run6.sh` | container entry |
