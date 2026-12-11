# Redesign #2 (ours_tta4): design and open choices

Written 2026-12-10, before any run on data. Only synthetic-input work ran before it: CPU unit tests on small synthetic
videos, and an engineering timing prototype (`dev/proto_c.py`: random-weight ResNet-50, random input) used only to
pick how row C is batched. Settings, rows and rules are fixed in `results/frozen_config.json` (SHA-256 in
`frozen_config.json.sha256`), written by `driver5.py --freeze`. The driver refuses to run if the code, a model file, the
alarm reference or a row changed afterwards. Nothing here was chosen on test videos or corrupted data.

## Why

Version 2 (ours_tta3), level 5, mean of the 12 corruptions: NoAdapt 13.61, BN-prior N=16 21.79, BN-prior + alarm boost
22.66. The forced-on clean check with the current frame at N=8 lost 1.89 mAP (limit 2.0). An earlier laptop diagnostic
(always-on full replacement, one stage at a time, clean validation) found layer4 the most fragile stage: replacing it
alone gave 54.95 → 8.59 mAP; layer3 gave 45.08; the stem and layers 1–2 gave about 50.
- **Option 1** keeps BN-prior and the boost but leaves layer4 at the source.
- **Option 2** is a gradient-based method: ViTTA, made causal.

## Rows (fixed by the job text)

| Row | What |
|---|---|
| NoAdapt | source network (version 2's outputs, reused) |
| BN-prior N=16 | version 2's row, reused |
| BN-prior + alarm boost | version 2's row, reused |
| **A: BN-prior-L4src** | as BN-prior N=16 (current frame, on from step 8), every BN layer of layer4 at the source statistics |
| **B: Boost-L4src** | as the boost row (N=16; N=8 while the alarm is strong), layer4 at the source statistics |
| **C: ViTTA-causal** | source model plus one gradient step per frame on a feature-statistics alignment loss (below) |

## Open choices (decided here, before any run)

### Comparison rows and alarm

1. **Comparison rows are reused, not re-run.** NoAdapt, BN-prior N=16 and boost are read unchanged from version 2's
   test units (`ours_tta3/out/units/g1v2_persistent_s5__<condition>`).
   - Those units were finished with version 2's frozen code (`4c4a3051b800`); the driver checks this and records each
     file's SHA-256 (`results/comparison_rows.json`).
   - So the rows are bit-identical by construction.
   - In every A/B test unit, this job's live NoAdapt probabilities and alarm levels must be bitwise equal to version 2's
     (same frames, model and code path), or the job stops, since then reuse would not be valid.
   - Re-running the rows in a different lane layout would not be guaranteed bitwise equal on the GPU.
2. **The alarm is identical to version 2 and group 1.**
   - Same reference file (SHA-256 checked) and thresholds (mild = p99, strong = 2 × mild), up after 4 steps, down after
     8 steps below 0.8×, warm-up 8 steps.
   - Delay 1: the level after step t−1 decides step t.
   - B's schedule is the boost row's, N = [16, 16, 8] for none / mild / strong, on from step 8.

### Rows A and B

3. **"Layer4 at source"** covers all 10 BN layers of layer4 (3 blocks × 3, plus `layer4.0.downsample.1`). They use the
   source running mean and variance exactly (as N = 0), at every step.
   - The stem and layers 1–3 mix exactly as BN-prior: the current frame's moments of the BN input, N/(N+1) source weight,
     variance floor 1e-5 (version 2's engine3, unchanged).
   - Unit tests: without the flag the engine is bitwise version 2's; with it, stem to layer3 are bitwise BN-prior and
     every layer4 BN uses the source statistics bitwise.
4. **"A/B layer4 BN outputs equal source-statistics outputs"** is tested as follows: the mean and variance given to every
   layer4 BN call of an A/B lane are bitwise the source running statistics. The same kernel with the same statistics
   gives the source-statistics output.
5. **Forced-on check of B's strong setting:** current frame N=8, layer4 at source, on at every step from step 8. If it
   fails, B is dropped, since this is B's own setting; A is not affected.

### Row C (ViTTA made causal; official code github.com/wlin-at/ViTTA read on 2026-12-10)

6. **BN output, not input.** The official hook (`CombineNormStatsRegHook_onereg`) uses
   `input[0] if self.before_norm else output`, and `--before_norm` defaults to False. So C aligns BN outputs.
7. **Layers:** every `BatchNorm2d` whose module name contains `layer3` or `layer4`. This follows the official
   `choose_layers` plus a substring match on `chosen_blocks = ['layer3', 'layer4']`, so downsample BNs are included.
   That is 29 layers: 19 in layer3 and 10 in layer4.
8. **Frame statistics:** per channel, the mean and the biased variance (`unbiased=False`, as official) over H × W of the
   current frame's BN output. The official code reduces over N × T × H × W of a 16-frame clip; here a step is one frame.
9. **Source statistics** come from the same per-frame quantities, averaged over all frames of the model's clean training
   videos, the alarm reference's lists: the source model uses all 200 validation videos, fold model k its 150 trained_on
   videos.
   - The model is unadapted, in eval mode, strict float32, on the same clean frames (`frames.py`).
   - This is the official procedure: `ComputeNormStatsHook`, a batch-size-weighted average of per-batch means and
     biased variances, at the granularity of the target statistics (one frame here).
   - Computed once (stage 0); the file's SHA-256 is recorded in `results/vitta_source_stats.json` and in every C unit.
   - Note: the official script's comment says "train", but its code loads `split='val'`. The job text (training videos)
     is followed here.
10. **Running estimates:**
    - μ_t = 0.1·F_t + 0.9·μ_{t−1}, variance likewise. Momentum 0.1 is the official default `momentum_mvg`.
    - The previous value is detached and the current frame's term is not, as in the official `MovingAverageTensor`.
    - The estimates start at the first adapted frame's statistics (step 8: μ_8 = F_8), as the job text says. The official
      code starts at 0 instead; that difference is noted.
11. **Loss:** for each layer, `L1(var, var_src) + L1(mean, mean_src)`, with `nn.L1Loss(reduction='mean')`, i.e. the mean
    over channels; the variance term comes first, as in the official `compute_regularization`.
    - The layers are summed in module order (official `loss_reg += ...`), with `lambda_feature_reg = 1`.
    - The official prediction-consistency term (default weight 0.1) is not used, because it needs resampled or augmented
      clips, which is not causal (job text).
12. **Optimizer:** the official default (`update_only_bn_affine` False) is
    `torch.optim.SGD(model.parameters(), lr, momentum=0.9, weight_decay=5e-4)`, with nesterov False and dampening 0.
    - lr is 5e-5 (job text; also the official default).
    - It covers all backbone parameters, including BN weights and biases.
    - It is implemented as a per-lane masked update; the unit test checks it is bitwise equal to `torch.optim.SGD` for
      identical gradients.
    - One gradient step per frame (official `n_gradient_steps = 1`).
13. **BN mode:** the official code calls `model.train()` and then puts every BN in eval (`fix_BNS` True). BN layers
    normalise with the source running statistics and never update them. ResNet-50 has no dropout, so this equals eval
    mode, which is used here. BN running statistics never change.
14. **Order per step t ≥ 8:**
    1. Forward with gradients on frame t.
    2. Loss and backward.
    3. SGD step.
    4. A no-grad forward with the updated weights gives step t's features: "inference right after adapting", like the
       official second, no-grad pass.
    - This is causal: only frames ≤ t are used.
    - Steps 0–7: the plain source model, with no statistics and no update. The GRU head is never updated.
15. **Episodic:** at the start of every video the weights, the momentum buffers and the running estimates are reset.
    The official `tta_online` keeps the model, the optimizer and the estimates across all videos of one corruption run,
    and restarts at each corruption. That difference is noted.
16. **Input:** one frame per 0.25 s step (the last frame of each 6-frame chunk), 224 × 224, as for all rows. The official
    code uses 16-frame clips with 2 augmented views (TANet); here the backbone is a 2-D TSN ResNet-50 and the stream is
    causal.
17. **Features:** the layer4 output averaged over H × W, as `Backbone.source`. The head is the fixed GRU.
18. **Batching:** the lanes of C (one per video slot, 16 per forward) each hold a private copy of all weights.
    - They run with `torch.func.vmap`; this was chosen on the synthetic prototype: 14 ms per lane-step at 16 lanes
      against 40 ms one at a time.
    - `cudnn.deterministic = True` for C.
    - Unit tests: vmapped gradients equal plain autograd (relative 1e-7), and batched lanes equal single-lane runs within
      float tolerance.
    - On out-of-memory the lane count is halved (minimum 4). This is engineering only; it is recorded in each unit.

### Checks, test and reporting

19. **Unit-test tolerances:** "exactly" means bitwise wherever the same computation runs (A/B vs version-2 rows, reset,
    causality). For C:
    - "learning rate 0 == NoAdapt": the weights are bitwise unchanged at every step, and the probabilities match
      NoAdapt within float tolerance, since the vmapped kernel differs from the source pass.
    - The end-to-end comparison with the independent reference passes if the features agree to 1e-4 relative and the
      weights to 1e-3 of their own movement. The optimizer is checked bitwise separately.
    - "Batched == single" uses a tolerance of 1e-4 on CPU and 1e-3 on GPU, as versions 1 and 2.
20. **Clean checks:**
    - Each row's mean mAP over the 4 folds is compared with NoAdapt's mean (NoAdapt from the A/B fold units).
    - Normal check: A, B and C each lose ≤ 0.5. Forced check: B's strong setting loses ≤ 2.0.
    - C's latency p99 must be ≤ 250 ms per step.
    - A failing row is dropped and the others continue; nothing is changed.
    - A failed unit test, or the per-unit NoAdapt guard (live vs saved features within 0.1 mAP), stops the job, since
      either means a broken pipeline.
21. **Latency:** batch 1, one lane, on the longest clean validation video; test videos are not used before stage 3.
    - Measured: A; B in its worst case (alarm pass plus N=8 every step); C (adaptation plus prediction at every step);
      BN-prior N=16 and NoAdapt as references.
    - 1,000 steps after 100 warm-up steps; C 300 after 20.
    - The GPU is shared with another user's job, so the times include that load.
22. **Smoke test:** the code path (A/B unit, C unit, analysis, report) on the 2 shortest validation videos, clean only.
    The outputs are deleted and nothing is chosen from them.
23. **Test order (job text):**
    1. A/B units for the 13 conditions (rows A and B only).
    2. `results/REPORT_AB.md`.
    3. A C timing run: 60 steps at the unit lane count, on validation frames.
    4. The estimate in `results/c_estimate.json`.
    5. The 13 C units, each claimed by one worker (`out/claims/`).
    - Extra workers run only on GPUs no other user is using (checked with nvidia-smi before starting one).
    - `FINAL_REPORT.md` is written when all C units are done.
24. **Metrics:** mAP, accuracy, class-balanced accuracy, predicted-background %, and recovered % = (row − NoAdapt) /
    (NoAdapt clean − NoAdapt) × 100. The mean is taken over the 12 per-condition values. Alarm shares are reported for B.
25. **Bootstrap:** paired over the 212 test videos, 1,000 resamples, seed 0 (version 2's code), for the mean of the 12
    corruptions and for clean. Pairs: A − BN-prior, B − BN-prior, B − boost, C − BN-prior, C − NoAdapt, C − B.
26. **Precision:** strict float32 (TF32 off, no autocast). Probabilities are stored in float16, as versions 1 and 2.
27. **Hardware:** GPU 7 (the user's choice, 2026-12-10; another user's job runs on it too). Container
    `tve25csai03_ours_tta4`, 8 frame-decoding workers.

## Files

| File | What |
|---|---|
| `code/c4.py` | rows, paths, settings |
| `code/engine4.py` | MixGroupL4, VittaLanes |
| `code/runner5.py` | runner4 plus the engine choice |
| `code/stats4.py` | ViTTA source statistics |
| `code/tests4.py` | unit tests |
| `code/driver5.py` | stages, workers |
| `code/report4.py` | analysis and reports |
| `code/run5.sh` | container entry |

The code reused from `ours_tta3/code` and `ours_tta2/code` is part of the code hash.

## Amendment (2026-12-10, before any check or test result)

The first launch stopped in stage 0 at a sanity check of the ViTTA source statistics written for this job
(`variance > 0` for every channel): some channel of hooked layer 2 had zero variance. No BN scale weight is zero, so
such a channel has a BN output that is constant within every frame (e.g. a feature map that is always zero). That is
legitimate, and ViTTA has no such check: the channel's variance term compares 0 with the frame's (also ~0) variance. The
check now requires finite values and variance >= 0, and the number of zero-variance channels per layer is recorded in
`results/vitta_source_stats.json`. Nothing was saved or seen from the stopped run (it stopped before writing the
statistics). No setting changed; the config was frozen again because the code hash changed.

Second amendment (2026-12-10 06:45 UTC): the latency stage crashed on a coding error (`del G` for the NoAdapt row,
which has no engine) before writing any latency number. Fixed; config frozen again (only `written` and `code` change).
The ViTTA source statistics (file SHA-256 unchanged) are kept; unit tests rerun under the new code hash.
