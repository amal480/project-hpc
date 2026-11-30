# Head-level TTA baselines: protocol

> **K400, old split (2026-11-30):** this protocol, its unit tests and Fisher caches use the frozen-K400
> heads of SPEC check 3, trained with the old held-out split (`splits/old_heldout20_randomstate0.txt`,
> 15 of 20 classes). On hold until the THUMOS source model is chosen (`train.md`); then the heads,
> normalisation, split (`splits/heldout20.txt`) and Fisher matrices are replaced and the tests re-run.

Written 2026-11-27. Scope: test-time adaptation of the **streaming head only**, on the stored `feat_last`
features (SPEC.md §5–§8). No backbone, no raw video. Base paper: EATA-C (Tan et al., TPAMI 2025).
Code: this folder, `experiments/head_tta/` (`htta_data.py`, `htta_methods.py`, `htta_run.py`, `htta_test.py`, `htta_report.py`, `htta_queue.sh`).
Old laptop code in `experiments/laptop_baseline/tta_head.py` and `.../stream.py` was used for ideas only. It had at least one
bug: EATA's redundancy threshold was 0.5 instead of the paper's 0.05.

## 1. Setup

| Item | Choice |
|---|---|
| Features | `data/features/feat_last/<condition>/<video>.npy`, `[T, 2048]` float16, T from the files (SPEC §2) |
| Head | GRU head of SPEC check 3 (`experiments/features/out/heads/head_feat_last_s{0,1,2}.pt`): proj (Linear 2048→512, LayerNorm, ReLU, Dropout 0.2), GRU 1024, Linear → 21 (background + 20). Trained on clean validation `feat_last` (180 videos; 20 held out by `RandomState(0)` for epoch choice), input standardised with the clean mean/std of those 180 videos. Same setup as here, so the heads are reused unchanged. |
| Source accuracy | clean test mAP 51.6 ± 1.7 (3 seeds; SPEC §8) |
| Seeds | Tuning: head seed 0. Final test tables: head seeds 0, 1, 2 (mean ± std). The seed also fixes EATA-C's sub-network sampling and the Fisher windows. |
| Adapted parameters | The affine parameters of the head's only normalisation layer (LayerNorm γ, β: 512 + 512). Everything else frozen. |
| Classes | 21-way softmax (background + 20 actions), the head's training output. All entropies and thresholds use C = 21. |

## 2. Streams

| Stream | Content |
|---|---|
| (a) persistent | the whole video under one corruption (one of 12 types × levels 3, 5), plus a `clean` stream |
| (b) switch | clean for steps `0 .. T//2 - 1`, corrupted from `T//2` on (same corruption and level) |

Videos are processed one 0.25 s step at a time, **causally**: the prediction for step t uses only steps ≤ t and
is made before any update that uses step t (unit test 2). Videos are played in a fixed order, sorted by name
(validation 200 videos, 167,037 steps; test 212 videos, 183,643 steps). The GRU memory is reset at the start of
every video, as in training.

## 3. Reset policy: both are reported

| Policy | What is carried from one video to the next |
|---|---|
| continual | adapted LayerNorm parameters, SGD momentum, EATA's moving-average prediction m. Videos concatenated in the fixed order. Never reset. (EATA-C's "lifelong" setting, without domain resets.) |
| episodic | nothing. Head, optimiser and m are reset to the source at every video (EATA-C's "episodic" setting, at video granularity). |

Both are cheap: a full validation run takes 3–16 s, measured. So every gradient method (TENT, EATA,
EATA-C) is tuned **and** tested under both policies, each with its own tuned setting. NoAdapt and LAME have no
state, so policy does not apply ("none"). LAME's window never crosses a video boundary.

## 4. Methods

All three gradient methods share the streaming scheme:

- **Window instead of batch.** A window of the W most recent steps stands in for the paper's mini-batch.
  Windows do not overlap, so every step is in at most one update, as every test sample is in the papers.
- **Predict, then update.** The steps of a window are predicted first; the update on that window comes
  after. This is the same order as the official code, where outputs come from the pre-update parameters.
- **Memory.** The window's forward pass starts from the live GRU memory (detached). The last window of a
  video may be shorter than W and is still used.
- **Optimiser.** SGD with momentum 0.9 for all three methods, as in the papers.

No method has any fix for background imbalance or temporal correlation. Loss, sample selection and
regulariser follow each paper exactly; only the items in the deviation tables differ.

### 4.1 NoAdapt
Source head, never updated. Reference for every table.

### 4.2 LAME (Boudiaf et al., CVPR 2022; official code `fiveai/LAME`, `src/adaptation/lame.py`)
Output-only correction, no parameters change. For the batch, with source probabilities p_i and L2-normalised
features f_i:

- **Objective:** minimise `Σ_i KL(z_i ‖ p_i) − λ Σ_ij w_ij z_iᵀz_j`.
- **Update:** `z_i ← softmax(log p_i + λ Σ_j w_ij z_j)`, with λ = 1, starting from z = p.
- **Stopping:** at most 100 iterations; stop when |E − E_old| ≤ 1e-8 |E_old|. E is the code's `entropy_energy`.
- **Affinity, rbf:** `w_ij = exp(−‖f_i − f_j‖² / 2σ²)`, where σ is the mean distance to the k-th nearest point (self included).
- **Affinity, kNN:** `w_ij = 1` for the k nearest neighbours (self excluded). Not symmetrised.

| | Paper / official code | Ours | Why |
|---|---|---|---|
| Batch | 16 i.i.d. images (code default `BATCH_SIZE = 16`); every image in the batch gets its corrected output | sliding window of the last W steps of the current video; only the newest step's z_t is output | causal per-step output; each step is decided when it arrives |
| Features | penultimate backbone features | GRU memory h_t (the classifier's input) | the head's penultimate layer |
| Affinity, k | `rbf`, k = 5 (`defaults.py`, `overall_best.yaml`) | same (paper setting); tuned over {rbf, kNN} × k {3, 5, 10} × W {16, 64} | none |
| First step of a video | n/a | window of 1 point: output p unchanged | σ = 0 is undefined for a single point |
| Classes | dataset classes | 21 incl. background | the head's output |

### 4.3 TENT (Wang et al., ICLR 2021)
Loss: mean prediction entropy of the batch, `H(ŷ) = −Σ_c p(y_c) log p(y_c)` (TENT Eq. 2), one SGD step per batch.

| | Paper | Ours | Why |
|---|---|---|---|
| Parameters | BatchNorm affine (γ, β) **and** normalisation by test-batch statistics | LayerNorm affine (γ, β) only | the head has no BatchNorm; LayerNorm normalises each step on its own, so there are no batch statistics to replace |
| Batch | 64 i.i.d. images (ImageNet-C) | window of W = 64 consecutive steps (paper setting); tuned W ∈ {16, 64} | streaming: only past steps exist, and they are temporally correlated (not corrected, as instructed) |
| lr | SGD 0.00025, momentum 0.9 (ResNet-50, batch 64; EATA-C §V lists the same for TENT) | same (paper setting); tuned lr ∈ {2.5e-4, 1e-3, 4e-3, 1.6e-2} | none |
| Classes | 1000 | 21 incl. background | the head's output |

### 4.4 EATA (Niu et al., ICML 2022; equations as numbered in EATA-C; official code `mr-eggplant/EATA`)
Objective (Eq. 9): `min S(x) E(x; Θ) + β R(Θ̃, Θ̃°)`, where

- S(x) = S_ent(x) · S_div(x) (Eq. 7).
- S_ent(x) = exp(−(E(x) − E0)) · 𝟙{E(x) < E0} (Eq. 3).
- S_div(x) = 𝟙{|cos(f(x), m^{t−1})| < ε} (Eq. 6).
- m^t = mean of the selected predictions at t = 1, then m^t = 0.1 ȳ^t + 0.9 m^{t−1}.
- R = Σ_i ω_i (θ_i − θ_i°)² (Eq. 8), with ω_i = (1/Q) Σ_q (∂ CE(f_{Θ°}(x_q), ŷ_q) / ∂θ_i)² (Eq. 10).

Order of operations as in the official code: entropy filter first, then the redundancy filter among the
reliable samples. m is updated with the samples that pass both filters, and there is no update if none pass.
Unit test 4 checks this against a line-by-line transcription of the official `forward_and_adapt_eata`:
same selections and parameters.

| | Paper | Ours | Why |
|---|---|---|---|
| Parameters | normalisation-layer affine (BN for ResNet) | LayerNorm affine | the head's only normalisation layer |
| Batch | 64 images | window W = 64 steps (paper); tuned W ∈ {16, 64} | streaming |
| E0 (class-dependent) | 0.4 · ln C, C = 1000 → 2.76 | 0.4 · ln 21 = 1.22 | the threshold is defined relative to ln C; C = 21 here |
| ε (redundancy) | 0.05 | 0.05 (paper); tuned ε ∈ {0.05, 0.5, 0.95} | with 21 classes and mostly-background predictions, cosines to m are close to 1, so the paper ε passes almost nothing: **1 update in 167,037 validation steps** (measured). Larger ε is a tuning value, not a change of the method. |
| β | 2000 | 2000 (paper); tuned β ∈ {500, 2000} | none |
| Fisher data | Q = 2000 clean ImageNet images in batches of 64, the source model's hard pseudo-labels; squared batch gradient averaged over batches (official code) | Q = 2000 steps of the 20 **clean held-out validation videos** (not trained on; used only to pick the head's epoch), random windows of W steps run from the source memory, hard pseudo-labels, squared window gradient averaged over windows | in-distribution clean data, same batch shape as an update |
| lr | SGD 0.00025, momentum 0.9 (ResNet-50) | same (paper); tuned lr ∈ {2.5e-4, 1e-3, 4e-3, 1.6e-2} | none |

### 4.5 EATA-C (Tan et al., TPAMI 2025, arXiv 2403.11491 v2): base paper
Objective (Eq. 15): `min S_c(x) [ L_c(x) + α C(x) E(x; Θ_sub) ] + β R(Θ̃, Θ̃°)`, where

- L_c(x) = KL(ŷ_sub ‖ ŷ_fuse) (Eq. 11).
- ŷ_fuse = (ŷ + (1 − p) ŷ_sub) / (2 − p) (Eq. 12). The full prediction ŷ is detached; only the sub-network gets gradients.
- C(x) = +1 if argmax ŷ = argmax ŷ_sub, −1 otherwise (Eq. 14). This is the min-max entropy of Eq. 13: entropy is minimised where full and sub-network agree and maximised where they disagree.
- S_c(x) = S_div(x) · 𝟙{E(x; Θ) < E0} (Eq. 16). There is no exp weight.
- R is EATA's Fisher term (Eqs. 8, 10).

The full network runs without gradient and gives the prediction. The sub-network is sampled per window and
runs with gradient; the loss is averaged over the selected steps. Unit test 5 checks the special case: with
drop rate 0 the KL term vanishes, C = +1 everywhere, and the update equals TENT with lr · α to 4e-9.

| | Paper | Ours | Why |
|---|---|---|---|
| Sub-network | stochastic depth: random residual blocks dropped, ratio 0.2 (ImageNet, ResNet-50 and ViT) | the head's own dropout on the projection output (512 units), p = 0.2, a new mask per step, sampled per window | the head has no residual blocks. Dropout at 0.2 is the sub-network family the head was **trained** with, as their ResNet-50 was trained with stochastic depth. |
| p in Eq. 12 | "a constant for smoothing", value not stated, no official code | p = 0.2 (= the drop ratio) | our reading; stated as an assumption |
| ŷ_sub inside ŷ_fuse | detach not stated (text: "detach the gradient from ŷ") | not detached | follows the text literally |
| Sub-network forward | on the selected samples only (Alg. 1) | on the whole window, loss on the selected steps only | a GRU needs the whole sequence to produce the memory at the selected steps |
| E0 | "0.4/0.5 × ln C" (mapping to ViT/ResNet not stated) | 0.4 · ln 21 | as EATA; C = 21 |
| ε | 0.07 (ResNet-50) | 0.07 (paper); tuned ε ∈ {0.07, 0.5, 0.95} | as for EATA: the paper ε selects almost nothing (measured: 1 update on validation) |
| α, β, Fisher Q | α = 0.1, β = 50, Q = 2000 | same (paper); tuned β ∈ {50, 500} | none |
| lr, batch | SGD 0.005, momentum 0.9 (ResNet-50), batch 64 | same, window W = 64 (paper); tuned lr ∈ {1.25e-3, 5e-3, 2e-2, 8e-2}, W ∈ {16, 64} | streaming |
| Parameters | normalisation affine parameters | LayerNorm affine | as above |

## 5. Metrics (per run)

| Metric | Definition |
|---|---|
| mAP | per-step AP over the 20 action classes (classes with ≥ 1 positive), Ambiguous steps ignored, ×100. Same as SPEC check 3. |
| Background share | % of (valid) steps whose argmax is background, next to the ground-truth background % |
| Missed-action rate | % of ground-truth action steps whose argmax is background |
| False-alarm rate | % of ground-truth background steps whose argmax is an action |
| ECE | top-1 expected calibration error, 15 bins, on the 21-way argmax (EATA-C's calibration claim) |
| Switch stream | additionally mAP and background share on the clean part and the corrupted part separately |
| Selection | updates made, steps seen, steps selected (EATA/EATA-C), sub-network disagreements (EATA-C) |
| Time | batch-1 latency per step: prediction ms + update ms at the end of each window (LAME: one window solve every step); worst step vs the **250 ms** deadline. Measured on an A100 in `htta_test.py` (`results/unit_tests.json`); runs themselves are batched by window, which gives identical outputs (unit test 1). |

Background share, missed-action and false-alarm rates are argmax decisions without class-dependent
thresholds, as instructed (no imbalance fixes).

## 6. Tuning protocol (SPEC §4)

- **Data:** validation videos only, head seed 0, persistent stream.
- **Conditions:** the 7 tuning types (Gaussian noise, defocus blur, motion blur, rain, contrast, JPEG, H.265 ABR)
  × levels 3 and 5, **pooled**: 14 conditions.
- **Selection:** for each method and reset policy, the grid setting with the highest **mean mAP over the 14**
  is chosen (`results/chosen.json`). The same setting is used for both test levels and all 3 seeds. No
  per-level or per-corruption tuning, and test is never looked at.
- **Two settings per method:** (1) the paper's own hyper-parameters (`PAPER` in `htta_run.py`; ResNet-50 /
  ImageNet values where the paper lists several), and (2) the tuned setting. Both are reported. The paper
  setting is always one point of the grid.

| Method | Grid | Settings |
|---|---|---|
| LAME | affinity {rbf, kNN} × k {3, 5, 10} × W {16, 64} | 12 |
| TENT | lr {2.5e-4, 1e-3, 4e-3, 1.6e-2} × W {16, 64} | 8 |
| EATA | lr {2.5e-4, 1e-3, 4e-3, 1.6e-2} × W {16, 64} × ε {0.05, 0.5, 0.95} × β {500, 2000} | 48 |
| EATA-C | lr {1.25e-3, 5e-3, 2e-2, 8e-2} × W {16, 64} × ε {0.07, 0.5, 0.95} × β {50, 500} | 48 |

Fixed (not tuned): E0 = 0.4 ln C, momentum 0.9, Fisher Q = 2000, EATA-C α = 0.1, drop 0.2, p = 0.2.

## 7. Run list

| Stage | Runs | Content |
|---|---|---|
| val (tuning) | **3,094** | LAME 12 × 14 = 168; TENT 8 × 2 policies × 14 = 224; EATA 48 × 2 × 14 = 1,344; EATA-C 1,344; NoAdapt 14 |
| select | — | `chosen.json`: best setting per method and policy |
| test (final) | **2,205** | 15 method rows (NoAdapt; LAME paper/tuned; TENT, EATA, EATA-C × paper/tuned × continual/episodic) × 3 seeds × (persistent: clean + 24, switch: 24 = 49 streams) |

Each run writes one JSON to `results/{val,test}/<run id>.json` (in this folder). The run id encodes method, setting,
hyper-parameters, condition, stream, policy and seed. Per-step probabilities are not stored.

**Execution:** one detached container `tve25csai03_headtta` runs `experiments/head_tta/htta_queue.sh`:

1. validation with 4 worker processes;
2. `select`;
3. test with 4 workers;
4. `htta_report.py`, which writes `results/report.md`.

Workers claim groups of runs that share features (split, condition, stream, seed) through lock files, and
finished runs are skipped, so the queue is resumable. Log: `logs/headtta.log`.

## 8. Reported tables

All from `results/report.md`:

- **Tuning:** the chosen settings and their validation mAP, next to the paper setting's.
- **Test, per stream (persistent, switch) and level (3, 5):** mAP mean ± std over 3 seeds for all 12 corruptions,
  the mean of 12, family means (noise / blur / weather + digital / compression) and clean.
- **Decision-level rates:** background share, missed-action rate, false-alarm rate and ECE; for the switch
  stream, also clean-part and corrupted-part mAP.
