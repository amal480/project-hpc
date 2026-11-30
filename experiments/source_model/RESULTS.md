# Source model: results (train.md Step 4)

Split: `splits/heldout20.txt` (20 held-out videos, all 20 classes). Clean data only. Held-out mAP is the selection metric; test mAP is reported, never used.

| Model | Held-out mAP (mean ± std) | per seed | Clean test mAP (mean ± std) | per seed | Seeds |
|---|---|---|---|---|---|
| Frozen K400 + GRU (new split) | 53.0 ± 0.9 | 53.5, 51.8, 53.7 | 52.5 ± 0.6 | 52.1, 52.1, 53.4 | 3 |
| (a) BN recalibrated + GRU | 55.2 ± 0.6 | 55.8, 55.3, 54.4 | 51.1 ± 0.9 | 51.0, 50.0, 52.3 | 3 |
| (b) fine-tuned layer3–4 + GRU, joint head, seed 0 (on `features_b`) | 56.7 | – | 53.8 | – | 1 |
| (b) joint head, seeds 0–2, best-epoch held-out on the cache path | 56.5 ± 0.4 | 57.1, 56.1, 56.4 | – | – | 3 |
| (b) features + fresh GRU | 55.0 ± 0.5 | 55.2, 54.3, 55.3 | 52.3 ± 0.6 | 52.8, 51.4, 52.6 | 3 |

## Decision changed (2026-11-30, by the project lead): source model = (b)

The pre-registered rule gave (a) (below). It was overridden: the held-out scores of (a) and of "(b) features +
fresh GRU" are tied (55.2 vs 55.0), and (b) is the standard TTA setup (a backbone fine-tuned on the target
dataset), with BN running statistics identical to (a)'s. Observations:

- **Source model:** the seed-0 (b) backbone (`out/ckpt_b_backbone_s0.pt`, best epoch 6), with the seed-0 joint
  head (`out/ckpt_b_head_s0.pt`, normalisation `out/head_a_norm.npz`) as the main head. Its clean test reference
  is **53.8** (one seed).
- **Seed spread:** the 3 fresh-GRU heads trained on the (b) features give 52.3 ± 0.6 clean test mAP.
- **Other references:** frozen K400 52.5, (a) 51.1 clean test mAP.
- **Val→test gap:** the BN statistics were recalibrated on validation videos and stay the same in (b)
  (`stats_last` of (b) equals (a)'s bit for bit), so the gap may come from a shift between validation and test.
- **Joint vs fresh GRU:** the 1.7 held-out gap (56.7 vs 55.0) comes from picking the best of 10 noisy held-out
  checks (per-epoch curves swing 50–57). It is not a train/eval mismatch: the backbone is in eval mode
  throughout, and the joint head scores 56.7 on raw-video features vs 57.1 on the cache path.

## Pre-registered rule outcome (rule fixed 2026-11-30, before any results)

(b) features + fresh GRU held-out mean **54.96** vs threshold (a) 55.17 + 1.0 = **56.17** → (a) by the rule; overridden to (b), see above.

## Stage 2: held-out mAP per epoch (cache path; epoch 0 = start, not eligible)

| Seed | ep 0 | ep 1 | ep 2 | ep 3 | ep 4 | ep 5 | ep 6 | ep 7 | ep 8 | ep 9 | ep 10 | best epoch | best |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 55.4 | 55.1 | 55.5 | 55.9 | 53.0 | 51.4 | 57.1 | 54.6 | 53.1 | 54.2 | 51.1 | 6 | 57.1 |
| 1 | 55.3 | 49.8 | 52.2 | 52.3 | 54.9 | 56.1 | 55.5 | 55.3 | 52.6 | 53.2 | 54.3 | 5 | 56.1 |
| 2 | 55.3 | 52.2 | 51.2 | 54.2 | 55.2 | 53.7 | 52.1 | 50.5 | 53.0 | 51.8 | 56.4 | 10 | 56.4 |

Stage 2 time and memory: seed 0: 14.7 min, peak 6.6 GiB, 0.16 s data + 0.69 s GPU per iteration, frozen-parts max |diff| 0; seed 1: 14.8 min, peak 6.6 GiB, 0.16 s data + 0.70 s GPU per iteration, frozen-parts max |diff| 0; seed 2: 14.7 min, peak 6.6 GiB, 0.16 s data + 0.70 s GPU per iteration, frozen-parts max |diff| 0

## 2.1 BN change (K400 → (a))

| Stage | BN layers | var rel. change mean / median | mean rel. change mean / median | mean shift in K400 std |
|---|---|---|---|---|
| stem | 1 | 0.168 / 0.136 | 0.819 / 0.565 | 0.037 |
| layer1 | 10 | 0.058 / 0.038 | 0.441 / 0.022 | 0.019 |
| layer2 | 13 | 0.052 / 0.034 | 0.223 / 0.014 | 0.010 |
| layer3 | 19 | 0.047 / 0.032 | 0.083 / 0.012 | 0.009 |
| layer4 | 10 | 0.063 / 0.046 | 0.176 / 0.033 | 0.016 |

## Frame cache check (frozen K400 on cached frames vs stored features)

- video_validation_0000051: feat_last cosine 0.9916 (min 0.9745), stats_last 0.9994 (min 0.9984)
- video_validation_0000154: feat_last cosine 0.9953 (min 0.9797), stats_last 0.9997 (min 0.9995)
- Starting point through the stage-2 cache path: held-out 55.42 (stored features: 55.78, seed 0)
