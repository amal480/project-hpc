# Baseline: does a streaming action detector degrade under shift?

Preliminary experiment for the Phase I Final Review.

## Setup

| Item | Choice |
|---|---|
| Data | THUMOS'14: 200 validation videos (train head; 20 held out to pick the epoch), 212 of 213 test videos (`video_test_0001292` could not be downloaded; it has only Ambiguous annotations, i.e. no labelled actions) |
| Decision rate | one step every 0.25 s (4 Hz), causal: each step uses only frames up to its end |
| Backbones (frozen) | ResNet-50 (ImageNet, 25.6M params, latest frame) and X3D-S (Kinetics-400, 3.8M params, 13 frames 0.2 s apart) |
| Head | GRU streaming head (projection + LayerNorm, GRU 1024, classifier), trained on clean features only |
| Shifts | five corruptions on **every** test frame, one medium severity: Gaussian noise (std 0.18), motion blur (11 px), defocus blur (radius 4 px), low light (0.3·x^1.5), JPEG (quality 15) |
| Metric | per-step mAP over 20 actions; Ambiguous steps ignored; mean of 3 training seeds |
| Shift score | d_t from the method: EMA of test features vs source mean/variance; threshold = 99th percentile on held-out clean validation video |

## Run

```
python extract_features.py --data D:/TTA --out D:/TTA/features   # several hours; resumable
python train_eval.py --model resnet50
python train_eval.py --model x3d_s
python latency.py                                                # GPU otherwise idle
```

Results are written to `results/`. `corruption_examples.png` shows one frame under each corruption.
