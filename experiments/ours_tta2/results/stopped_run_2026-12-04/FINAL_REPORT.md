# PARTIAL: Ours and the BN baselines on the source model (episodic)

Written 2026-12-04 05:39:04 (container clock). Status **STOPPED**: check '4 unit tests (on the GPU)' failed: {'pass': False, 'failed': ['adaptation off equals the source network'], 'n': 18, 'tests': {'alarm: bias-corrected average': {'pass': True, 'detail': ''}, 'alarm: 4-up / 8-down rules, warm-up ignored': {'pass': True, 'detail': ''}, 'adaptation off equals the source network': {'pass': False, 'detail':.

## 1. Summary

**What ran:** Stage 0 checks, latency, the clean check on the 4 fold models, freeze, and test no test group. Failed checks: ['4 unit tests (on the GPU)'].
**Not in this job (planned for later jobs, each approved separately):** level 3, switch and transient streams, TENT/EATA. They reuse this job's frozen settings, thresholds and delays (`results/frozen_config.json`, hash-checked).

---

## 2. Full tables

## 3. Latency (batch 1)

## 4. Checks

| Check | Result | Detail |
|---|---|---|
| 1 hashes, fold membership, step counts | passed | {"model_sha256": {"source": {"backbone.pt": "63fe2b988aade17e6aa2f3c0a2bda51af6fdcc7ced4dfa0140eeb142a7e35c2b", "head.pt": "9962d34b2012c12b68cda9fa31de9f59dd4abe01acc0f136b13ab36de68d7584", "norm.npz": "139dd43fa9e6978251f22f4d04cbe1faff1a7e6c1991dd95fda413149259640f"}, "fold0": {"backbone.pt": "e7 |
| 2 NoAdapt from saved features reproduces noadapt_source.json | passed | {"max_abs_diff": 0.0005915801247553532, "clean": 57.34610508295391} |
| 3 live frames vs saved features (fp16 and TF32) | passed | {"fails": [], "limits": {"fp16_vs_saved (rule 1, unchanged)": "abs <= 2e-3 + (2e-3 + 2^-11) x /saved/ at every element", "tf32_vs_saved (rule 2, current)": "feature cosine >= 0.999 at every step; statistics relative difference /live - saved/ / max(/saved/, 0.01): 99th percentile <= 1% per case; stat |
| 4 unit tests (on the GPU) | **FAILED** | {"failed": ["adaptation off equals the source network"], "n": 18} |

## 5. Design, hashes, time, disk, rerun

- Design choices: `experiments/ours_tta2/results/DESIGN.md`.
- Job time 0.24 h; disk used by `out/` 25.1 GB; code hash `4f4790fc5e528f4633e50daf80160e56080f6d9b6d6aa5680c5ec86d480646d0`.
- Model SHA-256 (checked at the start and before each test group):
  - source: backbone.pt `63fe2b988aade17e…`, head.pt `9962d34b2012c12b…`, norm.npz `139dd43fa9e69782…`
  - fold0: backbone.pt `e744de875d39f8a9…`, head.pt `ef083334d47bf97c…`, norm.npz `6e10efb4f8f2e968…`
  - fold1: backbone.pt `b850102963ac8cfa…`, head.pt `7a8ee9316ad26a7d…`, norm.npz `ac987ac1a10091bb…`
  - fold2: backbone.pt `ee49cec179a59775…`, head.pt `44995176f1582440…`, norm.npz `f4a22cfbf2477124…`
  - fold3: backbone.pt `4ef7d1da35133ca4…`, head.pt `398716b410071164…`, norm.npz `6d3e8d2e4028b4a1…`
- Rerun / later groups: `experiments/ours_tta2/code/launch.sh <groups>` (for example `g2_persistent_s3`); finished units are skipped and the frozen config is reused unchanged.

**Safe to commit:** `experiments/ours_tta2/code/` and the small files in `experiments/ours_tta2/results/`. Never commit `experiments/ours_tta2/out/`.
