"""train.md Step 4: the results table, the decision rule, RESULTS.md and results/source_model.json.

Decision rule (fixed in train.md before any results): choose (b) only if the mean held-out mAP of
"(b) features + fresh GRU" is at least (a)'s mean held-out mAP + 1.0; otherwise (a). Test mAP is never used.
The chosen model's 3 check_map.py heads (with its mu/sd) become the source heads.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")


def load(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None


def ms(v):
    return f"{np.mean(v):.1f} ± {np.std(v):.1f}"


def per(v):
    return ", ".join(f"{x:.1f}" for x in v)


def main():
    k4, a, b = load("check_map_k400_newsplit.json"), load("check_map_a.json"), load("check_map_b.json")
    st = [load(f"stage2_s{s}.json") for s in range(3)]
    jb = load("eval_joint_b_s0.json")
    bn, start = load("bn_change.json"), load("stage2_start_s0.json")
    a_mean = float(np.mean(a["held_out_mAP"]))
    b_mean = float(np.mean(b["held_out_mAP"]))
    thr = a_mean + 1.0
    choice = "b" if b_mean >= thr else "a"
    joint_held = [s["best_heldout_mAP"] for s in st]

    L = ["# Source model: results (train.md Step 4)", "",
         f"Split: `splits/heldout20.txt` (20 held-out videos, all 20 classes). Clean data only. "
         f"Held-out mAP is the selection metric; test mAP is reported, never used.", "",
         "| Model | Held-out mAP (mean ± std) | per seed | Clean test mAP (mean ± std) | per seed | Seeds |",
         "|---|---|---|---|---|---|"]
    for name, r in (("Frozen K400 + GRU (new split)", k4), ("(a) BN recalibrated + GRU", a)):
        c = r["conditions"]["clean"]["per_seed"]
        L.append(f"| {name} | {ms(r['held_out_mAP'])} | {per(r['held_out_mAP'])} | {ms(c)} | {per(c)} | 3 |")
    L.append(f"| (b) fine-tuned layer3–4 + GRU, joint head, seed 0 (on `features_b`) | {jb['heldout_mAP']:.1f} | – | "
             f"{jb['test_clean_mAP']:.1f} | – | 1 |")
    L.append(f"| (b) joint head, seeds 0–2, best-epoch held-out on the cache path | {ms(joint_held)} | {per(joint_held)} | "
             f"– | – | 3 |")
    c = b["conditions"]["clean"]["per_seed"]
    L.append(f"| (b) features + fresh GRU | {ms(b['held_out_mAP'])} | {per(b['held_out_mAP'])} | {ms(c)} | {per(c)} | 3 |")
    L += ["", "## Decision (rule fixed 2026-11-30, before any results)", "",
          f"(b) features + fresh GRU held-out mean **{b_mean:.2f}** vs threshold (a) {a_mean:.2f} + 1.0 = **{thr:.2f}** "
          f"→ **source model ({choice})**. Its 3 `check_map.py` heads become the source heads.", ""]
    L += ["## Stage 2: held-out mAP per epoch (cache path; epoch 0 = start, not eligible)", "",
          "| Seed | " + " | ".join(f"ep {e}" for e in range(11)) + " | best epoch | best |", "|---" * 14 + "|"]
    for s, r in enumerate(st):
        cur = {h["epoch"]: h["heldout_mAP"] for h in r["history"] if "epoch" in h}
        L.append(f"| {s} | " + " | ".join(f"{cur[e]:.1f}" if cur.get(e) is not None else "–" for e in range(11))
                 + f" | {r['best_epoch']} | {r['best_heldout_mAP']:.1f} |")
    L += ["", "Stage 2 time and memory: " + "; ".join(
        f"seed {s}: {r['wall_min']:.1f} min, peak {r['peak_gpu_mem_GiB']:.1f} GiB, "
        f"{r['time_per_iter_s']['data_wait']:.2f} s data + {r['time_per_iter_s']['gpu']:.2f} s GPU per iteration, "
        f"frozen-parts max |diff| {r['frozen_parts_max_abs_diff']:g}" for s, r in enumerate(st)), ""]
    L += ["## 2.1 BN change (K400 → (a))", "", "| Stage | BN layers | var rel. change mean / median | "
          "mean rel. change mean / median | mean shift in K400 std |", "|---|---|---|---|---|"]
    for s, r in bn["per_stage"].items():
        L.append(f"| {s} | {r['bn_layers']} | {r['var_rel_change_mean']:.3f} / {r['var_rel_change_median']:.3f} | "
                 f"{r['mean_rel_change_mean']:.3f} / {r['mean_rel_change_median']:.3f} | {r['mean_shift_in_std_mean']:.3f} |")
    chk = load("cache_trial_check.json")
    L += ["", "## Frame cache check (frozen K400 on cached frames vs stored features)", ""]
    for v, r in chk.items():
        L.append(f"- {v}: feat_last cosine {r['feat_last_cos_mean']:.4f} (min {r['feat_last_cos_min']:.4f}), "
                 f"stats_last {r['stats_last_cos_mean']:.4f} (min {r['stats_last_cos_min']:.4f})")
    L.append(f"- Starting point through the stage-2 cache path: held-out {start['heldout_mAP_start_cached_frames']:.2f} "
             f"(stored features: {a['held_out_mAP'][0]:.2f}, seed 0)")
    open(os.path.join(HERE, "RESULTS.md"), "w").write("\n".join(L) + "\n")

    src = {"choice": choice, "rule": "b iff mean held-out(b fresh GRU) >= mean held-out(a) + 1.0",
           "a_heldout_mean": a_mean, "b_heldout_mean": b_mean, "threshold": thr,
           "backbone": "out/ckpt_a_backbone.pt" if choice == "a" else "out/ckpt_b_backbone_s0.pt",
           "features": f"data/features_{choice}", "heads": [f"out/head_{choice}_s{s}.pt" for s in range(3)],
           "norm": f"out/head_{choice}_norm.npz", "split_file": "splits/heldout20.txt"}
    json.dump(src, open(os.path.join(R, "source_model.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
