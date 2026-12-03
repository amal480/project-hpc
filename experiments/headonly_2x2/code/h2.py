"""Head-only 2x2 explanation test (no choice is made from it): on the 4 joint-training folds, a head trained on
frozen features, (K400 BN statistics vs the fold's recalibrated statistics) x (old train_eval.py recipe vs new
phase-H recipe), last iteration/epoch in every case, scored on the fold's 50 unseen videos. Extra row: K400
features made from the frame cache (same frames as the recalibrated ones), to separate raw video vs cache."""
import json
import os
import sys
import time
import traceback

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import js                                                                  # noqa: E402  (copy of the joint training code)
from train_eval import GRUHead                                             # noqa: E402

HO = os.path.dirname(HERE)
TTA = js.TTA
RES, OUT = os.path.join(HO, "results"), os.path.join(HO, "out")
JSRC = os.path.join(TTA, "experiments", "joint_source")
WORKERS = 4


def log(s):
    print(f"{time.strftime('%F %T')} {s}", flush=True)


def status(s):
    open(os.path.join(RES, "STATUS.md"), "w").write(f"# Status: {s}\n\n- Updated: {time.strftime('%F %T')} (container clock)\n"
                                                    "- Log: `experiments/headonly_2x2/out/run.log`\n")


def old_recipe(feats, train, mu, sd, seed):
    """common/train_eval.py train_head, unchanged except that the LAST epoch is kept (no held-out selection)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = GRUHead(2048, 21).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    lab = {v: js.labels(v, len(feats[v])) for v in train}
    L, warm = 128, 32
    for ep in range(25):
        net.train()
        for _ in range(100):
            xb, yb, mb = [], [], []
            for v in np.random.choice(train, 32):
                x, (y, m) = feats[v], lab[v]
                if len(x) < L:
                    p = L - len(x)
                    x, y, m = np.pad(x, ((p, 0), (0, 0))), np.pad(y, ((p, 0), (0, 0))), np.pad(m, (p, 0))
                s = np.random.randint(0, len(x) - L + 1)
                xb.append(x[s:s + L]); yb.append(y[s:s + L]); mb.append(m[s:s + L])
            x = (torch.tensor(np.stack(xb), device="cuda") - mu) / sd
            y, m = torch.tensor(np.stack(yb), device="cuda"), torch.tensor(np.stack(mb), device="cuda")
            m[:, :warm] = False
            loss = js.masked_loss(net(x)[0], y, m)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    return net


def main():
    os.makedirs(RES, exist_ok=True)
    res = json.load(open(os.path.join(RES, "results.json"))) if os.path.exists(os.path.join(RES, "results.json")) else {}
    try:
        torch.backends.cudnn.benchmark = False
        folds = [[l.strip() for l in open(os.path.join(JSRC, "splits", f"fold{k}.txt")) if l.strip()] for k in range(4)]
        vids = sorted(v for f in folds for v in f)
        status("decoding the frame cache (4 workers)")
        log(f"### start: GPU {torch.cuda.get_device_name(0)} (device {os.environ.get('H2_GPU')}), {WORKERS} workers")
        frames = None
        sources = {"k400_raw": None, "k400_cache": None, **{f"recal_fold{k}": None for k in range(4)}}
        fdir = os.path.join(OUT, "features")
        os.makedirs(fdir, exist_ok=True)

        def feats_of(src):
            p = os.path.join(fdir, src + ".npz")
            if src == "k400_raw":
                return {v: np.load(os.path.join(js.DATA, "features", "feat_last", "clean", v + ".npy")).astype(np.float32) for v in vids}
            if not os.path.exists(p):
                nonlocal frames
                if frames is None:
                    t0 = time.time()
                    frames = js.load_frames(vids, WORKERS)
                    log(f"frame cache decoded: {sum(len(a) for a in frames.values())} frames in {(time.time() - t0) / 60:.1f} min")
                net = js.load_tsn_resnet().cuda().eval()
                if src != "k400_cache":
                    k = int(src[-1])
                    net.load_state_dict(torch.load(os.path.join(JSRC, "out", "runs", f"cv_L0.0001_fold{k}", "backbone_recalibrated.pt"),
                                                   map_location="cuda", weights_only=True))
                t0 = time.time()
                f = js.features(net, frames)
                np.savez(p, **{v: f[v].astype(np.float16) for v in vids})
                log(f"features {src}: {(time.time() - t0) / 60:.1f} min")
            z = np.load(p)
            return {v: z[v].astype(np.float32) for v in vids}

        for k in range(4):
            train, held = [v for j in range(4) if j != k for v in folds[j]], folds[k]
            for src in ("k400_raw", "k400_cache", f"recal_fold{k}"):
                F = None
                for recipe in ("old", "new"):
                    key = f"fold{k}|{src.split('_fold')[0]}|{recipe}"
                    if key in res:
                        continue
                    status(f"running {key}")
                    if F is None:
                        F = feats_of(src)
                        allf = np.concatenate([F[v] for v in train])
                        mu = torch.tensor(allf.mean(0), device="cuda")
                        sd = torch.tensor(np.sqrt(allf.var(0) + 1e-6), device="cuda")
                    t0 = time.time()
                    head = old_recipe(F, train, mu, sd, 0) if recipe == "old" else \
                        js.phase_h(F, train, mu, sd, 0, js.H_ITERS, lambda s: None)[0]
                    res[key] = dict(js.score(head, {v: F[v] for v in held}, mu, sd), minutes=(time.time() - t0) / 60)
                    log(f"{key}: out-of-fold mAP {res[key]['mAP']:.2f} ({res[key]['minutes']:.1f} min)")
                    json.dump(res, open(os.path.join(RES, "results.json.tmp"), "w"), indent=1)
                    os.replace(os.path.join(RES, "results.json.tmp"), os.path.join(RES, "results.json"))
        report(res)
        status("DONE")
        log("### DONE")
        return 0
    except BaseException:
        log("### CRASH\n" + traceback.format_exc())
        status("CRASHED (see the log)")
        return 1


def report(res):
    rows = [("k400_raw", "K400 BN statistics, features from raw video (existing `data/features`)"),
            ("k400_cache", "K400 BN statistics, features from the frame cache (extra row)"),
            ("recal", "recalibrated BN statistics (fold's `backbone_recalibrated.pt`), features from the frame cache")]
    rec = {"old": "old recipe (`train_eval.py`: constant lr, 25x100 iterations, GRUHead), last epoch",
           "new": "new recipe (phase H: warm-up + cosine, 2,500 iterations, extra dropout), last iteration"}
    L = ["# Head-only 2x2 test (explanation only; nothing is chosen from it)", "",
         "Frozen features, head trained on each fold's 150 training videos, scored on its 50 unseen videos (out-of-fold). "
         "Seed 0, last epoch/iteration in every case. mAP is the main measure.", "",
         "## Mean over the 4 folds", "", "| Features | Recipe | mAP (mean ± std) | per fold | Accuracy | Class-balanced accuracy | Predicted / true background % |",
         "|---|---|---|---|---|---|---|"]
    for s, sd in rows:
        for r, rd in rec.items():
            x = [res.get(f"fold{k}|{s}|{r}") for k in range(4)]
            x = [q for q in x if q]
            if not x:
                continue
            m = [q["mAP"] for q in x]
            L.append(f"| {sd} | {rd} | {np.mean(m):.2f} ± {np.std(m):.2f} | {', '.join(f'{q:.1f}' for q in m)} | "
                     f"{np.mean([q['accuracy'] for q in x]):.1f} | {np.mean([q['class_balanced_accuracy'] for q in x]):.1f} | "
                     f"{np.mean([q['pred_bg_pct'] for q in x]):.1f} / {np.mean([q['true_bg_pct'] for q in x]):.1f} |")
    cv = json.load(open(os.path.join(JSRC, "results", "cv_results.json")))
    pm = [cv["runs"][f"cv_L0.0001_fold{k}"]["phase_h"]["mAP"] for k in range(4)]
    jm = [cv["runs"][f"cv_L0.0001_fold{k}"]["after_bn_pass"]["mAP"] for k in range(4)]
    L += ["", f"For reference (joint training job, same folds): phase H only {np.mean(pm):.2f} (should match recalibrated + new "
          f"recipe), joint L = 1e-4 {np.mean(jm):.2f}. The old frozen-K400 53.0 was the best epoch chosen on the old 20 held-out "
          "videos, a different and optimistic setting.", "", "## How to read it", "",
          "- Recipe effect: compare old vs new within the same features.",
          "- BN-recalibration effect: compare K400 (frame cache) vs recalibrated within the same recipe (same frames).",
          "- Raw video vs frame cache: compare the two K400 rows.", ""]
    open(os.path.join(RES, "REPORT.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
