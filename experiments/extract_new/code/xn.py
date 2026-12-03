"""Fix the source model, extract test features (25 conditions) and clean validation features (5 models), score
no-adaptation, pack a download folder (tta/check/extractor.md + answers of 2026-12-03). Run by run.sh.

Exit codes: 0 done, 3 controlled stop (never retried), 42 out of GPU memory (supervisor moves to another GPU),
other = crash (retried by run.sh; finished files are skipped).
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import traceback

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")      # deterministic cuBLAS, as extract.py; before CUDA init
HERE = os.path.dirname(os.path.abspath(__file__))
XN = os.path.dirname(HERE)
TTA = XN
while not os.path.exists(os.path.join(TTA, "SPEC.md")):
    TTA = os.path.dirname(TTA)
OUT, RES, DL = os.path.join(XN, "out"), os.path.join(XN, "results"), os.path.join(XN, "download")
DATA = os.path.join(TTA, "data")
JS = os.path.join(TTA, "experiments", "joint_source")
RUNS = os.path.join(JS, "out", "runs")
FEATDIR = os.path.join(TTA, "experiments", "features")
EXTRACT = os.path.join(FEATDIR, "extract.py")
PY = "/workspace/tta/.venv/bin/python"
SOURCE = os.path.join(RUNS, "final_s0")
FOLDS = [os.path.join(RUNS, f"cv_L0.0001_fold{k}") for k in range(4)]
MODELS = {"source": SOURCE, **{f"fold{k}": FOLDS[k] for k in range(4)}}
K400 = os.path.join(DATA, "weights", "tsn_r50_k400.pth")
TYPES = ["gaussian_noise", "shot_noise", "impulse_noise", "salt_noise", "pepper_noise", "defocus_blur", "motion_blur",
         "zoom_blur", "rain", "contrast", "jpeg", "h265_abr"]
CONDS = ["clean"] + [f"{t}_s{l}" for t in TYPES for l in (3, 5)]
STEPS = {"test": 183643, "validation": 167037}
MAX_H = 16.0
sys.path.insert(0, HERE)
sys.path.insert(0, FEATDIR)


class CheckFailed(RuntimeError):
    pass


def require(ok, msg):
    if not ok:
        raise CheckFailed(msg)


def log(s):
    print(f"{time.strftime('%F %T')} {s}", flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def jdump(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w") as fh:
        json.dump(o, fh, indent=1, default=float)
    os.replace(p + ".tmp", p)


def jload(p, d=None):
    return json.load(open(p)) if os.path.exists(p) else d


STATE = os.path.join(OUT, "job_state.json")
T0 = [time.monotonic()]


def hours():
    s = jload(STATE, {"seconds": 0.0})
    now = time.monotonic()
    s["seconds"] += now - T0[0]
    T0[0] = now
    jdump(STATE, s)
    return s["seconds"] / 3600


def status(stage, last=""):
    h = hours()
    txt = (f"# Status: {stage}\n\n- Updated: {time.strftime('%F %T')} (container clock, 5.5 h behind the server)\n"
           f"- Job time so far: {h:.2f} h\n- Last result: {last or '-'}\n- Log: `experiments/extract_new/out/run.log`\n")
    with open(os.path.join(RES, "STATUS.md.tmp"), "w") as fh:
        fh.write(txt)
    os.replace(os.path.join(RES, "STATUS.md.tmp"), os.path.join(RES, "STATUS.md"))


def workers():
    load = os.getloadavg()[0]
    return (16 if load < 220 else 12 if load < 240 else 8), load


def model_files():
    return {name: {f: sha256(os.path.join(d, f)) for f in sorted(os.listdir(d))} for name, d in MODELS.items()}


def test_videos():
    return sorted(f[:-4] for f in os.listdir(os.path.join(DATA, "videos", "test")) if f.endswith(".mp4"))


def val_videos():
    return sorted(f[:-4] for f in os.listdir(os.path.join(DATA, "videos", "validation")) if f.endswith(".mp4"))


def clean_T():
    return {os.path.basename(p)[:-4]: int(np.load(p, mmap_mode="r").shape[0])
            for p in glob.glob(os.path.join(DATA, "features", "feat_last", "clean", "*.npy"))}


# ------------------------------------------------------------------ extraction
def extract(out, ckpt, splits, conds, vids, tag):
    """experiments/features/extract.py, unchanged. Streams its progress into the log and STATUS.md."""
    w, load = workers()
    cmd = [PY, "-W", "ignore", EXTRACT, "--out", out, "--splits", splits, "--kinds", "feat_last,stats_last",
           "--workers", str(w)]
    if ckpt:
        cmd += ["--backbone-ckpt", ckpt]
    if conds:
        cmd += ["--conditions", ",".join(conds)]
    if vids:
        cmd += ["--videos", ",".join(vids)]
    log(f"{tag}: extract.py with {w} workers (load {load:.0f}): {' '.join(cmd[3:])}")
    p = subprocess.Popen(cmd, cwd=TTA, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    last, lines = 0.0, []
    for line in p.stdout:
        lines.append(line.rstrip())
        if "ERROR" in line or time.time() - last > 300 or "finished" in line:
            log(f"  {tag}: {line.strip()[:200]}")
            status(f"RUNNING: {tag}", line.strip()[:200])
            last = time.time()
    rc = p.wait()
    if rc != 0 and any("out of memory" in l.lower() for l in lines):
        sys.exit(42)
    require(rc == 0, f"{tag}: extract.py failed (exit {rc}): {' | '.join(lines[-5:])}")
    return {"workers": w, "load": load}


def cos_check(a_dir, b_dir, conds, vids, kind="feat_last"):
    worst, n = 1.0, 0
    for c in conds:
        for v in vids:
            a = np.load(os.path.join(a_dir, kind, c, v + ".npy")).astype(np.float32)
            b = np.load(os.path.join(b_dir, kind, c, v + ".npy")).astype(np.float32)
            require(a.shape == b.shape, f"step counts differ: {c} {v} {a.shape} vs {b.shape}")
            cs = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
            worst, n = min(worst, float(cs.min())), n + len(cs)
    return worst, n


def unit_seconds(d):
    p = os.path.join(d, "timings.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def extract_val_multi(out, vids):
    """Clean validation, decoded once per video (extract.Units with the SPEC pipeline), all 5 models per chunk."""
    import torch
    import extract as E
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    todo = [v for v in vids if not all(os.path.exists(os.path.join(out, m, "stats_last", v + ".npy")) for m in MODELS)]
    if not todo:
        return {"videos": 0}
    nets = {m: E.TSN(K400, torch.device("cuda"),
                     os.path.join(d, "backbone.pt")) for m, d in MODELS.items()}
    units = [{"split": "validation", "video": v, "cond": "clean",
              "path": os.path.join(DATA, "videos", "validation", v + ".mp4")} for v in todo]
    w, load = workers()
    log(f"clean validation: {len(todo)} videos, 5 models, {w} workers (load {load:.0f})")
    loader = torch.utils.data.DataLoader(E.Units(units, os.path.join(out, "_tmp"), 128), batch_size=None,
                                         num_workers=w, worker_init_fn=E.worker_init, prefetch_factor=2, in_order=False)
    acc, done, t0 = {}, 0, time.time()
    for item in loader:
        key = item["key"]
        if not item["done"]:
            a = acc.setdefault(key, {m: ([], []) for m in MODELS} | {"next": 0})
            require(item["first_step"] == a["next"], f"chunk order {key}")
            for m, net in nets.items():
                f, st = net(item["last"], stats=True)
                a[m][0].append(f.half().cpu().numpy()); a[m][1].append(st.half().cpu().numpy())
            a["next"] += len(item["last"])
            continue
        require("error" not in item, f"clean validation decode failed for {key}: {item.get('error')}")
        _, v, _ = key.split("|")
        a = acc.pop(key)
        for m in MODELS:
            for k, arr in (("feat_last", np.concatenate(a[m][0])), ("stats_last", np.concatenate(a[m][1]))):
                E.save_atomic(os.path.join(out, m, k, v + ".npy"), arr)
        done += 1
        if done % 20 == 0:
            log(f"  clean validation: {done}/{len(todo)} videos, {(time.time() - t0) / 60:.1f} min")
            status("RUNNING: clean validation extraction (5 models)", f"{done}/{len(todo)} videos")
    return {"videos": done, "minutes": (time.time() - t0) / 60, "workers": w, "load": load}


# ------------------------------------------------------------------ scoring
def scorer():
    import torch
    import js
    js.ALLOW_TEST[0] = True

    def run(model_dir, feat_root, cond, vids):
        z = np.load(os.path.join(model_dir, "norm.npz"))
        mu, sd = torch.tensor(z["mu"], device="cuda"), torch.tensor(z["sd"], device="cuda")
        head = js.Head().cuda()
        head.load_state_dict(torch.load(os.path.join(model_dir, "head.pt"), map_location="cuda", weights_only=True))
        feats = {v: np.load(os.path.join(feat_root, cond, v + ".npy")).astype(np.float32) for v in vids}
        return js.score(head, feats, mu, sd)
    return run


def noadapt():
    run = scorer()
    te, va = test_videos(), val_videos()
    fm = jload(os.path.join(RES, "fold_membership.json"))
    out = {"test": {}, "folds_unseen_clean_validation": {}, "source_clean_validation_training_data": None}
    for c in CONDS:
        out["test"][c] = run(SOURCE, os.path.join(OUT, "features_source", "feat_last"), c, te)
        log(f"  no-adapt test {c}: mAP {out['test'][c]['mAP']:.2f}")
    for k in range(4):
        out["folds_unseen_clean_validation"][f"fold{k}"] = run(
            FOLDS[k], os.path.join(OUT, "features_val_clean", f"fold{k}"), "feat_last", fm[f"fold{k}"]["unseen"])
    out["source_clean_validation_training_data"] = run(SOURCE, os.path.join(OUT, "features_val_clean", "source"), "feat_last", va)
    old = jload(os.path.join(TTA, "experiments", "source_model", "results", "noadapt_b.json"))
    out["old"] = {"file": "experiments/source_model/results/noadapt_b.json",
                  "k400_newsplit_mean_of_3": {c: float(np.mean([r["mAP"] for r in old["test"][c]["k400"]])) for c in CONDS},
                  "b_joint_seed0": {c: float(old["test"][c]["joint"][0]["mAP"]) for c in CONDS}}
    for lv in (3, 5):
        cs = [f"{t}_s{lv}" for t in TYPES]
        out[f"mean_level{lv}"] = {k: float(np.mean([out["test"][c][k] for c in cs]))
                                  for k in ("mAP", "accuracy", "class_balanced_accuracy", "pred_bg_pct", "true_bg_pct")}
        out[f"mean_level{lv}"]["old_k400"] = float(np.mean([out["old"]["k400_newsplit_mean_of_3"][c] for c in cs]))
        out[f"mean_level{lv}"]["old_b"] = float(np.mean([out["old"]["b_joint_seed0"][c] for c in cs]))
    jdump(os.path.join(RES, "noadapt_source.json"), out)
    L = ["# No-adaptation results of the source model", "",
         "**Every test number is a reference only; no choice is made from it.** Ambiguous steps ignored. "
         "Old numbers are copied from `experiments/source_model/results/noadapt_b.json` (not recomputed): "
         "frozen K400 + GRU (new split, mean of 3 heads) and the old (b) joint head (seed 0).", "",
         "## Test, 212 videos", "", "| Condition | mAP | Accuracy | Class-balanced accuracy | Predicted / true background % | old K400 mAP | old (b) mAP |",
         "|---|---|---|---|---|---|---|"]
    for c in CONDS:
        r = out["test"][c]
        L.append(f"| {c} | {r['mAP']:.2f} | {r['accuracy']:.1f} | {r['class_balanced_accuracy']:.1f} | {r['pred_bg_pct']:.1f} / "
                 f"{r['true_bg_pct']:.1f} | {out['old']['k400_newsplit_mean_of_3'][c]:.2f} | {out['old']['b_joint_seed0'][c]:.2f} |")
    for lv in (3, 5):
        r = out[f"mean_level{lv}"]
        L.append(f"| **mean of 12, level {lv}** | **{r['mAP']:.2f}** | {r['accuracy']:.1f} | {r['class_balanced_accuracy']:.1f} | "
                 f"{r['pred_bg_pct']:.1f} / {r['true_bg_pct']:.1f} | {r['old_k400']:.2f} | {r['old_b']:.2f} |")
    L += ["", "## Clean validation", "", "| Model | Videos | mAP | Accuracy | Class-balanced accuracy | Predicted / true background % |",
          "|---|---|---|---|---|---|"]
    for k in range(4):
        r = out["folds_unseen_clean_validation"][f"fold{k}"]
        L.append(f"| fold{k} model (lr 1e-4), its 50 unseen videos | 50 | {r['mAP']:.2f} | {r['accuracy']:.1f} | "
                 f"{r['class_balanced_accuracy']:.1f} | {r['pred_bg_pct']:.1f} / {r['true_bg_pct']:.1f} |")
    r = out["source_clean_validation_training_data"]
    L.append(f"| source model, all 200 (its training data; reference only) | 200 | {r['mAP']:.2f} | {r['accuracy']:.1f} | "
             f"{r['class_balanced_accuracy']:.1f} | {r['pred_bg_pct']:.1f} / {r['true_bg_pct']:.1f} |")
    open(os.path.join(RES, "NOADAPT.md"), "w").write("\n".join(L) + "\n")
    return out


# ------------------------------------------------------------------ download
DESC = {}


def add(src, rel, desc, link=False):
    dst = os.path.join(DL, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        shutil.copy2(src, dst + ".tmp")
        os.replace(dst + ".tmp", dst)
    DESC[rel] = desc


def tar(rel, members, desc):
    """Uncompressed tar of (path on disk, name in tar) pairs."""
    dst = os.path.join(DL, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        with tarfile.open(dst + ".tmp", "w") as t:
            for p, n in members:
                t.add(p, arcname=n)
        os.replace(dst + ".tmp", dst)
    DESC[rel] = desc


def tree(root, prefix):
    out = []
    for d, _, fs in os.walk(root):
        for f in sorted(fs):
            if f.endswith(".npy") or f in ("meta.json", "timings.jsonl"):
                p = os.path.join(d, f)
                out.append((p, os.path.join(prefix, os.path.relpath(p, root))))
    return sorted(out, key=lambda x: x[1])


def download():
    os.makedirs(DL, exist_ok=True)
    fs = os.path.join(OUT, "features_source")
    for c in CONDS:
        m = [(p, n) for k in ("feat_last", "stats_last") for p, n in tree(os.path.join(fs, k, c), f"features_source/{k}/{c}")]
        tar(f"features/test_{c}.tar", m + [(os.path.join(fs, "meta.json"), "features_source/meta.json")],
            f"test features of the source model, condition {c}: feat_last [T,2048] + stats_last [T,1536] float16, 212 videos")
        status("RUNNING: download folder", f"tar {c}")
    for m in MODELS:
        tar(f"features/val_clean_{m}.tar", tree(os.path.join(OUT, "features_val_clean", m), f"features_val_clean/{m}"),
            f"clean validation features (200 videos, raw video, SPEC pipeline) of model {m}")
    jm = []
    for s in (0, 1, 2):
        jm += tree(os.path.join(JS, "out", f"features_final_s{s}"), f"features_final_s{s}")
    tar("features/joint_training_clean_features.tar", jm,
        "clean features made by the joint training job: test for seeds 0-2, validation for seed 0")
    for name, d in [("source_final_s0", SOURCE)] + [(f"fold{k}_lr1e-4", FOLDS[k]) for k in range(4)] + \
            [(f"final_s{s}", os.path.join(RUNS, f"final_s{s}")) for s in (1, 2)]:
        for f in sorted(os.listdir(d)):
            add(os.path.join(d, f), f"models/{name}/{f}", f"{name}: {f}")
    add(K400, "models/k400/tsn_r50_k400.pth", "original K400 TSN ResNet-50 weights (MMAction2)")
    for p in sorted(glob.glob(os.path.join(JS, "code", "*"))):
        add(p, f"code/joint_source/{os.path.basename(p)}", "joint training code")
    for p in sorted(glob.glob(os.path.join(HERE, "*.py")) + glob.glob(os.path.join(HERE, "*.sh"))):
        add(p, f"code/extract_new/{os.path.basename(p)}", "this job's code")
    for f in ("corruptions.py", "extract.py", "check_map.py"):
        add(os.path.join(FEATDIR, f), f"code/features/{f}", "feature extraction / corruption / head-evaluation code")
    add(os.path.join(TTA, "common", "train_eval.py"), "code/common/train_eval.py", "labels, GRU head, training, mAP")
    add(os.path.join(TTA, "common", "paths.py"), "code/common/paths.py", "data-folder lookup used by train_eval.py")
    add(os.path.join(TTA, "SPEC.md"), "code/SPEC.md", "feature extraction spec")
    for p in sorted(glob.glob(os.path.join(TTA, "splits", "*.txt")) + glob.glob(os.path.join(JS, "splits", "*"))):
        add(p, f"code/splits/{os.path.basename(p)}", "split / fold file")
    for f in ("BASELINE.md", "NOADAPT.md", "noadapt_source.json", "fold_membership.json", "checks.json", "lengths.json",
              "meta.json"):
        add(os.path.join(RES, f), f"results/{f}", "this job's result")
    for f in ("REPORT.md", "cv_results.json", "test_clean.json"):
        add(os.path.join(JS, "results", f), f"results/joint_training_{f}", "joint training result")
    dl = ["# Download from a Windows laptop", "",
          "Replace `USER` and `HOST` with your login and the server's address. No password is stored here; ssh asks for it.", "",
          "## scp (built into Windows 10/11, PowerShell)", "```powershell",
          "scp -r USER@HOST:/raid/Colleges/cet/CS/mtech/tve25csai03/tta/experiments/extract_new/download C:\\TTA\\download", "```", "",
          "## rsync (resumable; needs WSL or cwRsync on Windows)", "```bash",
          "rsync -avP USER@HOST:/raid/Colleges/cet/CS/mtech/tve25csai03/tta/experiments/extract_new/download/ /mnt/c/TTA/download/", "```", "",
          "## Verify the checksums (PowerShell)", "```powershell", "cd C:\\TTA\\download",
          "Get-Content MANIFEST.sha256 | ForEach-Object {",
          "  $h, $f = $_ -split '  ', 2",
          "  if ((Get-FileHash -Algorithm SHA256 $f).Hash.ToLower() -ne $h) { Write-Output \"MISMATCH $f\" }",
          "}", "```", "No output means every file matches. `MANIFEST.md` lists every file with its size and description."]
    open(os.path.join(DL, "DOWNLOAD.md"), "w").write("\n".join(dl) + "\n")
    DESC["DOWNLOAD.md"] = "how to download and verify"
    rows, sums, total = [], [], 0
    for rel in sorted(DESC):
        p = os.path.join(DL, rel)
        sz, h = os.path.getsize(p), sha256(p)
        total += sz
        rows.append(f"| `{rel}` | {sz / 1e6:,.1f} MB | `{h}` | {DESC[rel]} |")
        sums.append(f"{h}  {rel}")
    open(os.path.join(DL, "MANIFEST.sha256"), "w").write("\n".join(sums) + "\n")
    open(os.path.join(DL, "MANIFEST.md"), "w").write(
        f"# Download folder manifest\n\n{len(rows)} files, total {total / 1e9:.2f} GB (plus MANIFEST.md, MANIFEST.sha256).\n\n"
        "| File | Size | SHA-256 | What it is |\n|---|---|---|---|\n" + "\n".join(rows) + "\n")
    return {"files": len(rows) + 2, "gb": total / 1e9}


# ------------------------------------------------------------------ main
def main():
    for d in (OUT, RES):
        os.makedirs(d, exist_ok=True)
    chk = jload(os.path.join(RES, "checks.json"), {})
    try:
        import torch
        require(torch.cuda.is_available(), "the GPU is not usable")
        log(f"### start: GPU {torch.cuda.get_device_name(0)} (device {os.environ.get('XN_GPU', '?')}: {os.environ.get('XN_GPU_REASON', '')})")
        # 3. baseline
        log("### section 3: fixing the baseline (hashes of the source model, fold models, K400 weights)")
        status("RUNNING: section 3 (baseline)")
        h0 = model_files()
        base = jload(os.path.join(RES, "baseline.json"))
        if base is None:
            tc = jload(os.path.join(JS, "results", "test_clean.json"))
            base = {"source_model": {"dir": os.path.relpath(SOURCE, TTA), "files": h0["source"]},
                    "fold_models_lr1e-4": {f"fold{k}": {"dir": os.path.relpath(FOLDS[k], TTA), "files": h0[f"fold{k}"]} for k in range(4)},
                    "k400_weights": {"path": os.path.relpath(K400, TTA), "sha256": sha256(K400)},
                    "spec_sha256": sha256(os.path.join(TTA, "SPEC.md")),
                    "source_clean_test_from_joint_training": tc["seeds"]["0"],
                    "joint_training_clean_test_3_seeds": {k: tc[k] for k in tc if k.endswith(("_mean", "_std"))}}
            jdump(os.path.join(RES, "baseline.json"), base)
            r = base["source_clean_test_from_joint_training"]
            L = ["# Baseline: the source model (fixed; never changed again)", "",
                 f"Source model: `{base['source_model']['dir']}` (joint training, seed 0, lr 1e-4).", "",
                 "| Model | File | SHA-256 |", "|---|---|---|"]
            L += [f"| source | {f} | `{h}` |" for f, h in h0["source"].items()]
            L += [f"| fold{k} (lr 1e-4) | {f} | `{h}` |" for k in range(4) for f, h in h0[f"fold{k}"].items()]
            L += [f"| K400 weights | `{base['k400_weights']['path']}` | `{base['k400_weights']['sha256']}` |", "",
                  f"SPEC.md SHA-256 at the start of this job: `{base['spec_sha256']}` (after adding the measured step counts, 2026-12-03).", "",
                  "Clean test of the source model, copied from `experiments/joint_source/results/test_clean.json` (reference only): "
                  f"mAP {r['mAP']:.2f}, accuracy {r['accuracy']:.1f}%, class-balanced accuracy {r['class_balanced_accuracy']:.1f}%, "
                  f"predicted / true background {r['pred_bg_pct']:.1f}% / {r['true_bg_pct']:.1f}%. "
                  f"Mean of the 3 final seeds: {base['joint_training_clean_test_3_seeds']['mAP_mean']:.2f} ± {base['joint_training_clean_test_3_seeds']['mAP_std']:.2f}."]
            open(os.path.join(RES, "BASELINE.md"), "w").write("\n".join(L) + "\n")
        require(h0["source"] == base["source_model"]["files"], "the source model files changed since the baseline was fixed")
        fm = {f"fold{k}": {"trained_on": (c := jload(os.path.join(FOLDS[k], "config.json")))["train_videos"],
                           "unseen": c["heldout_videos"]} for k in range(4)}
        for k in range(4):
            require(len(fm[f"fold{k}"]["trained_on"]) == 150 and len(fm[f"fold{k}"]["unseen"]) == 50 and
                    not set(fm[f"fold{k}"]["trained_on"]) & set(fm[f"fold{k}"]["unseen"]), f"fold{k} membership is wrong")
        jdump(os.path.join(RES, "fold_membership.json"), fm)

        # 4. checks
        te, va, T = test_videos(), val_videos(), clean_T()
        require(len(te) == 212 and len(va) == 200, "video counts")
        if not chk.get("done"):
            status("RUNNING: section 4 (checks)")
            two = te[:2]
            d1 = os.path.join(OUT, "check1_k400_corrupted")
            extract(d1, None, "test", ["gaussian_noise_s5", "motion_blur_s5", "h265_abr_s5"], two, "check 1 (K400, corrupted)")
            c1, n1 = cos_check(d1, os.path.join(DATA, "features"), ["gaussian_noise_s5", "motion_blur_s5", "h265_abr_s5"], two)
            chk["1_corruption_pipeline"] = {"min_cosine": c1, "steps": n1, "pass": c1 >= 0.999}
            jdump(os.path.join(RES, "checks.json"), chk)
            require(c1 >= 0.999, f"check 1: K400 corrupted features differ (min cosine {c1:.6f})")
            d2 = os.path.join(OUT, "check2_source_clean")
            extract(d2, os.path.join(SOURCE, "backbone.pt"), "test", ["clean"], two, "check 2 (source model, clean)")
            c2, n2 = cos_check(d2, os.path.join(JS, "out", "features_final_s0"), ["clean"], two)
            chk["2_source_pipeline"] = {"min_cosine": c2, "steps": n2, "pass": c2 >= 0.999}
            jdump(os.path.join(RES, "checks.json"), chk)
            require(c2 >= 0.999, f"check 2: source-model clean features differ from the joint training job's (min cosine {c2:.6f})")
            spec = open(os.path.join(TTA, "SPEC.md")).read()
            code = open(EXTRACT).read()
            order_ok = ("layer1 mean (256 + 256) and layer2 (512 + 512)" in spec or "after layer1 (256 + 256) and layer2 (512 + 512)" in spec) and \
                "torch.cat([x1.mean(dim=(2, 3)), x1.std(dim=(2, 3)), x2.mean(dim=(2, 3)), x2.std(dim=(2, 3))], 1)" in code
            sd = max(float(np.abs(np.load(os.path.join(d2, "stats_last", "clean", v + ".npy")).astype(np.float32)
                                 - np.load(os.path.join(DATA, "features", "stats_last", "clean", v + ".npy")).astype(np.float32)).max()) for v in two)
            shp = {np.load(os.path.join(d2, "stats_last", "clean", v + ".npy")).shape[1] for v in two}
            chk["3_stats_order"] = {"order": "layer1 mean (0:256), layer1 std (256:512), layer2 mean (512:1024), layer2 std (1024:1536)",
                                    "order_confirmed_in_spec_and_code": order_ok, "dims": sorted(shp),
                                    "max_abs_diff_source_vs_k400": sd, "pass": order_ok and shp == {1536} and sd > 0}
            jdump(os.path.join(RES, "checks.json"), chk)
            require(chk["3_stats_order"]["pass"], f"check 3 failed: {chk['3_stats_order']}")
            u1, u2 = unit_seconds(d1), unit_seconds(d2)
            w = workers()[0]
            corr = float(np.mean([u["cpu_s"] / max(u["T"], 1) for u in u1]))     # CPU seconds per step, corrupted
            clean = float(np.mean([u["cpu_s"] / max(u["T"], 1) for u in u2]))
            test_h = (STEPS["test"] * (24 * corr + clean)) / w / 3600
            val_h = STEPS["validation"] * clean / w / 3600 + STEPS["validation"] * 5 / 1500 / 3600
            proj = (test_h + val_h + 0.5) * 1.15                                     # + scoring, tars and hashing
            chk["4_time"] = {"cpu_s_per_step_corrupted": corr, "cpu_s_per_step_clean": clean,
                             "sec_per_video_corrupted": corr * STEPS["test"] / 212, "sec_per_video_clean": clean * STEPS["test"] / 212,
                             "workers": w, "projected_hours": proj, "limit_hours": MAX_H, "pass": proj <= MAX_H}
            chk["done"] = True
            jdump(os.path.join(RES, "checks.json"), chk)
            log(f"### section 4 checks passed: cosine {c1:.6f} (K400 corrupted), {c2:.6f} (source clean); stats order ok; "
                f"projected {proj:.1f} h with {w} workers")
            if proj > MAX_H:
                status("STOPPED: projected time over 16 h", f"projected {proj:.1f} h")
                report("PARTIAL", f"projected {proj:.1f} h > {MAX_H} h")
                return 3

        # 5. test extraction, 25 conditions
        fs = os.path.join(OUT, "features_source")
        status("RUNNING: section 5 (test extraction, 25 conditions)")
        log("### section 5: test extraction with the source model, 25 conditions x 212 videos")
        extract(fs, os.path.join(SOURCE, "backbone.pt"), "test", CONDS, None, "test extraction")
        bad, tot = [], {}
        for c in CONDS:
            tot[c] = 0
            for v in te:
                for k, dim in (("feat_last", 2048), ("stats_last", 1536)):
                    p = os.path.join(fs, k, c, v + ".npy")
                    if not os.path.exists(p):
                        bad.append(f"missing {k}/{c}/{v}")
                        continue
                    s = np.load(p, mmap_mode="r").shape
                    if s != (T[v], dim):
                        bad.append(f"{k}/{c}/{v} {s} != {(T[v], dim)}")
                tot[c] += T[v]
        require(not bad, f"test features incomplete: {bad[:5]} ({len(bad)} problems)")
        require(all(t == STEPS["test"] for t in tot.values()), f"test step totals differ from {STEPS['test']}: {set(tot.values())}")
        jdump(os.path.join(RES, "lengths.json"), {"test": {v: T[v] for v in te}, "validation": {v: T[v] for v in va},
                                                  "totals": {"test": STEPS["test"], "validation": STEPS["validation"]}})
        meta = jload(os.path.join(fs, "meta.json"))
        meta["this_job"] = {"code_sha256": {os.path.basename(p): sha256(p) for p in sorted(glob.glob(os.path.join(HERE, "*")))
                                            if os.path.isfile(p)},
                            "extract_py_sha256": sha256(EXTRACT), "corruptions_py_sha256": sha256(os.path.join(FEATDIR, "corruptions.py")),
                            "source_model_sha256": h0["source"]}
        jdump(os.path.join(RES, "meta.json"), meta)
        log("### section 5 done: 25 x 212 files per kind, all row counts equal the clean T, 183,643 steps per condition")

        # 6. clean validation, 5 models
        status("RUNNING: section 6 (clean validation, 5 models)")
        log("### section 6: clean validation from raw video, decoded once, 5 models")
        vv = os.path.join(OUT, "features_val_clean")
        info6 = extract_val_multi(vv, va)
        for m in MODELS:
            for v in va:
                for k, dim in (("feat_last", 2048), ("stats_last", 1536)):
                    require(np.load(os.path.join(vv, m, k, v + ".npy"), mmap_mode="r").shape == (T[v], dim), f"validation {m} {k} {v}")
        worst = 1.0
        for v in va:
            a = np.load(os.path.join(vv, "source", "feat_last", v + ".npy")).astype(np.float32)
            b = np.load(os.path.join(JS, "out", "features_final_s0", "feat_last", "clean", v + ".npy")).astype(np.float32)
            worst = min(worst, float(((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)).min()))
        chk["6_source_validation_vs_joint"] = {"min_cosine": worst, "pass": worst >= 0.999, **info6}
        jdump(os.path.join(RES, "checks.json"), chk)
        require(worst >= 0.999, f"section 6: source clean validation features differ from the joint training job's ({worst:.6f})")

        # 7. no-adaptation
        status("RUNNING: section 7 (no-adaptation scores)")
        log("### section 7: no-adaptation scores")
        na = noadapt()
        log(f"### section 7 done: test mean mAP level 3 {na['mean_level3']['mAP']:.2f}, level 5 {na['mean_level5']['mAP']:.2f} (reference only)")

        # 8. download
        status("RUNNING: section 8 (download folder)")
        log("### section 8: download folder")
        free = shutil.disk_usage(TTA).free / 1e9
        require(free > 200, f"only {free:.0f} GB free on /raid")
        dl = download()
        h1 = model_files()
        require(h1 == h0, "the source or fold model files changed during the job")
        chk["source_model_hashes_unchanged"] = True
        jdump(os.path.join(RES, "checks.json"), chk)
        report("DONE", "", dl)
        status("DONE", f"download folder {dl['gb']:.1f} GB, {dl['files']} files")
        log("### DONE")
        return 0
    except CheckFailed as e:
        log(f"### CONTROLLED STOP: {e}")
        report("PARTIAL", str(e))
        status("STOPPED (check failed)", str(e))
        return 3
    except SystemExit as e:
        return int(e.code or 0)
    except BaseException as e:
        log("### CRASH\n" + traceback.format_exc())
        status("CRASHED (run.sh retries; finished files are kept)", f"{type(e).__name__}: {e}"[:400])
        return 42 if "out of memory" in str(e).lower() else 1


def report(state, reason, dl=None):
    chk, na, base = jload(os.path.join(RES, "checks.json"), {}), jload(os.path.join(RES, "noadapt_source.json")), jload(os.path.join(RES, "baseline.json"))
    L = [f"# Source-model extraction job: {state}", "", f"Written {time.strftime('%F %T')} (container clock)." + (f" **Stopped:** {reason}" if reason else ""), "",
         "## 1. Summary", ""]
    if na:
        L.append(f"The source model (`experiments/joint_source/out/runs/final_s0`, fixed in BASELINE.md) was used to extract all 25 test "
                 f"conditions (212 videos) and clean validation for itself and the 4 fold models. Without adaptation it scores "
                 f"{na['test']['clean']['mAP']:.2f} mAP on clean test, {na['mean_level3']['mAP']:.2f} on the mean of the 12 corruptions at level 3 "
                 f"and {na['mean_level5']['mAP']:.2f} at level 5 (old frozen K400: {na['mean_level3']['old_k400']:.2f} / {na['mean_level5']['old_k400']:.2f}; "
                 f"old (b): {na['mean_level3']['old_b']:.2f} / {na['mean_level5']['old_b']:.2f}). All test numbers are reference only.")
    else:
        L.append("The job did not reach the no-adaptation scores.")
    L += ["", "## 2. Checks and hashes", ""]
    for k, v in chk.items():
        if isinstance(v, dict):
            L.append(f"- **{k}:** {'passed' if v.get('pass') else '**FAILED**'}: `{json.dumps({a: b for a, b in v.items() if a != 'pass'})[:400]}`")
    L.append(f"- Source model files unchanged before/after: {'yes' if chk.get('source_model_hashes_unchanged') else 'not checked yet (job did not finish)'}. "
             f"Hashes: `results/BASELINE.md`.")
    L += ["", "## 3. No-adaptation table", "", "See `results/NOADAPT.md` (reference only for every test number)." if na else "Not reached.", ""]
    st = jload(STATE, {"seconds": 0})
    du = sum(os.path.getsize(os.path.join(d, f)) for base_ in (OUT, DL) for d, _, fs in os.walk(base_) for f in fs if os.path.exists(os.path.join(d, f)))
    L += ["## 4. Time, disk, retries, changes", "",
          f"- Job time: {st['seconds'] / 3600:.2f} h. Disk used by `out/` and `download/`: {du / 1e9:.1f} GB. "
          f"Crashes retried: {open(os.path.join(OUT, 'run.log')).read().count('### CRASH') if os.path.exists(os.path.join(OUT, 'run.log')) else 0}.",
          "- Changes agreed before launch: step counts checked against the measured 183,643 (test) / 167,037 (validation) and each "
          "video's clean T (SPEC.md got a one-line note; its new hash is in BASELINE.md); paths `experiments/features/{corruptions,extract,check_map}.py`; "
          "test extraction uses `extract.py` unchanged; clean validation uses a small extractor built from `extract.py`'s own functions "
          "(decode once, 5 models); tars and models are copies, not links.", ""]
    L += ["## 5. Download folder", ""]
    L.append(f"`experiments/extract_new/download/`: {dl['files']} files, {dl['gb']:.1f} GB. See `MANIFEST.md` (sizes, SHA-256, descriptions) "
             "and `DOWNLOAD.md` (scp / rsync from Windows, checksum check)." if dl else "Not made.")
    L += ["", "Safe to commit: `experiments/extract_new/code/` and the small files in `experiments/extract_new/results/`, "
          "plus `check/extractor.md` and the `SPEC.md` note. Never commit `out/`, `download/`, `*.npy`, `*.npz`, `*.pt`, `*.tar`."]
    if base:
        L.append(f"\nSource model SHA-256 (backbone.pt): `{base['source_model']['files'].get('backbone.pt')}`.")
    open(os.path.join(RES, "REPORT.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
