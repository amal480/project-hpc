"""ViTTA source statistics (row C), once per model, from the model's own clean TRAINING videos (the alarm reference's
lists: source model = all 200 validation videos, fold model k = its 150 trained_on videos).

For every BN layer ViTTA aligns (engine4.hooked_bns: BatchNorm2d in layer3/layer4, downsample BNs included), on the BN
OUTPUT of the unadapted model (eval mode, strict float32), per frame: per-channel mean and biased variance over H x W
(the same per-frame quantities row C's running estimates average). Source statistics = their average over all frames
of the training videos (each frame weight 1; ViTTA: batch-size-weighted average of per-batch statistics).
Frames: the same clean last-of-step frames as everything else (frames.py). No labels; no test video; no corruption.
"""
import os
import time

import numpy as np
import torch

from c4 import MODELS, VSTATS, jdump, require, sha256, videos
from engine4 import hooked_bns

BATCH = 64


def train_lists():
    fm = videos()["folds"]
    return {"source": sorted(videos()["validation"]), **{f"fold{k}": sorted(fm[f"fold{k}"]["trained_on"]) for k in range(4)}}


@torch.no_grad()
def compute(ctxs, prep, log=print, res_json=None):
    lists = train_lists()
    require(len(lists["source"]) == 200 and all(len(lists[f"fold{k}"]) == 150 for k in range(4)), "training lists differ from 200 / 150")
    allv = lists["source"]
    for k in range(4):
        require(set(lists[f"fold{k}"]) <= set(allv), f"fold{k} training videos not in the validation set")
    acc = {}
    for m, c in ctxs.items():
        bns = hooked_bns(c.bb.net)
        acc[m] = {"names": [n for n, _ in bns], "s_mean": [torch.zeros(b.num_features, dtype=torch.float64, device=c.dev) for _, b in bns],
                  "s_var": [torch.zeros(b.num_features, dtype=torch.float64, device=c.dev) for _, b in bns], "frames": 0, "videos": 0}
    prep.plan([("clean", v) for v in allv])
    t0 = time.time()
    for i, v in enumerate(allv):
        fr = prep.get(["clean"], v)["clean"]
        for m, c in ctxs.items():
            if v not in lists[m]:
                continue
            bb, A = c.bb, acc[m]
            mods = [b for _, b in hooked_bns(bb.net)]
            outs = []
            hs = [b.register_forward_hook(lambda mod, inp, o: outs.append(o)) for b in mods]
            try:
                for s in range(0, len(fr), BATCH):
                    outs.clear()
                    x = bb.norm(torch.from_numpy(np.array(fr[s:s + BATCH])))
                    n = bb.net
                    n.layer4(n.layer3(n.layer2(n.layer1(n.maxpool(n.relu(n.bn1(n.conv1(x))))))))
                    for j, o in enumerate(outs):
                        o = o.float()
                        A["s_mean"][j] += o.mean((2, 3)).double().sum(0)
                        A["s_var"][j] += o.var((2, 3), unbiased=False).double().sum(0)
            finally:
                for h in hs:
                    h.remove()
            A["frames"] += len(fr)
            A["videos"] += 1
        prep.done(["clean"], v)
        if (i + 1) % 20 == 0:
            log(f"ViTTA source statistics: {i + 1}/{len(allv)} videos, {(time.time() - t0) / 60:.1f} min")
    z = {}
    info = {}
    for m, A in acc.items():
        require(A["videos"] == len(lists[m]), f"{m}: {A['videos']} videos used, expected {len(lists[m])}")
        for j in range(len(A["names"])):
            z[f"{m}|mean|{j}"] = (A["s_mean"][j] / A["frames"]).cpu().numpy()
            z[f"{m}|var|{j}"] = (A["s_var"][j] / A["frames"]).cpu().numpy()
            require(np.isfinite(z[f"{m}|mean|{j}"]).all() and np.isfinite(z[f"{m}|var|{j}"]).all() and (z[f"{m}|var|{j}"] >= 0).all(),
                    f"{m}: non-finite or negative source statistics at layer {j}")
        # channels with zero variance (a constant BN output in every frame, e.g. a feature map that is always zero)
        # are legitimate: their variance term compares 0 with the frame's (also ~0) variance; counted, not removed
        zero = {A["names"][j]: int((z[f"{m}|var|{j}"] == 0).sum()) for j in range(len(A["names"])) if (z[f"{m}|var|{j}"] == 0).any()}
        info[m] = {"videos": A["videos"], "frames": A["frames"], "layers": A["names"], "zero_variance_channels": zero}
    os.makedirs(os.path.dirname(VSTATS), exist_ok=True)
    np.savez(VSTATS + ".tmp.npz", **{k.replace("|", "__"): v for k, v in z.items()})
    os.replace(VSTATS + ".tmp.npz", VSTATS)
    out = {"file": os.path.relpath(VSTATS, os.path.dirname(os.path.dirname(VSTATS))), "sha256": sha256(VSTATS), "models": info,
           "minutes": (time.time() - t0) / 60}
    if res_json:
        jdump(res_json, out)
    return out


def load(model, dev):
    z = np.load(VSTATS)
    L = sorted({int(k.split("__")[2]) for k in z.files if k.startswith(model + "__mean__")})
    return [(torch.tensor(z[f"{model}__mean__{j}"], dtype=torch.float32, device=dev),
             torch.tensor(z[f"{model}__var__{j}"], dtype=torch.float32, device=dev)) for j in L]
