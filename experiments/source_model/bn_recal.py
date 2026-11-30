"""train.md 2.1: recalibrate the BN running statistics of the K400 backbone on clean THUMOS -> checkpoint (a).

Every cached frame (frame index 5 of each step) of the 180 training videos (splits/train180.txt), centre crop
(Resize 256 + CenterCrop 224, ImageNet mean/std, as extraction), no augmentation, no gradients. BN layers in
train mode with momentum=None after reset_running_stats() (running stats = plain average of the batch
statistics over all batches; PyTorch stores the unbiased batch variance); everything else in eval mode.
Frames shuffled across videos with RandomState(0), batches of 256, fp32 (no autocast) for the statistics.
Held-out and test videos are not used.

  .venv/bin/python experiments/source_model/bn_recal.py
Writes out/ckpt_a_backbone.pt (torchvision resnet50 state dict, fc = Identity) and results/bn_change.json.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import frames as Fr                                                     # noqa: E402
sys.path.insert(0, os.path.join(Fr.TTA, "experiments", "features"))
import extract as E                                                     # noqa: E402

STAGES = {"stem": ("bn1",), "layer1": ("layer1",), "layer2": ("layer2",), "layer3": ("layer3",),
          "layer4": ("layer4",)}


class Frames(torch.utils.data.Dataset):
    """(video, step) pairs over the cache; the JPEG buffers of all videos are held in RAM (shared by fork)."""

    def __init__(self, videos, order):
        self.bufs = {v: Fr.read_cache(v)[:2] for v in videos}
        self.items = order

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        v, t = self.items[i]
        buf, off = self.bufs[v]
        return torch.from_numpy(np.asarray(E.PREPROCESS(Image.fromarray(Fr.decode_jpeg(buf, off, t))))), i


def stage_of(name):
    for s, pre in STAGES.items():
        if name.split(".")[0] in pre:
            return s
    return None


def main():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    split = [l.strip() for l in open(os.path.join(Fr.TTA, "splits", "train180.txt")) if l.strip()]
    assert len(split) == 180
    vids = sorted(split)
    items = [(v, t) for v in vids for t in range(len(Fr.read_cache(v)[1]) - 1)]
    order = [items[i] for i in np.random.RandomState(0).permutation(len(items))]
    print(f"{len(items)} frames from {len(vids)} training videos", flush=True)

    dev = torch.device("cuda")
    model = E.TSN(os.path.join(Fr.TTA, "data", "weights", "tsn_r50_k400.pth"), dev)
    net = model.net
    old = {k: v.detach().clone() for k, v in net.state_dict().items()}
    bns = [m for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    net.eval()
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
        m.train()
    loader = torch.utils.data.DataLoader(Frames(vids, order), batch_size=256, shuffle=False, num_workers=16,
                                         worker_init_fn=lambda _: torch.set_num_threads(1), drop_last=False)
    t0, n = time.time(), 0
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(dev).permute(0, 3, 1, 2).float() / 255
            net((x - model.mean) / model.std)
            n += len(x)
            if n % (256 * 100) < 256:
                print(f"  {n}/{len(items)} frames, {time.time() - t0:.0f}s", flush=True)
    net.eval()
    sd = net.state_dict()
    torch.save(sd, os.path.join(HERE, "out", "ckpt_a_backbone.pt"))

    # change per stage: running_var relative |dv|/v_old; running_mean |dm|/sqrt(v_old) (shift in K400 std units)
    # and |dm|/|m_old| (relative, as asked; large where K400 means are near 0)
    tab = {}
    for k in sd:
        if not (k.endswith("running_mean") or k.endswith("running_var")):
            continue
        s = stage_of(k)
        base = k.rsplit(".", 1)[0]
        vo, mo = old[base + ".running_var"], old[base + ".running_mean"]
        t = tab.setdefault(s, {"bn_layers": set(), "var_rel": [], "mean_shift_std": [], "mean_rel": []})
        t["bn_layers"].add(base)
        if k.endswith("running_var"):
            t["var_rel"].append(((sd[k] - vo).abs() / vo.clamp_min(1e-12)).cpu())
        else:
            t["mean_shift_std"].append(((sd[k] - mo).abs() / vo.clamp_min(1e-12).sqrt()).cpu())
            t["mean_rel"].append(((sd[k] - mo).abs() / mo.abs().clamp_min(1e-12)).cpu())
    out = {}
    for s in STAGES:
        t = tab[s]
        cat = {k: torch.cat(v) for k, v in t.items() if k != "bn_layers"}
        out[s] = {"bn_layers": len(t["bn_layers"]), "channels": int(len(cat["var_rel"])),
                  "var_rel_change_mean": float(cat["var_rel"].mean()), "var_rel_change_median": float(cat["var_rel"].median()),
                  "mean_rel_change_mean": float(cat["mean_rel"].mean()), "mean_rel_change_median": float(cat["mean_rel"].median()),
                  "mean_shift_in_std_mean": float(cat["mean_shift_std"].mean())}
    changed = [k for k in sd if not (k.endswith("running_mean") or k.endswith("running_var") or
                                     k.endswith("num_batches_tracked")) and not torch.equal(sd[k], old[k])]
    assert not changed, f"non-BN-statistics tensors changed: {changed[:5]}"
    res = {"frames": len(items), "videos": len(vids), "batch": 256, "shuffle": "RandomState(0) permutation",
           "seconds": time.time() - t0, "num_batches_tracked": int(bns[0].num_batches_tracked),
           "per_stage": out, "only_bn_statistics_changed": True,
           "ckpt_sha256": E.sha256(os.path.join(HERE, "out", "ckpt_a_backbone.pt"))}
    json.dump(res, open(os.path.join(HERE, "results", "bn_change.json"), "w"), indent=1)
    print(f"{'stage':8s} {'BN':>3s} {'var rel (mean/median)':>24s} {'mean rel (mean/median)':>24s} {'mean shift / K400 std':>22s}")
    for s, r in out.items():
        print(f"{s:8s} {r['bn_layers']:3d} {r['var_rel_change_mean']:12.3f} / {r['var_rel_change_median']:.3f} "
              f"{r['mean_rel_change_mean']:12.3f} / {r['mean_rel_change_median']:.3f} {r['mean_shift_in_std_mean']:18.3f}")
    print(f"saved out/ckpt_a_backbone.pt ({res['seconds']:.0f}s)")


if __name__ == "__main__":
    main()
