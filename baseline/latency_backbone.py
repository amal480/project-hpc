"""Per-step latency (batch 1, one 224x224 frame) of backbone-level adaptation.

  plain        : ResNet-50 forward, BN folded into the convolutions (best case for deployment)
  plain (BN)   : ResNet-50 forward, BN as separate layers (what eval mode runs by default)
  stream BN    : forward with BN statistics updated from the frame (Tier B, extract_bn_adapt.StreamBN)
  backprop BN  : one TENT-style update of all BN affine parameters (forward + backward + step)

Usage: python latency_backbone.py
"""
import copy
import json
import os
from paths import ROOT

import numpy as np
import torch
import torch.nn as nn

from extract_bn_adapt import StreamBN, wrap_bn
from extract_resnet_k400 import load_tsn_resnet
from latency import timeit

W = os.path.join(ROOT, "weights/tsn_r50_k400.pth")


def fold_bn(net):
    """Fold every BatchNorm into the preceding convolution (inference-only deployment)."""
    net = copy.deepcopy(net)

    def fuse(conv, bn):
        w = conv.weight
        s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        conv.weight = nn.Parameter(w * s.view(-1, 1, 1, 1))
        conv.bias = nn.Parameter(bn.bias - bn.running_mean * s)
        return conv

    net.conv1 = fuse(net.conv1, net.bn1); net.bn1 = nn.Identity()
    for layer in (net.layer1, net.layer2, net.layer3, net.layer4):
        for b in layer:
            for i in (1, 2, 3):
                setattr(b, f"conv{i}", fuse(getattr(b, f"conv{i}"), getattr(b, f"bn{i}")))
                setattr(b, f"bn{i}", nn.Identity())
            if b.downsample is not None:
                b.downsample = nn.Sequential(fuse(b.downsample[0], b.downsample[1]))
    return net


def main():
    res = {}
    base = load_tsn_resnet(W).eval()
    for dev in ("cuda", "cpu"):
        n = 200 if dev == "cuda" else 30
        torch.set_num_threads(os.cpu_count())
        x = torch.randn(1, 3, 224, 224, device=dev)
        plain = base.to(dev).eval()
        folded = fold_bn(plain).to(dev).eval()
        stream = copy.deepcopy(plain)
        wrap_bn(stream, torch.tensor([0.01], device=dev), torch.tensor([True], device=dev))
        stream = stream.to(dev).eval()
        out = {}
        ctx = (lambda: torch.autocast("cuda", dtype=torch.float16)) if dev == "cuda" \
            else (lambda: torch.autocast("cpu", enabled=False))
        with torch.no_grad(), ctx():
            out["plain_folded"] = timeit(lambda: folded(x), dev, n)
            out["plain_bn"] = timeit(lambda: plain(x), dev, n)
            out["stream_bn"] = timeit(lambda: stream(x), dev, n)
        # TENT-style update of BN affine params (train-mode BN, batch of 1 frame)
        tent = copy.deepcopy(plain).to(dev)
        params = [p for m in tent.modules() if isinstance(m, nn.BatchNorm2d)
                  for p in (m.weight, m.bias)]
        for p in tent.parameters():
            p.requires_grad_(False)
        for p in params:
            p.requires_grad_(True)
        tent.eval()                         # running stats fixed; only affine params learn
        opt = torch.optim.SGD(params, lr=1e-4, momentum=0.9)
        head = nn.Linear(2048, 21).to(dev)

        def step():
            with ctx():
                logits = head(tent(x))
                p = logits.float().softmax(-1)
                loss = -(p * logits.float().log_softmax(-1)).sum()
            opt.zero_grad(); loss.backward(); opt.step()
        out["backprop_bn_update"] = timeit(step, dev, n)
        res[dev] = out
        print(dev, {k: f"{v['mean_ms']:.1f} ms (p95 {v['p95_ms']:.1f})" for k, v in out.items()},
              flush=True)
    res["bn_params"] = sum(p.numel() for m in base.modules() if isinstance(m, nn.BatchNorm2d)
                           for p in (m.weight, m.bias))
    with open(os.path.join("results", "latency_backbone.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
