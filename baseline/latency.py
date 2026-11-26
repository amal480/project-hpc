"""Measure per-step latency (batch size 1) on this machine.

  * backbone: ResNet-50 on one frame, X3D-S on a 13-frame clip
  * GRU head: one streaming step
  * adaptation: one update of the head's LayerNorm parameters only,
    using a buffer of 16 recent steps (entropy loss), as in the proposed method

Run when the GPU is otherwise idle.  Usage: python latency.py
"""
import json
import os
import time

import numpy as np
import torch
import torchvision

from train_eval import GRUHead


def timeit(fn, device, n=200, warm=30):
    for _ in range(warm):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        if device == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return {"mean_ms": float(np.mean(ts)), "p95_ms": float(np.percentile(ts, 95))}


def main():
    res = {"gpu": torch.cuda.get_device_name(0)}
    r50 = torchvision.models.resnet50(weights=None)
    r50.fc = torch.nn.Identity()
    x3d = torch.hub.load("facebookresearch/pytorchvideo", "x3d_s", pretrained=False,
                         trust_repo=True)
    head = GRUHead(2048, 21)
    res["params_M"] = {
        "resnet50": sum(p.numel() for p in r50.parameters()) / 1e6,
        "x3d_s": sum(p.numel() for p in x3d.parameters()) / 1e6,
        "gru_head": sum(p.numel() for p in head.parameters()) / 1e6,
        "adapted_layernorm": sum(p.numel() for p in head.proj[1].parameters()) / 1e6,
    }

    for dev in ("cuda", "cpu"):
        n = 200 if dev == "cuda" else 30
        r = r50.eval().to(dev)
        xm = x3d.eval().to(dev)
        h = head.eval().to(dev)
        frame = torch.randn(1, 3, 224, 224, device=dev)
        clip = torch.randn(1, 3, 13, 182, 182, device=dev)
        feat = torch.randn(1, 1, 2048, device=dev)
        state = torch.zeros(1, 1, 1024, device=dev)
        out = {}
        with torch.no_grad():
            if dev == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    out["resnet50_step"] = timeit(lambda: r(frame), dev, n)
                    out["x3d_s_step"] = timeit(lambda: xm(clip), dev, n)
            else:
                out["resnet50_step"] = timeit(lambda: r(frame), dev, n)
                out["x3d_s_step"] = timeit(lambda: xm(clip), dev, n)
            out["gru_head_step"] = timeit(lambda: h(feat, state), dev, n)

        # one adaptation update: LayerNorm parameters only, 16-step buffer
        h.train()               # cuDNN GRU backward needs training mode...
        h.proj[3].eval()        # ...but keep dropout off, as at test time
        params = list(h.proj[1].parameters())
        for p in h.parameters():
            p.requires_grad_(False)
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.SGD(params, lr=1e-3)
        buf = torch.randn(1, 16, 2048, device=dev)

        def update():
            logits, _ = h(buf, state)
            p = logits.softmax(-1)
            loss = -(p * p.clamp_min(1e-8).log()).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        out["adapt_update"] = timeit(update, dev, n)
        for p in h.parameters():
            p.requires_grad_(True)
        res[dev] = out

    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "latency.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
