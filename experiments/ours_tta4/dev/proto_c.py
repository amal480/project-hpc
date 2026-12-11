"""Engineering prototype (synthetic input, random-init ResNet-50; no data): time a ViTTA-style step
(forward with grad -> L1 stats loss on layer3/4 BN outputs -> backward -> SGD -> no-grad forward) per lane,
sequential loop vs torch.func.vmap over L lanes."""
import time, sys, copy
import torch, torch.nn.functional as F, torchvision
from torch.func import functional_call, vmap, grad_and_value
torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda"
net = torchvision.models.resnet50(); net.fc = torch.nn.Identity(); net = net.eval().to(dev)
bns = [m for n, m in net.named_modules() if isinstance(m, torch.nn.BatchNorm2d) and (n.startswith("layer3") or n.startswith("layer4"))]
print("hooked BN layers", len(bns))
names = [n for n, _ in net.named_parameters()]
P0 = {n: p.detach() for n, p in net.named_parameters()}
B0 = {n: b for n, b in net.named_buffers()}
src = [(torch.randn(m.num_features, device=dev), torch.rand(m.num_features, device=dev)) for m in bns]

def fwd(params, x, collect):
    outs = []
    hs = [m.register_forward_hook(lambda m, i, o: outs.append(o)) for m in bns] if collect else []
    try:
        f = functional_call(net, (params, B0), (x,))
    finally:
        for h in hs: h.remove()
    return f, outs

def loss_fn(params, x):
    _, outs = fwd(params, x[None], True)
    l = 0
    for o, (sm, sv) in zip(outs, src):
        o = o[0]; mu = o.mean((1, 2)); var = o.var((1, 2), unbiased=False)
        l = l + (mu - sm).abs().mean() + (var - sv).abs().mean()
    return l

def clock():
    torch.cuda.synchronize(); return time.perf_counter()

x1 = torch.randn(1, 3, 224, 224, device=dev)
# sequential, plain autograd, one lane
m1 = copy.deepcopy(net)
opt = torch.optim.SGD(m1.parameters(), lr=5e-5, momentum=0.9, weight_decay=5e-4)
outs = []
for m in [mm for n, mm in m1.named_modules() if isinstance(mm, torch.nn.BatchNorm2d) and n[:6] in ("layer3", "layer4")]:
    m.register_forward_hook(lambda m, i, o: outs.append(o))
ts = []
for k in range(40):
    t0 = clock(); outs.clear()
    m1(x1); l = 0
    for o, (sm, sv) in zip(outs, src):
        l = l + (o.mean((0, 2, 3)) - sm).abs().mean() + (o.var((0, 2, 3), unbiased=False) - sv).abs().mean()
    opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad(): outs.clear(); m1(x1)
    ts.append(clock() - t0)
print(f"sequential 1 lane: {1000*sorted(ts[10:])[15]:.1f} ms/step", flush=True)
for L in [int(a) for a in sys.argv[1:]]:
    P = {n: p[None].repeat(L, *[1]*p.dim()).clone() for n, p in P0.items()}
    x = torch.randn(L, 3, 224, 224, device=dev)
    g_v = vmap(grad_and_value(loss_fn))
    pred = vmap(lambda p, xx: fwd(p, xx[None], False)[0][0])
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for k in range(12):
        t0 = clock()
        g, l = g_v(P, x)
        with torch.no_grad():
            for n in P: P[n].sub_(5e-5 * (g[n] + 5e-4 * P[n]))
            f = pred(P, x)
        ts.append(clock() - t0)
    t = sorted(ts[3:])[4]
    print(f"vmap L={L}: {1000*t:.1f} ms/step, {1000*t/L:.2f} ms per lane-step, peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)
    del P, g, x
    torch.cuda.empty_cache()
