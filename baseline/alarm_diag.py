"""Which shift statistic separates clean from corrupted test video?
AUROC per step (clean test steps vs corrupted test steps), after 40 warm-up steps.
Usage: python alarm_diag.py <model>
"""
import glob, os, sys
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import ROOT
from train_eval import GRUHead

model = sys.argv[1]
F = os.path.join(ROOT, "features", model)
conds = ["noise", "motion_blur", "defocus_blur", "low_light", "jpeg"]
val = sorted(glob.glob(f"{F}/clean/video_validation_*.npy"))
test = sorted(os.path.basename(p) for p in glob.glob(f"{F}/clean/video_test_*.npy"))

# source statistics from clean validation features (streamed to save RAM)
n, s, s2 = 0, 0, 0
for p in val:
    x = np.load(p).astype(np.float64); n += len(x); s += x.sum(0); s2 += (x ** 2).sum(0)
mu = s / n; var = s2 / n - mu ** 2 + 1e-6
norm_s = np.sqrt((mu ** 2 + var).sum())

net = GRUHead(len(mu), 21).cuda().eval()
net.load_state_dict(torch.load(os.path.join(HERE, "results", f"head_{model}.pt")))
mu_t = torch.tensor(mu, dtype=torch.float32).cuda(); sd_t = torch.tensor(np.sqrt(var), dtype=torch.float32).cuda()


def scores(x, m=0.02, warm=40):
    with torch.no_grad():
        p = net((torch.tensor(x).cuda()[None] - mu_t) / sd_t)[0][0].softmax(-1).cpu().numpy()
    ent = -(p * np.log(p + 1e-8)).sum(1)
    mh, vh, nh, eh = mu.copy(), var.copy(), 0.0, None
    out = []
    for i, f in enumerate(x):
        mh = (1 - m) * mh + m * f
        vh = (1 - m) * vh + m * (f - mh) ** 2
        nh = np.linalg.norm(f) if i == 0 else (1 - m) * nh + m * np.linalg.norm(f)
        eh = ent[i] if i == 0 else (1 - m) * eh + m * ent[i]
        if i >= warm:
            out.append([np.mean((mh - mu) ** 2 / var),            # current alarm: mean shift
                        np.mean(np.abs(np.log(vh / var))),       # spread (variance) shift
                        abs(np.log(nh / norm_s)),                # feature size shift
                        eh])                                     # prediction uncertainty
    return np.array(out).reshape(-1, 4)


clean = np.concatenate([scores(np.load(f"{F}/clean/{v}").astype(np.float32)) for v in test])
names = ["mean shift (current)", "spread shift", "feature size", "prediction uncertainty"]
print(f"{model}: AUROC clean vs corrupted (0.5 = coin flip, 1.0 = perfect)")
print(f"{'condition':<14}" + "".join(f"{n:>24}" for n in names))
for c in conds:
    cor = np.concatenate([scores(np.load(f"{F}/{c}/{v}").astype(np.float32)) for v in test])
    y = np.r_[np.zeros(len(clean)), np.ones(len(cor))]
    au = [roc_auc_score(y, np.r_[clean[:, k], cor[:, k]]) for k in range(4)]
    print(f"{c:<14}" + "".join(f"{a:>24.2f}" for a in au), flush=True)
