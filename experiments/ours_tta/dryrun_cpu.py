"""Developer check (not part of the job): the real driver code end to end on the CPU with tiny inputs.
Real networks; synthetic 32x32 frames and labels; short videos; everything is written to a temporary folder."""
import os
import shutil
import tempfile
import types

import numpy as np
import torch

torch.set_num_threads(8)
torch.cuda.synchronize = lambda *a: None
torch.cuda.reset_peak_memory_stats = lambda *a: None
torch.cuda.max_memory_allocated = lambda *a: 0
import common as C                                                      # noqa: E402
import driver as D                                                      # noqa: E402
import frames as Fr                                                     # noqa: E402
import report as R                                                      # noqa: E402
import runner as Ru                                                     # noqa: E402
import stage0 as S0                                                     # noqa: E402
import tuning as Tu                                                     # noqa: E402

V = C.videos()
VID = {"train": V["train"][:3], "heldout": V["heldout"][:2], "test": V["test"][:3]}
LEN = {v: 70 + 4 * i for i, v in enumerate(VID["heldout"] + VID["test"])} | {v: 140 for v in VID["train"]}
real = C.saved


def labels(v):
    r = np.random.RandomState(int(v[-4:]))
    y = np.zeros((LEN[v], 21), np.float32)
    k = r.randint(0, 5, LEN[v] // 5 + 1).repeat(5)[:LEN[v]]
    y[np.arange(LEN[v]), k] = 1
    return y, r.rand(LEN[v]) > 0.05


def frame(cond, v):
    r = np.random.RandomState(int(v[-4:]) + len(cond))
    x = np.random.RandomState(int(v[-4:])).randint(40, 200, (1, 4, 4, 3)).repeat(8, 1).repeat(8, 2) + r.randint(-9, 9, (LEN[v], 32, 32, 3))
    if cond != "clean":
        x = x + r.normal(0, 60, x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def patch(name, f):
    for m in (C, D, Fr, R, Ru, S0, Tu):
        if hasattr(m, name):
            setattr(m, name, f)


patch("n_steps", lambda v: LEN[v])
patch("videos", lambda: VID)
patch("labels", labels)
patch("saved", lambda kind, c, v: real(kind, c, v)[:LEN[v]] if len(real(kind, c, v)) >= LEN[v] else
      np.resize(real(kind, c, v), (LEN[v], real(kind, c, v).shape[1])))


class FakePool:
    def __init__(self, n): pass
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def map(self, f, jobs, chunksize=1): return [f(j) for j in jobs]


R.mp = types.SimpleNamespace(get_context=lambda k: types.SimpleNamespace(Pool=FakePool))
R.NBOOT = 20
tmp = tempfile.mkdtemp(prefix="dryrun_", dir=C.OUT)
D.OUT = S0.OUT = Ru.OUT = os.path.join(tmp, "out")
D.RES = os.path.join(tmp, "results")
D.FROZEN = os.path.join(D.RES, "frozen_config.json")
os.makedirs(os.path.join(D.OUT, "units")); os.makedirs(D.RES)
G = Tu.GRID
G["T1"].update(layers=["all", "l34"], m=[0.05], ours_beta=[[0.25, 0.5], [0.5, 0.8], [0.5, 1.0]], prior_beta=[0.25, 0.5])
G["T2"].update(alpha=[0.9])
G["T3"].update(lr=[4e-3], lam=[500.0])
D.GROUPS = [("persistent_s5", ["clean", "gaussian_noise_s5", "jpeg_s5"], "persistent"),
            ("persistent_s3", ["rain_s3"], "persistent"), ("transient_s5", ["jpeg_s5", "rain_s5"], "transient"),
            ("switch_s5", ["jpeg_s5"], "switch")]
mon = D.Monitor()
ctx = Ru.Ctx("cpu", "fp32_strict", root=os.path.join(D.OUT, "units"), progress=mon.progress)
ctx.frame_fn, ctx.enforce_noadapt = frame, False
ctx.prep = types.SimpleNamespace(unit_s=[])
print("prepare:", {k: v for k, v in S0.prepare(ctx).items() if k != "thresholds_mild"}, flush=True)
d = S0.check_batched(ctx, "dry")
print("check 5 (dry):", d["pass"], d["max_prob_diff"], d["where"], flush=True)
assert d["pass"]
lat = S0.latency(ctx, n_warm=2, n=4)
C.write_json(os.path.join(D.RES, "latency.json"), lat)
print("latency delays:", lat["delays"], flush=True)
sm = D.smoke_test(ctx, mon)
print("smoke:", sm, flush=True)
ctx.enforce_noadapt = False
sm["steps"] *= 1000                                                     # keep the time estimate small
D.tuning_stage(ctx, mon, sm, lat["delays"])
cfg = Tu.load_frozen(D.FROZEN)
print("frozen:", cfg["settings"]["episodic"], flush=True)
try:
    D.log("hash check: changing the frozen file must be refused")
    s = open(D.FROZEN).read(); open(D.FROZEN, "w").write(s + " ")
    Tu.load_frozen(D.FROZEN)
    raise SystemExit("a changed frozen config was accepted")
except C.CheckFailed as e:
    print("refused:", e); open(D.FROZEN, "w").write(s)
D.test_stage(ctx, mon)
D.finalize(mon, "DONE", "")
txt = open(os.path.join(D.RES, "FINAL_REPORT.md")).read()
print("report:", len(txt), "characters;", sorted(os.listdir(D.RES)), flush=True)
shutil.copy(os.path.join(D.RES, "FINAL_REPORT.md"), os.path.join(C.OUT, "dryrun_report_SYNTHETIC.md"))
print(open(os.path.join(D.RES, "STATUS.md")).read())
os.remove(os.path.join(D.RES, "test_switch_s5.json"))                   # a partial report must also build
D.finalize(mon, "STOPPED", "dry-run partial report")
print(open(os.path.join(D.RES, "FINAL_REPORT.md")).read()[:400])
shutil.rmtree(tmp)
print("DRY RUN OK")
