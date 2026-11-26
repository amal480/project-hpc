import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
torch.set_num_threads(int(os.environ.get("THREADS", "4")))
from common import *
from stream import run, build_videos
import tta_head as T
S = setup(); vids = S["test_vids"][:6]
videos, ys, ms, cm = build_videos(S, "motion_blur", "persistent", with_g=False, vids=vids)
fis = T.compute_fisher(load_head(MAIN, 0), S) if "eata" in sys.argv else None
for m in sys.argv[1:]:
    head = load_head(MAIN, 0); t0 = time.time()
    p, st = run(head, T.make(m, 1e-3, fis), videos, S["mu"], S["sd"])
    print(DEV, m, f"{time.time()-t0:.1f}s for {st['steps']} steps, mAP {map_score(p, ys, ms, vids):.1f}", flush=True)
