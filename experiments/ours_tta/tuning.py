"""Tuning on the 20 held-out videos with the joint head only (phase_c.md section 5), then the frozen config."""
import itertools
import os

import numpy as np

from common import (FILES, POLICIES, VAL_CONDS, VAL_CORR, code_hash, mean_map, require, sha256, write_json)
from runner import additions_on_saved, lane, run_unit

LAYERS = ["all", "l24", "l34"]                        # more adapted BN layers first
GRID = {
    "T1": {"layers": LAYERS, "m": [0.01, 0.05], "ours_beta": [[0.25, 0.5], [0.5, 0.8], [0.5, 1.0]],
           "prior_beta": [0.25, 0.5, 0.8], "ours_defaults": {"rho": 0.05, "pct": 99, "alpha": 0.9}},
    "T2": {"rho": [0.05, 0.1], "pct": [95, 99], "alpha": [0.9, 0.98]},
    "T3": {"gru": ["none", "reset", "replay"],
           # Phase A's EATA grid is lr {2.5e-4, 1e-3, 4e-3, 1.6e-2} x beta {500, 2000} = 8 pairs; the limit is 6.
           # Fixed subset: the smallest learning rate is dropped (see DESIGN.md).
           "lr": [1e-3, 4e-3, 1.6e-2], "lam": [500.0, 2000.0], "guard": [False, True]},
    "rules": {"clean_loss_max": 0.5, "tie": 0.1, "keep_gain": 0.3, "keep_clean_loss": 0.5, "keep_other_loss": 0.3}}
NLAY = {"all": 3, "l24": 2, "l34": 1}
CUTS = ["rho 0.1", "layers 3-4 for all methods", "pair (0.5, 0.8) for ours and beta 0.5 for AlwaysOn-prior"]


def apply_cuts(n):
    import copy
    g = copy.deepcopy(GRID)
    if n >= 1:
        g["T2"]["rho"] = [0.05]
    if n >= 2:
        g["T1"]["layers"] = ["all", "l24"]
    if n >= 3:
        g["T1"]["ours_beta"].remove([0.5, 0.8])
        g["T1"]["prior_beta"].remove(0.5)
    return g


def t1_settings(g):
    t, out = g["T1"], []
    for la, m in itertools.product(t["layers"], t["m"]):
        for b in t["ours_beta"]:
            out.append(("ours", dict(layers=la, m=m, beta=b, **t["ours_defaults"])))
        for b in t["prior_beta"]:
            out.append(("prior", dict(layers=la, m=m, beta=[b, b])))
        out.append(("ema", dict(layers=la, m=m, beta=[1.0, 1.0])))
    return out


def make_lane(row, pol, cell, s, delays, lane_id="", **kw):
    """Lane for a setting; row decides the mode unless overridden."""
    a = dict(layers=s["layers"], m=s["m"], beta=s["beta"], delay=delays["core"][s["layers"]])
    if row in ("ema", "prior"):
        a["mode"] = "always"
    else:
        a.update(alpha=s["alpha"], rho=s["rho"], pct=s["pct"])
    a.update(kw)
    return dict(lane(row, pol, cell, **a), id=lane_id)


def t1_lanes(g, delays, ncell=1):
    return [make_lane(row, pol, c, s, delays, f"#{i}") for c in range(ncell)
            for i, (row, s) in enumerate(t1_settings(g)) for pol in POLICIES]


def t2_settings(g, base):
    t = g["T2"]
    return [dict(base, rho=r, pct=p, alpha=a) for r, p, a in itertools.product(t["rho"], t["pct"], t["alpha"])]


def t2_lanes(g, t1, delays, ncell=1):
    return [make_lane("ours", pol, c, s, delays, f"#{i}") for c in range(ncell) for pol in POLICIES
            for i, s in enumerate(t2_settings(g, t1[pol]["ours"]["setting"]))]


def tie_key(s, i):
    """Smaller strong beta, mild beta, m, fewer adapted layers, higher percentile, smaller rho, alpha, grid order."""
    return (s["beta"][1], s["beta"][0], s["m"], NLAY[s["layers"]], -s.get("pct", 0), s.get("rho", 0), s.get("alpha", 0), i)


def choose(cands, clean_ref):
    """cands: [(index, setting, score, clean mAP)]. Returns the chosen entry and the clean-guard state."""
    r = GRID["rules"]
    ok = [c for c in cands if clean_ref - c[3] <= r["clean_loss_max"]]
    if ok:
        best = max(c[2] for c in ok)
        pick = min((c for c in ok if best - c[2] <= r["tie"]), key=lambda c: tie_key(c[1], c[0]))
        return pick, True
    least = min(clean_ref - c[3] for c in cands)
    pick = min((c for c in cands if clean_ref - c[3] <= least + 1e-12), key=lambda c: (-c[2], tie_key(c[1], c[0])))
    return pick, False


def cells_of(stream):
    return [(c, "persistent") for c in VAL_CONDS] if stream == "persistent" else [(c, "transient") for c in VAL_CORR]


def chunks(x, n):
    return [x[i:i + n] for i in range(0, len(x), n)]


def run_tuning(ctx, vids, g, delays, res_dir, name="tune", on_unit=lambda: None, t2_cells=5, t3_cells=8):
    """Returns the chosen settings. All scores are held-out mAP of the joint head."""
    sc = {"grid": g}

    def scored(units, row, pol, n):
        """[n][cell] -> mAP, for lanes row#i."""
        out = [dict() for _ in range(n)]
        for u in units:
            for cell in map(tuple, u.meta["cells"]):
                for i in range(n):
                    if row == "noadapt":
                        out[i][cell] = mean_map(u.probs("noadapt", "none", cell), vids)
                    else:
                        out[i][cell] = mean_map(u.probs(f"{row}#{i}", pol, cell), vids)
        return out

    def corr(d, stream):
        return float(np.mean([d[(c, stream)] for c in VAL_CORR]))

    # ---------------------------------------------------------------- T1
    units = []
    for cell in cells_of("persistent"):
        units.append(run_unit(ctx, f"{name}_T1_{cell[0]}", vids, [cell], t1_lanes(g, delays)))
        on_unit()
    na = scored(units, "noadapt", "none", 1)[0]
    clean_ref = na[("clean", "persistent")]
    sc["noadapt"] = {"|".join(k): v for k, v in na.items()}
    st = t1_settings(g)
    t1, rows = {}, []
    for pol in POLICIES:
        t1[pol] = {}
        for row in ("ours", "prior", "ema"):
            idx = [i for i, (r, _) in enumerate(st) if r == row]
            maps = [{cell: mean_map(u.probs(f"{row}#{i}", pol, cell), vids) for u in units
                     for cell in map(tuple, u.meta["cells"])} for i in idx]
            cands = [(i, st[i][1], corr(m, "persistent"), m[("clean", "persistent")]) for i, m in zip(idx, maps)]
            rows += [{"stage": "T1", "policy": pol, "row": row, "setting": c[1], "score": c[2], "clean": c[3]} for c in cands]
            pick, ok = choose(cands, clean_ref)
            t1[pol][row] = {"setting": pick[1], "score": pick[2], "clean": pick[3], "clean_guard_ok": ok}
    write_json(os.path.join(res_dir, "tuning_T1.json"), {"noadapt": sc["noadapt"], "rows": rows, "chosen": t1})

    # ---------------------------------------------------------------- T2
    t2u = {"persistent": [], "transient": []}
    for stream in t2u:
        for k, cc in enumerate(chunks(cells_of(stream), t2_cells)):
            t2u[stream].append(run_unit(ctx, f"{name}_T2_{stream}_{k}", vids, cc, t2_lanes(g, t1, delays, len(cc))))
            on_unit()
    t2, rows = {}, []
    for pol in POLICIES:
        ss = t2_settings(g, t1[pol]["ours"]["setting"])
        mp, mt = (scored(t2u[s], "ours", pol, len(ss)) for s in ("persistent", "transient"))
        cands = []
        for i, s in enumerate(ss):
            a, b = corr(mp[i], "persistent"), corr(mt[i], "transient")
            cands.append((i, s, (a + b) / 2, mp[i][("clean", "persistent")]))
            rows.append({"stage": "T2", "policy": pol, "setting": s, "persistent": a, "transient": b,
                         "score": (a + b) / 2, "clean": mp[i][("clean", "persistent")]})
        pick, ok = choose(cands, clean_ref)
        t2[pol] = {"setting": pick[1], "score": pick[2], "clean": pick[3], "clean_guard_ok": ok}
    write_json(os.path.join(res_dir, "tuning_T2.json"), {"rows": rows, "chosen": t2})

    # ---------------------------------------------------------------- T3: additions on saved core features
    cu = []
    for stream in ("persistent", "transient"):
        for k, cc in enumerate(chunks(cells_of(stream), t3_cells)):
            ls = [make_lane("core", pol, c, t2[pol]["setting"], delays) for c in range(len(cc)) for pol in POLICIES]
            cu.append(run_unit(ctx, f"{name}_T3core_{stream}_{k}", vids, cc, ls, save_core=True))
            on_unit()

    def evaluate(variants):
        """variants: [(name, {policy: (gru, head)})] -> {(name, policy): {cell: mAP}} and head counters."""
        def mk(cells, core):
            return [{"row": n, "policy": l["policy"], "cond": l["cond"], "gru": v[l["policy"]][0],
                     "head": v[l["policy"]][1], "alpha": l["alpha"], "delay": delays["head"][l["layers"]]}
                    for l in core for n, v in variants if l["policy"] in v]
        out, cnt = {}, {}
        for u, adds, res, cc in additions_on_saved(ctx, cu, vids, mk):
            cells = [tuple(c) for c in u.meta["cells"]]
            for a, r, c in zip(adds, res, cc):
                k = (a["row"], a["policy"])
                out.setdefault(k, {})[cells[a["cond"]]] = mean_map(r, vids)
                for q, x in c.items():
                    cnt.setdefault(k, {}).setdefault(q, 0)
                    cnt[k][q] += x
            on_unit()
        return out, cnt

    r = GRID["rules"]

    def summary(m):
        return {"clean": m[("clean", "persistent")], "persistent": corr(m, "persistent"), "transient": corr(m, "transient")}

    def keeps(x, base, main, other):
        return (x[main] - base[main] >= r["keep_gain"] and base["clean"] - x["clean"] <= r["keep_clean_loss"]
                and base[other] - x[other] <= r["keep_other_loss"])

    t3 = {pol: {} for pol in POLICIES}
    ev, _ = evaluate([(x, {pol: (x, None) for pol in POLICIES}) for x in g["T3"]["gru"]])
    for pol in POLICIES:
        s = {x: summary(ev[(x, pol)]) for x in g["T3"]["gru"]}
        simple = {x: i for i, x in enumerate(g["T3"]["gru"])}

        def top(names):
            b = max(s[x]["transient"] for x in names)
            return min((x for x in names if b - s[x]["transient"] <= r["tie"]), key=lambda x: simple[x])
        non = [x for x in g["T3"]["gru"] if x != "none"]
        ok = [x for x in non if keeps(s[x], s["none"], "transient", "persistent")]
        t3[pol]["gru"] = {"scores": s, "kept": top(ok) if ok else "none", "ablation": top(ok or non)}
    heads = [dict(lr=a, lam=b, guard=c) for a, b, c in itertools.product(g["T3"]["lr"], g["T3"]["lam"], g["T3"]["guard"])]
    var = [("none", {pol: (t3[pol]["gru"]["kept"], None) for pol in POLICIES})] + \
          [(f"h{i}", {pol: (t3[pol]["gru"]["kept"], h) for pol in POLICIES}) for i, h in enumerate(heads)]
    ev, cnt = evaluate(var)
    for pol in POLICIES:
        s = [summary(ev[(f"h{i}", pol)]) for i in range(len(heads))]
        base = summary(ev[("none", pol)])

        def toph(ids):
            b = max(s[i]["persistent"] for i in ids)
            return min((i for i in ids if b - s[i]["persistent"] <= r["tie"]),
                       key=lambda i: (heads[i]["lr"], -heads[i]["lam"], not heads[i]["guard"], i))
        ok = [i for i in range(len(heads)) if keeps(s[i], base, "persistent", "transient")]
        on = toph([i for i in range(len(heads)) if heads[i]["guard"]])
        off = toph([i for i in range(len(heads)) if not heads[i]["guard"]])
        best = toph(ok) if ok else None
        t3[pol]["head"] = {"base": base, "rows": [dict(h, **x, counters=cnt[(f"h{i}", pol)]) for i, (h, x) in enumerate(zip(heads, s))],
                           "kept": None if best is None else heads[best], "guard_on": heads[on], "guard_off": heads[off]}
    # ablation: the chosen head updates on the core alone (GRU option "none")
    ev, _ = evaluate([("core_alone", {p: ("none", None) for p in POLICIES}),
                      ("head_on", {p: ("none", t3[p]["head"]["guard_on"]) for p in POLICIES}),
                      ("head_off", {p: ("none", t3[p]["head"]["guard_off"]) for p in POLICIES}),
                      ("final", {p: (t3[p]["gru"]["kept"], t3[p]["head"]["kept"]) for p in POLICIES})])
    for pol in POLICIES:
        t3[pol]["on_core_alone"] = {n: summary(ev[(n, pol)]) for n in ("core_alone", "head_on", "head_off", "final")}
    write_json(os.path.join(res_dir, "tuning_T3.json"), t3)
    return {"noadapt_heldout": sc["noadapt"], "clean_reference": clean_ref, "T1": t1, "T2": t2, "T3": t3}


def freeze(ctx, chosen, g, cuts, delays, path, kind="real", extra=None):
    cfg = {"kind": kind, "grid_used": g, "cuts": cuts, "delays": delays, "thresholds": ctx.th, "floor": ctx.floor,
           "precision": ctx.bb.precision, "code": code_hash(), "files": {k: sha256(p) for k, p in FILES.items()},
           "settings": {pol: {"core": chosen["T2"][pol]["setting"], "ema": chosen["T1"][pol]["ema"]["setting"],
                              "prior": chosen["T1"][pol]["prior"]["setting"],
                              "gru_kept": chosen["T3"][pol]["gru"]["kept"],
                              "gru_ablation": chosen["T3"][pol]["gru"]["ablation"],
                              "head_kept": chosen["T3"][pol]["head"]["kept"],
                              "head_guard_on": chosen["T3"][pol]["head"]["guard_on"],
                              "head_guard_off": chosen["T3"][pol]["head"]["guard_off"]} for pol in POLICIES},
           "heldout": chosen, **(extra or {})}
    write_json(path, cfg)
    with open(path + ".sha256", "w") as fh:
        fh.write(sha256(path) + "\n")
    return cfg


def load_frozen(path, kind="real"):
    """The only way test code gets its settings: checks file, hash, kind, code and model files."""
    import json
    require(os.path.exists(path) and os.path.exists(path + ".sha256"), "frozen_config.json or its hash is missing")
    require(sha256(path) == open(path + ".sha256").read().strip(), "frozen_config.json does not match its SHA-256")
    cfg = json.load(open(path))
    require(cfg["kind"] == kind, f"frozen config kind is {cfg['kind']!r}, not {kind!r}")
    require(cfg["code"] == code_hash(), "the code changed after the settings were frozen")
    require(all(cfg["files"][k] == sha256(p) for k, p in FILES.items()), "a model or split file changed after freezing")
    return cfg


def test_lanes(cfg, ncell):
    """The adaptive rows of section 4 and the head additions for `ncell` cells."""
    S, D, lanes, adds = cfg["settings"], cfg["delays"], [], []
    for c in range(ncell):
        for pol in POLICIES:
            s = S[pol]
            core = s["core"]
            lanes += [make_lane("ema", pol, c, s["ema"], D), make_lane("prior", pol, c, s["prior"], D),
                      make_lane("core", pol, c, core, D), make_lane("no_alarm", pol, c, core, D, mode="always"),
                      make_lane("no_levels", pol, c, core, D, levels=False),
                      make_lane("no_revert", pol, c, core, D, revert=False)]
            b = {"policy": pol, "cond": c, "alpha": core["alpha"], "delay": D["head"][core["layers"]]}
            adds += [dict(b, row="core_gru", gru=s["gru_ablation"], head=None),
                     dict(b, row="core_head_guard_on", gru="none", head=s["head_guard_on"]),
                     dict(b, row="core_head_guard_off", gru="none", head=s["head_guard_off"]),
                     dict(b, row="final", gru=s["gru_kept"], head=s["head_kept"])]
    return lanes, adds
