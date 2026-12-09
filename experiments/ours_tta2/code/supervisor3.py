"""Host-side supervisor for the relaunch of 2026-12-04 (plain python3 on the host, no torch, no sudo).

  setsid nohup python3 experiments/ours_tta2/code/supervisor3.py g1_persistent_s5 > /dev/null 2>&1 < /dev/null &

Uses only GPUs that are idle when taken: no compute process of anyone, utilisation <= 5% in each of the last 3
samples (1 min apart), and >= 40 GiB free. Checked again right before each container start.
  - Leader: on the reference GPU (GPU 3, where the stopped run's checks ran) once it is idle; Stage 0 incl. check 7,
    latency, then units.
  - Workers: after Stage 0 has passed, on other idle GPUs (at most MAX_GPUS in all, our containers only); each first
    passes check 7d against the reference outputs.
  - Every minute, for each GPU we are on: if another user's process uses it, or free memory < 6 GiB, the GPU is flagged
    (out/v3/flags/gpu<i>.json); its worker finishes the unit it is running and leaves; the other workers take the
    remaining units. No new worker on a GPU unless it is idle again.
  - Claims of containers that are no longer running (and whose unit is not done) are released, so the unit restarts
    on another worker.
  - Stops starting containers when the STOP file exists (a failed check or guard stops the whole job) or the report
    is written. Never touches containers that are not ours (prefix tve25csai03_ours_tta2_).
GPUs used: results/gpus_used.json. Status: results/STATUS.md. Log: out/v3/supervisor.log.
"""
import collections
import json
import os
import subprocess
import sys
import time

H = "/raid/Colleges/cet/CS/mtech/tve25csai03"
O2 = os.path.join(H, "tta", "experiments", "ours_tta2")
V3, RES = os.path.join(O2, "out", "v3"), os.path.join(O2, "results")
IMAGE = "nvcr.io/nvidia/pytorch:25.04-py3"
PREFIX = "tve25csai03_ours_tta2_"
REF_GPU, MAX_GPUS = "3", 4
IDLE_UTIL, IDLE_FREE_GIB, TIGHT_FREE_GIB, SAMPLES = 5, 40, 6, 3
# relaxed by the user on 2026-12-07 ("relax the rule, use gpu 6"): a GPU is idle if utilisation <= 5% for 3 min,
# processes of others hold <= 2 GiB in total (e.g. a leftover process at 0% use) and >= 40 GiB are free.
OTHER_MAX_MIB = 2048
BASE = {}                       # gpu -> pids of others present when we took it (allowed while they stay small)


def others(g):
    return [a for a in g["apps"] if a[1] != UID]


def idle_now(g):
    return (sum(float(a[2]) for a in others(g)) <= OTHER_MAX_MIB and not [a for a in g["apps"] if a[1] == UID]
            and g["util"] <= IDLE_UTIL and g["free_gib"] >= IDLE_FREE_GIB)
MAX_CRASHES = 3
UID = os.getuid()
GROUPS = sys.argv[1] if len(sys.argv) > 1 else "g1_persistent_s5"


def log(s):
    with open(os.path.join(V3, "supervisor.log"), "a") as fh:
        fh.write(f"{time.strftime('%F %T')} {s}\n")


def jload(p, d=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return d


def jdump(p, o):
    with open(p + ".tmp", "w") as fh:
        json.dump(o, fh, indent=1)
    os.replace(p + ".tmp", p)


def sh(args):
    return subprocess.run(args, capture_output=True, text=True, timeout=120).stdout


def owner(pid):
    try:
        return os.stat(f"/proc/{pid}").st_uid
    except OSError:
        return None


def gpus():
    """{index: {free_gib, util, apps: [(pid, uid, MiB)]}}"""
    G, byuuid = {}, {}
    for ln in sh(["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu",
                  "--format=csv,noheader,nounits"]).strip().splitlines():
        i, u, used, tot, ut = [x.strip() for x in ln.split(",")]
        G[i] = {"free_gib": (float(tot) - float(used)) / 1024, "util": float(ut), "apps": []}
        byuuid[u] = i
    for ln in sh(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"]).strip().splitlines():
        p = [x.strip() for x in ln.split(",")]
        if len(p) == 3 and p[0] in byuuid:
            G[byuuid[p[0]]]["apps"].append((p[1], owner(p[1]), p[2]))
    return G


def ours_running():
    out = {}
    for ln in sh(["docker", "ps", "--format", "{{.Names}}"]).split():
        if ln.startswith(PREFIX):
            out[ln] = ln[len(PREFIX):].split("_")[0].lstrip("g")
    return out


def start(gpu, role, k, why):
    name = f"{PREFIX}g{gpu}_{k}"
    args = ["docker", "run", "-d", "--rm", "--name", name, "--gpus", f'"device={gpu}"', "--shm-size", "16g",
            "--user", f"{UID}:{os.getgid()}", "-e", "HOME=/workspace", "-e", "OMP_NUM_THREADS=4",
            "-e", f"O2_GPU={gpu}", "-e", f"O2_NAME={name}", "-e", f"O2_FRAMES=/workspace/tta/experiments/ours_tta2/out/v3/frames_{name}",
            "-v", f"{H}:/workspace", "-w", "/workspace/tta", IMAGE,
            "bash", "experiments/ours_tta2/code/run3.sh", role, GROUPS]
    r = subprocess.run(args, capture_output=True, text=True, timeout=300)
    ok = r.returncode == 0
    if ok:
        BASE[gpu] = {a[0] for a in others(gpus()[gpu])}
        jdump(os.path.join(V3, "base_pids.json"), {k: sorted(v) for k, v in BASE.items()})
    log(f"start {name} ({role}) on GPU {gpu}: {why} -> {'ok' if ok else 'FAILED ' + r.stderr[-300:]}")
    if ok:
        U = jload(os.path.join(RES, "gpus_used.json"), [])
        U.append({"container": name, "gpu": gpu, "role": role, "started": time.strftime("%F %T"), "taken_because": why,
                  "other_processes_at_start": [{"pid": a[0], "uid": a[1], "MiB": a[2]} for a in others(gpus()[gpu])]})
        jdump(os.path.join(RES, "gpus_used.json"), U)
    return ok


def note_exit(name, info, extra=""):
    U = jload(os.path.join(RES, "gpus_used.json"), [])
    for u in U:
        if u["container"] == name and "ended" not in u:
            u.update(ended=info.get("time"), exit=info.get("exit"), note=extra)
    jdump(os.path.join(RES, "gpus_used.json"), U)


def stage0_done():
    C = jload(os.path.join(RES, "checks.json"), {})
    L = jload(os.path.join(RES, "latency.json"), {})
    return bool(C.get("complete")) and L.get("code") == C.get("code")


def done(uid):
    return os.path.exists(os.path.join(V3, "units", uid, "DONE.json"))


def status(run, G, msg):
    L = [f"# Status: {'STOPPED' if os.path.exists(os.path.join(V3, 'STOP')) else 'DONE' if os.path.exists(os.path.join(V3, 'FINISHED')) else 'RUNNING'}",
         "", f"- Updated: {time.strftime('%F %T')} (host clock)", f"- Supervisor: {msg}"]
    st = jload(os.path.join(V3, "started.json"), {})
    if st:
        L.append(f"- Wall time since start: {(time.time() - st['t']) / 3600:.2f} h (no time limit)")
    if os.path.exists(os.path.join(V3, "STOP")):
        L.append("- STOP: " + open(os.path.join(V3, "STOP")).read().strip().replace("\n", "; "))
    plan = jload(os.path.join(V3, "test_plan.json"))
    units = sorted(os.listdir(os.path.join(V3, "units"))) if os.path.isdir(os.path.join(V3, "units")) else []
    L.append(f"- Finished units: {sum(done(u) for u in units)} ({', '.join(u for u in units if done(u)) or 'none'})")
    if plan:
        L.append(f"- Group 1: {sum(done(u) for u in plan)} / {len(plan)} conditions done")
    L += ["", "| Container | GPU | Stage | Unit | Updated | GPU free GiB / util % |", "|---|---|---|---|---|---|"]
    for n, g in sorted(run.items()):
        s = jload(os.path.join(V3, "status", n + ".json"), {})
        gg = G.get(g, {})
        L.append(f"| {n} | {g} | {s.get('stage', '')} | {s.get('unit', '')} | {s.get('updated', '')} | "
                 f"{gg.get('free_gib', 0):.0f} / {gg.get('util', 0):.0f} |")
    L += ["", "Logs: `experiments/ours_tta2/out/v3/logs/`, supervisor `out/v3/supervisor.log`. GPUs used: `results/gpus_used.json`."]
    with open(os.path.join(RES, "STATUS.md.tmp"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    os.replace(os.path.join(RES, "STATUS.md.tmp"), os.path.join(RES, "STATUS.md"))


def main():
    for d in ("flags", "claims", "exits", "units", "status", "logs"):
        os.makedirs(os.path.join(V3, d), exist_ok=True)
    import fcntl
    lk = open(os.path.join(V3, "supervisor.lock"), "w")
    try:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another supervisor is running")
        return 1
    log(f"### supervisor start (pid {os.getpid()}), groups {GROUPS}")
    BASE.update({k: set(v) for k, v in jload(os.path.join(V3, "base_pids.json"), {}).items()})
    hist = collections.defaultdict(lambda: collections.deque(maxlen=SAMPLES))
    seen_exit, crashes, k, msg = set(), 0, 0, ""
    while True:
        try:
            G = gpus()
            for i, g in G.items():
                hist[i].append(idle_now(g))
            run = ours_running()
            mine = set(run.values())
            # flags for the GPUs we are on
            for i in mine:
                g = G.get(i, {"apps": [], "free_gib": 99})
                base = BASE.get(i, set())
                other = [a for a in others(g) if a[0] not in base or float(a[2]) > OTHER_MAX_MIB]
                bad = (f"another user's process on GPU {i} (pid {other[0][0]}, {other[0][2]} MiB)" if other else
                       f"free memory {g['free_gib']:.1f} GiB < {TIGHT_FREE_GIB}" if g["free_gib"] < TIGHT_FREE_GIB else "")
                old = jload(os.path.join(V3, "flags", f"gpu{i}.json"), {})
                jdump(os.path.join(V3, "flags", f"gpu{i}.json"), {"ok": not bad, "reason": bad, "time": time.strftime("%F %T")})
                if bad and old.get("ok", True):
                    log(f"GPU {i} flagged: {bad}; its worker finishes its current unit and leaves")
            # exits
            for f in os.listdir(os.path.join(V3, "exits")):
                n = f[:-5]
                if n in seen_exit or n in run:
                    continue
                seen_exit.add(n)
                info = jload(os.path.join(V3, "exits", f), {})
                rc = info.get("exit")
                fl = jload(os.path.join(V3, "flags", f"gpu{info.get('gpu')}.json"), {})
                note_exit(n, info, "" if fl.get("ok", True) else fl.get("reason", ""))
                log(f"{n} exited with {rc}")
                if rc not in (0, 3):
                    crashes += 1
            # release claims of containers that are gone
            for f in os.listdir(os.path.join(V3, "claims")):
                c = jload(os.path.join(V3, "claims", f), {})
                if c and c.get("container") not in run and not done(c.get("uid", "")):
                    os.remove(os.path.join(V3, "claims", f))
                    log(f"released claim {f} of {c.get('container')} (not running); the unit restarts on another worker")
            stop = os.path.exists(os.path.join(V3, "STOP"))
            fin = os.path.exists(os.path.join(V3, "FINISHED"))
            if (stop or fin) and not run:
                msg = "job stopped (see STOP)" if stop else "job finished; report written"
                status(run, G, msg)
                log("### supervisor end: " + msg)
                return 0
            if crashes >= MAX_CRASHES and not run:
                msg = f"{crashes} worker crashes; not restarting (see logs)"
                status(run, G, msg)
                log("### supervisor end: " + msg)
                return 1
            msg = "running"
            if not stop and not fin and crashes < MAX_CRASHES:
                idle = [i for i in G if i not in mine and len(hist[i]) == SAMPLES and all(hist[i])]
                if not stage0_done():
                    if run:
                        msg = "Stage 0 running on the reference GPU"
                    else:
                        # user, 2026-12-04: if only one GPU is free, run on it. GPU 3 preferred; otherwise the idle GPU
                        # with the most free memory is the check-7d reference; GPU 3 later gets a worker that must pass 7d.
                        if idle:
                            i = REF_GPU if REF_GPU in idle else max(idle, key=lambda x: G[x]["free_gib"])
                            G2 = gpus()[i]                             # check again right before taking it
                            if idle_now(G2):
                                k += 1
                                start(i, "leader", f"{k}L", f"idle: util {G2['util']:.0f}%, "
                                      f"{G2['free_gib']:.0f} GiB free" + ("" if i == REF_GPU else f" (GPU {REF_GPU} not idle)"))
                        else:
                            msg = "waiting for an idle GPU (util <= 5% for 3 min, others <= 2 GiB, >= 40 GiB free)"
                else:
                    plan = jload(os.path.join(V3, "test_plan.json"))
                    if plan:
                        claimed = {f[:-5] for f in os.listdir(os.path.join(V3, "claims"))}
                        want = min(MAX_GPUS, len(run) + len([u for u in plan if not done(u) and u not in claimed]))
                    else:
                        want = MAX_GPUS
                    if len(run) < want:
                        if idle:
                            i = REF_GPU if REF_GPU in idle else max(idle, key=lambda x: G[x]["free_gib"])
                            G2 = gpus()[i]
                            if idle_now(G2):
                                k += 1
                                start(i, "worker", str(k), f"idle: util {G2['util']:.0f}%, {G2['free_gib']:.0f} GiB free")
                        elif not run:
                            msg = "waiting for an idle GPU"
            status(ours_running(), G, msg)
        except Exception as e:                                    # keep supervising
            log(f"supervisor error: {type(e).__name__}: {e}")
        time.sleep(60)


if __name__ == "__main__":
    sys.exit(main())
