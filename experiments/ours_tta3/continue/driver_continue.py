"""Continue version 2 (ours_tta3) to the test stage after the clean-check gate stopped it.

USER DECISION (recorded verbatim in results/continue_decision.json): made by the user after the clean-validation
checks and before any test result: run the test stage with ALL 6 rows; keep V2-average but label it everywhere as
having failed the forced-on clean check; no setting changes; V2 stays the main method.

This file lives outside code/ on purpose: the frozen code (code/, hashed in frozen_config.json) is unchanged and
load_frozen() still verifies it. Nothing here changes a row, a threshold or a metric. It only
  1. checks that the frozen config, code and models are unchanged and that the ONLY failed clean check is
     forced_average8 (otherwise it stops);
  2. runs driver4.test_stage exactly as frozen (212 test videos, persistent, clean + 12 corruptions at level 5);
  3. builds the report with report3.build, with V2-average's display name carrying the failure label, and adds a
     section recording the decision.
Unit tests, smoke test, latency and the clean checks already ran with this frozen code and are not repeated.
"""
import json
import os
import shutil
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
O3 = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(O3, "code"))

import driver4 as D  # noqa: E402  (frozen driver; its main() is not called)
from c3 import NAMES, RES, CheckFailed, code_hash, jdump, jload, require, sha256  # noqa: E402

LABEL = "V2-average [failed the forced-on clean check (running average N=8: -3.63 mAP)]"
DECISION = ("Decision (user's, made after the clean-validation checks, before any test result): run the test stage "
            "with ALL 6 rows. Keep V2-average but label it everywhere as \"failed the forced-on clean check (running "
            "average N=8: -3.63 mAP)\". No setting changes; V2 stays the main method.")
REPORT = os.path.join(RES, "FINAL_REPORT.md")


def check_gate():
    cc = jload(os.path.join(RES, "clean_check.json"))
    require(cc["code"] == code_hash(), "clean_check.json was made with different code")
    failed = sorted(n for k in ("check_a", "check_b") for n, x in cc[k].items() if not x["pass"])
    require(failed == ["forced_average8"], f"failed clean checks differ from the ones the user decided on: {failed}")
    x = cc["check_b"]["forced_average8"]
    require(abs(x["loss"] - 3.6258057029953576) < 1e-9, "forced_average8 loss differs from the reported -3.63")
    return cc


def decision_section():
    d = jload(os.path.join(RES, "continue_decision.json"))
    return ["## 0. Decision to continue after a failed clean check (the user's)", "",
            f"The clean-check gate stopped the frozen run (exit 3): forced-on running average N=8 lost "
            f"{d['failed']['loss']:.2f} mAP (limit {d['failed']['limit']}). {DECISION}", "",
            f"Recorded {d['time']}. The test stage below was run by `experiments/ours_tta3/continue/driver_continue.py` "
            f"(SHA-256 `{d['continue_script_sha256'][:12]}`), which calls the frozen `driver4.test_stage` unchanged; frozen "
            f"config and code hash verified unchanged. The stopped report is kept as `results/FINAL_REPORT_STOPPED.md`.",
            "Every place this report names V2-average carries the label of its failed check.", ""]


def main():
    try:
        import torch
        import frames as Fr
        from runner2 import Ctx, load_model
        require(torch.cuda.is_available(), "the GPU is not usable")
        torch.backends.cudnn.benchmark = False
        cfg = D.load_frozen()
        cc = check_gate()
        if not os.path.exists(os.path.join(RES, "continue_decision.json")):
            jdump(os.path.join(RES, "continue_decision.json"), {
                "decision": DECISION, "by": "user", "time": time.strftime("%F %T"),
                "failed": {"row": "forced_average8", **cc["check_b"]["forced_average8"]},
                "frozen_config_sha256": sha256(D.FROZEN), "code": code_hash(),
                "continue_script_sha256": sha256(os.path.abspath(__file__)), "label": LABEL})
        if os.path.exists(REPORT) and not os.path.exists(os.path.join(RES, "FINAL_REPORT_STOPPED.md")):
            shutil.copy2(REPORT, os.path.join(RES, "FINAL_REPORT_STOPPED.md"))
        D.log(f"### continue (user decision): {torch.cuda.get_device_name(0)}; code {code_hash()[:12]}; frozen {sha256(D.FROZEN)[:12]}")
        D.check_models()
        prep = Fr.Prep(workers=8, max_gb=30)
        try:
            refs = D.alarm_refs()
            m = "source"
            c = Ctx(m, D.MODELS[m], root=D.U, progress=lambda *x: None, loaded=load_model(D.MODELS[m], "cuda", "fp32_strict"))
            c.prep, c.force_level = prep, None
            c.mu_s, c.var_s, c.th = refs[m]["mu"], refs[m]["var"], refs[m]["th"]
            require(c.th["99"] == cfg["alarm"]["thresholds_mild"][m], f"{m}: threshold differs from the frozen config")
            D.log("### stage: test (all 6 rows, as frozen)")
            D.test_stage(c)
        finally:
            prep.close()
        D.log("### stage: report")
        import report3
        NAMES["v2_average"] = LABEL           # display name only; same dict object report3 uses
        report3.build("DONE", "test stage run after a failed clean check, by the user's decision (section 0)")
        L = open(REPORT).read().split("\n")
        i = next(k for k, s in enumerate(L) if s.startswith("## 1."))
        open(REPORT, "w").write("\n".join(L[:i] + decision_section() + L[i:]))
        D.log("### DONE: report written")
        return 0
    except CheckFailed as e:
        D.log(f"### CONTROLLED STOP (continue): {e}")
        return 3
    except BaseException:
        D.log("### CRASH (continue)\n" + traceback.format_exc())
        return 1


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
