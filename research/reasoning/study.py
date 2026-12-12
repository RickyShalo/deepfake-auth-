"""Compare contracts on controlled cases and retain the evidence boundary on archived records."""
from collections import Counter
from dataclasses import replace
import json
from statistics import median
from time import perf_counter_ns
import tracemalloc

from .evidence import Attempt, Reading, ROOT, THRESHOLD
from .integration import archive_demo, window_demo
from .parity import replay
from .scenarios import fixture, TITLES


def flat_default(rows, contract):
    """First-stop replay needs one observed number per primitive, with no substitutions."""
    frames=[]
    keys=dict(screen="score",identity="cosine",roll="tilt_degrees")
    for slot in ("start","response"):
        frame={}
        for kind,key in keys.items():
            values={r.value for r in rows if r.slot==slot and r.kind==kind and r.state=="observed"}
            if len(values)==1:
                frame[key]=values.pop()
        if "score" in frame:
            frame["threshold"]=THRESHOLD
        if not frame:
            break
        frames.append(frame)
    return replay(dict(route="challenge",detector="community",direction=contract.direction,frames=frames))


def execute(contract,rows,offer=False):
    trial=Attempt(contract)
    for r in rows:
        trial.add(r)
    return trial.inspect(3.,permit_read=offer)


def comparisons():
    comparisons=[]
    for i,title in enumerate(TITLES,1):
        c,rows=fixture(i)
        shipped=flat_default(rows,c)
        simple=execute(replace(c,require_physical=False),rows)
        deterministic=execute(c,rows)
        # The teaching cases contain no complete timestamped 80-ms yaw histories.
        # D must execute with the explicit unavailable state. The separate matched
        # source study tests D when a calibrated interval can actually be issued.
        advisory=Reading(c.attempt,"yaw_radius","prediction",("no-yaw-history",),3.,
                         "missing",None,"Required forecast history unavailable")
        selective=execute(c,[*rows,advisory])
        combined=execute(c,[*rows,advisory],offer=True)
        comparisons.append(dict(case=title, presentations=len(rows), stored=combined["readings_retained"],
            A_replay=shipped.reason, A_gate_conditional_access=shipped.passed,
            B_explicit_default=simple["decision"], C_declared_requirements=deterministic["decision"],
            D_optional_interval=selective["decision"], optional_forecast=selective["forecast"],
            E_joint_odds="unidentified",
            F_bounded=combined["decision"], shared_support=combined["support_groups"],
            unknown=combined["unresolved"], failed=combined["failed"]))
    return comparisons


def main():
    trials=comparisons()
    joined=archive_demo()
    control=window_demo()
    c,rr=fixture(1)
    run=[]
    for _ in range(9):
        start=perf_counter_ns()
        for i in range(200):
            execute(c,rr)
        run.append((perf_counter_ns()-start)/200e3)
    tracemalloc.start()
    execute(c,rr)
    _,peak=tracemalloc.get_traced_memory()
    tracemalloc.stop()
    result=dict(fabricated_cases=trials, actual_new_human_transactions=0,
        public_digital_records=len(joined),
        public_primitive_audit=Counter((x["audit"] or {"decision":"insufficient"})["decision"] for x in joined),
        controlled_window=dict(chosen=control["chosen_probe"],
                               actions=[s["decision"] for s in control["stages"]]),
        median_us_warm_build_and_decide=median(run),python_peak_bytes_single_case=peak,
        scope="Default scalar evidence processing only; excludes physical acquisition and pretrained models.")
    (ROOT/"results/phase3/integration.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
