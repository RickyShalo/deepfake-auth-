"""Join measured quantities only within their source transaction. One bounded worked example."""
from dataclasses import asdict, replace
import json
import numpy as np

from .acquisition import choose_discriminating_probe
from .camera_reliability import measure
from .evidence import Attempt, Contract, Reading, ROOT, THRESHOLD
from .parity import public_records, public_witness, replay
from .scenarios import fixture
from .uncertainty import radius_for, issue_yaw


def scene_reading(contract, frames, supports, now, *, captured_at):
    """Use only available RGB in chronological order on the two declared scene supports."""
    if len(frames)!=7 or len(supports)!=7 or len(captured_at)!=7:
        raise ValueError("seven synchronized observations required")
    t=np.asarray(captured_at,dtype=float)
    if (not np.isfinite(t).all() or np.any(np.diff(t)<=0) or t[-1]>now or
            len(set(supports))!=7 or
            (supports[0],supports[-1])!=(contract.start,contract.response) or
            (t[0],t[-1])!=(contract.start_time,contract.response_time)):
        raise ValueError("capture provenance or schedule mismatch")
    estimate,gap=measure(frames)
    if not np.isfinite(estimate):
        state,value,note="missing",None,"Outer-ring registration unavailable"
    elif not np.isfinite(gap) or gap>2.:
        state,value,note="unreliable",float(estimate),"Two scene bands did not yield agreement within 2 degrees"
    else:
        state,value,note="observed",float(estimate),"Both bands agree under in-plane model; stationarity separate"
    return Reading(contract.attempt,"camera_roll","scene",tuple(supports),now,state,value,note)


def window_demo():
    """Fabricated causal interpretation. No media, identity or truth from another dataset."""
    c,records=fixture(6)
    from research.temporal.motion import control, eye_roll
    c=replace(c,response_time=.64)
    diagram=control(2,"head")
    ix=np.array([0,1,2,4,6,7,8])
    frames=diagram["rgb"][ix]
    points=diagram["points"][ix]
    actual_roll=eye_roll(points)
    support=[c.start,*[f"fixture-mid-{n}" for n in ix[1:-1]],c.response]
    capture_times=ix*.08
    trial=Attempt(c)
    for row in records:
        row=replace(row,at=min(row.at,.64))
        if row.kind=="roll":
            row=replace(row,value=float(actual_roll[0 if row.slot=="start" else -1]),
                        note="Measured eye line of colored marker pair in drawing")
        trial.add(row)
    measured=scene_reading(c,frames,support,.64,captured_at=capture_times)
    trial.add(measured)
    # Three consecutive measured marker geometries at 80 ms from this same drawing.
    p=points[-3:]
    separation=np.linalg.norm(p[:,1]-p[:,0],axis=1)
    prefix=(p[:,2,0]-(p[:,0,0]+p[:,1,0])/2)/separation
    center,residual,_=issue_yaw(prefix)
    params=json.loads((ROOT/"results/phase3/uncertainty.json").read_text())["velocity"]["calibration"]
    diagnostic_support=tuple(support[-3:])
    for kind,value in (("yaw_future",center),("yaw_radius",radius_for(residual,params))):
        trial.add(Reading(c.attempt,kind,"prediction",diagnostic_support,.64,"predicted",float(value),
                          "Target .72 s; 80-ms detector calibration applied illustratively to drawn markers"))
    options={"repeat eye-line":{"head":"tilted","camera":"tilted"},
             "inspect independent platform":{"head":"fixed","camera":"rotated"}}
    chosen=choose_discriminating_probe(["head","camera"],options,1)
    before=trial.inspect(.64,permit_read=bool(chosen))
    # Recording a forecast of what the witness might show cannot resolve anything.
    trial.add(Reading(c.attempt,"stationary","scene",(f"reference/{c.attempt}",),.65,"predicted",1.,
                      "Predicted reference; actual source not yet read"))
    predicted=trial.inspect(.65)
    # The two-world selector ranks actions within the illustrative head-only/camera-only pair.
    # Other worlds and measurement error survive in the full trace.
    # Only the external rig receipt is revealed by the optional read. The RGB
    # samples and their registration were already available at the first decision.
    trial.add(Reading(c.attempt,"stationary","scene",(f"reference/{c.attempt}",),.70,
                      "observed",1.,"Fabricated independent rig receipt; one optional read"))
    trial.add(Reading(c.attempt,"in_plane","scene",(f"reference/{c.attempt}",),.70,
                      "observed",1.,"Same rig receipt specifies optical-axis-only rotation"))
    observed=trial.finish(.70)
    repeated=trial.finish(.71)
    return dict(stages=[before,predicted,observed,repeated],chosen_probe=chosen,
                observations=[asdict(r) for r in trial.readings],category="fabricated engineering control",
                final_interpretation=observed["possible_motion_causes"])


def archive_demo():
    """Historical digital measurement audit. Route entry alone supplies no nonce or clock."""
    records=[]
    for index,row in enumerate(public_records()):
        live=row["route"]=="challenge"
        # These two published controls explicitly document invalid challenges.
        invalid=public_witness(row)=="invalid_challenge"
        outcome=replay(row,upstream="invalid_challenge" if invalid else None)
        name=f"published-{index+1}"
        if live and row.get("direction") not in ("left","right"):
            # No issued direction is retained. Display the verified historical reason only.
            records.append(dict(case=name,route=row["route"],parity=dict(reason=outcome.reason,basis=outcome.basis),
                                audit=None,missing_context=True))
            continue
        c=Contract(name,row["route"],"source-0","source-1" if live else None,row.get("direction") if live else None)
        attempt=Attempt(c)
        if invalid:
            attempt.add(Reading(name,"binding","context",(f"receipt/{name}",),0.,"observed",0.,
                                "Published invalid-input fixture"))
        for i,frame in enumerate(row.get("frames",[])):
            slot="start" if i==0 else "response"
            for key,kind in [("score","screen"),("cosine","identity"),("tilt_degrees","roll")]:
                value=frame.get(key)
                if value is not None and (kind!="screen" or frame.get("threshold")==THRESHOLD):
                    attempt.add(Reading(name,kind,slot,(f"source-{i}",),float(i),"observed",value,
                                        "Retained scalar; sequence index is not a wall-clock measurement"))
        records.append(dict(case=name,route=row["route"],parity=dict(reason=outcome.reason,basis=outcome.basis),
                            audit=attempt.inspect(2.),missing_context=live and not invalid))
    return records
