"""Test an observation-time reliability cue against independently measured camera roll."""
import json
from time import perf_counter
import numpy as np
from research.temporal.camera import ROOT, read_source, matched_truth, integrated_camera_roll
from research.temporal.motion import ring_signatures


def measure(frames):
    bands = ring_signatures(frames)
    outer, inner = [integrated_camera_roll(bands[:,i]) for i in range(2)]
    return outer, abs(outer-inner)


def describe(rows, mask, truth_count):
    if not mask.any():
        return {"n":0, "coverage":0}
    err=np.abs(rows[mask,0]-rows[mask,2])
    zero=np.abs(rows[mask,2])
    return dict(n=len(err),coverage=len(err)/truth_count,mae=float(err.mean()),median=float(np.median(err)),
                p95=float(np.percentile(err,95)),zero_mae=float(zero.mean()),
                worse_than_zero=int(np.sum(err>zero)),gain_vs_zero=float((zero-err).mean()))


def main():
    start=perf_counter()
    images,traj=read_source()
    times=sorted(images)
    measurements=[]
    # Record the estimates and quality before joining to external pose.
    pairs=[]
    for i in range(0,len(times)-6,7):
        t=times[i:i+7]
        measurements.append(measure([images[u] for u in t]))
        pairs.append([t[0],t[-1]])
    truth=[matched_truth(pair,traj) for pair in pairs]
    rows=np.array([[outer,gap,np.nan if v is None else v[2]] for (outer,gap),v in zip(measurements,truth)])
    known=np.isfinite(rows[:,2])
    native=known & np.isfinite(rows[:,0])
    paired=native & np.isfinite(rows[:,1])
    dominant=np.array([v is not None and abs(v[2])>=2 and np.hypot(v[0],v[1])<=.5*abs(v[2]) for v in truth])
    masks=dict(native=native, both=paired, agree_two_degrees=paired & (rows[:,1]<=2))
    for fraction in [.5,.75,1.]:
        # Include all ties; estimate risk on the realized count. Offline rank diagnostic.
        threshold=np.quantile(rows[paired,1],fraction,method="inverted_cdf")
        masks[f"gap_rank_{int(100*fraction)}"]=paired & (rows[:,1]<=threshold)
    results={}
    for name,mask in masks.items():
        results[name] = {k:describe(rows,mask&g,int((known&g).sum())) for k,g in
                         (("all",known),("roll_dominant",dominant),("mixed_or_small",~dominant))}
    output=dict(source="TUM Freiburg 1 RPY, one physical recording", scheduled=len(rows), external_truth=int(known.sum()),
                results=results,uniform_matched_draw_expected_mae=results["both"]["all"]["mae"],
                seconds_including_decode=perf_counter()-start)
    (ROOT/"results/phase3/camera.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
