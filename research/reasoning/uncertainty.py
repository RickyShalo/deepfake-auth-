"""Offline calibration of one-step measurement intervals and selective error."""
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from research.temporal.prediction import quantile, stats

ROOT = Path(__file__).resolve().parents[2]
RATES = (.50, .75, .90)
METHODS = ("fixed", "conditional", "scaled")
COLUMNS = ("person","visit","origin","center","error","previous","speed",
           "confidence_risk","outside","history_complete","target_seen","reappeared")


def issue_yaw(history, center="velocity"):
    """One 80-ms forecast, previous revealed residual and motion magnitude from three slots."""
    x = np.asarray(history, float)
    if x.shape != (3,):
        raise ValueError("requires three consecutive scheduled yaw measurements")
    a,b,c = x
    if center == "velocity":
        return 2*c-b, abs(c-(2*b-a)), abs(c-b)
    if center == "persistence":
        return c, abs(c-b), abs(c-b)
    raise ValueError("unknown forecast")


def outside_box(points, box):
    if not np.isfinite(points).all() or not np.isfinite(box).all():
        return np.nan
    return float(((points < box[:2]) | (points > box[2:])).any())


def dataset(inputs, center, *, withhold=False):
    rows = []
    for person, visit, data in inputs:
        target = data["yaw"]
        history = target.copy()
        if withhold:
            history[np.isin(np.arange(len(history)) % 16, (6,7,8,9))] = np.nan
        for t in range(4, len(history)-1):
            prefix = history[t-2:t+1]
            y,previous,speed = issue_yaw(prefix, center)
            conf = 1.-data["confidence"][t] if np.isfinite(prefix[-1]) else np.nan
            outside = outside_box(data["points"][t],data["boxes"][t]) if np.isfinite(prefix[-1]) else np.nan
            # All predictor and selector inputs are fixed at this point.
            error = abs(target[t+1]-y)
            rows.append((person,visit,t,y,error,previous,speed,conf,outside,
                         np.isfinite(prefix).all(),np.isfinite(target[t+1]),
                         np.isfinite(prefix[-1]) and np.isnan(prefix[:-1]).any()))
    return np.array(rows, dtype=[(key,float) for key in COLUMNS])


def matched(rows):
    return rows[(rows["history_complete"]==1) & np.isfinite(rows["error"])]


def calibration(rows):
    rows = matched(rows)
    people,err,prior = rows["person"],rows["error"],rows["previous"]
    fixed = quantile(err,people,.90)
    high = prior > fixed
    floor = max(1e-12, float(quantile(prior,people,.5)))
    def group(mask):
        return float(quantile(err[mask],people[mask],.90)) if mask.any() else float(fixed)
    return dict(fixed=float(fixed), low=group(~high), high=group(high), scale_floor=floor,
                multiplier=float(quantile(err/(prior+floor),people,.90)),
                high_count=int(high.sum()), high_people=len(np.unique(people[high])))


def radius_for(previous_error, calibration, method="conditional"):
    """Radius for future measured nose displacement, expressed in inter-eye units."""
    previous = np.asarray(previous_error,float)
    if np.any(previous < 0):
        raise ValueError("an absolute residual cannot be negative")
    fixed = calibration["fixed"]
    if method == "fixed":
        width = np.full_like(previous, fixed)
    elif method == "conditional":
        width = np.where(previous>fixed,calibration["high"],calibration["low"])
    elif method == "scaled":
        width = (previous+calibration["scale_floor"])*calibration["multiplier"]
    else:
        raise ValueError("unknown interval method")
    out = np.where(np.isfinite(previous),width,fixed)
    return float(out) if out.ndim == 0 else out


def interval_score(error, radius):
    return 2*radius + 20*np.maximum(0.,error-radius)


def interval_result(rows, cal):
    err, prior, people = rows["error"],rows["previous"],rows["person"]
    miss = prior > cal["fixed"]
    reference = interval_score(err, cal["fixed"])
    result = {}
    for name in METHODS:
        r = radius_for(prior,cal,name)
        score = interval_score(err,r)
        result[name]={}
        for k,mask in (("all",np.ones(len(rows),bool)),("after_miss",miss),
                       ("after_covered", np.isfinite(prior) & ~miss)):
            p = people[mask]
            result[name][k] = dict(covered=stats((err<=r)[mask],p), radius=stats(r[mask],p),
                                   score=stats(score[mask],p), score_minus_fixed=stats((score-reference)[mask],p))
    return result


def matched_selection(rows, feature, rate):
    """Retrospective, covariate-only exact within-person count; independent of outcomes."""
    best, reference = [], []
    for p in np.unique(rows["person"]):
        ids = np.flatnonzero((rows["person"] == p) & np.isfinite(rows[feature]))
        k = int(np.floor(len(ids)*rate))
        if k:
            order = np.argsort(rows[feature][ids], kind="stable")
            best.extend(ids[order[:k]])
            reference.extend(ids[np.floor((np.arange(k)+.5)*len(ids)/k).astype(int)])
    return np.asarray(best,int), np.asarray(reference,int)


def selection(cal, assess, features):
    out = {}
    for key in features:
        out[key]={}
        for rate in RATES:
            threshold = quantile(cal[key],cal["person"],rate)
            ok = assess[key] <= threshold
            selected, ref = matched_selection(assess,key,rate)
            err,p = assess["error"],assess["person"]
            out[key][str(rate)] = dict(threshold=float(threshold), retained=int(ok.sum()),
                coverage=stats(ok,p), risk=stats(err[ok],p[ok]), tied_at_threshold=int((assess[key]==threshold).sum()),
                matched_count=len(selected), matched_risk=stats(err[selected],p[selected]),
                matched_minus_uniform=stats(err[selected]-err[ref],p[selected]))
    return out


def fixed_gate(rows, gate):
    return dict(kept=int(gate.sum()), coverage=stats(gate,rows["person"]),
                risk=stats(rows["error"][gate],rows["person"][gate]))


def timing(cal):
    x = .1
    batch=[]
    for _ in range(7):
        start=perf_counter_ns()
        for _ in range(1000):
            radius_for(x,cal)
        batch.append((perf_counter_ns()-start)/1e6)
    return dict(median_microseconds_per_scalar=float(np.median(batch)),batches=7,iterations_per_batch=1000)


def summarize(cal_inputs, assess_inputs, center):
    train=dataset(cal_inputs,center)
    tested=dataset(assess_inputs,center)
    cal=calibration(train)
    rows=matched(tested)
    masked=dataset(assess_inputs,center,withhold=True)
    folds=[]
    for p in np.unique(train["person"]):
        fold=calibration(train[train["person"]!=p])
        variants={}
        for name in METHODS:
            r=radius_for(rows["previous"],fold,name)
            score=interval_score(rows["error"],r)
            variants[name]=[float(np.mean(r)),float(np.mean(rows["error"]<=r)),float(np.mean(score))]
        folds.append(variants)
    sensitivity={name:np.percentile([f[name] for f in folds],[0,100],axis=0).tolist() for name in METHODS}
    gaps={}
    valid=np.isfinite(masked["error"])
    for key,mask in (("native_all",valid),("incomplete_prefix",valid & (masked["history_complete"]==0)),
                     ("reappearance",valid & (masked["reappeared"]==1))):
        subgroup=masked[mask]
        gaps[key] = dict(error=stats(subgroup["error"],subgroup["person"]),
                         missing_past_error=int((~np.isfinite(subgroup["previous"])).sum()),
                         intervals=interval_result(subgroup,cal))
    design={}
    for role,arr in (("calibration",train),("assessment",tested),("digital_withholding",masked)):
        design[role]=dict(scheduled=len(arr),issued=int(np.isfinite(arr["center"]).sum()),
                          missing_targets=int((arr["target_seen"]==0).sum()),
                          scorable=int(np.isfinite(arr["error"]).sum()), matched=len(matched(arr)),
                          reappeared=int(arr["reappeared"].sum()))
    return dict(calibration=cal,design=design,intervals=interval_result(rows,cal),
                leave_one_calibrator_min_max_radius_coverage_score=sensitivity,
                digital_withholding=gaps,
                full_gate=fixed_gate(rows,np.ones(len(rows),bool)),
                all_points_in_box=fixed_gate(rows,rows["outside"]==0),
                selective=selection(matched(train),rows,("confidence_risk","previous","speed")),
                timing=timing(cal))


def muct_observations():
    """Join allowed manual labels to already issued single-image geometry and confidence."""
    from hashlib import sha256
    from io import BytesIO
    import re
    import tarfile

    from PIL import Image
    import torch
    from research.perceptual.cohort import partition
    from research.temporal.manual_geometry import ARCHIVE, ARCHIVE_SHA, LABEL_ARCHIVE, LABEL_SHA, annotations
    from research.temporal.source import models, observation

    for path, checksum in ((ARCHIVE,ARCHIVE_SHA), (LABEL_ARCHIVE,LABEL_SHA)):
        if sha256(path.read_bytes()).hexdigest()!=checksum:
            raise ValueError("MUCT archive differs from registered release")
    dev=partition([str(i) for i in range(200,308)])["development"]
    people=sorted(dev,key=lambda p: sha256(("phase3b-muct:"+p).encode()).digest())
    if len(people)!=54:
        raise ValueError("unexpected MUCT development roster")
    torch.set_num_threads(2)
    detector,_=models()
    features={}
    with tarfile.open(ARCHIVE,"r|gz") as archive, torch.inference_mode():
        for member in archive:
            match=re.fullmatch(r"jpg/(i(\d{3})([tuv])a-[fm][gn])\.jpg",member.name)
            if match is None or match[2] not in dev:
                continue
            name=match[1].encode()
            if name in features or not member.isfile():
                raise ValueError("unexpected duplicate or invalid MUCT photo")
            with Image.open(BytesIO(archive.extractfile(member).read())) as im:
                status,result=observation(im,detector)
            features[name]=(people.index(match[2]),"tuv".index(match[3]),status,result)
    if len(features)!=162:
        raise ValueError("incomplete MUCT camera-A schedule")
    labels=annotations(LABEL_ARCHIVE,set(features))
    values=[]
    for name,(person,lamp,status,result) in sorted(features.items()):
        err=confidence=resolution=outside=np.nan
        if status=="ok":
            half,box,_,_,confidence=result
            p=(half+.5)*2-.5
            resolution=-np.linalg.norm(p[1]-p[0])
            outside=outside_box(p,box*2.)
            manual=labels[name]
            ipd=np.linalg.norm(manual[1]-manual[0])
            if ipd>0:
                err=np.linalg.norm(manual-p,axis=1).mean()/ipd
        values.append((person,lamp,err,1-confidence,resolution,outside))
    rows=np.array(values,dtype=[(k,float) for k in ("person","lamp","error","confidence_risk",
                                                    "resolution_risk","outside")])
    return rows


def muct_panel(rows):
    train,test=rows[rows["person"]<18],rows[rows["person"]>=18]
    a,b=train[np.isfinite(train["error"])],test[np.isfinite(test["error"])]
    floors={}
    for key in ("confidence_risk","resolution_risk"):
        fold=[]
        for p in np.unique(a["person"]):
            sub=a[a["person"]!=p]
            threshold=quantile(sub[key],sub["person"],.75)
            keep=b[key]<=threshold
            fold.append([np.mean(keep),stats(b["error"][keep],b["person"][keep])["mean"]])
        floors[key]=np.percentile(fold,[0,100],axis=0).tolist()
    return dict(calibration_people=18,assessment_people=36,
                calibration_scheduled=len(train),calibration_measured=len(a),
                assessment_scheduled=len(test),assessment_measured=len(b),
                available=stats(np.isfinite(test["error"]),test["person"]),
                full_gate=fixed_gate(b,np.ones(len(b),bool)),all_points_in_box=fixed_gate(b,b["outside"]==0),
                selective=selection(a,b,("confidence_risk","resolution_risk")),
                loo_at75_coverage_risk_min_max=floors,
                lamp_nme=[stats(b["error"][b["lamp"]==lamp],b["person"][b["lamp"]==lamp]) for lamp in range(3)],
                all_dev_nme=stats(rows["error"],rows["person"]))


def expected_uniform(rows, features):
    """Expected risk for K uniformly sampled slots per person equals their full mean."""
    out = {}
    for key in features:
        out[key] = {}
        for rate in RATES:
            keep, _ = matched_selection(rows,key,rate)
            selected = rows[keep]
            people = np.unique(selected["person"])
            delta = []
            for p in people:
                person = rows[(rows["person"]==p) & np.isfinite(rows[key])]
                chosen = selected[selected["person"]==p]
                delta.append(chosen["error"].mean()-person["error"].mean())
            out[key][str(rate)] = stats(np.array(delta),people)
    return out


def alternative_scale(train, tested, center):
    cal=calibration(train)
    train,rows=matched(train),matched(tested)
    # For persistence the preceding absolute residual equals the latest absolute step.
    floor = max(1e-12, float(quantile(train["speed"],train["person"],.5)))
    mult = quantile(train["error"]/(train["speed"]+floor),train["person"],.9)
    width = mult*(rows["speed"]+floor)
    score = interval_score(rows["error"],width)
    original = radius_for(rows["previous"],cal,"scaled")
    mixed = .5*(width + original)
    return dict(speed_floor=floor, speed_factor=float(mult),
        speed_coverage=stats(rows["error"]<=width,rows["person"]),
        speed_score=stats(score,rows["person"]),
        speed_minus_residual_score=stats(score-interval_score(rows["error"],original),rows["person"]),
        equal_mean_scale_minus_speed_score=stats(interval_score(rows["error"],mixed)-score,rows["person"]),
        max_abs_speed_minus_previous=float(np.max(abs(rows["speed"]-rows["previous"]))),
        selective_minus_expected_uniform=expected_uniform(rows,("confidence_risk","speed","previous")))


def main():
    from research.temporal.source import clips
    fields=("times","yaw","confidence","points","boxes")
    a=list(clips("calibration",fields=fields))
    b=list(clips("assessment",fields=fields))
    for inputs,expected in ((a,range(7)),(b,range(7,21))):
        design=[(p,v) for p,v,_ in inputs]
        if sorted(design)!=[(p,v) for p in expected for v in range(3)]:
            raise ValueError("unexpected development roster or duplicate visit")
        if any(len(d["times"])!=80 or not np.allclose(np.diff(d["times"]),.08) for _,_,d in inputs):
            raise ValueError("unexpected temporal schedule")
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review",action="store_true",help="replay the separately documented diagnostic checks")
    args=parser.parse_args()
    manual=muct_observations()
    if args.review:
        result={m:alternative_scale(dataset(a,m),dataset(b,m),m) for m in ("velocity","persistence")}
        test=manual[(manual["person"]>=18) & np.isfinite(manual["error"])]
        result["muct_selective_minus_expected_uniform"]=expected_uniform(test,("confidence_risk","resolution_risk"))
        path=ROOT/"results/phase3/uncertainty-review.json"
    else:
        result={m:summarize(a,b,m) for m in ("velocity","persistence")}
        result["muct"]=muct_panel(manual)
        path=ROOT/"results/phase3/uncertainty.json"
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
