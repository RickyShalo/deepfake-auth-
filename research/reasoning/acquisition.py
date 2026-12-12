"""Bounded observational scheduling on physical development clips and finite-world controls."""
from collections import Counter
from dataclasses import dataclass
from itertools import groupby
import json
from math import log2
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from research.temporal.prediction import quantile, stats

ROOT = Path(__file__).resolve().parents[2]
MARGIN = .25
COST = .05
DISCOUNT = .5
CANDIDATES = np.arange(4, 10)
POLICIES = ("none", "fixed_middle", "uniform", "latest", "quality_timing", "quality_only",
            "surprise", "linear_crossing", "clock", "conditional", "clock_forced", "conditional_forced")


def choose_discriminating_probe(hypotheses, outcomes, remaining):
    """Advisory probe name or None. Only complete deterministic signatures can inform this control."""
    worlds = tuple(sorted(set(hypotheses)))
    if remaining <= 0 or len(worlds) < 2:
        return None
    best, highest = None, 0.
    for action, signatures in sorted(outcomes.items()):
        labels = [signatures.get(world) for world in worlds]
        if any(label is None for label in labels):
            continue
        sizes = Counter(labels)
        entropy = -sum(n / len(worlds) * log2(n / len(worlds)) for n in sizes.values())
        if entropy > highest:
            best, highest = action, entropy
    return best


def compatible_after_observation(hypotheses, signatures, measurement, *, observed):
    """A missing or hypothetical measurement cannot remove any explanation."""
    worlds = set(hypotheses)
    if not observed or measurement is None:
        return worlds
    return {w for w in worlds if signatures.get(w) in (None, measurement)}


def illustrative_probe():
    worlds = {"head", "camera"}
    outcomes = {"repeat_eye_line": {"head": "clockwise", "camera": "clockwise"},
                "verified_platform": {"head": "stationary", "camera": "rotated"}}
    chosen = choose_discriminating_probe(worlds, outcomes, 1)
    return dict(category="fabricated deterministic world table", chosen=chosen,
                repeat_only=choose_discriminating_probe(worlds, {"repeat": outcomes["repeat_eye_line"]}, 1),
                budget_zero=choose_discriminating_probe(worlds, outcomes, 0),
                predicted_only_count=len(compatible_after_observation(worlds, outcomes[chosen],
                                                                      "rotated", observed=False)),
                independently_observed_count=len(compatible_after_observation(worlds, outcomes[chosen],
                                                                              "rotated", observed=True)))


@dataclass(frozen=True)
class Block:
    person: int
    index: int
    yaw: np.ndarray
    confidence: np.ndarray


def blocks(clips):
    output = []
    for person, visit, data in clips:
        for j in range(8):
            sl = slice(10*j, 10*j+10)
            output.append(Block(person, 24*person+8*visit+j, data["yaw"][sl], data["confidence"][sl]))
    return output


def reward(slot):
    return 1 - DISCOUNT * np.maximum(0, slot-3) / 6


def features(history):
    good = np.flatnonzero(np.isfinite(history))
    displacement = history[good[-1]]-history[0]
    speed = 0.
    if len(good) >= 2:
        a, b = good[-2:]
        speed = (history[b]-history[a])/(b-a)
    group = 2*int(abs(displacement) >= MARGIN/2) + int(displacement*speed > 0)
    return group, speed, good[-1]


def innovation(history):
    if not np.isfinite(history[1:4]).all():
        return np.nan
    return abs(history[3] - (2*history[2]-history[1]))


def calibrate(samples):
    """Each participant's conditional observation rate receives equal weight within its cell."""
    pending = []
    confidences, innovations, people = [], [], []
    for row in samples:
        past = row.yaw[:4]
        confidences.append(row.confidence[3])
        innovations.append(innovation(past))
        people.append(row.person)
        if not np.isfinite(past[0]) or np.any(abs(past[1:]-past[0]) >= MARGIN):
            continue
        group = features(past)[0]
        # A scheduled missing read cannot establish a crossing; retain it among opportunities.
        hit = abs(row.yaw[CANDIDATES]-past[0]) >= MARGIN
        pending.append((row.person, group, hit))
    def rates(selected):
        means = []
        for _, rows in groupby(sorted(selected, key=lambda r:r[0]), key=lambda r:r[0]):
            means.append(np.mean([r[2] for r in rows], axis=0))
        return means
    all_means = rates(pending)
    if not all_means:
        raise ValueError("no usable calibration prefixes")
    pooled = np.mean(all_means, axis=0)
    groups = []
    supports = []
    for group in range(4):
        selected = [r for r in pending if r[1]==group]
        means = rates(selected)
        groups.append((np.sum(means, axis=0) + 2*pooled)/(len(means)+2))
        supports.append(dict(blocks=len(selected), people=len(means)))
    return dict(conf_floor=float(quantile(np.array(confidences),np.array(people),.25)),
                radius=float(quantile(np.array(innovations),np.array(people),.9)),
                clock=pooled, conditional=np.array(groups), supports=supports)


def pick_slot(policy, history, confidence, calibration, index):
    """Choose before any optional measurements are available. Inputs end at slot 3."""
    if len(history)!=4 or len(confidence)!=4 or not np.isfinite(history[0]):
        raise ValueError("expected four prefix slots with a usable anchor")
    missing = not np.isfinite(history).all() or not np.isfinite(confidence[3])
    poor = missing or confidence[3] < calibration["conf_floor"]
    if policy=="none":
        return None
    if policy=="fixed_middle":
        return 6
    if policy=="uniform":
        return 4 + index % 6
    if policy=="latest":
        return 9
    if policy=="quality_only":
        return 9 if poor else None
    if policy=="quality_timing":
        return 4 if poor else 9
    if policy=="surprise":
        return 4 if poor or innovation(history)>calibration["radius"] else 9
    group, speed, last = features(history)
    if policy=="linear_crossing":
        projection = history[last] + speed*(CANDIDATES-last)
        predicted = CANDIDATES[abs(projection-history[0]) >= MARGIN]
        return int(predicted[0]) if len(predicted) else 9
    if policy not in ("conditional","clock","conditional_forced","clock_forced"):
        raise ValueError("unknown read policy")
    rates = calibration["clock"] if policy.startswith("clock") else calibration["conditional"][group]
    value = rates*reward(CANDIDATES)-COST
    if max(value)<=0 and not policy.endswith("_forced"):
        return None
    return int(CANDIDATES[np.argmax(value)])


def observe(read, policy, calibration, index):
    """Ask the reader for at most four prefix slots and one permissible extra slot."""
    history = np.full(4,np.nan)
    confidence = np.full(4,np.nan)
    for i in range(4):
        history[i],confidence[i]=read(i)
        if i==0 and not np.isfinite(history[0]):
            return dict(witness=None, slot=None, reads=1, valid=False, stop=0, gap=True)
        if abs(history[i]-history[0])>=MARGIN:
            return dict(witness=i,slot=None,reads=i+1,valid=False,stop=i,
                        gap=not np.isfinite(history[:i+1]).all())
    slot=pick_slot(policy,history,confidence,calibration,index)
    gap=not np.isfinite(history).all()
    if slot is None:
        return dict(witness=None,slot=None,reads=4,valid=False,stop=3,gap=gap)
    measurement,_=read(slot)
    valid=bool(np.isfinite(measurement))
    witnessed=valid and abs(measurement-history[0])>=MARGIN
    return dict(witness=slot if witnessed else None,slot=slot,reads=5,valid=valid,stop=slot,gap=gap)


def evaluate(samples, calibration, *, mask_until=None):
    rows={key:[] for key in POLICIES}
    for block in samples:
        def read(slot):
            if mask_until is not None and 2<=slot<=mask_until:
                return np.nan,np.nan
            return block.yaw[slot],block.confidence[slot]
        arms={key:observe(read,key,calibration,block.index) for key in POLICIES}
        # Only reporting has access to dense original measurements.
        crosses=np.flatnonzero(abs(block.yaw-block.yaw[0])>=MARGIN)
        first=int(crosses[0]) if len(crosses) else None
        for key,result in arms.items():
            w,slot=result["witness"],result["slot"]
            event=w is not None
            optional=slot is not None
            if event and (first is None or w<first):
                raise AssertionError("an event was claimed without an observed witness")
            rows[key].append(dict(person=block.person,event=event,reference_event=first is not None,
                reference_unknown=first is None and not np.isfinite(block.yaw).all(),
                prefix_event=event and w<=3,reads=result["reads"],request=optional,
                read_valid=result["valid"],gap=result["gap"],resolved_gap=optional and result["valid"] and result["gap"],
                optional_hit=event and optional,latency=80*result["stop"],
                detection_delay=80*(w-first) if event else np.nan,
                discount_units=max(0,w-3)/6 if event else 0.,score=(reward(w) if event else 0.)-COST*optional,
                slot=-1 if slot is None else slot))
    return rows


def summarize(rows):
    out={}
    people=np.array([r["person"] for r in rows["none"]])
    for key,entries in rows.items():
        def col(k):
            return np.array([r[k] for r in entries])
        counts={k:int(col(k).sum()) for k in ("event","prefix_event","reads","request","read_valid",
                                               "resolved_gap","gap","optional_hit")}
        out[key]=dict(**counts,unresolved=len(entries)-counts["event"],
            unproductive_optional_reads=counts["request"]-counts["optional_hit"],
            optional_slot_counts=[int((col("slot")==s).sum()) for s in CANDIDATES],
            stop_ms=stats(col("latency"),people),detection_delay_ms_among_witnessed=stats(col("detection_delay"),people),
            utility=stats(col("score"),people))
    checks={}
    for baseline in ("none","latest","linear_crossing","clock","surprise","uniform","quality_timing"):
        delta=np.array([a["score"]-b["score"] for a,b in zip(rows["conditional"],rows[baseline])])
        checks[baseline]=stats(delta,people)
    labels=rows["none"]
    return dict(blocks=len(labels),people=len(set(people)),dense_reference_events=sum(r["reference_event"] for r in labels),
                dense_reference_unknown=sum(r["reference_unknown"] for r in labels),arms=out,
                paired_conditional_minus_baseline=checks)


def score_preferences(rows):
    people=np.array([r["person"] for r in rows["none"]])
    out={}
    for discount,cost in ((0.,.05),(.5,0.),(.5,.1),(1.,.05)):
        scores={k:np.array([r["event"]-discount*r["discount_units"]-cost*r["request"] for r in entries])
                for k,entries in rows.items()}
        out[f"time_{discount}_read_{cost}"]={k:stats(scores["conditional"]-scores[k],people)
                                              for k in ("none","latest","clock","linear_crossing")}
    return out


def main():
    from research.temporal.source import clips
    start=perf_counter_ns()
    fields=("yaw","confidence")
    cal=blocks(clips("calibration",fields=fields))
    assess=blocks(clips("assessment",fields=fields))
    config=calibrate(cal)
    trace=evaluate(assess,config)
    public=dict(source="VidTIMIT original development 7/14 people, 3 visits, eight ten-slot blocks",
                calibration=dict(quality_floor=config["conf_floor"], surprise_radius=config["radius"],
                                 stratum_support=config["supports"], marginal_read_rates=config["clock"].tolist(),
                                 conditioned_read_rates=config["conditional"].tolist()),
                physical_assessment=summarize(trace), preference_sensitivity=score_preferences(trace),
                fabricated_probe=illustrative_probe())
    digital={}
    for until in (4,7):
        digital[f"withheld_2_through_{until}"]=summarize(evaluate(assess,config,mask_until=until))
    public["digital_missingness_control"]=digital
    heldout={p:[] for p in POLICIES}
    deltas=[]
    read_disagreements=[]
    for p in sorted({r.person for r in cal}):
        fold=calibrate([r for r in cal if r.person!=p])
        own=evaluate([r for r in cal if r.person==p],fold)
        for key in POLICIES:
            heldout[key].extend(own[key])
        alt=evaluate(assess,fold)
        deltas.append(np.mean([a["score"]-b["score"] for a,b in zip(alt["conditional"],alt["latest"])]))
        read_disagreements.append(sum(r["slot"]!=s["slot"] for r,s in zip(alt["conditional"],trace["conditional"])))
    public["calibration_loo_physical_gaps"]=summarize(heldout)
    public["leave_one_calibrator_sensitivity"]=dict(conditional_minus_latest_range=[min(deltas),max(deltas)],
                assessment_schedules_changed_range=[min(read_disagreements),max(read_disagreements)])
    row=assess[0]
    timings=[]
    for _ in range(9):
        t=perf_counter_ns()
        for _ in range(200):
            pick_slot("conditional",row.yaw[:4],row.confidence[:4],config,row.index)
        timings.append((perf_counter_ns()-t)/200/1000)
    public["cost"]=dict(warm_conditional_selection_median_us=median(timings),max_online_reads=5,
                       prefix_yaw_confidence_float64_bytes=64,calibration_rate_table_float64_bytes=240,
                       analysis_wall_seconds=(perf_counter_ns()-start)*1e-9)
    dest=ROOT/"results/phase3/acquisition.json"
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(public,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
