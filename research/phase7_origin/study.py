"""Paired operating outcomes on development groups. No changes to the live screen."""
import json
from time import perf_counter

import numpy as np

from research.phase6_origin.study import get_scores, auc, wins
from research.perception.representations import fit
from research.readout.pixels import TOKEN
from .design import N, VIEWS, BRANCHES, SCENES, ROOT, OUT, WORK, dev, roster, digest
from .extract import BLOCK, schedule, block_key

CAL = 256
PAIRS = {f"{side}_both_{scene}": (f"{side}_full_{scene}",f"{side}_patch_{scene}")
         for side in "HL" for scene in SCENES}
PAIRS.update({f"{side}_full_late":(f"{side}_full_dim",f"{side}_full_second") for side in "HL"})
ARMS = VIEWS + list(PAIRS)
DRAWS, REFITS = 2000, 300


def check_history():
    for name, expected in {
            "readout/fit": "94ecfe89ef6d2f068ca42f0d5fe85fdf9a4793048ba67b47170473dfb49d54a4",
            "readout/calibration": "f50c0bd0becf8a7c9c00ac38bc548148e64970d79194c66a7ceaaa73e47552cf",
            "phase6_origin/measurements": "ffb597b38740532b18b80e6ced6ab55ce229e7f64308554ff7efd9a554c18f57"
    }.items():
        from hashlib import sha256
        if sha256((ROOT/f".runtime/{name}.npz").read_bytes()).hexdigest() != expected:
            raise ValueError(f"historical array changed: {name}")


def read():
    check_history()
    cases,_ = schedule()
    if len(cases) != CAL+len(BRANCHES)*N:
        raise ValueError("changed panel")
    x = np.empty((len(cases),len(VIEWS),1160))
    timing, deviations, peaks, storage = [], [], [], 0
    for i in range(0,len(cases),BLOCK):
        path = WORK/f"block-{i:03d}.npz"
        storage += path.stat().st_size
        with np.load(path) as d:
            z = d["x"]
            if str(d["digest"]) != block_key(cases[i:i+BLOCK]) or z.shape != (BLOCK,len(VIEWS),1160):
                raise ValueError("key or schedule differs")
            if not np.isfinite(z).all() or d["timing"].shape != (1+len(VIEWS),):
                raise ValueError("invalid measurement")
            x[i:i+BLOCK] = z
            timing.append(d["timing"])
            deviations.extend(d["parity"])
            peaks.append(int(d["rss"]))
    np.testing.assert_array_equal(x[:,:3], np.stack([row for _,_,row in cases]))
    elapsed = np.array(timing)
    run = elapsed[:,1:]>0
    costs = {}
    for region in ("full","patch"):
        cols = np.array([region in v for v in VIEWS])
        durations = elapsed[:,1:][run & cols]/BLOCK
        costs[region] = dict(p50_p95_ms=np.percentile(durations*1000,[50,95]).tolist(),
                             batches=len(durations), seconds=durations.sum()*BLOCK)
    receipt = dict(schedule_digest=block_key(cases), rows=len(cases), views=VIEWS,
                   measured=len(cases)*len(VIEWS), new=int(run.sum()*BLOCK)-len(deviations)*BLOCK, reused=len(cases)*3, unresolved=0,
                   parity_n=len(deviations)*BLOCK, max_abs_parity=float(max(deviations)),
                   peak_process_bytes=max(peaks), stored_bytes=storage,
                   preparation_seconds=elapsed[:,0].sum(), costs=costs)
    return x,receipt


def extend(scores):
    m = np.column_stack([(scores[:,VIEWS.index(i)]+scores[:,VIEWS.index(j)])*.5
                         for i,j in PAIRS.values()])
    return np.column_stack((scores,m))


def cutoff(real):
    """Strictly above third-largest of 256 independent real calibration parents."""
    if real.shape[-2]!=CAL or not np.isfinite(real).all():
        raise ValueError("incomplete real calibration")
    return np.nextafter(np.partition(real,-3,axis=-2)[...,-3,:],np.inf)


def split(scores):
    return scores[:CAL], scores[CAL:].reshape(N,len(BRANCHES),-1)


def operating(scores, original):
    real_cal, obs = split(scores)
    c = cutoff(real_cal)
    tables = {"pooled_boundary":float(original), "by_view_boundary":c.tolist(), "metrics":{}}
    for j, arm in enumerate(ARMS):
        v = obs[:,:,j]
        real = np.sort(v[:,0])
        tables["metrics"][arm] = dict(
            auc_vs_real=[auc(value, v[:,0]) for value in v.T[1:]],
            codec_wins_vs_parent=wins(v[:,1:3]-v[:,0:1]).sum(0).tolist(),
            fixed=(v>=original).sum(0).tolist(), recalibrated=(v>=c[j]).sum(0).tolist(),
            above_max=(v>real[-1]).sum(0).tolist(), above_second=(v>real[-2]).sum(0).tolist())
    return tables


def paired(a,b):
    """Changes in positive calls. A positive can be a false alarm."""
    n = int(b.sum())
    return dict(left=int(a.sum()), right=n, newly_positive=int((a&~b).sum()),
                newly_negative=int((b&~a).sum()), delta=float(a.mean()-b.mean()),
                relative_change=float((a.sum()-n)/n) if n else None)


def comparisons():
    c = {}
    for region in ("full","patch","both"):
        for scene in SCENES:
            c[f"detail_{region}_{scene}"] = (f"H_{region}_{scene}",f"L_{region}_{scene}")
    for side in "HL":
        for scene in SCENES:
            for a in ("patch","both"):
                c[f"{side}_{a}_vs_full_{scene}"] = (f"{side}_{a}_{scene}",f"{side}_full_{scene}")
        for alt in ("dim","second","late","lower"):
            c[f"{side}_early_vs_{alt}"] = (f"{side}_full_pixels",f"{side}_full_{alt}")
    return c


def contrast(scores, original, seed):
    c,v = split(scores)
    transferred = v >= cutoff(c)
    fixed = v >= original
    tails = np.sort(v[:,0,:],axis=0)
    summaries = {}
    for k,(left,right) in comparisons().items():
        i,j = ARMS.index(left), ARMS.index(right)
        summaries[k] = dict(left=left,right=right)
        for name,flags in (("fixed",fixed),("calibrated",transferred)):
            summaries[k][name] = [paired(a,b) for a,b in zip(flags[:,:,i].T,flags[:,:,j].T,strict=True)]

    # Keep each source's full set of views intact. Codec contrasts share the real draw.
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(DRAWS//50):
        real, fake = [rng.integers(N,size=(50,N)) for _ in (0,1)]
        boundary = cutoff(c[rng.integers(CAL,size=(50,CAL))])
        obs = v[real]
        obs[:,:,3] = v[fake,3]
        draws.append((obs >= boundary[:,None,None,:]).mean(axis=1))
    d = np.concatenate(draws)
    for row in summaries.values():
        a,b = ARMS.index(row["left"]),ARMS.index(row["right"])
        row["calibrated_delta_ci95"] = np.percentile(d[:,:,a]-d[:,:,b],[2.5,97.5],axis=0).T.tolist()
    high, low = [np.array([ARMS.index(f"{side}_full_{name}") for name in SCENES]) for side in "HL"]
    primary = {}
    for name,flags in (("fixed",fixed),("calibrated",transferred),
                       ("above_max",v>tails[-1]),("above_second",v>tails[-2])):
        primary[name] = [paired(f[:,high],f[:,low]) for f in flags.transpose(1,0,2)]
    diff = (d[:,:,high]-d[:,:,low]).mean(axis=2)
    primary["calibrated_delta_ci95"] = np.percentile(diff,[2.5,97.5],axis=0).T.tolist()
    primary["calibrated_positive_fraction_bootstrap"] = (diff>0).mean(0).tolist()
    primary["draws"] = len(diff)
    primary["criteria_met"] = bool(primary["calibrated"][3]["delta"] >= .05 and
                                  primary["calibrated_delta_ci95"][3][0]>0 and
                                  np.all(transferred[:,0,high].sum(0) <= transferred[:,0,low].sum(0)))
    return primary,summaries


def fit_sensitivity(groups, x):
    # Full 4F ridge refit. x includes independent calibration observations first.
    train,labels = groups["fit"]
    rng = np.random.default_rng(71202)
    cols = [VIEWS.index(f"{side}_full_{s}") for side in "HL" for s in SCENES]
    chosen = np.ascontiguousarray(x[:,cols,TOKEN])
    out = []
    for _ in range(REFITS):
        ids = np.concatenate([rng.choice(i,len(i)) for i in (np.where(labels==k)[0] for k in (0,1))])
        w,b = fit(train[ids,:,TOKEN].reshape(-1,384),np.repeat(labels[ids],3))
        c,v = split(chosen@w+b)
        cut = cutoff(c[rng.integers(CAL,size=CAL)])
        subset = v[rng.integers(N,size=N)]
        subset[:,3] = v[rng.integers(N,size=N),3]
        positive = subset>=cut
        out.append(positive[:,:,:3].mean(axis=(0,2))-positive[:,:,3:].mean(axis=(0,2)))
    return dict(draws=len(out), calibrated_delta_ci95=np.percentile(out,[2.5,97.5],axis=0).T.tolist())


def main():
    start = perf_counter()
    x,receipt = read()
    order,pool = roster()
    groups = dev(order,pool)
    receipt["rosters"] = {k:digest(v) for k,v in order.items()}
    raw, cuts, _ = get_scores(groups["fit"],groups["calibration"],x)
    baseline = json.loads((ROOT/"results/phase6_origin/study.json").read_text())["matched"]
    report = dict(receipt=receipt, arms=ARMS, branches=BRANCHES, readouts={})
    for name,s in raw.items():
        scores = extend(s)
        row = report["readouts"][name] = operating(scores,cuts[name])
        for k,scene in zip(("clean","jpeg60","dim_capture/3"),SCENES,strict=True):
            old = baseline[k][name]["positive_counts"]
            np.testing.assert_array_equal(row["metrics"][f"H_full_{scene}"]["fixed"],np.array(old)[[0,2,3,4]])
    report["primary"],report["descriptive"] = contrast(extend(raw["token"]),cuts["token"],71201)
    report["full_fit_sensitivity"] = fit_sensitivity(groups,x)
    report["analysis_seconds"] = perf_counter()-start
    print(report["primary"],report["full_fit_sensitivity"],report["receipt"])
    (OUT/"study.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
