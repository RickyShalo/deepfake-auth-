"""Calibrated component scores under repeated evidence, using only the original development file."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = ("clean","jpeg80","resize128","dim")
THRESHOLD = 5.499437332153321


def source_arrays(rows):
    grouped = {"fit": {}, "calibration": {}}
    for row in rows:
        split, source, label = row["split"], row["sha256"], int(row["label"])
        if split not in grouped or label not in (0,1) or row["condition"] not in CONDITIONS:
            raise ValueError("unexpected split, label or transformation")
        key = grouped[split].setdefault(source, (label,{}))
        if key[0] != label or row["condition"] in key[1] or not np.isfinite(float(row["original"])):
            raise ValueError("inconsistent label, duplicate or nonfinite observation")
        key[1][row["condition"]] = float(row["original"])
    if set(grouped["fit"]) & set(grouped["calibration"]):
        raise ValueError("source crosses partitions")
    output = []
    for group in grouped.values():
        records = [group[k] for k in sorted(group)]
        if not records or any(set(r[1]) != set(CONDITIONS) for r in records):
            raise ValueError("incomplete source schedule")
        y = np.array([r[0] for r in records])
        if y.mean() != .5:
            raise ValueError("expected balanced development benchmark")
        x = np.array([[r[1][c] for c in CONDITIONS] for r in records])
        output.append((x,y))
    return output


def fit_score(x, labels, z, regularization=1.):
    mu,sd=x.mean(axis=0),x.std(axis=0)
    if np.any(sd<=0):
        raise ValueError("constant feature")
    fit=LogisticRegression(C=regularization,max_iter=1000,tol=1e-9).fit((x-mu)/sd,labels)
    weights=fit.coef_[0]/sd
    intercept=fit.intercept_[0]-mu@weights
    return z@weights+intercept, dict(weights=weights.tolist(),intercept=float(intercept))


def losses(log_odds, labels):
    labels=np.asarray(labels)
    return dict(log_loss=np.logaddexp(0.,(1-2*labels)*log_odds), brier=(expit(log_odds)-labels)**2)


def paired_mean(values, draws):
    """Average per source before jointly resampling all renditions."""
    per_source=np.asarray(values).reshape(len(values),-1).mean(axis=1)
    return dict(mean=float(per_source.mean()),
                ci95=np.percentile(per_source[draws].mean(axis=1),[2.5,97.5]).tolist())


def reliability_bins(score,truth):
    p=expit(score).ravel()
    y=np.broadcast_to(truth,score.shape).ravel()
    index=np.minimum((p*10).astype(int),9)
    bins=[]
    for k in range(10):
        use=index==k
        if use.any():
            bins.append(dict(bin=k,n=int(use.sum()),predicted=float(p[use].mean()),observed=float(y[use].mean())))
    return bins


def summarize(scores, labels, baseline, draws):
    all_loss={name:losses(s,labels) for name,s in scores.items()}
    result={}
    for name,loss in all_loss.items():
        result[name]=dict(scores={k:paired_mean(x,draws) for k,x in loss.items()},
                          delta_baseline={k:paired_mean(x-all_loss[baseline][k],draws) for k,x in loss.items()},
                          calibration_bins=reliability_bins(scores[name],labels))
    return result


def regularization_controls(x, y, z, t, draws):
    """Post-result check: repeated standardised columns reduce the L2 cost of a fixed margin."""
    replicated=np.repeat(x[:,:1],4,axis=1)
    repeated_probe=np.repeat(z[:,:1],4,axis=1)
    copies,_=fit_score(replicated,y,repeated_probe)
    clean_c4,_=fit_score(x[:,:1],y,z[:,:1],4.)
    joint_c1,_=fit_score(x,y,z)
    joint_rescaled,_=fit_score(x,y,z,.25)
    clean_c1,_=fit_score(x[:,:1],y,z[:,:1])
    joint_fit = dict(clean_c1=clean_c1,clean_c4=clean_c4,clean_copies_c1=copies,
                     joint_c1=joint_c1,joint_c_quarter=joint_rescaled)
    # Source arrays are digest-ordered. Create deterministic folds within each class on fit only.
    fold=np.empty(len(y),int)
    for c in (0,1):
        indices=np.flatnonzero(y==c)
        fold[indices]=np.arange(len(indices))%4
    tuned={}
    c_grid=[.25,1.,4.,16.,64.,256.]
    choices={}
    for name,train,test in (("clean",x[:,:1],z[:,:1]),("mean",x.mean(axis=1)[:,None],z.mean(axis=1)[:,None]),
                            ("joint",x,z)):
        validation=[]
        for parameter in c_grid:
            estimates=np.empty(len(y))
            for k in range(4):
                held=fold==k
                estimates[held],_=fit_score(train[~held],y[~held],train[held],parameter)
            validation.append(float(np.mean(losses(estimates,y)["log_loss"])))
        chosen=c_grid[int(np.argmin(validation))]
        choices[name]=dict(chosen=chosen,fit_cv_log_losses=validation)
        tuned[name],_=fit_score(train,y,test,chosen)
    return dict(max_clean_replication_equivalence_logodds_difference=float(np.max(abs(copies-clean_c4))),
                matched_strength=summarize(joint_fit,t,"clean_c4",draws),
                c_grid=c_grid,fit_cv=choices,fit_selected=summarize(tuned,t,"clean",draws))


def main():
    folder=ROOT/"results/sensory"
    path=folder/"development.csv"
    lock=json.loads((folder/"lock.json").read_text())
    if sha256(path.read_bytes()).hexdigest()!=lock["development_sha256"]:
        raise ValueError("original development evidence changed")
    with path.open() as f:
        (x,y),(z,t)=source_arrays(csv.DictReader(f))
    if (len(x),len(z))!=(384,512):
        raise ValueError("unexpected original development source counts")
    rng=np.random.default_rng(3093)
    draws=np.concatenate([rng.choice(np.flatnonzero(t==c),(2000,np.sum(t==c))) for c in (0,1)],axis=1)
    pooled,params=fit_score(x.reshape(-1,1),np.repeat(y,4),z[...,None])
    reference=lock["rules"]["recalibrated"]
    np.testing.assert_allclose(params["weights"],reference["weights"],rtol=1e-7)
    np.testing.assert_allclose(params["intercept"],reference["intercept"],rtol=1e-7)
    repeated=dict(raw=z,calibrated=pooled,exact_copy_aware=pooled,naive_four=4*pooled,naive_hundred=100*pooled)
    label=t[:,None]
    joint,weights=fit_score(x,y,z)
    clean,_=fit_score(x[:,:1],y,z[:,:1])
    mean,_=fit_score(x.mean(axis=1,keepdims=True),y,z.mean(axis=1,keepdims=True))
    comparison=dict(clean_only=clean,mean_score=mean,joint=joint)
    per_condition={}
    for j,c in enumerate(CONDITIONS):
        s=z[:,j]
        positive=s>=THRESHOLD
        per_condition[c]=dict(scored=len(s),scheduled=len(s),false_positive=int((positive & (t==0)).sum()),
            false_negative=int((~positive & (t==1)).sum()),real=int((t==0).sum()),synthetic=int(t.sum()),
            proper_scores={arm:{k:float(v.mean()) for k,v in losses(value[:,j],t).items()}
                           for arm,value in repeated.items()})
    report=dict(source="Original sensory development data, original-path scores only",
                source_file_sha256=lock["development_sha256"],fit_sources=len(y),assessment_sources=len(t),
                assessment_rows=len(t)*4, study_prior=.5,shipped_cutoff=THRESHOLD,scalar_calibrator=params,
                paired_copy_comparison=summarize(repeated,label,"calibrated",draws),
                per_condition=per_condition,
                actual_paired_renditions=summarize(comparison,t,"clean_only",draws),joint_calibrator=weights,
                joint_minus_mean={k:paired_mean(v-losses(mean,t)[k],draws) for k,v in losses(joint,t).items()},
                evaluation_input_pearson=np.corrcoef(z.T).tolist(),
                within_class_input_pearson={str(c):np.corrcoef(z[t==c].T).tolist() for c in (0,1)},
                condition_order=CONDITIONS)
    report["post_result_regularization_controls"]=regularization_controls(x,y,z,t,draws)
    (ROOT/"results/phase3/dependence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
