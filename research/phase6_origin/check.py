"""Independent arithmetic from measured arrays. No study code imports or media retrieval."""
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"results/phase6_origin"
LOCAL = ROOT/".runtime"


def ridge(tx, y, obs):
    mean, sd = tx.mean(0), tx.std(0)
    sd[sd < 1e-10] = 1
    x = (tx-mean)/sd
    # Independent augmented least-squares solver in standardized coordinates.
    a = np.vstack((x, np.eye(x.shape[1]) * (.1*np.linalg.norm(x))))
    z = np.r_[y-y.mean(), np.zeros(x.shape[1])]
    w = np.linalg.lstsq(a,z,rcond=None)[0]
    return ((obs-mean)/sd)@w+y.mean()


def area(fake, real):
    g = fake[:,None] - real[None,:]
    return ((g>0).sum()+.5*(g==0).sum())/g.size


def check_cardinality(prof, quality, dim, labels, width, result):
    f, r = np.where(labels == 1)[0], np.where(labels == 0)[0]
    dist = np.mean(((quality[f,None]-quality[r])/prof.std(0))**2, axis=2)**.5
    graph = abs(dim[f,None]-dim[r]) <= width
    for key, limit in (("all",np.inf),("matched",.5)):
        assignment = maximum_bipartite_matching(csr_matrix(graph & (dist<=limit)))
        assert result[key]["n"] == (assignment>=0).sum()


def main():
    primary = json.loads((OUT/"study.json").read_text())
    challenge = json.loads((OUT/"challenge.json").read_text())
    with np.load(LOCAL/"readout/fit.npz") as d:
        train = d["x"]
        z = train[...,8:392].reshape(-1,384)
        y = np.repeat(d["y"],3)
        prof = d["profile"][:,:15]
        ty = d["y"]
    with np.load(LOCAL/"readout/calibration.npz") as d:
        c = ridge(z,y,d["x"][...,8:392])[d["y"]==0].flatten()
        boundary = np.nextafter(np.sort(c)[-8], np.inf)
        np.testing.assert_allclose(boundary,primary["history"]["cutoffs"]["token"],atol=1e-10,rtol=0)
    with np.load(LOCAL/"readout/assessment.npz") as d:
        s = ridge(z,y,d["x"][...,8:392])
        f, r = s[d["y"]==1], s[d["y"]==0]
        grid = [[area(a,b) for b in r.T] for a in f.T]
        hist = primary["history"]
        np.testing.assert_array_equal(grid, hist["histories"]["token"]["auc"])
        np.testing.assert_equal(grid[1][2]-grid[2][1], hist["signed_shift"])
        quality = d["profile"][:,:15]
        qs = ridge(prof,ty,quality)
        np.testing.assert_equal(area(qs[d["y"]==1],qs[d["y"]==0]),hist["quality"]["all_source_features_auc"])
        check_cardinality(prof,quality,d["x"][:,2,0],d["y"],.01*train[...,0].std(),hist["quality"])
    exact, errors = {}, []
    with np.load(LOCAL/"phase6_origin/measurements.npz") as d:
        tokens = ridge(z,y,d["x"][...,8:392])
        for j, channel in enumerate(("clean","jpeg60","dim_capture/3")):
            row = primary["matched"][channel]["token"]
            scores = tokens[:,:,j]
            np.testing.assert_array_equal((scores>=boundary).sum(0), row["positive_counts"])
            np.testing.assert_array_equal([area(v,scores[:,0]) for v in scores.T[1:]], row["auc_vs_real"])
            errors.append(float(np.max(abs(scores.mean(0)-row["mean_scores"]))))
        for i,k in ((2,"taesd"),(3,"taef1")):
            wins = int(np.sum(tokens[:,i,2] > tokens[:,1,2]))
            assert wins == row["vs_bicubic"][k]["wins"] and not row["vs_bicubic"][k]["ties"]
            exact[k] = list(binomtest(wins,len(tokens)).proportion_ci(.9875))
    with np.load(LOCAL/"phase6_origin/challenge.npz") as d:
        scores = ridge(z,y,d["x"][...,8:392])
        for i,k in ((2,"taesd"),(4,"taef1")):
            for ref, key in ((0,"vs_original"),(i-1,"vs_control")):
                assert int((scores[:,i]>scores[:,ref]).sum()) == challenge["token"][k][key]["wins"]
    receipt = dict(checked_histories=36, exact_cardinalities=True, original_descriptor_auc_checked=True,
                   token_max_mean_difference=max(errors), token_boundary=boundary, exact_control_ci9875=exact,
                   challenge_pair_counts_checked=4)
    (OUT/"check.json").write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n")
    print(receipt)


if __name__ == "__main__":
    main()
