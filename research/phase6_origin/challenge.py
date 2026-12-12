"""Post-result controls, same 96 parents. No primary criterion changes."""
from io import BytesIO
import json
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from research.milestone.corruptions import apply, resample, as_rgb
from research.readout.pixels import ROOT, original_bytes, digest, batch_features, load
from .extract import BRANCHES, CHAINS, CACHE, N, select_sources, encoders
from .study import OUT, auc, get_scores, match, wins, DRAWS

LABELS = ("original", "control_sd", "taesd", "control_f1", "taef1")


def mse(im, target):
    return np.square(np.asarray(im, float)-target).mean()


def controls(images, original):
    edges = np.arange(16,257,4)
    errors = np.array([mse(resample(original, edge/256), original) for edge in edges])
    targets = [mse(im, original) for im in images]
    choice = np.argmin(abs(errors[:, None]-targets), axis=0)
    chosen = [resample(original, edge/256) for edge in edges[choice]]
    return chosen, edges[choice], errors[choice], targets


@torch.inference_mode()
def extract():
    from detector_runtime import community_model
    torch.set_num_threads(3)
    names, inventory = select_sources()
    codecs = encoders()
    processor, model, device = community_model()
    if device != "cpu":
        raise ValueError("CPU only")
    rows, edges, actual, intended = [], [], [], []
    start = perf_counter()
    with ZipFile(ROOT / ".runtime/development/official.zip") as archive:
        for i, h in enumerate(names[:N]):
            with Image.open(BytesIO(original_bytes(archive, inventory[h]))) as im:
                src = im.convert("RGB")
            tensor = torch.from_numpy(np.array(src)).permute(2, 0, 1)[None].float()/255
            recon = [as_rgb(codec.decoder(codec.encoder(tensor)).clamp(0, 1)[0].permute(1, 2, 0).numpy()*255)
                     for codec in codecs]
            rivals, e, a, t = controls(recon, src)
            edges.append(e)
            actual.append(a)
            intended.append(t)
            ordered = [src, rivals[0], recon[0], rivals[1], recon[1]]
            views = [apply(im, f"challenge/{name}/{h}", "dim_capture", 3)
                     for name, im in zip(LABELS, ordered, strict=True)]
            rows.append(batch_features(views, processor, model))
            if i % 16 == 0:
                print("Parent", i+1, perf_counter()-start, flush=True)
    with np.load(CACHE/"measurements.npz") as old:
        np.testing.assert_array_equal(old["mse"][:, 1:], intended)
        if str(old["digest"]) != digest(names):
            raise ValueError("changed roster")
    np.savez(CACHE/"challenge.npz", x=rows, edges=edges, mse=actual, target=intended,
             digest=digest(names), schedule=LABELS, seconds=perf_counter()-start)
    print("Done", perf_counter()-start, flush=True)



def paired(a, b, i):
    credit = wins(a-b)
    return dict(wins=int((a>b).sum()), ties=int((a==b).sum()), point=credit.mean(),
                ci95=np.percentile(credit[i].mean(1), [2.5,97.5]).tolist())


def contrast(old, new, i, j, threshold, draws):
    a, b = new[:, j], new[:, j-1]
    return dict(vs_original=paired(a, new[:,0], draws),
                vs_control=paired(a, b, draws),
                independent_codec_vs_old_original=paired(a, old[:,0], draws),
                first_codec_vs_new_matched_mse=paired(old[:,i], b, draws),
                first_codec_vs_new_original=paired(old[:,i], new[:,0], draws),
                independent_codec_vs_old_bicubic=paired(a, old[:,1], draws),
                auc_vs_original=auc(a, new[:,0]), auc_vs_control=auc(a, b),
                positives_in_control_codec=[int((x >= threshold).sum()) for x in (b, a)])


def residual(groups, profiles, rng):
    from research.perception.representations import fit
    from research.readout.study import linear
    (tx, ty), cal, (x,y) = groups
    train, _, z = [p[:, :15] for p in profiles]
    quality = linear(z, *fit(train,ty))
    raw, _, _ = get_scores((tx,ty), cal, x)
    logit = raw["scalar"][:,2]
    token = raw["token"][:,2]
    result = {}
    for caliper in (.5, .75, 1., 1.25, np.inf):
        f, r, dist = match(train, z, logit, y, .01*tx[...,0].std(), caliper)
        scores = [wins(s[f]-s[r]) for s in (quality, token, logit)]
        q, t, l = scores
        joint = np.histogram2d(q,t,bins=[[-.1,.1,.9,1.1]]*2)[0]
        result[str(caliper)] = dict(n=len(f), distance=dist.mean(), quality_token_logit=np.mean(scores,axis=1).tolist(),
                                    quality_by_token_wrong_tied_right=joint.astype(int).tolist(),
                                    token_minus_quality=paired(t, q, rng.integers(len(f), size=(DRAWS,len(f)))))
        result[str(caliper)]["token_minus_quality_difference_ci95"] = np.percentile(
            rng.choice(t-q, (DRAWS,len(f))).mean(1), [2.5,97.5]).tolist()
    return result


def run():
    names, _ = select_sources()
    with np.load(CACHE/"challenge.npz") as d, np.load(CACHE/"measurements.npz") as m:
        if str(d["digest"]) != str(m["digest"]) or str(d["digest"]) != digest(names):
            raise ValueError("parent groups")
        if d["schedule"].tolist() != list(LABELS) or d["x"].shape != (N,5,1160):
            raise ValueError("incomplete intervention")
        if (m["branches"].tolist() != list(BRANCHES) or m["chains"].tolist() != list(CHAINS)
                or m["x"].shape != (N,5,3,1160)
                or not np.isfinite(m["x"]).all() or not np.isfinite(d["x"]).all()):
            raise ValueError("invalid parent cache or nonfinite measurement")
        np.testing.assert_array_equal(m["mse"][:,1:], d["target"])
        err = np.abs(d["mse"] - d["target"])
        result = dict(n=N, scheduled=N*5, unresolved=0, seconds=float(d["seconds"]),
                      mean_errors=d["mse"].mean(0).tolist(), mean_absolute_mismatch=err.mean(0).tolist(),
                      max_absolute_mismatch=err.max(0).tolist(), edge_quartiles=np.percentile(d["edges"], [25,50,75],axis=0).tolist())
        x = np.concatenate((m["x"][:,:,2], d["x"]), axis=1)
    rng = np.random.default_rng(62006)
    draws = rng.integers(N, size=(DRAWS,N))
    groups, profiles, _, _ = load()
    scores, cuts, _ = get_scores(*groups[:2], x)
    result["source"] = residual(groups,profiles,rng)
    for k, score in scores.items():
        old, new = np.split(score,2,axis=1)
        result[k] = dict(real_flags=int((new[:,0]>=cuts[k]).sum()),
                         taesd=contrast(old,new,2,2,cuts[k],draws), taef1=contrast(old,new,3,4,cuts[k],draws))
    for i,j in ((2,2),(3,4)):
        # Comparison against original. Bootstrap whole parent histories, always with both labels.
        k = LABELS[j]
        diff = {}
        for name in ("token","scalar"):
            s = scores[name][:,5:]
            diff[name] = wins(s[:,j]-s[:,0])
        delta = diff["token"]-diff["scalar"]
        gap = result[k+"_gap"] = dict(point=delta.mean(), ci95=np.percentile(delta[draws].mean(1),[2.5,97.5]).tolist(),
            repairs=int((delta>0).sum()), regressions=int((delta<0).sum()))
        for label, a, b in (("original_field",i,0),("independent_fields",5+j,5)):
            f,r = scores["scalar"][:,a], scores["scalar"][:,b]
            mask = abs(f[:,None]-r) <= .01*groups[0][0][...,0].std()
            gap[label] = dict(near=int(mask.sum()), same_parent=int(mask.trace()))
    (OUT/"challenge.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["--extract"]:
        extract()
    elif not sys.argv[1:]:
        run()
    else:
        raise SystemExit("use --extract to measure or no arguments to score")
