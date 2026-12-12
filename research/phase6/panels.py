"""Schedules for fixed cohorts. The model receives neither names nor labels."""
from pathlib import Path
import numpy as np
from .loop import gallery, pair_features, conventional


def load(root,role,field="x",variant="main"):
    folder=root/("features" if field=="x" else "legacy")/role
    n={"train":13,"cal":10,"test":16,"return":21}[role]
    def read(i,key):
        with np.load(folder/f"{i:02}_{key}.npz") as f:
            return f[field]
    references,records=[],[]
    for i in range(n):
        if role=="return":
            ref=read(i,"v0")[[0,8,16]]
            if variant=="exchange":
                ref[0]=read(i,"v1")[0]
            references.append(ref)
            for j in ((2,) if variant=="exchange" else (1,2)):
                records.append((i,"visit"+str(j),read(i,"v"+str(j))))
        else:
            references.append(read(i,"ref"))
            if variant=="pose":
                for j,r in enumerate(read(i,"pose")):
                    records.append((i,"linked" if j<4 else "extreme",r[None]))
                continue
            for cam in range(1,6 if role=="test" else 5):
                records.append((i,f"cam{cam}",read(i,"walk1"+str(cam))))
            if role=="test" and (folder/f"{i:02}_walk21.npz").exists():
                for cam in range(1,6):
                    records.append((i,"repeat",read(i,"walk2"+str(cam))))
    expected={"train":52,"cal":40,"test":105,"return":42}[role]
    if len(records)!=(expected if variant=="main" else 96 if variant=="pose" else 21):
        raise ValueError("missing scheduled series")
    owners,groups,rows=zip(*records)
    return np.stack(references),np.asarray(owners),np.array(groups),np.stack(rows)


def features(panel,mode="loop",period=4):
    refs,owners,_,series=panel
    g=gallery(refs)
    values=np.stack([pair_features(g,z,mode,period) for z in series])
    values[:,~g[-1].any(1)]=0
    y=owners[:,None]==np.arange(len(refs))
    return values.reshape(-1,*values.shape[2:]),y.ravel()


def baselines(panel):
    refs,_,_,rows=panel
    rows=[conventional(refs,z) for z in rows]
    return {k:np.stack([e[k] for e in rows]) for k in rows[0]}


def legacy(panel):
    from .observe import unit
    refs,_,_,rows=panel
    valid=np.isfinite(refs[:,:,0]).any(1)
    good=np.isfinite(rows[:,:,0]).any(1)
    s=unit(np.nansum(rows,1))@unit(np.nansum(refs,1)).T
    return np.where(good[:,None]&valid,s,np.nan)
