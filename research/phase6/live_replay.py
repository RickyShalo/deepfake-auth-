"""Offline causal demonstration. No camera, persistence, verifier or claimed provenance."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from .loop import gallery,pair_features
from .observe import Sensor,DIM
from .study import readers
from .learn import predict


class Disclosure:
    """A finite schedule of delayed reads. The next reader cannot run before its forecast."""
    def __init__(self,callbacks,log,read):
        self.callbacks=callbacks
        self.log=log
        self.read=read

    def __len__(self):
        return len(self.callbacks)

    def __iter__(self):
        seen=set()
        for t,callback in enumerate(self.callbacks):
            if len(self.log)!=t+1 or self.log[-1]["slot"]!=t:
                raise RuntimeError("observation requested before prediction")
            image=callback()
            if image is not None:
                key=sha256(image.tobytes()).digest()
                if key not in seen:
                    seen.add(key)
                    status,row=self.read(image)
                else:
                    status,row="duplicate",None
            else:
                status,row="missing",None
            self.log[-1]["status"]=status
            yield row if row is not None else np.full(DIM,np.nan,dtype="f")


def timeline(refs,callbacks,read,nets,cut,period):
    """Read each input once, then expose cumulative and current-support states separately."""
    if not callbacks or period<1:
        raise ValueError("declare nonempty schedule")
    log=[]
    rows=Disclosure(callbacks,log,read)
    gallery_data=gallery(refs)
    seq=pair_features(gallery_data,rows,period=period,log=log)
    seq[~gallery_data[-1].any(1)]=0
    for i,record in enumerate(log):
        votes=predict(nets,seq[:,:i+1])
        logits=votes.mean(0).astype(float)
        record.update(score=[float(s) if np.isfinite(s) else None for s in logits],
                      seed_span=[float(s) if np.isfinite(s) else None for s in np.ptp(votes,axis=0)],
                      matches=(logits>=cut).tolist(),current_measured=record["status"]=="ok",
                      origin="unmeasured",prompt="unmeasured")
    return log


def originals(root,reference_rgb,callbacks,cut,period):
    """In-memory, already authorized RGB only. Callbacks return RGB or None."""
    sensor=Sensor(root/"models")
    def read(image):
        original=np.asarray(image)
        if original.ndim!=3 or original.shape[-1]!=3 or original.dtype!=np.uint8:
            raise ValueError("RGB uint8 required")
        state,row,_=sensor.read(original[:,:,::-1].copy())
        return state,row
    gallery_rows=[]
    for image in reference_rgb:
        _,row=read(image)
        gallery_rows.append(np.full(DIM,np.nan,dtype="f") if row is None else row)
    return timeline(np.stack(gallery_rows)[None],callbacks,read,readers(root)["loop"],cut,period)


def fabricated(switch=True):
    """Invent vectors, without any face or participant-derived observations."""
    r=np.zeros((2,3,DIM),dtype="f")
    for i in range(2):
        r[i,:,i]=1
        r[i,:,128+i:-9:1024]=1
        r[i,:,-9:]=[.85,0,.5,.45,.25,.93,10,52,15]
    initial=r[0,0].copy()
    initial[-9:]=[.08,.7,.35,.45,.09,.58,3,20,4]
    views=[initial]
    for t in range(1,5):
        view=r[int(switch),0].copy()
        view[-7]=.4+.045*t
        views.append(view)
    return r,[lambda v=v:v for v in [*views,None]]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step",action="store_true")
    parser.add_argument("--root",type=Path,default=Path(".runtime/phase6"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    nets=readers(args.root)["loop"]
    c=1.9379805326461794  # Separate Phase 6 gallery-calibration cutoff.
    print("Invented features • clip evidence only • origin and current prompt unmeasured")
    print("Cutoff",round(c,3),"• spread is the range across three fits, not a probability")
    for switch in (True,False):
        refs,calls=fabricated(switch)
        print("Changed appearance" if switch else "Consistent appearance")
        for record in timeline(refs,calls,lambda row:("ok",row),nets,c,6):
            expected=record["expected"]
            print("Slot",record["slot"],"· predicted center",np.round(expected,3) if expected else "unavailable")
            if args.step:
                input("Enter to reveal the measurement ")
            print(" ",record["status"],"· center",np.round(record.get("measured",[]),3),
                  "· logits",np.round(record["score"],3),"· spread",np.round(record["seed_span"],3),
                  "· clip matches A/B",record["matches"])
            if record.get("innovation",[0])[0]:
                print("  Appearance discrepancy",round(record["innovation"][1],3),
                      "· center error in box widths",round(record["innovation"][2],3))
            if record["status"]!="ok":
                print("  No current measurement. Earlier evidence remains historical.")


if __name__=="__main__":
    main()
