"""Post-result development checks. Prior controls and cutoffs remain unchanged."""
import json
from time import perf_counter
import cv2
import numpy as np
from .sense import ROOT, warp, CENTERS, hist, EYES, unit
from .fit import fit, rows, HEADS, stack
from .scales import loaded, scene
from .pairs import pooled, scores, take, make, SPLITS, positions
from .evaluate import stats, cutoff, paired, bounds


def pair_func(name,d):
    nr=1 if name=="lamps" else 3
    def pair(v):
        g=pooled(v[:,:nr])
        if name=="walk":
            q=pooled(v[:,nr:].reshape(len(v),4,32,-1))
        elif name=="visit":
            q=v[:,nr+np.array([0,8,16,26,34,42])]
        else:
            q=v[:,nr:]
        if not np.allclose(np.linalg.norm(q[np.isfinite(q[...,0])],axis=-1),1.,atol=2e-5):
            raise ValueError('query must be a unit vector')
        return g,q
    s={}
    for key,v in d.items():
        if key.startswith("L"):
            continue
        if key.startswith("H"):
            side={a:pair(d[a+key[1:]]) for a in "HL"}
            for i in side:
                for j in side:
                    s[i+j+key[1:]]=scores(side[j][1],side[i][0])
        else:
            g,q=pair(v)
            s[key]=scores(q,g)
    return s


def manual():
    from research.phase6_lamps.check import MANUAL,PHOTOS,roster,eyes,PINS
    from hashlib import sha256
    import tarfile
    assert sha256(MANUAL.read_bytes()).hexdigest()==PINS[MANUAL]
    with tarfile.open(PHOTOS) as a:
        allowed={tag:k for k,(tag,_) in roster(a).items()}
    with tarfile.open(MANUAL) as a:
        return dict(eyes(a.extractfile("muct-landmarks/muct76-opencv.csv"),allowed))


def sources(name):
    from .sense import Measure
    sensor=Measure(ROOT/"models")
    truth=manual() if name=="lamps" else {}
    def read(image):
        sensor.net.setInput(cv2.dnn.blobFromImage(image,swapRB=True))
        return unit(sensor.net.forward("fc1").ravel())
    with np.load(ROOT/(name+"-depth.npz")) as f:
        values=dict(f)
    times=[]
    if name!="walk":
        values["fixedmask"]=np.full((*values["112"].shape[:2],198),np.nan,"f")
        values["maskonly"]=np.full_like(values["fixedmask"],np.nan)
        if truth:
            for key in ("pupils","detected_eyes"):
                values[key]=np.full_like(values["112"],np.nan)
        for pos,img,m in loaded(ROOT,name):
            if not np.isfinite(m).all():
                continue
            h,w=img.shape[:2]
            masked=img.copy()
            masked[h//10:9*h//10,w//7:6*w//7]=127
            values["fixedmask"][pos]=scene(masked)
            poly=cv2.transform(np.float32([[[0,0],[112,0],[112,112],[0,112]]]),cv2.invertAffineTransform(m))[0]
            blank=np.full_like(img,65)
            cv2.fillConvexPoly(blank,poly.round().astype("i"),(127,127,127))
            values["maskonly"][pos]=scene(blank)
            start=perf_counter()
            side=max(4,round(26/np.linalg.norm(m[0,:2])))
            for c in CENTERS[:2]:
                hist(warp(img,m,side,c,26))
            times.append((perf_counter()-start)*1e3)
            if pos in truth:
                face,state=sensor.locate(img)
                assert state=="ok"
                for key,pair in (("pupils",truth[pos]),("detected_eyes",face[4:8].reshape(2,2))):
                    a,b=pair
                    # Complex multiplication implementing the two-point similarity.
                    u=(complex(*(EYES[1]-EYES[0]))/complex(*(b-a)))
                    matrix=np.array([[u.real,-u.imag],[u.imag,u.real]])
                    transform=np.column_stack((matrix,EYES[0]-matrix@a))
                    values[key][pos]=read(warp(img,transform,112))
    return pair_func(name,values),np.percentile(times,[50,95]).tolist() if times else None


def transfer():
    raw={name:make(name)[0] for name in SPLITS}
    report={}
    selected=json.loads((ROOT/"fit.json").read_text())
    for name in raw:
        a=positions(name,0)
        b=positions(name,1)
        r={}
        for mode in ("norm","multi","context","non_sface"):
            for style in ("local","leave_out"):
                if mode=="norm":
                    val=raw[name][mode]
                else:
                    ids={k:positions(k,0) for k in raw if (k==name)==(style=="local")}
                    params=fit(*rows(raw,ids,HEADS[mode]),selected[mode]["penalty_inverse"])
                    val=stack(raw[name],HEADS[mode])@params[:-1]+params[-1]
                c=cutoff(take(val,a))
                r[mode+"_"+style]=dict(cut=c,**stats(take(val,b),c))
        report[name]=r
    return report


def run():
    cv2.setNumThreads(2)
    data={}
    times={}
    for k in SPLITS:
        data[k],times[k]=sources(k)
    results={}
    for name,table in data.items():
        source="lamps" if name=="walk" else name
        cal={k:take(data[source][k],positions(source,2)) for k in table}
        ids=np.arange(13) if name=="walk" else positions(name,3)
        test={k:take(s,ids) for k,s in table.items()}
        cuts={k:cutoff(v) for k,v in cal.items()}
        r={}
        for key,v in test.items():
            r[key]=dict(cut=cuts[key],**stats(v,cuts[key]))
            if key[:2] in ("HH","LL","LH","HL"):
                h="HH"+key[2:]
                r[key].update(fixed=stats(v,cuts[h]),against_intact=paired(v,test[h],cuts[key],cuts[h]))
        r["paired_224"]=bounds(cal,test,"HH224_56","LL224_56")
        results[name]=r
    return dict(detail=results,selective_two_ms_p50_p95=times,validation_transfer=transfer())


if __name__=="__main__":
    print(json.dumps(run(),indent=2,allow_nan=False))
