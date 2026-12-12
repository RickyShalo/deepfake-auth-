"""Independent publisher inventory to scheduled observations. No learned filters."""
from hashlib import md5, sha1, sha256
import json
from pathlib import Path
import re
from urllib.parse import quote
from urllib.request import urlopen
from zipfile import ZipFile

RELEASE = "424e4895a0e01e473938db8117650f66e1b08eb5"
ZENODO = "920bdea0bffd10bdd28ad61efe8ccab399af905b84553eb72bf98468eb7d2d7b"
TREE = "a0569ea52c35f3c8aa41f5e0de08224bdd1f3ac6bfea6bcb7978b1ff074f05cb"
POSES = (23, 33, 43, 32, 34, 22, 42, 13, 53)


def inventory(root):
    raw = (root/"tree.json").read_bytes()
    data = json.loads(raw)
    if sha256(raw).hexdigest() != TREE or data["sha"] != RELEASE or data["truncated"]:
        raise ValueError("check release tree")
    files = {}
    for e in data["tree"]:
        p = e["path"]
        if e["type"] != "blob" or not p.startswith("frmdb/original/"):
            continue
        person = p.split("/")[2]
        photo = re.search(r"_Mugshots/Img_(\d\d)\.JPG$", p)
        clip = re.search(r"_Video([12])/.*Cam([1-5])\.mkv$", p)
        if photo and int(photo[1]) in POSES:
            key = (person, "photo", int(photo[1]))
        elif clip:
            key = (person, "walk"+clip[1], int(clip[2]))
        else:
            continue
        if key in files:
            raise ValueError("ambiguous slot")
        files[key] = e
    if len(files) != 39*len(POSES)+260 or len({v["sha"] for v in files.values()}) != len(files):
        raise ValueError("missing or duplicate original")
    return files


def roles(files):
    parts = {}
    for second, sizes in [(True,(4,4)), (False,(9,6))]:
        people = [p for p, t, i in files if t=="photo" and i==33 and
                  ((p,"walk2",1) in files)==second]
        a,b = sizes
        for j,p in enumerate(sorted(people,key=lambda k: sha256(("p6-frm-1/"+k).encode()).digest())):
            parts[p] = "train" if j<a else "cal" if j<a+b else "test"
    return parts


def verify(path, entry):
    raw = path.read_bytes()
    if len(raw)!=entry["size"] or sha1(b"blob %d\0"%len(raw)+raw).hexdigest()!=entry["sha"]:
        raise ValueError("FRMDB bytes disagree with release")


def fetch(root):
    from concurrent.futures import ThreadPoolExecutor
    from time import sleep
    entries = inventory(root)
    split = roles(entries)
    folder = root/"original"
    folder.mkdir(exist_ok=True,mode=0o700)
    def one(entry):
        out = folder/entry["sha"]
        if not out.exists():
            for i in range(4):
                try:
                    url = "https://raw.githubusercontent.com/airtlab/face-recognition-from-mugshots-database/"
                    with urlopen(url+RELEASE+"/"+quote(entry["path"]),timeout=60) as resp:
                        temp = out.with_suffix(".part")
                        temp.write_bytes(resp.read())
                    verify(temp,entry)
                    temp.replace(out)
                    break
                except Exception as exc:
                    if i==3:
                        return type(exc).__name__
                    sleep(2**i)
        verify(out,entry)
    for role in ("train","cal","test"):
        rows = [v for k,v in entries.items() if split[k[0]]==role]
        with ThreadPoolExecutor(4) as pool:
            errors = [r for r in pool.map(one,rows) if r]
        print(role,len(rows),"failed",len(errors),set(errors),flush=True)


if __name__ == "__main__":
    import sys
    fetch(Path(sys.argv[1]))


def prepare_returns(index, archives, root):
    """Copy only the approved transport bytes, with no access to evaluation archives."""
    if sha256(index.read_bytes()).hexdigest()!=ZENODO:
        raise ValueError("publisher index")
    entries = {Path(e["key"]).stem:e for e in json.loads(index.read_bytes())["files"]
               if e["key"].endswith(".zip")}
    if len(entries)!=43:
        raise ValueError("release size")
    selected = sorted(entries,key=lambda k: sha256(("phase1b-split-v1:"+k).encode()).digest())[:21]
    folder = root/"returns"
    folder.mkdir(mode=0o700,exist_ok=True)
    if any(folder.iterdir()):
        raise ValueError("stage returns only into an empty directory")
    for idx,p in enumerate(selected):
        entry=entries[p]
        full = archives/entry["key"]
        if full.exists():
            if "md5:"+md5(full.read_bytes()).hexdigest()!=entry["checksum"]:
                raise ValueError("zip integrity")
            src=full
            with ZipFile(src) as z:
                names=z.namelist()
        else:
            partial=archives/(entry["key"]+".rotation")
            receipt=json.loads((partial/"receipt.json").read_bytes())
            src=partial/"candidates.zip"
            members=(partial/"members.json").read_bytes()
            if (receipt["publisher_md5"]!=entry["checksum"] or receipt["size"]!=entry["size"]
                or receipt["members_sha256"]!=sha256(members).hexdigest()
                or receipt["candidates_sha256"]!=sha256(src.read_bytes()).hexdigest()):
                raise ValueError("partial archive integrity")
            names=json.loads(members)
        with ZipFile(src) as z:
            for j,visit in enumerate(("head","head2","head3")):
                prefix=f"{p}/video/{visit}/"
                files=sorted((x for x in names if x.startswith(prefix) and x[len(prefix):].isdigit()),
                             key=lambda x:int(x[len(prefix):]))
                for t in range(0,151,6):
                    if t<len(files) and files[t] in z.namelist():
                        (folder/f"{idx:02}-{j}-{t:03}").write_bytes(z.read(files[t]))


def stream(root,role):
    """Yield an entire scheduled series, with None in every unavailable slot."""
    import cv2
    import numpy as np
    if role=="return":
        for i in range(21):
            for j in range(3):
                paths=[root/"returns"/f"{i:02}-{j}-{t:03}" for t in range(0,151,6)]
                yield f"{i:02}_v{j}",[cv2.imread(str(p)) if p.exists() else None for p in paths],25,6
        return
    files=inventory(root)
    people=sorted(k for k,v in roles(files).items() if v==role)
    def path(key):
        entry=files[key]
        p=root/"original"/entry["sha"]
        verify(p,entry)
        return str(p)
    for i,p in enumerate(people):
        prefix=f"{i:02}_"
        yield prefix+"ref",[cv2.imread(path((p,"photo",k))) for k in POSES[:3]],0,0
        if role=="test":
            yield prefix+"pose",[cv2.imread(path((p,"photo",k))) for k in POSES[3:]],0,0
        for visit in ("walk1","walk2"):
            for cam in range(1,6):
                if (p,visit,cam) not in files or (role!="test" and (cam==5 or visit=="walk2")):
                    continue
                cap=cv2.VideoCapture(path((p,visit,cam)))
                n=round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps=cap.get(cv2.CAP_PROP_FPS)
                if n<=0:
                    # Missing container duration. Count decoded slots without measuring faces.
                    n=sum(1 for _ in iter(cap.grab,False))
                    cap.release()
                    cap=cv2.VideoCapture(path((p,visit,cam)))
                gap=round(fps/10)
                slots=(np.rint(np.linspace(0,n-1-3*gap,8)).astype(int)[:,None]+gap*np.arange(4)).ravel()
                if n<=0 or gap<=0 or not np.all(np.diff(slots)>0):
                    raise ValueError("invalid capture clock")
                out=[None]*len(slots)
                loc={k:j for j,k in enumerate(slots)}
                for t in range(n):
                    if not cap.grab():
                        break
                    if t in loc:
                        out[loc[t]]=cap.retrieve()[1]
                cap.release()
                yield prefix+visit+str(cam),out,fps,gap
