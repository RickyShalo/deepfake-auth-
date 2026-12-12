"""Metadata first. Split verification requires no detector or historical prediction file."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import csv
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT/".runtime/phase7_origin"
OUT = ROOT/"results/phase7_origin"
N = 96
BRANCHES = ("real", "taesd", "taef1", "stylegan")
SCENES = ("clean", "jpeg", "dim")
WHOLE = SCENES + ("second", "pixels", "lower")
VIEWS = [f"{scale}_{region}_{scene}" for scale in ("H", "L")
         for region, fields in (("full",WHOLE), ("patch",SCENES)) for scene in fields]


def digest(names):
    return sha256("".join(names).encode()).hexdigest()


def roster():
    lock = json.loads((ROOT/"results/sensory/lock.json").read_text())

    def rows(rel):
        path = ROOT/"results"/rel
        expected = (lock["source_manifest_sha256"] if rel == "sensory/sources.csv"
                    else lock["inputs"]["results/"+rel])
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("metadata drift")
        with path.open(newline="") as stream:
            yield from csv.DictReader(stream)

    groups = Counter()
    pool = {}
    for r in rows("development/inventory.csv"):
        groups[r["group"]] += 1
        if r["role"] == r["split"] == "train":
            pool[r["sha256"]] = r
    pool = {k:v for k,v in pool.items() if groups[v["group"]] == 1}
    old = list(rows("sensory/sources.csv"))
    excluded = {r["sha256"] for r in old}
    # External metadata for duplicate exclusion only.
    codes = []
    for r in rows("development/external-inventory.csv"):
        excluded.add(r["sha256"])
        codes.append(int(r["phash"],16))
    for salt, n in (("phase4d/1/",128), ("phase4-transfer/1/",128), ("phase4f/1/",256),
                    ("reassessment/factorial/1/",256), ("phase6/origin/1/", N)):
        selected = []
        for label in "01":
            candidates = [h for h,r in pool.items() if h not in excluded and r["label"]==label]
            candidates.sort(key=lambda h:sha256((salt+h).encode()).digest())
            for h in candidates:
                phash = int(pool[h]["phash"],16)
                if all((phash^code).bit_count()>4 for code in codes):
                    selected.append(h)
                    if len(selected) == (1+int(label))*n:
                        break
        if len(selected) != 2*n:
            raise ValueError("incomplete development schedule")
        excluded.update(selected)
    if digest(selected) != "a63ea59fda4e7a209d5f783d0f7f4ee68ae72e26e2350156ab0f02159b04c23b":
        raise ValueError("wrong Phase 6B parents")
    order = {s:sorted(r["sha256"] for r in old if r["split"]==s) for s in ("fit","calibration")}
    order["sample"] = selected
    all_names = sum(order.values(), [])
    if len({pool[h]["group"] for h in all_names}) != 384+512+2*N:
        raise ValueError("cross-split source group")
    return order, {k:pool[k] for k in all_names}


def dev(order, pool):
    data = {}
    for key, n in (("fit",384), ("calibration",512)):
        labels = np.array([int(pool[h]["label"]) for h in order[key]])
        with np.load(ROOT/f".runtime/readout/{key}.npz") as d:
            a = d["x"]
            if (str(d["digest"]) != digest(order[key]) or not np.array_equal(labels,d["y"])
                    or labels.sum() != n//2 or d["schedule"].tolist() != ["clean","jpeg60","dim_capture/3"]
                    or a.shape != (n,3,1160) or not np.isfinite(a).all()):
                raise ValueError("4F development mismatch")
            data[key] = a, labels
    return data
