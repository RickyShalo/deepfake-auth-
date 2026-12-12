"""Select the panel by hash using only the historical duplicate inventory."""
import csv
import hashlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INVENTORY = ROOT / "results/development/inventory.csv"
EXTERNAL = ROOT / "results/development/external-inventory.csv"
SIZES = {"fit": 192, "calibration": 256, "evaluation": 384}
SEED = "deepfake-auth-sensory-01/"


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def select_sources():
    inventory = read_csv(INVENTORY)
    group_sizes = Counter(r["group"] for r in inventory)
    external = read_csv(EXTERNAL)
    external_hashes = [int(r["phash"], 16) for r in external]
    external_bytes = {r["sha256"] for r in external}
    panel = []
    for label in ("0", "1"):
        candidates = (r for r in inventory if r["role"] == r["split"] == "train"
                      and r["label"] == label and group_sizes[r["group"]] == 1)
        ordered = sorted(candidates, key=lambda r: hashlib.sha256(
            (SEED + r["sha256"]).encode()).digest())
        accepted = []
        for row in ordered:
            phash = int(row["phash"], 16)
            if row["sha256"] in external_bytes or any((phash ^ h).bit_count() <= 4 for h in external_hashes):
                continue
            accepted.append(row)
            if len(accepted) == sum(SIZES.values()):
                break
        if len(accepted) != sum(SIZES.values()):
            raise ValueError("Insufficient eligible training sources.")
        start = 0
        for split, count in SIZES.items():
            for r in accepted[start:start + count]:
                panel.append(dict(split=split, path=r["path"], sha256=r["sha256"],
                                  label=r["label"], group=r["group"]))
            start += count
    return sorted(panel, key=lambda r: r["sha256"])
