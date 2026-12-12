"""Validate a private, capture-level schedule before looking at either split."""
import csv
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path
import re

from research.perceptual.metrics import CHANGED, CONDITIONS


@dataclass(frozen=True)
class Capture:
    subject: str
    session: str
    capture: str
    role: str
    condition: str
    path: str
    sha256: str
    authorization: str
    origin: str
    source_id: str


def digest(data):
    return sha256(data).hexdigest()


def partition(people):
    ranked = sorted(set(people), key=lambda p: digest(("phase1b-split-v1:" + p).encode()))
    half = len(ranked) // 2
    if half < 2:
        raise ValueError("need at least two independent people in each split")
    return {"development": set(ranked[:half]), "evaluation": set(ranked[half:])}


def sampling_status(rows, groups):
    """Design/size checks only. Accuracy, power and adoption require separate evidence."""
    cells = defaultdict(list)
    for row in rows:
        if row.role == "probe":
            cells[row.subject, row.session].append(row.condition)
    people = groups["development"] | groups["evaluation"]
    visit_counts = defaultdict(int)
    for subject, _ in cells:
        visit_counts[subject] += 1
    required = sorted(("ordinary", *CHANGED))
    full = (all(visit_counts[p] == 2 for p in people)
            and all(sorted(conditions) == required for conditions in cells.values()))
    return dict(complete_primary_schedule=full, minimum_per_split=128,
                participants_by_split={s: len(ids) for s, ids in groups.items()},
                meets_primary_sampling_requirements=full and all(len(ids) >= 128 for ids in groups.values()))


def read_schedule(manifest, *, primary, contents=None):
    if contents is None:
        contents = manifest.read_bytes()
    with StringIO(contents.decode("utf-8"), newline="") as stream:
        reader = csv.DictReader(stream)
        if sorted(reader.fieldnames or []) != sorted(Capture.__annotations__):
            raise ValueError("manifest columns must match the documented schema")
        rows = [Capture(**r) for r in reader]
    people = defaultdict(list)
    seen = {key: set() for key in ("capture", "source_id", "sha256", "path")}
    for row in rows:
        people[row.subject].append(row)
        keys = (row.subject, row.session, row.capture, row.source_id, row.authorization)
        if any(not value or value.strip() != value for value in keys):
            raise ValueError("missing identity, capture, session, source or authorization")
        if row.origin != "capture" or row.condition not in CONDITIONS or row.role not in ("probe", "enroll"):
            raise ValueError("only documented original captures and known roles/conditions are accepted")
        if bool(row.path) != bool(row.sha256):
            raise ValueError("a missing scheduled capture must omit both path and digest")
        if row.path:
            path = Path(row.path)
            full = (manifest.parent / path).resolve()
            if path.is_absolute() or not full.is_relative_to(manifest.parent.resolve()):
                raise ValueError("image path escapes the private cohort directory")
            if not re.fullmatch("[0-9a-f]{64}", row.sha256):
                raise ValueError("invalid SHA-256 digest")
        for key in seen:
            value = str(full) if key == "path" and row.path else getattr(row, key)
            if value and value in seen[key]:
                raise ValueError(f"{key} was reused across observations")
            seen[key].add(value)

    for person_rows in people.values():
        enroll = [r for r in person_rows if r.role == "enroll"]
        probes = [r for r in person_rows if r.role == "probe"]
        sessions = {r.session for r in probes}
        if (len(enroll) != 3 or len({r.session for r in enroll}) != 1 or not probes
                or any(r.condition != "ordinary" or r.session in sessions for r in enroll)):
            raise ValueError("need three ordinary enrollment captures and disjoint probe visits")

    groups = partition(people)
    if primary:
        status = sampling_status(rows, groups)
        if not status["complete_primary_schedule"]:
            raise ValueError("primary requires two probe visits with all five conditions once per visit")
        if not status["meets_primary_sampling_requirements"]:
            raise ValueError("primary requires 128 people per split; use feasibility for smaller pilots")
    return rows, groups
